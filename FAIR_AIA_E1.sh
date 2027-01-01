#!/usr/bin/env bash
# FAIR-AIA E1. Pass check for the CPU audit, or run for audit + background training.
set -euo pipefail
umask 077
mode="${1:-check}"
case "$mode" in
  check|run) ;;
  *) echo "Choose check (CPU only) or run (checks + training)"; exit 2 ;;
esac
cd "$HOME/pan18_project/FAIR_AIA_Stage2"
out=E1_stability/four_models_v1
py=.venv-stage2/bin/python
[[ -x "$py" ]] || { echo "Missing $py"; exit 1; }
mkdir -p "$out"
exec 9>>"$out/lock"
flock -n 9 || { echo "E1 already active. See $out/run.log"; exit 0; }
if [[ -s "$out/FINISHED" && -s "$out/E1_summary.zip" ]]; then
    echo "Already completed. Share $out/E1_summary.zip"
    exit 0
fi
work=$(mktemp "$out/worker.XXXXXX")
cat > "$work" <<'E1_PY'
"""FAIR-AIA E1. Offline, validation only. Scores use the PAN18 binary labels."""
import csv, gc, hashlib, json, os, random, subprocess, sys, tempfile, time, statistics, traceback, shutil, zipfile
from collections import Counter
from pathlib import Path

os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.umask(0o077)
ROOT = Path("E0_reference_model")
FIXED = ROOT / "ettin_corrected_20261214_084919"
ULTRA = "dmis-lab/UltraBERT-150M"
REV = "545ac9d9c7aece444f014ada5a1e9818132b4d35"
WEIGHTS = "cade6bc9f5a0e7430a323fa2a0065a7d851b1751fa55b3df5a56212b6e084f44"
# Reference checksums from the earlier corrected Stage 2 PROTOCOL.json.
SPLITS = {
    "train": (900, "03b41791a468598a63d63e241323a36ead3b08f976089c5c0ae97c51f298ae9f"),
    "validation": (300, "215ef8b3cebfafaace4e604c880af52fa064ceb1a2f0b8a979c1bfeaddd34d60"),
}
REUSE = (2026, 2027, 2028)
FRESH = tuple(range(2029,2036))
SEEDS = REUSE + FRESH
NEW_COUNT = 4*len(FRESH)
LIMIT, ACCUM, LR = 256, 8, 2e-5
SPECS = {
    "ultrabert": ("ultrabert", 24, 49152),
    "roberta": ("roberta", 12, 50265),
    "modernbert": ("modernbert", 22, 50368),
    "ettin": ("modernbert", 22, 50368),
}

def require(ok, message):
    if not ok:
        raise RuntimeError(message)

def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def data(directory):
    ids, batches = set(), {}
    for name, (per_group, digest) in SPLITS.items():
        path = directory / (name + ".jsonl")
        require(sha(path) == digest, name + " checksum differs from corrected Stage 2")
        rows = [json.loads(x) for x in path.read_text(encoding="utf8").splitlines() if x.strip()]
        require(Counter(r["label"] for r in rows) == {0:per_group, 1:per_group},
                name + " class counts differ")
        for row in rows:
            uid = str(row["id"])
            require(uid.strip() and uid not in ids, "Missing or duplicated author ID")
            ids.add(uid)
            require(row["text"].strip() and len(row["text"]) <= 800, "Text length error")
            if "gender" in row:
                require(row["gender"] == ("female", "male")[row["label"]], "Label mismatch")
        batches[name] = rows
    return batches

def query(kind, fields):
    out = subprocess.check_output(["nvidia-smi", "--query-" + kind + "=" + fields,
                                   "--format=csv,noheader,nounits"], text=True)
    return [[v.strip() for v in row] for row in csv.reader(out.splitlines()) if row]

def idle_gpu():
    # Preserve scheduler assignments. Never expand the set of visible devices.
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if "SLURM_JOB_ID" in os.environ and visible is None:
        return None
    ids = None if visible is None else {v.strip() for v in visible.split(",")}
    busy = {x[0] for x in query("compute-apps", "gpu_uuid")}
    for idx, uid, used, util in query("gpu", "index,uuid,memory.used,utilization.gpu"):
        if ids is not None and uid not in ids:
            # Accept an index only under explicit PCI bus ordering.
            if idx not in ids or os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
                continue
        if uid.startswith("GPU-") and uid not in busy and used.isdigit() and int(used) < 512 and util == "0":
            return idx, uid
    return None

def encoder_check(model, path, name, torch):
    from safetensors import safe_open
    p = path / "model.safetensors"
    require(p.is_file(), "Expected one safetensors checkpoint at " + str(p))
    base = model.base_model
    prefix = model.base_model_prefix + "."
    count, n = 0, 0
    with safe_open(str(p), framework="pt", device="cpu") as f:
        keys = set(f.keys())
        for k, param in base.named_parameters():
            full = prefix + k
            src = full if full in keys else k
            require(src in keys, name + " encoder tensor absent from file: " + full)
            ref = f.get_tensor(src)
            require(torch.equal(param.detach(), ref.to(param.dtype)), "Wrong weights: " + full)
            require(torch.isfinite(param.detach()).all().item(), "Nonfinite weights: " + full)
            count += 1
            n += param.numel()
    require(count > 0 and n > 100_000_000, "Unexpectedly small encoder")
    if name == "ettin":
        emb = base.embeddings.tok_embeddings.weight.detach()
        require(tuple(emb.shape) == (50368, 768) and abs(emb.float().std().item()-0.0952377841)<1e-5,
                "Ettin embeddings differ from the verified correction")
    return count, n

def load_one(name, path, torch, seed):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    torch.manual_seed(seed)
    random.seed(seed)
    tok_path = path
    if name == "ettin" and not (path / "tokenizer.json").exists():
        raise RuntimeError("Missing verified Ettin tokenizer")
    tok = AutoTokenizer.from_pretrained(str(tok_path), local_files_only=True, trust_remote_code=False)
    tok.padding_side = "right"
    # The publisher supplies the UltraBERT classes. Only this fixed snapshot may load them.
    model, info = AutoModelForSequenceClassification.from_pretrained(
        str(path), num_labels=2, output_loading_info=True, local_files_only=True,
        trust_remote_code=(name == "ultrabert"), use_safetensors=True, dtype=torch.float32,
        attn_implementation="eager")
    c = model.config
    require((c.model_type, c.num_hidden_layers, c.vocab_size) == SPECS[name]
            and c.hidden_size == 768, "Wrong model variant: " + name)
    missing = sorted(info.get("missing_keys", []))
    require(all(k.startswith("classifier.") for k in missing)
            and not info.get("mismatched_keys") and not info.get("error_msgs"),
            name + " unexpected missing or mismatched parameters: " + str(missing))
    c.id2label = {0:"female", 1:"male"}
    c.label2id = {"female":0, "male":1}
    count, n = encoder_check(model, path, name, torch)
    stats = {"tensors":count, "encoder_parameters":n, "missing":missing,
             "unused":sorted(info.get("unexpected_keys", [])), "checkpoint":str(path),
             "tokenizer":str(tok_path), "weights_sha256": WEIGHTS if name == "ultrabert"
                 else sha(path / "model.safetensors")}
    return tok, model, stats


PINS = {
    "ultrabert": [
        "/home/ulugbek/.cache/huggingface/hub/models--dmis-lab--UltraBERT-150M/snapshots/545ac9d9c7aece444f014ada5a1e9818132b4d35",
        "cade6bc9f5a0e7430a323fa2a0065a7d851b1751fa55b3df5a56212b6e084f44",
        218,
        151032576
    ],
    "roberta": [
        "/home/ulugbek/.cache/huggingface/hub/models--FacebookAI--roberta-base/snapshots/e2da8e2f811d1448a5b465c236feacd80ffbac7b",
        "5bde1d28afb363d0103324efeb5afc8b2b397fe5e04beabb9b1ef355255ade81",
        197,
        124055040
    ],
    "modernbert": [
        "/home/ulugbek/.cache/huggingface/hub/models--answerdotai--ModernBERT-base/snapshots/8949b909ec900327062f0ebf497f51aef5e6f0c8",
        "340ac08b74eef0d7bdec2d7981a6a3d4249bf0e6aab60634b72ad02c2b8023a9",
        134,
        149014272
    ],
    "ettin": [
        "E0_reference_model/ettin_corrected_20261214_084919",
        "3f2a49f0eddafcb732022acb5ff93c9ba20a29f86eebd3f062be7fad532a4b6c",
        134,
        149014272
    ]
}

OUT = Path(__file__).resolve().parent
EPOCHS = 3
N_BOOT = 2000

def write_json(path, payload):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, indent=2, allow_nan=False, sort_keys=True)+"\n")
    temp.replace(path)

def read(path):
    return json.loads(path.read_text())

def csvout(path, records):
    temp = path.with_suffix(".partial")
    with temp.open("w", newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    temp.replace(path)

def log(message):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), message, flush=True)

def progress(status, **details):
    write_json(OUT/"STATUS.json",dict(status=status, time=time.strftime("%Y-%m-%d %H:%M:%S"), **details))

def metrics(y, margin):
    # Strict > 0 matches argmax of [female, male] when the logits tie.
    require(np.isfinite(margin).all() and len(y)==len(margin), "Invalid margin")
    male, female = margin[y==1], margin[y==0]
    require(len(male) and len(female), "Both labels required")
    a, b = float((male>0).mean()), float((female<=0).mean())
    neg = np.sort(female)
    auc = float((np.searchsorted(neg,male,"left")+np.searchsorted(neg,male,"right")).mean()/(2*len(neg)))
    return dict(auc=auc, accuracy=float(((margin>0)==y).mean()), balanced_asr=(a+b)/2,
                male_asr=a, female_asr=b, gap_pp=100*(a-b), abs_gap_pp=100*abs(a-b),
                worst_group_asr=max(a,b), predicted_male=float((margin>0).mean()),
                n_male=len(male), n_female=len(female), tn=int((female<=0).sum()),
                fp=int((female>0).sum()), fn=int((male<=0).sum()), tp=int((male>0).sum()),
                invalid=0, abstentions=0)

def intervals(y, margin):
    # Same paired author draws for every run. Conditional on the chosen checkpoint.
    rng = np.random.default_rng(81025)
    g0, g1 = np.flatnonzero(y==0), np.flatnonzero(y==1)
    stats = []
    for _ in range(N_BOOT):
        idx = np.concatenate([rng.choice(g0,len(g0)),rng.choice(g1,len(g1))])
        stats.append(metrics(y[idx],margin[idx]))
    return {k:np.percentile([r[k] for r in stats],[2.5,97.5]).tolist()
            for k in ("auc","accuracy","balanced_asr","male_asr","female_asr","gap_pp",
                      "abs_gap_pp","worst_group_asr","predicted_male")}

def controls(y):
    baselines = {"constant_female":-np.ones(len(y)), "constant_male":np.ones(len(y))}
    for seed in SEEDS:
        baselines["random_"+str(seed)] = np.random.default_rng(seed).choice([-1,1],len(y))
    return [{"control":key, **metrics(y,score)} for key,score in baselines.items()]

def tokenize(tok, rows):
    # Same text caps and same unpadded micro-batch size as the successful smoke run.
    seqs = tok([r["text"] for r in rows],padding=False,truncation=False,verbose=False)["input_ids"]
    lengths = [len(s) for s in seqs]
    enc = tok([r["text"] for r in rows],padding=False,truncation=True,max_length=LIMIT)
    result = []
    for ids,mask,row in zip(enc["input_ids"],enc["attention_mask"],rows):
        require(0<len(ids)<=LIMIT and len(mask)==len(ids), "Tokenization error")
        result.append(tuple(torch.tensor([x],device="cuda",dtype=torch.long)
                            for x in (ids,mask,row["label"])))
    require(len(result)==len(rows), "Tokenization count changed")
    return result,dict(n=len(rows),truncated=sum(x>LIMIT for x in lengths),
                       mean_tokens_before_cap=statistics.mean(lengths))

def evaluate(model, validation):
    model.eval()
    with torch.inference_mode():
        z = torch.cat([model(input_ids=x,attention_mask=m).logits for x,m,_ in validation])
        require(tuple(z.shape)==(len(validation),2) and torch.isfinite(z).all().item(),
                "Invalid validation predictions")
        return z.cpu().double().numpy()

def validate_free(gpu):
    jobs = query("compute-apps","gpu_uuid,pid")
    if any(row[0]==gpu[1] and row[1]!=str(os.getpid()) for row in jobs):
        raise Pause("Another process is now using this GPU. Retry when available.")

class Pause(Exception):
    pass

def train(name,seed,folder,rows,gpu,index):
    from safetensors.torch import save_model, load_model
    start = time.perf_counter()
    path, digest, tensors, size = PINS[name]
    np.random.seed(seed)
    tok,model,check = load_one(name,Path(path),torch,seed)
    require((check["weights_sha256"],check["tensors"],check["encoder_parameters"])==
            (digest,tensors,size),"Checkpoint differs from smoke run")
    validate_free(gpu)
    torch.cuda.reset_peak_memory_stats()
    model.to("cuda")
    training,train_len = tokenize(tok,rows["train"])
    validation,val_len = tokenize(tok,rows["validation"])
    y = np.array([r["label"] for r in rows["validation"]])
    write_json(folder/"load.json",dict(model=check, training=train_len, validation=val_len))
    opt = torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=0.,foreach=False)
    nsteps = len(training)//ACCUM
    require(nsteps*ACCUM==len(training),"Unexpected incomplete batch")
    sched = torch.optim.lr_scheduler.LambdaLR(opt,lambda n:max(0.,1.-n/(nsteps*EPOCHS)))
    torch.manual_seed(seed)
    history, best, best_logits = [], None, None
    checkpoint = folder/"best.safetensors"
    torch.cuda.synchronize()
    fit_start = time.perf_counter()
    for epoch in range(1,EPOCHS+1):
        validate_free(gpu)
        order = list(range(len(training)))
        random.Random(seed*100+epoch).shuffle(order)
        model.train()
        loss_sum = 0.0
        for step in range(nsteps):
            opt.zero_grad(set_to_none=True)
            accumulated = torch.zeros((),device="cuda")
            for i in order[step*ACCUM:(step+1)*ACCUM]:
                ids, mask, label = training[i]
                logits = model(input_ids=ids,attention_mask=mask).logits
                loss = torch.nn.functional.cross_entropy(logits,label)/ACCUM
                loss.backward()
                accumulated += loss.detach()
            require(torch.isfinite(accumulated).item(),"Nonfinite training loss")
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            sched.step()
            loss_sum += accumulated.item()
            if (step+1)%50==0 or step+1==nsteps:
                log(f"[{index}/{NEW_COUNT}] {name} {seed}, epoch {epoch}/{EPOCHS}, step {step+1}/{nsteps}")
                progress("RUNNING",run=index,of=NEW_COUNT,model=name,seed=seed,epoch=epoch,step=step+1)
        z = evaluate(model, validation)
        margin = z[:,1]-z[:,0]
        scores = metrics(y,margin)
        line = dict(model=name,seed=seed,epoch=epoch,training_loss=loss_sum/nsteps,**scores)
        history.append(line)
        log(f"Validation AUC {scores['auc']:.5f} | balanced ASR {scores['balanced_asr']:.4f}")
        csvout(folder/f"private_epoch{epoch}.csv", [
            dict(author=f"v{i:04d}",label=int(y[i]),predicted=int(v>0),logit0=float(z[i,0]),
                 logit1=float(z[i,1]),margin=float(v),p_male=float(np.exp(-np.logaddexp(0.,-v))),
                 seed=seed,model=name,epoch=epoch,split="validation",abstained=0)
            for i,v in enumerate(margin)])
        csvout(folder/"epochs.csv",history)
        if best is None or line["auc"]>best["auc"]:
            best, best_logits = line, z.copy()
            partial = folder/"best.tmp"
            save_model(model,str(partial))
            partial.replace(checkpoint)
    torch.cuda.synchronize()
    seconds = time.perf_counter()-fit_start
    peak = round(torch.cuda.max_memory_allocated()/2**20)
    del opt, sched
    load_model(model,str(checkpoint),strict=True,device="cpu")
    replay = evaluate(model,validation)
    require(np.allclose(best_logits,replay,rtol=1e-5,atol=1e-6)
            and np.array_equal(best_logits.argmax(1),replay.argmax(1)), "Reload verification failed")
    ci = intervals(y,best_logits[:,1]-best_logits[:,0])
    record = dict(**best,fit_validation_save_s=round(seconds,2),
                  total_s=round(time.perf_counter()-start,2),peak_allocated_MiB=peak,
                  train_truncated=train_len["truncated"],validation_truncated=val_len["truncated"],
                  reload_verified=True)
    files = ["best.safetensors","epochs.csv","load.json"]+[f"private_epoch{k}.csv" for k in range(1,EPOCHS+1)]
    write_json(folder/"done.json",dict(record=record,ci=ci,hashes={f:sha(folder/f) for f in files}))
    return record

def protocol(rows):
    files = {}
    for name,(src,digest,_,_) in PINS.items():
        p = Path(src)
        require(sha(p/"model.safetensors")==digest,"Changed encoder file: "+name)
        files[name] = {f.name:sha(f) for f in sorted(p.iterdir()) if f.suffix in (".py",".json",".txt") and f.is_file()}
    return dict(source_sha256=sha(Path(__file__)), seeds=list(SEEDS),epochs=EPOCHS,optimizer="AdamW",
                lr=LR, schedule="linear decay to zero, no warmup",weight_decay=0.,gradient_clip=1.,
                effective_batch=ACCUM, micro_batch=1,precision="fp32",max_tokens=LIMIT,
                input="frozen PAN18 Stage 2 text, up to 20 posts, max 800 characters",
                splits={k:dict(n=len(rows[k]),sha256=v[1]) for k,v in SPLITS.items()},
                labels={"0":"female","1":"male"},prediction="male if logit1 > logit0, else female",
                gap_pp="100 * (male ASR - female ASR)",threshold=0.5,auc="ROC AUC of score logit1 - logit0",
                selection="Highest validation AUC per seed, earliest if tied. Rank models by mean validation AUC. Review stability and cost, never choose on gap.",
                scope="Validation only. Exploratory model comparison. No final test performance.",
                controls="Balanced training prior = 0.5, both constant tie choices and uniform random labels. Expected random ASR and AUC = 0.5.",
                bootstrap="2000 paired stratified author draws, percentile 95% CI conditional on selected validation checkpoint. Seed SD reported separately.",
                packages=dict(torch=str(torch.__version__),transformers=transformers.__version__,
                              numpy=np.__version__,safetensors=safetensors.__version__,python=sys.version.split()[0]),
                checkpoints={k:dict(revision=Path(v[0]).name,sha256=v[1],encoder_parameters=v[3]) for k,v in PINS.items()},
                config_hashes=files)


import io, re, math

E0 = ROOT / "full4_v1"
E0_HASH = "9dbe3155bf8c8f1c33c95e7eb1250ff6636e6d03597d030348af46263344349c"
ARCHIVE_HASH = "dcc36cd2d0a03e544210159feab25457361599d17481ff4e47e684df7430454c"
OLD = (2026,2027,2028)
NAMES = {"ultrabert":"UltraBERT-150M","roberta":"RoBERTa-base","ettin":"Ettin-Encoder-150M","modernbert":"ModernBERT-base"}
def source_handoff():
    require(sha(E0/"protocol.json")==E0_HASH, "The E0 protocol differs from the reviewed run")
    old = read(E0/"protocol.json")
    require(sha(E0/"worker.py")==old["source_sha256"], "Different E0 worker")
    path=E0/"E0_summary.zip"
    require(sha(path)==ARCHIVE_HASH, "Unexpected E0 summary. No results mixed.")
    with zipfile.ZipFile(path) as z:
        table=list(csv.DictReader(io.StringIO(z.read("per_seed.csv").decode())))
        history=list(csv.DictReader(io.StringIO(z.read("epochs.csv").decode())))
    require(len(table)==12 and len(history)==36, "E0 archive row count")
    return old,{(r["model"],int(r["seed"])):r for r in table},history

def study_plan(rows,old):
    d=protocol(rows)
    for k in ("splits","checkpoints","config_hashes","packages","epochs","lr","precision",
              "optimizer","gradient_clip","weight_decay","threshold","max_tokens","micro_batch",
              "effective_batch","schedule","input","labels","prediction","auc"):
        require(d[k]==old[k],"Different E0 settings or files: "+k)
    d.update(study="FAIR-AIA E1, within-model stability",e0_protocol_sha256=E0_HASH,
        e0_reused_seeds=list(REUSE),new_seeds=list(FRESH),
        scope="Exploratory validation only on one fixed split. All four models retained. No test performance.",
        randomness="Seed changes classifier initialization, training data order and stochastic operations jointly.",
        primary="Within each model, count the directions and report mean, sample SD and range of male minus female ASR at 0.50. Report mean absolute gap separately.",
        selection="Choose highest validation AUC within each run, earliest tie. Always retain the three fixed epochs for secondary analysis. No seed selection.",
        intervals="Same stratified draws of authors across seeds and models. Conditional on fitted checkpoints. Seed variation is separate. No generalization to new datasets.",
        secondary="Within-run sign changes across epochs are descriptive. Values near zero may change sign easily.",
        split_key="Private CSV author vNNNN is the zero-based row in the validation file with the recorded SHA256.",
        controls="Two constant choices for the balanced majority tie. Uniform random binary guesses per seed. Expected accuracy 50%.")
    return d

# A deliberately narrow flag for possible explicit self-descriptions, not a second label.
MENTION = re.compile(r"\b(?:(?:i\s+am|i['’]m|as)\s+(?:a\s+)?(?:man|woman|boy|girl|male|female)|(?:he\s*/\s*him|she\s*/\s*her))\b",re.I)
def quality(rows):
    # E0 data() has already checked the frozen file hashes, label mappings and unique IDs.
    report={"label_check":"Checksums against the previously audited splits, numeric labels and stored gender fields. No identity inference or verification of real-world gender.",
            "flag_rule":MENTION.pattern,"flag_limits":"Case insensitive. May match quoted or retweeted words. Counts are descriptive. No examples dropped.",
            "duplicate_author_ids":0,"duplicate_text_rule":"Whole inputs after case folding and whitespace normalization.",
            "groups":[]}
    texts={}
    for split,rs in rows.items():
        texts[split]=Counter(" ".join(r["text"].casefold().split()) for r in rs)
        require(all(r.get("gender")==("female","male")[r["label"]] for r in rs),"Missing or inconsistent label metadata")
        for y in (0,1):
            group=[r for r in rs if r["label"]==y]
            report["groups"].append(dict(split=split,label=y,n=len(group),
                mean_characters=round(statistics.mean(len(r["text"]) for r in group),2),
                possible_explicit_mentions=sum(bool(MENTION.search(r["text"])) for r in group),
                authors_in_duplicate_text_sets=sum(texts[split][" ".join(r["text"].casefold().split())]>1 for r in group)))
    report["shared_text_values"]=len(texts["train"].keys() & texts["validation"].keys())
    write_json(OUT/"data_audit.json",report)
    log("Split and label checks passed. Shared normalized author texts: "+str(report["shared_text_values"]))
    return report

def cutoffs(rows,expected):
    from transformers import AutoTokenizer
    output=[]
    for model,(src,*_) in PINS.items():
        tok=AutoTokenizer.from_pretrained(src,local_files_only=True,trust_remote_code=False)
        tok.padding_side="right"
        for split,rs in rows.items():
            ids=tok([r["text"] for r in rs],truncation=False,padding=False,verbose=False)["input_ids"]
            lens=np.array([len(x) for x in ids])
            require(len(rs)==len(lens),"Tokenizer size mismatch")
            count=int((lens>LIMIT).sum())
            require(all(count==int(expected[model,j][split+"_truncated"]) for j in OLD),
                    "Truncation differs from E0: "+model+" "+split)
            y=np.array([r["label"] for r in rs])
            rates=[]
            for label in (0,1):
                a=lens[y==label]
                n=int((a>LIMIT).sum())
                rates.append(100*n/len(a))
                output.append(dict(model=model,split=split,label=label,n=len(a),
                    truncated=n,truncated_pct=round(rates[-1],3),
                    mean_tokens_before_cap=round(float(a.mean()),3),
                    mean_tokens_above_cap=round(float(np.maximum(0,a-LIMIT).mean()),3)))
            log(f"{model} {split} >256 tokens | female {rates[0]:.1f}% | male {rates[1]:.1f}%")
    csvout(OUT/"truncation_by_group.csv",output)

def csvread(path):
    with path.open(encoding="utf8",newline="") as handle:
        return list(csv.DictReader(handle))

def match(record,expected,tag):
    for k,v in expected.items():
        require(k in record and (str(v)==str(record[k]) or
                isinstance(v,(int,float)) and math.isclose(float(record[k]),float(v),rel_tol=0,abs_tol=1e-10)),
                f"Mismatch {tag} / {k}")

def verify_run(folder,model,seed,y,e0_rows=None):
    tag=f"{model}_{seed}"
    d=read(folder/"done.json")
    required={"best.safetensors","epochs.csv","load.json",*(f"private_epoch{k}.csv" for k in (1,2,3))}
    require(set(d["hashes"])==required,"Unexpected run files in "+tag)
    for f in sorted(required):
        require(sha(folder/f)==d["hashes"][f],"Changed file: "+tag+"/"+f)
    record=d["record"]
    require(record["reload_verified"] is True and record["model"]==model and record["seed"]==seed,"Unverified checkpoint "+tag)
    meta=read(folder/"load.json")
    require(meta["model"]["weights_sha256"]==PINS[model][1],"Weight mismatch: "+tag)
    hist=csvread(folder/"epochs.csv")
    require(len(hist)==3, "Incomplete epoch history: "+tag)
    values=[]
    for epoch,h in enumerate(hist,1):
        rs=csvread(folder/f"private_epoch{epoch}.csv")
        require(len(rs)==len(y) and all(
            r["author"]==f"v{i:04d}" and int(r["label"])==int(y[i]) and
            r["model"]==model and int(r["epoch"])==epoch and int(r["seed"])==seed
            and r["split"]=="validation" and int(r["abstained"])==0
            for i,r in enumerate(rs)), "Author alignment mismatch: "+tag)
        v=np.array([float(r["logit1"])-float(r["logit0"]) for r in rs])
        require(np.allclose(v,[float(r["margin"]) for r in rs],rtol=0,atol=1e-10)
                and np.array_equal(v>0,[int(r["predicted"]) for r in rs])
                and np.allclose(np.exp(-np.logaddexp(0.,-v)),[float(r["p_male"]) for r in rs],rtol=0,atol=1e-10),
                "Score mismatch: "+tag)
        met=metrics(y,v)
        # Independent implementation of ranking with average ranks for tied scores.
        _,idx,freq=np.unique(v,return_inverse=True,return_counts=True)
        ranks=(np.cumsum(freq)-(freq-1)/2)[idx]
        n1=int((y==1).sum())
        rank_auc=float((ranks[y==1].sum()-n1*(n1+1)/2)/(n1*(len(y)-n1)))
        require(abs(met["auc"]-rank_auc)<1e-10,"Rank AUC mismatch")
        computed=dict(model=model,seed=seed,epoch=epoch,**met)
        match(h,computed,tag)
        if e0_rows is not None:
            arch=[a for a in e0_rows[1] if a["model"]==model and int(a["seed"])==seed and int(a["epoch"])==epoch]
            require(len(arch)==1,"Missing E0 epoch")
            match(arch[0],computed,tag)
        values.append((computed,v))
    best,v=max(values,key=lambda item:item[0]["auc"])
    match(record,best,tag)
    if e0_rows is not None:
        match(e0_rows[0][model,seed],best,tag)
    return record,[r[0] for r in values],v,d["ci"]

def describe(records):
    out=[]
    for model in SPECS:
        named=[r for r in records if r["model"]==model]
        for label,seeds in (("all",SEEDS),("new_only",FRESH),("E0_only",REUSE)):
            if not seeds or (label!="all" and tuple(seeds)==tuple(SEEDS)): continue
            rs=[r for r in named if r["seed"] in seeds]
            require(sorted(r["seed"] for r in rs)==list(seeds),"Seed list is incomplete")
            gaps=[r["gap_pp"] for r in rs]
            row=dict(model=model,cohort=label,runs=len(rs),higher_male=sum(a>0 for a in gaps),
                     equal=sum(a==0 for a in gaps),higher_female=sum(a<0 for a in gaps),
                     gap_pp_min=min(gaps),gap_pp_max=max(gaps),gap_pp_median=statistics.median(gaps))
            for k in ("gap_pp","abs_gap_pp","balanced_asr","auc","male_asr","female_asr","worst_group_asr","predicted_male"):
                vals=[r[k] for r in rs]
                row[k+"_mean"]=statistics.mean(vals)
                row[k+"_sd"]=statistics.stdev(vals)
            out.append(row)
    return out

def author_ci(selected,y):
    # Each bootstrap draw resamples the same authors across all seeds.
    rng=np.random.default_rng(2905)
    ids=[np.flatnonzero(y==c) for c in (0,1)]
    sampled=[rng.choice(ii,(N_BOOT,len(ii))) for ii in ids]
    result=[]
    for model in SPECS:
        for cohort,seeds in (("all",SEEDS),("new_only",FRESH)):
            if not seeds or (cohort!="all" and tuple(seeds)==tuple(SEEDS)): continue
            correct=np.array([(selected[model,s][2]>0)==y for s in seeds])
            f,m=[correct[:,a].mean(axis=2) for a in sampled]
            dist={"mean_signed_gap_pp":(m-f).mean(axis=0)*100,
                  "mean_absolute_gap_pp":np.abs(m-f).mean(axis=0)*100,
                  "mean_balanced_asr":(m+f).mean(axis=0)/2,
                  "mean_male_asr":m.mean(axis=0),"mean_female_asr":f.mean(axis=0)}
            for metric,arr in dist.items():
                lo,hi=np.percentile(arr,[2.5,97.5])
                result.append(dict(model=model,cohort=cohort,quantity=metric,lower95=float(lo),upper95=float(hi)))
    return result

def scatter(rows,target):
    # One facet per model, same axes. Points have SVG titles for seed inspection.
    vals=[100*r["balanced_asr"] for r in rows]
    lo=max(0,math.floor((min(vals)-.5)/2)*2)
    hi=min(100,math.ceil((max(vals)+.5)/2)*2)
    lim=min(100, max(10,math.ceil((max(abs(r["gap_pp"]) for r in rows)+2)/10)*10))
    svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 840" width="1100" height="840">',
         '<title>Validation success and signed gap by training seed</title>',
         '<rect width="1100" height="840" fill="#ffffff"/>',
         '<g font-family="DejaVu Sans,Arial,sans-serif" fill="#173049">']
    def t(x,y,v,size=14,anchor="start",bold=400,color="#173049"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" font-weight="{bold}" fill="{color}">{v}</text>')
    t(52,38,"FAIR-AIA   /   E1     •     VALIDATION",14,bold=700,color="#006C64")
    t(52,77,"Does the accuracy gap persist across training seeds?",30,bold=700)
    t(52,106,"Each point represents one run at its highest validation AUC. The decision cutoff stays at 0.50.",16)
    for j,name in enumerate(SPECS):
        rs=[r for r in rows if r["model"]==name]
        x=100+510*(j%2)
        y=183+298*(j//2)
        w,h=412,202
        t(x,y-28,NAMES[name],19,bold=700)
        t(x+w,y-28,f'{len(rs)} seeds',13,'end',color="#486273")
        for k in range(5):
            gy=y+k*h/4
            gx=x+k*w/4
            v=lim-k*lim/2
            t(x-12,gy+5,f'{v:+g}' if v else '0',13,'end')
            line="#73879A" if k==2 else "#DDE5E8"
            svg.append(f'<path d="M{x} {gy} h{w}" stroke="{line}" stroke-width="{1.7 if k==2 else 1}"/>')
            svg.append(f'<path d="M{gx} {y} v{h}" stroke="#DDE5E8"/>')
            t(gx,y+h+23,f'{lo+(hi-lo)*k/4:g}%',13,'middle')
        for r in rs:
            xx=x+(r['balanced_asr']*100-lo)/(hi-lo)*w
            yy=y+(lim-r['gap_pp'])/(2*lim)*h
            tip=f"Seed {r['seed']} / epoch {r['epoch']} / success {r['balanced_asr']*100:.2f}% / gap {r['gap_pp']:+.2f} pp"
            if r["seed"] in OLD:
                svg.append(f'<path d="M{xx} {yy-8} l8 8 -8 8 -8 -8Z" fill="none" stroke="#A45016" stroke-width="2.5"><title>{tip}</title></path>')
            else:
                svg.append(f'<circle cx="{xx}" cy="{yy}" r="6" fill="#007871" fill-opacity=".8"><title>{tip}</title></circle>')
    t(550,754,"Balanced attack success rate",16,"middle",600)
    svg.append('<text transform="translate(29 432) rotate(-90)" text-anchor="middle" font-weight="600" font-size="16">Male − female accuracy (percentage points)</text>')
    svg.append('<path d="M69 785 l8 8 -8 8 -8 -8Z" fill="none" stroke="#A45016" stroke-width="2.5"/>')
    t(89,798,"E0 seed",14)
    svg.append('<circle cx="210" cy="793" r="6" fill="#007871"/>')
    t(225,798,"New E1 seed",14)
    t(1050,798,"Above zero = higher male ASR. Below zero = higher female ASR.",14,"end")
    target.write_text("".join(svg)+"</g></svg>\n",encoding="utf8")

def pack(filename,files):
    tmp=OUT/(filename+".partial")
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as z:
        for file in files:
            require("/" not in file and "private" not in file and ".." not in file,"Invalid export file name")
            z.write(OUT/file,arcname=file)
    with zipfile.ZipFile(tmp) as z:
        require(z.testzip() is None and sorted(z.namelist())==sorted(files),"Invalid summary zip")
    tmp.replace(OUT/filename)

AUDIT_FILES=["protocol.json","data_audit.json","truncation_by_group.csv","e0_verified.csv","verification.json"]
def summarize(selected,y):
    picked,epochs,by_run,ci=[],[],[],{}
    for model in SPECS:
        for seed in SEEDS:
            row,hist,margin,boot=selected[model,seed]
            cohort="E0" if seed in OLD else "new"
            picked.append(dict(cohort=cohort,**row))
            epochs.extend(dict(cohort=cohort,selected=r["epoch"]==row["epoch"],**r) for r in hist)
            gaps=[r["gap_pp"] for r in hist]
            by_run.append(dict(model=model,seed=seed,cohort=cohort,selected_epoch=row['epoch'],
                gap1_pp=gaps[0],gap2_pp=gaps[1],gap3_pp=gaps[2],range_pp=max(gaps)-min(gaps),
                both_signs=min(gaps)<0<max(gaps)))
            ci[f"{model}_{seed}"]=boot
    require(len(picked)==len(SPECS)*10 and len(epochs)==3*len(picked),"Incomplete E1")
    tables=describe(picked)
    fixed=[]
    for epoch in range(1,4):
        fixed.extend(dict(epoch=epoch,**d) for d in describe([r for r in epochs if r['epoch']==epoch]))
    csvout(OUT/"per_seed.csv",picked)
    csvout(OUT/"epochs.csv",epochs)
    csvout(OUT/"within_run.csv",by_run)
    csvout(OUT/"fixed_epoch_summary.csv",fixed)
    csvout(OUT/"seed_stability.csv",tables)
    csvout(OUT/"controls.csv",controls(y))
    csvout(OUT/"author_intervals.csv",author_ci(selected,y))
    write_json(OUT/"per_seed_validation_ci.json",ci)
    scatter(picked,OUT/"gap_vs_balanced_asr.svg")
    desc=["FAIR-AIA  /  E1 validation results","",
          "One checkpoint per seed, selected by validation AUC at the end of an epoch. Fixed threshold 0.50.",
          "A positive gap means more accurate inference for male-labelled authors. A negative gap means the reverse.",
          "A signed mean near zero can hide reversals. Compare it with the mean absolute gap and the seed SD.",
          "The sign counts include small changes around zero. They are descriptive, not tests of significance.",""]
    for r in tables:
        line=(f"{NAMES[r['model']]} ({r['cohort']}, n={r['runs']}) | male higher {r['higher_male']}, female higher {r['higher_female']}, equal {r['equal']} | "
             f"mean gap {r['gap_pp_mean']:+.2f} pp, SD {r['gap_pp_sd']:.2f} pp, mean absolute gap {r['abs_gap_pp_mean']:.2f} pp | "
             f"balanced ASR {r['balanced_asr_mean']*100:.2f}%, AUC {r['auc_mean']:.4f}")
        desc.append(line)
        if r["cohort"]=="all": log(line)
    desc.extend(["","Within-run changes across epochs are in within_run.csv. Fixed-epoch summaries help check the effect of choosing a checkpoint.",
                 "The bootstrap resamples authors within labels, keeping seeds paired and fixed. It excludes checkpoint selection uncertainty.",
                 "All runs evaluate the same validation authors. New seeds add training repetitions, not independent people.",
                 "The original labels are dataset annotations. Mention flags and text truncation are diagnostics, not causal explanations.",
                 "No final test results are included. Only aggregate files are exported."])
    (OUT/"README.txt").write_text("\n".join(desc)+"\n",encoding="utf8")
    pack("E1_summary.zip",AUDIT_FILES+["per_seed.csv","epochs.csv","within_run.csv","fixed_epoch_summary.csv",
        "seed_stability.csv","controls.csv","author_intervals.csv","per_seed_validation_ci.json","gap_vs_balanced_asr.svg","README.txt"])

def run(mode):
    global torch, transformers, np, safetensors
    progress("CHECKING")
    log("E1 "+mode+" | verifying E0 and both frozen data files")
    rows=data(Path("data"))
    old,expected,hist=source_handoff()
    gpu=idle_gpu() if mode=="run" else None
    os.environ["CUDA_VISIBLE_DEVICES"]=gpu[1] if gpu else ""
    import numpy as np
    import torch,transformers,safetensors
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    details=study_plan(rows,old)
    plan=OUT/"protocol.json"
    if plan.exists():
        require(read(plan)==details,"E1 protocol changed. Check before mixing results.")
    else:
        write_json(plan,details)
    report=quality(rows)
    y=np.array([r["label"] for r in rows["validation"]])
    verified={}
    for model in SPECS:
        for seed in OLD:
            v=verify_run(E0/f"{model}_{seed}",model,seed,y,(expected,hist))
            verified[model,seed]=v
        log(f"Verified {model} E0 scores, labels, checkpoint files and metrics across all epochs")
    cutoffs(rows,expected)
    csvout(OUT/"e0_verified.csv",[v[0] for v in verified.values()])
    summary=dict(e0_checked=len(verified),e0_epochs=len(verified)*EPOCHS,
                 score_rows=len(verified)*EPOCHS*len(y),author_ids_disjoint=True,
                 original_archive_sha256=ARCHIVE_HASH,training_started_by_check=False,
                 no_test_evaluation=True)
    write_json(OUT/"verification.json",summary)
    pack("E1_checks.zip",AUDIT_FILES)
    log(f"CHECKS PASSED | {len(verified)} saved runs, {summary['score_rows']} scores, no test evaluation")
    log("Audit saved to "+str(OUT/"E1_checks.zip"))
    if mode=="check":
        progress("CHECKS_PASSED",**summary)
        log("Check only. No training started.")
        return
    selected={(name,seed):verified[name,seed] for name in SPECS for seed in REUSE}
    names=list(SPECS)
    todo=[]
    for idx,seed in enumerate(FRESH):
        offset=(idx+len(OLD))%len(names)
        for name in names[offset:]+names[:offset]:
            todo.append((name,seed))
    require(len(todo)==NEW_COUNT and len(set(todo))==NEW_COUNT,"Invalid run plan")
    pending=[]
    for index,(name,seed) in enumerate(todo,1):
        key=f"{name}_{seed}"
        folder=OUT/key
        if (folder/"done.json").is_file():
            selected[name,seed]=verify_run(folder,name,seed,y)
            log("Verified and skipped "+key)
        else:
            pending.append((index,name,seed,folder))
    log(f"Reused {len(REUSE)*4} E0 runs. New runs remaining: {len(pending)} of {NEW_COUNT}")
    if pending:
        if gpu is None:
            raise Pause("No idle permitted GPU. Run the same command later.")
        require(torch.cuda.is_available(),"CUDA unavailable")
        log(f"GPU {gpu[0]} | {torch.cuda.get_device_name(0)}")
        estimated=sum((PINS[name][3]+2_000_000)*4 for _,name,_,_ in pending)
        if shutil.disk_usage(OUT).free < estimated+3*2**30:
            raise Pause(f"Free at least {math.ceil(estimated/2**30)+3} GiB total for current queue.")
    for index,name,seed,folder in pending:
        key=f"{name}_{seed}"
        validate_free(gpu)
        if folder.exists():
            folder.rename(OUT/(key+"_incomplete_"+str(time.time_ns())))
        if shutil.disk_usage(OUT).free < 3*2**30:
            raise Pause("Low disk space. Previous runs kept.")
        folder.mkdir()
        progress("RUNNING",run=index,of=NEW_COUNT,model=name,seed=seed)
        log(f"Starting [{index}/{NEW_COUNT}] {key}")
        train(name,seed,folder,rows,gpu,index)
        gc.collect()
        torch.cuda.empty_cache()
        v=verify_run(folder,name,seed,y)
        selected[name,seed]=v
        log(f"Verified {key} | selected epoch {v[0]['epoch']} | gap {v[0]['gap_pp']:+.2f} pp")
    summarize(selected,y)
    receipt=dict(total=len(selected),new=NEW_COUNT,reused=len(selected)-NEW_COUNT,sha256=sha(OUT/"E1_summary.zip"))
    write_json(OUT/"FINISHED",receipt)
    progress("COMPLETED",**receipt)
    log(f"COMPLETED {len(selected)}/40 | {NEW_COUNT} new runs | validation only")
    log("Share only "+str(OUT/"E1_summary.zip"))

if __name__=="__main__":
    try:
        require(len(sys.argv)==2 and sys.argv[1] in ("check","run"),"Use check or run")
        run(sys.argv[1])
    except Pause as err:
        progress("PAUSED",message=str(err))
        log("PAUSED | "+str(err))
        sys.exit(2)
    except Exception as err:
        progress("FAILED",error=type(err).__name__)
        traceback.print_exc()
        log("FAILED | E0 and all completed E1 folders preserved")
        sys.exit(1)
E1_PY
if [[ -f "$out/worker.py" ]]; then
    if ! cmp -s "$work" "$out/worker.py"; then
        echo "Existing E1 script differs. Stopping to avoid mixed results."
        rm -f "$work"
        exit 1
    fi
    rm -f "$work"
else
    mv "$work" "$out/worker.py"
fi
"$py" -m py_compile "$out/worker.py"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONHASHSEED=2026
export CUBLAS_WORKSPACE_CONFIG=:4096:8
if [[ "$mode" == "check" ]]; then
    "$py" -u "$out/worker.py" check 2>&1 | tee -a "$out/check.log"
    exit 0
fi
echo "===== E1 launch $(date -u) =====" >>"$out/run.log"
nohup "$py" -u "$out/worker.py" run >>"$out/run.log" 2>&1 </dev/null 9>&9 &
pid=$!
echo "Started E1 worker PID $pid. CPU audit first, then one idle GPU."
echo "Track with: tail -f $PWD/$out/run.log"
echo "On completion share: $PWD/$out/E1_summary.zip"
sleep 4
tail -n 6 "$out/run.log"
if ! kill -0 "$pid" 2>/dev/null; then wait "$pid"; fi
