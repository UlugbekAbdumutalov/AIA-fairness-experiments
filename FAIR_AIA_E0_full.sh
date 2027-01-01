#!/usr/bin/env bash
# Run with bash FAIR_AIA_E0_full.sh. Repeating the command resumes unfinished runs.
set -euo pipefail
umask 077
cd "$HOME/pan18_project/FAIR_AIA_Stage2"
out=E0_reference_model/full4_v1
py=.venv-stage2/bin/python
[[ -x "$py" ]] || { echo "Missing $py"; exit 1; }
mkdir -p "$out"
exec 9>>"$out/lock"
flock -n 9 || { echo "E0 already running. Check $out/run.log"; exit 0; }
work=$(mktemp "$out/worker.XXXXXX")
cat > "$work" <<'E0_PY'
"""FAIR-AIA E0. Offline, validation only. Scores use the PAN18 binary labels."""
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
SEEDS = (2026, 2027, 2028)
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
                log(f"[{index}/12] {name} {seed}, epoch {epoch}/{EPOCHS}, step {step+1}/{nsteps}")
                progress("RUNNING",run=index,model=name,seed=seed,epoch=epoch,step=step+1)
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

def aggregate(records):
    collected = []
    for name in SPECS:
        runs = [r for r in records if r["model"]==name]
        require(sorted(r["seed"] for r in runs)==list(SEEDS), "Incomplete seed set")
        item = dict(model=name,seeds=len(runs))
        for k in ("auc","balanced_asr","male_asr","female_asr","gap_pp","abs_gap_pp",
                  "worst_group_asr","predicted_male","fit_validation_save_s","peak_allocated_MiB"):
            vals = [r[k] for r in runs]
            item[k+"_mean"] = statistics.mean(vals)
            item[k+"_sd"] = statistics.stdev(vals)
        collected.append(item)
    return sorted(collected,key=lambda x:(-x["auc_mean"],x["auc_sd"]))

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

def summarize(folders, rows):
    records, epochs, ci = [], [], {}
    for key,folder in folders.items():
        obj = read(folder/"done.json")
        records.append(obj["record"])
        ci[key] = obj["ci"]
        with (folder/"epochs.csv").open() as f:
            epochs.extend(csv.DictReader(f))
    require(len(records)==12 and len(epochs)==36,"Missing runs or epochs")
    csvout(OUT/"per_seed.csv",records)
    csvout(OUT/"epochs.csv",epochs)
    csvout(OUT/"models.csv",aggregate(records))
    csvout(OUT/"controls.csv",controls(np.array([r["label"] for r in rows["validation"]])))
    write_json(OUT/"validation_ci.json",ci)
    files = ["protocol.json","models.csv","per_seed.csv","epochs.csv","controls.csv","validation_ci.json"]
    tmp = OUT/"summary.partial"
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as z:
        for file in files:
            z.write(OUT/file,arcname=file)
    with zipfile.ZipFile(tmp) as z:
        require(z.testzip() is None and sorted(z.namelist())==sorted(files),"Summary archive failed checks")
    tmp.replace(OUT/"E0_summary.zip")

def run():
    global torch, transformers, np, safetensors
    progress("CHECKING")
    log("Checking training and validation splits, GPU and frozen checkpoint files")
    rows = data(Path("data"))
    gpu = idle_gpu()
    if gpu is None:
        raise Pause("No idle permitted GPU. Try the same command when a GPU is available.")
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu[1]
    import numpy as np
    import torch,transformers,safetensors
    require(torch.cuda.is_available(),"No CUDA device")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    log(f"GPU {gpu[0]}: {torch.cuda.get_device_name(0)}")
    require(torch.__version__=="2.5.1+cu121" and transformers.__version__=="5.16.1",
            "Environment changed from the verified smoke run")
    details = protocol(rows)
    plan = OUT/"protocol.json"
    if plan.exists():
        require(read(plan)==details, "Protocol changed. Stopping before mixing results.")
    else:
        write_json(plan,details)
    folders = {}
    # Rotate model order across seeds. All models see the same seed-specific author order.
    todo = []
    names = list(SPECS)
    for i,seed in enumerate(SEEDS):
        for name in names[i:]+names[:i]:
            todo.append((name,seed))
    for index,(name,seed) in enumerate(todo,1):
        key = f"{name}_{seed}"
        folder = OUT/key
        folders[key] = folder
        if (folder/"done.json").exists():
            saved = read(folder/"done.json")
            require(saved["record"]["model"]==name and saved["record"]["seed"]==seed,
                    "Inconsistent completion record")
            for filename,digest in saved["hashes"].items():
                require(sha(folder/filename)==digest, "Changed saved result in "+key)
            log("Verified and skipped completed "+key)
            continue
        if folder.exists():
            folder.rename(OUT/(key+"_incomplete_"+str(time.time_ns())))
        require(shutil.disk_usage(OUT).free > 3*2**30,"Insufficient remaining disk space")
        validate_free(gpu)
        folder.mkdir()
        progress("RUNNING",run=index,model=name,seed=seed)
        log(f"Starting [{index}/12] {key}")
        record = train(name,seed,folder,rows,gpu,index)
        gc.collect()
        torch.cuda.empty_cache()
        log(f"Finished {key} | epoch {record['epoch']} | validation AUC {record['auc']:.5f}")
    summarize(folders,rows)
    write_json(OUT/"FINISHED",dict(count=12,summary_sha256=sha(OUT/"E0_summary.zip")))
    progress("COMPLETED",completed=12)
    log("COMPLETED 12/12. Validation only. Share "+str(OUT/"E0_summary.zip"))

if __name__=="__main__":
    try:
        run()
    except Pause as e:
        progress("PAUSED",message=str(e))
        log("PAUSED: "+str(e))
        sys.exit(2)
    except Exception as e:
        progress("FAILED",error=type(e).__name__)
        traceback.print_exc()
        log("FAILED. Keep the log and all completed runs.")
        sys.exit(1)
E0_PY
if [[ -f "$out/worker.py" ]]; then
    if ! cmp -s "$work" "$out/worker.py"; then
        echo "Existing experiment has different code. Stopped to avoid mixing results."
        rm -f "$work"
        exit 1
    fi
    rm -f "$work"
else
    mv "$work" "$out/worker.py"
fi
"$py" -m py_compile "$out/worker.py"
if [[ -s "$out/FINISHED" && -s "$out/E0_summary.zip" ]]; then
    echo "All runs already complete. See $out/E0_summary.zip."
    exit 0
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONHASHSEED=2026
export CUBLAS_WORKSPACE_CONFIG=:4096:8
nohup "$py" -u "$out/worker.py" >> "$out/run.log" 2>&1 < /dev/null 9>&9 &
pid=$!
echo "E0 worker PID $pid. Checking availability and inputs."
echo "Track with: tail -f $PWD/$out/run.log"
echo "After COMPLETED, share: $PWD/$out/E0_summary.zip"
sleep 4
tail -n 10 "$out/run.log"
if ! kill -0 "$pid" 2>/dev/null; then wait "$pid"; fi
