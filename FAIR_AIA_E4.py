#!/usr/bin/env python3
"""FAIR-AIA E4 discovery (validation only). Resume per author.
No training, no test access. E4.1/2 plus E4.3 annotation sample and E4.5 overlap.
"""
import os, sys, json, csv, io, math, random, re, time, hashlib, zipfile, itertools
import importlib.util, importlib.metadata, subprocess, gc
from pathlib import Path
from collections import Counter
import numpy as np

ROOT=Path.home()/"pan18_project"/"FAIR_AIA_Stage2"
E1=ROOT/"E1_stability/four_models_v1"
FINAL=ROOT/"final_test/e1_e2_e3_v1"
OUT=ROOT/"E4_textual_evidence/roberta_discovery_v1"
THIS=Path(__file__).resolve()
WORKER_SHA="e2fc629ac57c160dddb1ff6ce29067fb9949d5601c9e329526c9b505b77db759"
FINAL_SHA="63a4b8a9cfae9c32bb8c39bf539bd0dce0a8b0a57f9e914bfe189057489fe13b"
E1_SHA="98fa04be1ea67468c46d3ed24b4f790027be6ded3d39fae0232873b4dec4aaf0"
VAL_SHA="215ef8b3cebfafaace4e604c880af52fa064ceb1a2f0b8a979c1bfeaddd34d60"
LIMIT,SAMPLES,CONTROLS,TOP,BATCH=256,500,30,3,32
WORD=re.compile(r"\w+")
ALPHA=(5,10)
def require(ok,msg):
    if not ok: raise RuntimeError(msg)
def sha(p):
    with p.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()
def read(p): return json.loads(p.read_text(encoding="utf8"))
def save(p,x):
    p.parent.mkdir(parents=True,exist_ok=True); t=p.with_name(p.name+".partial")
    t.write_text(json.dumps(x,ensure_ascii=False,allow_nan=False,indent=2),encoding="utf8");t.replace(p)
def csvout(p,rows):
    require(bool(rows),"No rows");t=p.with_name(p.name+".partial")
    with t.open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    t.replace(p)
def log(x): print(time.strftime("%F %T"),x,flush=True)
def sigmoid(x): return np.exp(-np.logaddexp(0.,-np.asarray(x)))
def loadworker():
    p=E1/"worker.py";require(sha(p)==WORKER_SHA,"Worker changed")
    spec=importlib.util.spec_from_file_location("e1worker",p);w=importlib.util.module_from_spec(spec);spec.loader.exec_module(w);return w
def select(rows):
    # Use validation only. Minimize relaxation of a 2pp balanced-ASR tolerance.
    combos=list(itertools.combinations(rows,3))
    def spread(c,k):return max(float(x[k]) for x in c)-min(float(x[k]) for x in c)
    eligible=[c for c in combos if spread(c,"balanced_asr")<=.02000000001]
    require(eligible,"No three comparable checkpoints within 2 pp; review design")
    return max(eligible,key=lambda c:(spread(c,"gap_pp"),-spread(c,"balanced_asr"),sum(float(x["auc"]) for x in c),tuple(-int(x["seed"]) for x in c)))
def plan():
    require(sha(E1/"E1_summary.zip")==E1_SHA and sha(FINAL/"final_test_summary.zip")==FINAL_SHA,"Source archive mismatch")
    with zipfile.ZipFile(E1/"E1_summary.zip") as z:
        p1=json.loads(z.read("protocol.json"))
        rows=[r for r in csv.DictReader(io.StringIO(z.read("per_seed.csv").decode())) if r["model"]=="roberta"]
    with zipfile.ZipFile(FINAL/"final_test_summary.zip") as z:p=json.loads(z.read("protocol.json"))
    require(len(rows)==10 and p["validation_sha256"]==VAL_SHA,"Wrong E1 inventory")
    chosen=select(rows); jobs=[]
    for r in chosen:
        j=next(q for q in p["jobs"] if q["job"]==f'e1_roberta_{r["seed"]}')
        require(j["epoch"]==int(r["epoch"]),"Epoch mismatch")
        folder=Path(j["folder"]);require(sha(folder/"done.json")==j["training_receipt_sha256"],"Training receipt mismatch")
        jobs.append(dict(j,validation_gap_pp=float(r["gap_pp"]),validation_balanced_asr=float(r["balanced_asr"])))
    v=ROOT/"data/validation.jsonl";require(sha(v)==VAL_SHA,"Validation split mismatch")
    data=[json.loads(x) for x in v.read_text(encoding="utf8").splitlines() if x.strip()]
    y=np.array([r["label"] for r in data]);require(len(data)==600 and Counter(y)=={0:300,1:300} and len({r["id"] for r in data})==600,"Invalid validation population")
    rng=random.Random(4403); groups=[[i for i,r in enumerate(data) if r["label"]==g] for g in (0,1)]
    for g in groups:rng.shuffle(g)
    order=[i for pair in zip(*groups) for i in pair]
    protocol=dict(script_sha256=sha(THIS),source_E1_sha256=E1_SHA,source_final_sha256=FINAL_SHA,
          validation_sha256=VAL_SHA,jobs=jobs,selection="Three RoBERTa selected checkpoints, validation balanced ASR spread <=2 pp; maximize signed gap range; tie: smaller ASR range, higher sum AUC, lower seeds.",
          settings=dict(perturbations=SAMPLES,matched_random=CONTROLS,max_word_types=TOP,batch=BATCH,limit=LIMIT,lime=importlib.metadata.version("lime"),numpy=np.__version__,seed=4403),
          edit="Remove word-type token positions only from original visible window; all occurrences; exact matched token and occurrence counts; no retokenization.",
          target="Original default predicted label, LIME weighted ridge on class probability, 500 perturbations; evaluate fixed default and E2 min-gap rules plus score ranking.",
          discovery_indices=order[:100],processing_order=order,base_config_hashes=p1["config_hashes"]["roberta"],
          test_used=False,private="Individual evidence stays on VM; aggregate summary only. E4.3 manual taxonomy and E4.4 held-out intervention are not completed by this script.")
    OUT.mkdir(parents=True,exist_ok=True)
    pp=OUT/"protocol.json"
    if pp.exists():require(read(pp)==protocol,"Protocol changed; do not overwrite")
    else:save(pp,protocol)
    return protocol,data

def features(text, ids, offsets, special):
    """Only complete visible words; ambiguous shared tokens stay fixed."""
    require(len(ids) == len(offsets) == len(special) <= LIMIT, 'Invalid tokenizer output')
    matches = list(WORD.finditer(text))
    positions, occurrences, blocked = {}, Counter(), set()
    visible_end = max((b for (a, b), s in zip(offsets, special) if not s), default=0)
    for m in matches:
        if m.start() >= visible_end:
            continue
        word = m.group()
        pp = [i for i, ((a, b), s) in enumerate(zip(offsets, special))
              if not s and b > m.start() and a < m.end()]
        complete = pp and m.end() <= visible_end
        if complete:
            covered = set()
            for i in pp:
                covered.update(range(max(offsets[i][0], m.start()), min(offsets[i][1], m.end())))
            complete = len(covered) == m.end() - m.start()
        if not complete:
            blocked.add(word)
            continue
        positions.setdefault(word, set()).update(pp)
        occurrences[word] += 1
    owners = {}
    for word, pp in positions.items():
        for p in pp:
            owners.setdefault(p, []).append(word)
    for words in owners.values():
        if len(words) > 1:
            blocked.update(words)
    result = [{'word': w, 'positions': sorted(pp), 'occurrences': occurrences[w]}
              for w, pp in positions.items() if w not in blocked]
    # A decoder may have no automatic BOS/EOS. Keep existing context rather
    # than inventing an EOS-only input when every editable word is absent.
    if result and {p for f in result for p in f['positions']} == set(range(len(ids))):
        blocked.add(result.pop()['word'])
    return result, sorted(blocked)


def edited_ids(ids, ff, absent):
    removed = {p for i in absent for p in ff[i]['positions']}
    return [token for p, token in enumerate(ids) if p not in removed]


def matched_sets(weights, ff, seed):
    keys = [(f['occurrences'], len(f['positions'])) for f in ff]
    available, needed, selected = Counter(keys), Counter(), []
    skipped = 0
    for i in sorted(range(len(ff)), key=lambda i: (-weights[i], ff[i]['word'])):
        if weights[i] <= 0:
            break
        key = keys[i]
        if available[key] < 2 * (needed[key] + 1):
            skipped += 1
            continue
        selected.append(i)
        needed[key] += 1
        if len(selected) == TOP:
            break
    pools = {k: [i for i in range(len(ff)) if keys[i] == k and i not in selected] for k in needed}
    rng = random.Random(seed)
    controls = [sorted(i for k, count in sorted(needed.items()) for i in rng.sample(pools[k], count))
                for _ in range(CONTROLS)] if selected else []
    for cc in controls:
        require(not set(selected) & set(cc) and len(cc) == len(set(cc)), 'Invalid comparison words')
        require(Counter(keys[i] for i in selected) == Counter(keys[i] for i in cc), 'Unmatched edit budgets')
    return sorted(selected), controls, skipped


def rowpath(j,i): return OUT/j["job"]/f"row_{i:04d}.json"
def validate_row(p,j,i,y):
    r=read(p)
    require(r["job"]==j["job"] and r["index"]==i and r["label"]==int(y)
            and r["protocol_sha256"]==sha(OUT/"protocol.json"),"Row provenance mismatch")
    require(len(r["random_margins"])==CONTROLS and np.isfinite([r["original_margin"],r["selected_margin"],*r["random_margins"]]).all(),"Invalid saved row")
    return r


def process_author(torch,model,tok,j,i,row,original):
    from lime.lime_base import LimeBase
    enc=tok(row["text"],truncation=True,max_length=LIMIT,return_offsets_mapping=True,
            return_special_tokens_mask=True,padding=False)
    ids=enc["input_ids"]; ff,blocked=features(row["text"],ids,enc["offset_mapping"],enc["special_tokens_mask"])
    n=len(ff); orig=float(original[1]-original[0]); target=int(orig>0); seed=440300+i
    def margins(sequences):
        output=[]
        with torch.inference_mode():
            for pos in range(0,len(sequences),BATCH):
                chunk=sequences[pos:pos+BATCH]
                width=max(map(len,chunk)); pad=tok.pad_token_id
                x=torch.tensor([q+[pad]*(width-len(q)) for q in chunk],device="cuda")
                mask=torch.tensor([[1]*len(q)+[0]*(width-len(q)) for q in chunk],device="cuda")
                z=model(input_ids=x,attention_mask=mask).logits.cpu().double().numpy()
                output.extend((z[:,1]-z[:,0]).tolist())
        require(np.isfinite(output).all(),"Nonfinite perturbation scores")
        return np.asarray(output)
    base=float(margins([ids])[0]);require(abs(base-orig)<1e-4 and (base>0)==(orig>0),"Original token replay mismatch")
    selected=[]; controls=[]; weights=np.zeros(n); r2=None; skipped=0
    if n:
        rng=np.random.RandomState(seed); x=np.ones((SAMPLES,n))
        for a in x[1:]:a[rng.choice(n,rng.randint(1,n+1),replace=False)]=0
        seq=[edited_ids(ids,ff,np.flatnonzero(a==0)) for a in x]
        m=margins(seq);require(abs(m[0]-base)<1e-4 and (m[0]>0)==(base>0),"Batched replay mismatch")
        p=sigmoid(m); probs=np.column_stack([1-p,p]); dist=100*(1-np.sqrt(x.mean(axis=1)))
        lime=LimeBase(lambda d:np.sqrt(np.exp(-(d/25)**2)),verbose=False,random_state=seed)
        _,ww,r2,_=lime.explain_instance_with_data(x,probs,dist,target,n,feature_selection="none")
        for k,v in ww:weights[k]=v
        require(np.isfinite(weights).all() and math.isfinite(float(r2)),"Bad LIME weights")
        selected,controls,skipped=matched_sets(weights,ff,seed+100000)
    if selected:
        edits=margins([edited_ids(ids,ff,selected)]+[edited_ids(ids,ff,c) for c in controls])
        sel=float(edits[0]); randoms=edits[1:].tolist()
    else:sel=orig;randoms=[orig]*CONTROLS
    ranked=sorted(range(n),key=lambda k:(-weights[k],ff[k]["word"]))
    # All word/context information remains local. Save only positive ranked words and controls.
    evidence=[dict(word=ff[k]["word"],weight=float(weights[k]),positions=ff[k]["positions"],
                   occurrences=ff[k]["occurrences"],selected=k in selected) for k in ranked if weights[k]>0]
    visible_end=max((end for (_,end),special in zip(enc["offset_mapping"],enc["special_tokens_mask"]) if not special),default=0)
    return dict(job=j["job"],index=i,label=int(row["label"]),protocol_sha256=sha(OUT/"protocol.json"),
                original_margin=orig,selected_margin=sel,random_margins=randoms,
                visible_end=visible_end,
                n_features=n,n_selected=len(selected),deleted_tokens=sum(len(ff[k]["positions"]) for k in selected),
                skipped_positive=skipped,lime_r2=float(r2) if r2 is not None else None,
                evidence=evidence,top_words=[ff[k]["word"] for k in ranked[:TOP] if weights[k]>0])


def worker(mode):
    import torch
    from safetensors.torch import load_model
    w=loadworker(); w.torch=torch;w.np=np
    p,data=plan();gpu=("0",os.environ["CUDA_VISIBLE_DEVICES"])
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    indices=p["processing_order"][:4] if mode=="smoke" else p["processing_order"]
    try:
        for j in p["jobs"]:
            todo=[i for i in indices if not rowpath(j,i).exists()]
            for i in indices:
                if rowpath(j,i).exists():validate_row(rowpath(j,i),j,i,data[i]["label"])
            if not todo:continue
            w.validate_free(gpu)
            src=Path(j["folder"]); ck=src/"best.safetensors";require(sha(ck)==j["checkpoint_sha256"],"Checkpoint changed")
            base=Path(w.PINS["roberta"][0]);require({f.name:sha(f) for f in sorted(base.iterdir()) if f.suffix in (".py",".json",".txt") and f.is_file()}==p["base_config_hashes"],"Base config changed")
            tok,model,check=w.load_one("roberta",base,torch,j["training_seed"])
            require((check["weights_sha256"],check["tensors"],check["encoder_parameters"])==tuple(w.PINS["roberta"][1:]),"Encoder verification failed")
            load_model(model,str(ck),strict=True,device="cpu");model.to("cuda");model.eval()
            score=src/f'private_epoch{j["epoch"]}.csv'
            require(sha(score)==read(src/"done.json")["hashes"][score.name],"Saved validation scores changed")
            with score.open(newline="",encoding="utf8") as f:rr=list(csv.DictReader(f))
            require(len(rr)==600 and all(r["author"]==f"v{i:04d}" and int(r["label"])==data[i]["label"] for i,r in enumerate(rr)),"Score order mismatch")
            original=np.array([[float(r["logit0"]),float(r["logit1"])] for r in rr])
            # Reproduce every original score using the original inference code.
            val,_=w.tokenize(tok,data); replay=w.evaluate(model,val);del val
            require(np.allclose(replay,original,rtol=1e-5,atol=1e-6) and np.array_equal(replay.argmax(1),original.argmax(1)),"Checkpoint replay failed")
            log(f'{j["job"]}: original validation replay PASS | {len(todo)} authors remaining')
            for k,i in enumerate(todo,1):
                w.validate_free(gpu)
                r=process_author(torch,model,tok,j,i,data[i],original[i])
                save(rowpath(j,i),r);validate_row(rowpath(j,i),j,i,data[i]["label"])
                if k==1 or k%20==0 or k==len(todo):log(f'{j["job"]}: {len(indices)-len(todo)+k}/{len(indices)} completed')
            del model,tok;gc.collect();torch.cuda.empty_cache()
    except w.Pause as e:log("PAUSED | "+str(e));return 2
    if mode=="smoke":
        log("SMOKE PASS | 3 checkpoints x 4 authors, no test use");return 0
    summarize(p,data);return 0


def auc(y,s):
    neg=np.sort(s[y==0]);pos=s[y==1]
    return float((np.searchsorted(neg,pos,"left")+np.searchsorted(neg,pos,"right")).mean()/(2*len(neg)))
def pred(s,t):
    return s>0 if t==.5 else sigmoid(s)>t
def interval(x):return [float(v) for v in np.quantile(x,[.025,.975])]


def summarize(p,data):
    y=np.array([r["label"] for r in data]); idx={g:np.flatnonzero(y==g) for g in (0,1)}
    rng=np.random.default_rng(4403);B=2000
    draws={g:rng.choice(idx[g],(B,300)) for g in (0,1)}
    # Resample each author jointly across edits; 30 random draws are averaged within author.
    output=[];delta=[];four=[];flips=[];overlap=[];evidence={};allrows={}
    rule_names=("default","min_absolute_gap")
    for j in p["jobs"]:
        job=j["job"];rows=[validate_row(rowpath(j,i),j,i,y[i]) for i in range(600)];allrows[job]=rows
        a=np.array([r["original_margin"] for r in rows]);b=np.array([r["selected_margin"] for r in rows]);c=np.array([r["random_margins"] for r in rows])
        scores={"original":a[:,None],"selected":b[:,None],"random":c}
        aucs={k:float(np.mean([auc(y,s[:,i]) for i in range(s.shape[1])])) for k,s in scores.items()}
        # AUC bootstrap over the same authors and all 30 controls.
        # Weighted ranks, tied values are held together.
        weights=np.zeros((B,600),dtype=np.int16)
        for g in (0,1):
            for ii,d in enumerate(draws[g]):weights[ii]+=np.bincount(d,minlength=600).astype(np.int16)
        def aucboot(s):
            order=np.argsort(s,kind="stable");ss=s[order]
            starts=np.r_[0, np.flatnonzero(ss[1:]!=ss[:-1])+1]
            w=weights[:,order]
            neg=np.add.reduceat(w*(y[order]==0),starts,axis=1)
            pos=np.add.reduceat(w*(y[order]==1),starts,axis=1)
            return (pos*(np.cumsum(neg,axis=1)-.5*neg)).sum(axis=1)/90000
        ab={k:np.mean([aucboot(s[:,i]) for i in range(s.shape[1])],axis=0) for k,s in scores.items()}
        for rn in rule_names:
            threshold=j["thresholds"][rn]; orig=pred(a,threshold); stats={};boots={}
            for cond,s in scores.items():
                q=pred(s,threshold); correct=(q==y[:,None]).mean(axis=1); pm=q.mean(axis=1)
                m=float(correct[idx[1]].mean());f=float(correct[idx[0]].mean())
                ma=correct[draws[1]].mean(axis=1);fa=correct[draws[0]].mean(axis=1)
                stats[cond]=dict(male_asr=m,female_asr=f,balanced_asr=(m+f)/2,gap_pp=100*(m-f),
                    abs_gap_pp=100*abs(m-f),worst_group_asr=max(m,f),predicted_male=float(pm.mean()),auc=aucs[cond])
                boots[cond]=dict(male_asr=ma,female_asr=fa,balanced_asr=(ma+fa)/2,gap_pp=100*(ma-fa),
                    abs_gap_pp=100*np.abs(ma-fa),worst_group_asr=np.maximum(ma,fa),predicted_male=(ma+1-fa)/2,auc=ab[cond])
                for k,v in stats[cond].items():
                    lo,hi=interval(boots[cond][k]);output.append(dict(job=job,seed=j["training_seed"],rule=rn,condition=cond,metric=k,value=v,lower95=lo,upper95=hi))
                for group,ii in (("male",idx[1]),("female",idx[0]),("predicted_male",np.flatnonzero(orig)),("predicted_female",np.flatnonzero(~orig))):
                    if len(ii):
                        flips.append(dict(job=job,rule=rn,condition=cond,group=group,n=len(ii),
                            flip=float((q[ii]!=orig[ii,None]).mean()),
                            right_to_wrong=float(((orig[ii,None]==y[ii,None]) & (q[ii]!=y[ii,None])).mean()),
                            wrong_to_right=float(((orig[ii,None]!=y[ii,None]) & (q[ii]==y[ii,None])).mean())))
            for u,v in (("selected","original"),("random","original"),("selected","random")):
                for k in stats[u]:
                    lo,hi=interval(boots[u][k]-boots[v][k]);delta.append(dict(job=job,seed=j["training_seed"],rule=rn,contrast=u+"_minus_"+v,metric=k,delta=stats[u][k]-stats[v][k],lower95=lo,upper95=hi))
        target=(a>0).astype(int); sign=2*target-1; true_sign=2*y-1
        drop=sigmoid(sign*a)-sigmoid(sign*b); rd=sigmoid(sign*a)-sigmoid(sign[:,None]*c).mean(axis=1)
        true_drop=sigmoid(true_sign*a)-sigmoid(true_sign*b)
        logodds_extra=sign*(c.mean(axis=1)-b)
        for g in (1,0):
            for correct in (True,False):
                ii=np.flatnonzero((y==g)&((target==y)==correct))
                if not len(ii):continue
                ridx=rng.choice(ii,(B,len(ii)))
                for metric,arr in (("selected_probability_drop",drop),("extra_probability_drop",drop-rd),("true_probability_drop",true_drop),("extra_predicted_logodds_drop",logodds_extra),("flip",(pred(b,.5)!=target).astype(float))):
                    lo,hi=interval(arr[ridx].mean(axis=1));four.append(dict(job=job,gender="male" if g else "female",original_correct=correct,n=len(ii),metric=metric,mean=float(arr[ii].mean()),median=float(np.median(arr[ii])),lower95=lo,upper95=hi))
        evidence[job]=dict(n_authors=600,eligible=sum(r["n_selected"]>0 for r in rows),mean_words=float(np.mean([r["n_selected"] for r in rows])),mean_tokens=float(np.mean([r["deleted_tokens"] for r in rows])))
    for ja,jb in itertools.combinations(allrows,2):
        for g in (0,1):
            vals=[]
            for i in idx[g]:
                a=set(allrows[ja][i]["top_words"]);b=set(allrows[jb][i]["top_words"])
                if a|b:vals.append(len(a&b)/len(a|b))
            overlap.append(dict(job_a=ja,job_b=jb,gender="male" if g else "female",n=len(vals),mean_jaccard=float(np.mean(vals)) if vals else None))
    # Manual taxonomy discovery pack (PRIVATE, not in shareable ZIP).
    sample=[]
    for i in p["discovery_indices"]:
        for j in p["jobs"]:
            r=allrows[j["job"]][i]
            sample.append(dict(author_index=i,label=int(y[i]),job=j["job"],original_prediction=int(r["original_margin"]>0),
                text=data[i]["text"][:r["visible_end"]],top_evidence=r["evidence"][:10],annotation=""))
    save(OUT/"PRIVATE_annotation_sample.json",sample)
    for name,vals in (("metrics.csv",output),("paired_deltas.csv",delta),("four_groups.csv",four),("flips.csv",flips),("seed_overlap.csv",overlap)):csvout(OUT/name,vals)
    save(OUT/"edit_coverage.json",evidence)
    save(OUT/"interpretation.json",dict(split="validation only; exploratory",uncertainty="2000 paired stratified author bootstrap conditional on each selected checkpoint; random trials averaged, no seed-generalization CI",top_words="Positive LIME weights; Jaccard excludes empty unions; same perturbation seed per author across checkpoints",limitations="Selected checkpoints are purposive; edit may change meaning, category effects not established. PRIVATE annotation pack stays on VM. E4.3/4 and repeated-LIME stability are unfinished."))
    files=("protocol.json","metrics.csv","paired_deltas.csv","four_groups.csv","flips.csv","seed_overlap.csv","edit_coverage.json","interpretation.json")
    dest=OUT/"E4_discovery_summary.zip";tmp=OUT/"E4_discovery_summary.partial"
    with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for f in files:z.write(OUT/f,f)
    tmp.replace(dest);save(OUT/"FINISHED",dict(sha256=sha(dest),authors=1800));log("COMPLETED | Share "+str(dest))


def supervise(mode):
    import fcntl
    p,data=plan()
    for j in p["jobs"]:log(f'Selected {j["job"]}: epoch {j["epoch"]}, accuracy {j["validation_balanced_asr"]:.4f}, gap {j["validation_gap_pp"]:+.2f} pp')
    if mode=="check":log("CHECK PASS | no GPU or test data used");return 0
    w=loadworker()
    with (OUT/"lock").open("a") as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:log("E4 already running");return 0
        if (OUT/"FINISHED").exists():
            require(sha(OUT/"E4_discovery_summary.zip")==read(OUT/"FINISHED")["sha256"],"Finished archive mismatch");log("Already completed");return 0
        while True:
            gpu=w.idle_gpu()
            if gpu is None or gpu[0]!="0":log("GPU 0 busy or not permitted; waiting 30 seconds");time.sleep(30);continue
            env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=gpu[1],CUDA_DEVICE_ORDER="PCI_BUS_ID",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",PYTHONHASHSEED="2026",CUBLAS_WORKSPACE_CONFIG=":4096:8")
            rc=subprocess.run([sys.executable,"-u",str(THIS),"--worker",mode],env=env,pass_fds=(lock.fileno(),)).returncode
            if rc==0:return 0
            require(rc==2,"Worker failed; completed per-author files preserved")
            log("GPU contention; retrying");time.sleep(30)


def selftest():
    ff,_=features("cat cat unseen",[10,11,12,13],[(0,0),(0,3),(4,7),(0,0)],[1,0,0,1])
    require(len(ff)==1 and edited_ids([10,11,12,13],ff,[0])==[10,13],"Frozen word mapping failed")
    f=[dict(word=str(i),positions=[i],occurrences=1) for i in range(8)]
    s,c,_=matched_sets(np.arange(8,dtype=float),f,4403);require(len(s)==3 and len(c)==30,"Matching failed")
    y=np.array([0,0,1,1]);require(auc(y,np.array([0,1,2,3]))==1 and auc(y,np.zeros(4))==.5,"AUC failed")
    print("SELF TEST PASS")


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]==["--self-test"]:selftest()
    elif len(sys.argv)==3 and sys.argv[1]=="--worker":sys.exit(worker(sys.argv[2]))
    elif len(sys.argv)==2 and sys.argv[1] in ("check","smoke","run"):selftest();sys.exit(supervise(sys.argv[1]))
    else:raise SystemExit("Use check, smoke, run or --self-test")


