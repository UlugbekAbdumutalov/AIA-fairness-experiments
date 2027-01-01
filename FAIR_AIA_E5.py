#!/usr/bin/env python3
"""FAIR-AIA E5. Cross-encoder replication of E3, validation only.
Uses the exact E1 training worker and E2 threshold selection implementation.
Usage: FAIR_AIA_Stage2/.venv-stage2/bin/python -u FAIR_AIA_E5.py check|run
"""
import csv
import gc
import hashlib
import importlib.util
import json
import os
import random
import shutil
import statistics
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path.home() / 'pan18_project' / 'FAIR_AIA_Stage2'
E1 = ROOT / 'E1_stability' / 'four_models_v1'
E2 = ROOT / 'E2_thresholds' / 'four_models_v1'
E3 = ROOT / 'E3_training_imbalance' / 'roberta_1000_v1'
E3_SHA = 'e8b7b2bf223f498518d6e7758bf95250830c81105488c9716f27e13ba341cbab'
OUT = ROOT / 'E5_replication' / 'modernbert_1000_v1'
SCRIPT = Path(__file__).resolve()
E1_SHA = '98fa04be1ea67468c46d3ed24b4f790027be6ded3d39fae0232873b4dec4aaf0'
E2_SHA = 'b4e1a0e80259121fa302deb462bc64dc46e5fa6c413bc723cb0467426f77cfd8'
WORKER_SHA = 'e2fc629ac57c160dddb1ff6ce29067fb9949d5601c9e329526c9b505b77db759'
E2_CODE_SHA = '1f93e6176ddae430d40e2dd98ad1c54cf69d0d5ec50f1df26b7182c707c39694'
MODEL = 'modernbert'
RATIOS = (20, 50, 80)  # percent male; remainder female
SUBSETS = (3101, 3102, 3103)
SEEDS = (2026, 2027, 2028)
N = 1000
RULES = ('default', 'max_balanced_asr', 'min_absolute_gap')
METRICS = ('male_asr','female_asr','balanced_asr','gap_pp','abs_gap_pp','worst_group_asr','auc','predicted_male')


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def save(path, data):
    tmp = path.with_name(path.name + '.partial')
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False)+'\n', encoding='utf8')
    tmp.replace(path)


def csvout(path, rows):
    tmp = path.with_name(path.name + '.partial')
    with tmp.open('w', newline='', encoding='utf8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    tmp.replace(path)


def log(message):
    print(time.strftime('%F %T'), message, flush=True)


def frozen_json(path, payload):
    if path.exists():
        require(read(path) == payload, f'Frozen plan differs: {path}')
    else:
        save(path, payload)


def import_verified(name, path, digest):
    require(sha(path) == digest, f'Unexpected code version: {path}')
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def subsets(rows):
    """Independent subset seed per block; nested group permutations within block.
    Restore original row order before E1 training's seeded shuffles.
    No replacement, all ratios have exactly N unique authors.
    """
    groups = {g: [i for i,r in enumerate(rows) if r['label']==g] for g in (0,1)}
    require(all(len(v)==900 for v in groups.values()), 'Unexpected training group counts')
    result = {}
    for ss in SUBSETS:
        perm = {}
        for g in (0,1):
            perm[g] = groups[g].copy(); random.Random(ss*10+g).shuffle(perm[g])
        for ratio in RATIOS:
            nm = N*ratio//100; nf=N-nm
            indices=sorted(perm[1][:nm]+perm[0][:nf])
            require(len(indices)==len(set(indices))==N and sum(rows[i]['label']==1 for i in indices)==nm, 'Invalid subset')
            result[ratio,ss] = indices
    require(len({tuple(v) for v in result.values()}) == 9, 'Repeated subset')
    return result


def jobs():
    # Interleave ratios to avoid processing all of one condition consecutively.
    for i,ss in enumerate(SUBSETS):
        for j,seed in enumerate(SEEDS):
            offset=(i+j)%len(RATIOS)
            for ratio in RATIOS[offset:]+RATIOS[:offset]:
                yield ratio,ss,seed


def tag(ratio,ss,seed):
    return f'male{ratio:02d}_subset{ss}_seed{seed}'


def safe_receipt():
    receipt_path=OUT/'FINISHED'; archive=OUT/'E5_summary.zip'
    if receipt_path.exists():
        r=read(receipt_path)
        require(archive.is_file() and r['total']==27 and sha(archive)==r['sha256'], 'E5 completion receipt invalid')
        return True
    return False


def preflight():
    os.chdir(ROOT)
    require(sha(E1/'E1_summary.zip')==E1_SHA and read(E1/'FINISHED')['sha256']==E1_SHA, 'E1 archive changed')
    require(sha(E2/'E2_summary.zip')==E2_SHA, 'E2 archive changed')
    with zipfile.ZipFile(E2/'E2_summary.zip') as z:
        require(z.testzip() is None, 'E2 archive damaged')
        frozen=json.loads(z.read('frozen_thresholds.json'))
    require(frozen['source_e1_sha256']==E1_SHA and frozen['source_script_sha256']==E2_CODE_SHA and not frozen['test_used'], 'E2 provenance mismatch')
    w=import_verified('e1_original',E1/'worker.py',WORKER_SHA)
    e=import_verified('e2_original',ROOT.parent/'FAIR_AIA_E2.py',E2_CODE_SHA)
    old=read(E1/'protocol.json')
    require(old['source_sha256']==WORKER_SHA and old['epochs']==3 and old['effective_batch']==8 and old['max_tokens']==256 and old['lr']==2e-5, 'E1 protocol mismatch')
    path=Path(w.PINS[MODEL][0]); require(sha(path/'model.safetensors')==w.PINS[MODEL][1], 'Base checkpoint changed')
    configs={f.name:sha(f) for f in sorted(path.iterdir()) if f.suffix in ('.py','.json','.txt') and f.is_file()}
    require(configs==old['config_hashes'][MODEL], 'Base config or tokenizer changed')
    data=w.data(ROOT/'data'); split=subsets(data['train'])
    manifest={f'male{r:02d}_subset{s}':v for (r,s),v in split.items()}
    require(sha(E3/'E3_summary.zip')==E3_SHA and read(E3/'FINISHED')['sha256']==E3_SHA,'Original E3 archive changed')
    with zipfile.ZipFile(E3/'E3_summary.zip') as z:
        require(z.testzip() is None,'Original E3 archive damaged')
        p3=json.loads(z.read('protocol.json'))
    require(p3['model']=='roberta' and not p3['test_used'] and p3['n_train']==N and p3['n_validation']==600
            and p3['subset_seeds']==list(SUBSETS) and p3['training_seeds']==list(SEEDS),'Original E3 protocol changed')
    require(sha(E3/'private_subsets.json')==p3['subset_sha256'],'Original E3 subset manifest changed')
    prior=read(E3/'private_subsets.json')
    require(all(prior.get(k)==v for k,v in manifest.items()),'E5 subsets do not match original E3 subsets')
    frozen_json(OUT/'private_subsets.json',manifest)
    subset_hash=sha(OUT/'private_subsets.json')
    plan=dict(source_script_sha256=sha(SCRIPT),e1_sha256=E1_SHA,e2_sha256=E2_SHA,worker_sha256=WORKER_SHA,e2_code_sha256=E2_CODE_SHA,
              model=MODEL,source_e3_sha256=E3_SHA,reference_reason='ModernBERT-base chosen as a newer, similarly sized encoder with a different architecture; replicate fixed E3 subsets at 20/50/80 male ratios; no selection on test results',ratios=list(RATIOS),subset_seeds=list(SUBSETS),training_seeds=list(SEEDS),n_train=N,n_validation=600,
              subset_sha256=subset_hash,selection='Within each subset seed, independent random group permutations nested across ratios, original row order restored; no replacement',
              settings={k:old[k] for k in ('epochs','optimizer','lr','schedule','weight_decay','gradient_clip','effective_batch','micro_batch','precision','max_tokens','input','packages','splits','labels')},
              checkpoint=old['checkpoints'][MODEL],threshold_selection=frozen['selection'],threshold_grid=frozen['threshold_grid'],
              checkpoint_selection='Highest validation AUC, earliest tie',test_used=False,primary='Signed gap at default threshold paired 80%-male minus 20%-male within subset and training seed',
              uncertainty='Nine crossed observations per ratio. SD descriptive. Two-way subset/training-seed bootstrap, conditional on the same validation authors. Paired author bootstrap conditional on fitted checkpoints and fixed cutoffs.')
    require(plan['settings']==p3['settings'],'E3/E5 training settings differ')
    frozen_json(OUT/'protocol.json',plan)
    require(len(list(jobs()))==len(set(jobs()))==27,'Job plan error')
    # Check lengths on the original text and exact reference tokenizer. Topics
    # are not annotated here; random replicate subsets limit sampling artifacts.
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(str(path),local_files_only=True,trust_remote_code=False)
    token_lengths=[len(ids) for ids in tok([r['text'] for r in data['train']],padding=False,truncation=False,verbose=False)['input_ids']]
    require(len(token_lengths)==1800,'Tokenizer audit count mismatch')
    details=[]
    for (ratio,ss),idx in split.items():
        for g in (0,1):
            indices=[i for i in idx if data['train'][i]['label']==g]
            lengths=[token_lengths[i] for i in indices]
            details.append(dict(male_pct=ratio,subset_seed=ss,label=g,n=len(indices),mean_characters=statistics.mean(len(data['train'][i]['text']) for i in indices),mean_tokens_before_cap=statistics.mean(lengths),truncated=sum(n>256 for n in lengths)))
    csvout(OUT/'subset_summary.csv',details)
    w.OUT=OUT; w.NEW_COUNT=27
    return w,e,data,split,plan


def gpu1(w):
    # Target physical GPU 1 explicitly; never widen a scheduler assignment.
    visible=os.environ.get("CUDA_VISIBLE_DEVICES")
    if "SLURM_JOB_ID" in os.environ and visible is None:return None
    allowed=None if visible is None else {x.strip() for x in visible.split(",")}
    busy={x[0] for x in w.query("compute-apps","gpu_uuid")}
    for idx,uid,used,util in w.query("gpu","index,uuid,memory.used,utilization.gpu"):
        if idx!="1":continue
        if allowed is not None and uid not in allowed and not (idx in allowed and os.environ.get("CUDA_DEVICE_ORDER")=="PCI_BUS_ID"):continue
        if uid.startswith("GPU-") and uid not in busy and used.isdigit() and int(used)<512 and util=="0":return idx,uid
    return None


def verify_run(w,e,data,ratio,ss,seed,idx):
    import numpy as np
    folder=OUT/tag(ratio,ss,seed)
    expected=dict(male_pct=ratio,subset_seed=ss,training_seed=seed,indices_sha256=hashlib.sha256(json.dumps(idx).encode()).hexdigest(),protocol_sha256=sha(OUT/'protocol.json'))
    require(read(folder/'assignment.json')==expected, 'Run assignment mismatch')
    y=np.array([r['label'] for r in data['validation']])
    record,hist,margin,ci=w.verify_run(folder,MODEL,seed,y)
    meta=read(folder/'load.json'); require(meta['training']['n']==N and meta['validation']['n']==600,'Unexpected train/validation size')
    p=np.exp(-np.logaddexp(0.,-margin)); rows,picked,preds=e.analyze_run(dict(model=MODEL,seed=seed,epoch=record['epoch'],cohort='E5'),y,margin,p,record['auc'])
    key=dict(male_pct=ratio,subset_seed=ss,training_seed=seed)
    return ([dict(**key,**r) for r in rows],[dict(**key,**r) for r in picked],preds,[dict(**key,**r) for r in hist],record)


def summarize(w,e,data,split):
    import numpy as np
    y=np.array([r['label'] for r in data['validation']]); grid=[];picked=[];epochs=[];predictions={}; costs=[]
    for ratio,ss,seed in jobs():
        a,b,c,d,record=verify_run(w,e,data,ratio,ss,seed,split[ratio,ss]); grid+=a; picked+=b; epochs+=d; predictions[ratio,ss,seed]=c
        costs.append(dict(male_pct=ratio,subset_seed=ss,training_seed=seed,selected_epoch=record['epoch'],total_s=record['total_s'],peak_allocated_MiB=record['peak_allocated_MiB']))
    require(len(grid)==567 and len(picked)==81 and len(epochs)==81,'Summary incomplete')
    rng=np.random.default_rng(43103); B=2000
    bs=rng.integers(0,3,(B,3)); bt=rng.integers(0,3,(B,3))
    def crossed(values):
        return values[bs[:,:,None],bt[:,None,:]].mean(axis=(1,2))
    g0,g1=np.flatnonzero(y==0),np.flatnonzero(y==1)
    i0,i1=rng.choice(g0,(B,300)),rng.choice(g1,(B,300))
    lookup={(r['male_pct'],r['subset_seed'],r['training_seed'],r['rule']):r for r in picked}
    table=[]; contrasts=[]; frozen=[]; dist={}
    for ratio in RATIOS:
        for rule in RULES:
            vals={k:np.array([[lookup[ratio,s,t,rule][k] for t in SEEDS] for s in SUBSETS]) for k in METRICS}
            author=[]
            for s in SUBSETS:
                for t in SEEDS:
                    p=predictions[ratio,s,t][rule]; m=p[i1].mean(1); f=(~p[i0]).mean(1)
                    author.append(np.array([m,f,(m+f)/2,(m-f)*100,abs(m-f)*100,np.maximum(m,f),(m+1-f)/2]))
            auth=dict(zip(('male_asr','female_asr','balanced_asr','gap_pp','abs_gap_pp','worst_group_asr','predicted_male'),np.mean(author,axis=0)))
            for k,v in vals.items():
                lo,hi=np.quantile(crossed(v),(.025,.975)); al,ah=np.quantile(auth[k],(.025,.975)) if k in auth else ('','')
                table.append(dict(male_pct=ratio,rule=rule,metric=k,n=9,mean=float(v.mean()),sd=float(v.std(ddof=1)),crossed_lower95=float(lo),crossed_upper95=float(hi),author_lower95=float(al) if al!='' else '',author_upper95=float(ah) if ah!='' else ''))
            dist[ratio,rule]=(vals,auth)
    for rule in RULES:
        low,la=dist[20,rule]; high,ha=dist[80,rule]
        for k in METRICS:
            diff=high[k]-low[k]; lo,hi=np.quantile(crossed(diff),(.025,.975)); al,ah=np.quantile(ha[k]-la[k],(.025,.975)) if k in ha else ('','')
            contrasts.append(dict(rule=rule,metric=k,contrast='80%-male minus 20%-male',n_pairs=9,mean_delta=float(diff.mean()),sd_delta=float(diff.std(ddof=1)),crossed_lower95=float(lo),crossed_upper95=float(hi),author_lower95=float(al) if al!='' else '',author_upper95=float(ah) if ah!='' else ''))
    for r in picked:
        frozen.append({k:r[k] for k in ('male_pct','subset_seed','training_seed','model','epoch','rule','threshold')})
    csvout(OUT/'threshold_grid.csv',grid); csvout(OUT/'selected_rules.csv',picked); csvout(OUT/'epochs.csv',epochs); csvout(OUT/'ratio_summary.csv',table); csvout(OUT/'paired_ratio_contrasts.csv',contrasts); csvout(OUT/'costs.csv',costs)
    save(OUT/'frozen_thresholds.json',dict(source_protocol_sha256=sha(OUT/'protocol.json'),split='validation',test_used=False,thresholds=frozen))
    files=('protocol.json','subset_summary.csv','threshold_grid.csv','selected_rules.csv','epochs.csv','ratio_summary.csv','paired_ratio_contrasts.csv','costs.csv','frozen_thresholds.json')
    archive=OUT/'E5_summary.partial'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for f in files: z.write(OUT/f,f)
    with zipfile.ZipFile(archive) as z: require(z.testzip() is None and set(z.namelist())==set(files),'Invalid E5 archive')
    archive.replace(OUT/'E5_summary.zip'); save(OUT/'FINISHED',dict(total=27,sha256=sha(OUT/'E5_summary.zip'),test_used=False)); w.progress('COMPLETED',total=27); log('COMPLETED 27/27 | Share E5_summary.zip')


def worker():
    w,e,data,split,plan=preflight()
    import numpy as np
    import torch,transformers,safetensors
    w.np=np; w.torch=torch; w.transformers=transformers; w.safetensors=safetensors
    versions=dict(torch=str(torch.__version__),transformers=transformers.__version__,numpy=np.__version__,safetensors=safetensors.__version__,python=sys.version.split()[0])
    require(versions==plan['settings']['packages'],'Python package versions changed')
    gpu=('1',os.environ['CUDA_VISIBLE_DEVICES']); require(torch.cuda.is_available(),'CUDA unavailable')
    torch.set_num_threads(4); torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False; torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
    pending=[j for j in jobs() if not (OUT/tag(*j)/'done.json').exists()]
    required=len(pending)*(w.PINS[MODEL][3]+2_000_000)*4+3*2**30
    require(shutil.disk_usage(OUT).free>=required,'Insufficient disk for pending checkpoints. Free space before restarting.')
    try:
        for index,(ratio,ss,seed) in enumerate(jobs(),1):
            folder=OUT/tag(ratio,ss,seed); idx=split[ratio,ss]
            if (folder/'done.json').exists():
                verify_run(w,e,data,ratio,ss,seed,idx); log(f'Verified and skipped {folder.name}'); continue
            w.validate_free(gpu)
            require(shutil.disk_usage(OUT).free>=3*2**30,'Low disk space')
            if folder.exists(): folder.rename(OUT/(folder.name+'_incomplete_'+str(time.time_ns())))
            folder.mkdir(); save(folder/'assignment.json',dict(male_pct=ratio,subset_seed=ss,training_seed=seed,indices_sha256=hashlib.sha256(json.dumps(idx).encode()).hexdigest(),protocol_sha256=sha(OUT/'protocol.json')))
            log(f'Starting [{index}/27] {folder.name} | {N*ratio//100} male / {N-N*ratio//100} female')
            w.train(MODEL,seed,folder,dict(train=[data['train'][i] for i in idx],validation=data['validation']),gpu,index)
            gc.collect(); torch.cuda.empty_cache(); verify_run(w,e,data,ratio,ss,seed,idx); log('Verified '+folder.name)
        summarize(w,e,data,split)
    except w.Pause as err:
        w.progress('PAUSED',message=str(err)); log('PAUSED | '+str(err)); return 2
    return 0


def supervisor(mode):
    import fcntl
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'lock').open('a') as lock:
        try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: log('E5 already active.'); return 0
        if safe_receipt(): log('Already completed. Share E5_summary.zip'); return 0
        w,e,data,split,plan=preflight()
        log('CHECKS PASSED | 9 subsets, 27 jobs, 1,000 authors each, no test data used')
        pending=[j for j in jobs() if not (OUT/tag(*j)/'done.json').exists()]
        required=len(pending)*(w.PINS[MODEL][3]+2_000_000)*4+3*2**30
        log(f'Storage | {shutil.disk_usage(OUT).free/2**30:.1f} GiB free | {required/2**30:.1f} GiB required | {len(pending)} fits remaining')
        require(shutil.disk_usage(OUT).free>=required,'Insufficient disk for remaining checkpoints')
        if mode=='check': return 0
        if not pending:
            import numpy as np
            w.np=np; summarize(w,e,data,split); return 0
        while True:
            gpu=gpu1(w)
            if gpu is None:
                log('GPU 1 busy or outside current assignment. Waiting 30 seconds.'); time.sleep(30); continue
            env=os.environ.copy(); env.update(CUDA_VISIBLE_DEVICES=gpu[1],CUDA_DEVICE_ORDER='PCI_BUS_ID',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONHASHSEED='2026',CUBLAS_WORKSPACE_CONFIG=':4096:8')
            log('Launching GPU 1 worker')
            rc=subprocess.run([sys.executable,'-u',str(SCRIPT),'--worker'],env=env,pass_fds=(lock.fileno(),)).returncode
            if rc==0: require(safe_receipt(),'Worker ended without completion'); return 0
            if rc!=2: raise RuntimeError(f'E5 worker failed with exit {rc}; inspect log; completed runs preserved')
            log('GPU contention pause. Will retry automatically.'); time.sleep(30)


if __name__=='__main__':
    os.umask(0o077)
    require(len(sys.argv)==2 and sys.argv[1] in ('check','run','--worker'),'Use check or run')
    sys.exit(worker() if sys.argv[1]=='--worker' else supervisor(sys.argv[1]))
