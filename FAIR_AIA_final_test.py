#!/usr/bin/env python3
"""Final held-out evaluation of E1/E2 and E3, with thresholds frozen on validation.
No training, no test-set threshold search, no export of individual scores.
Run check first. Run mode supervises the GPU worker and resumes completed jobs.
"""
import csv
import gc
import hashlib
import importlib.util
import io
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path.home()/'pan18_project'/'FAIR_AIA_Stage2'
E0 = ROOT/'E0_reference_model'/'full4_v1'
E1 = ROOT/'E1_stability'/'four_models_v1'
E2 = ROOT/'E2_thresholds'/'four_models_v1'
E3 = ROOT/'E3_training_imbalance'/'roberta_1000_v1'
OUT = ROOT/'final_test'/'e1_e2_e3_v1'
SCRIPT = Path(__file__).resolve()
E3_SHA = 'e8b7b2bf223f498518d6e7758bf95250830c81105488c9716f27e13ba341cbab'
E3_CODE_SHA = '6193d58472399df1eaea1073f864170339c5a4c147c581236ccdf29ee4e27dfe'
TEST_SHA = '9f4a4650133c048c0a6ca6c8eb81859c3822810579712638cdf8bc39f4c6fd48'
RULES = ('default','max_balanced_asr','min_absolute_gap')
METRICS = ('male_asr','female_asr','balanced_asr','gap_pp','abs_gap_pp','worst_group_asr','auc','predicted_male')


def require(ok, msg):
    if not ok: raise RuntimeError(msg)


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(4<<20),b''): h.update(chunk)
    return h.hexdigest()


def read(path): return json.loads(path.read_text(encoding='utf8'))


def save(path, obj):
    tmp=path.with_name(path.name+'.partial'); tmp.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n',encoding='utf8'); tmp.replace(path)


def csvout(path, rows):
    tmp=path.with_name(path.name+'.partial')
    with tmp.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    tmp.replace(path)


def load_module(name,path,digest):
    require(sha(path)==digest,'Changed code: '+str(path)); spec=importlib.util.spec_from_file_location(name,path); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod


def log(msg): print(time.strftime('%F %T'),msg,flush=True)


def get_bundle(folder,filename,digest):
    p=folder/filename; require(sha(p)==digest,'Changed summary: '+str(p))
    with zipfile.ZipFile(p) as z:
        require(z.testzip() is None,'Damaged archive: '+str(p)); return {name:z.read(name) for name in z.namelist()}


def readcsv_bytes(b): return list(csv.DictReader(io.StringIO(b.decode('utf8'))))


def build_plan():
    import numpy as np
    os.chdir(ROOT)
    d=load_module('e3_approved',ROOT.parent/'FAIR_AIA_E3.py',E3_CODE_SHA)
    w=load_module('e1_approved',E1/'worker.py',d.WORKER_SHA)
    e=load_module('e2_approved',ROOT.parent/'FAIR_AIA_E2.py',d.E2_CODE_SHA)
    w.np=np
    o1=get_bundle(E1,'E1_summary.zip',d.E1_SHA); o2=get_bundle(E2,'E2_summary.zip',d.E2_SHA); o3=get_bundle(E3,'E3_summary.zip',E3_SHA)
    p1=json.loads(o1['protocol.json']); p3=json.loads(o3['protocol.json'])
    require(read(E1/'FINISHED')['sha256']==d.E1_SHA and read(E3/'FINISHED')['sha256']==E3_SHA,'Missing completion receipts')
    require(sha(E1/'protocol.json')==hashlib.sha256(o1['protocol.json']).hexdigest() and sha(E3/'protocol.json')==hashlib.sha256(o3['protocol.json']).hexdigest(),'Live training protocol differs')
    require(p1['source_sha256']==d.WORKER_SHA and p3['source_script_sha256']==E3_CODE_SHA and not p3['test_used'],'Training provenance differs')
    u2=json.loads(o2['frozen_thresholds.json']); u3=json.loads(o3['frozen_thresholds.json'])
    require(not u2['test_used'] and not u3['test_used'] and u2['source_e1_sha256']==d.E1_SHA and u3['source_protocol_sha256']==sha(E3/'protocol.json'),'Frozen rules differ')
    data=w.data(ROOT/'data'); splits=d.subsets(data['train'])
    require(sha(E3/'private_subsets.json')==p3['subset_sha256'] and read(E3/'private_subsets.json')=={f'male{r:02d}_subset{s}':v for (r,s),v in splits.items()},'E3 subset manifest changed')
    # Lock exact original test bytes from the previously audited corrected Stage 2 protocol.
    testpath=ROOT/'data'/'test.jsonl'; require(sha(testpath)==TEST_SHA,'Original test split checksum differs')
    test=[json.loads(line) for line in testpath.read_text(encoding='utf8').splitlines() if line.strip()]
    ids={str(x['id']) for group in data.values() for x in group}; tids={str(x['id']) for x in test}
    require(len(test)==len(tids)==600 and not (ids&tids) and sum(x['label']==0 for x in test)==sum(x['label']==1 for x in test)==300 and all(0<len(x['text'].strip()) and len(x['text'])<=800 for x in test),'Test split or labels invalid')
    for m,(path,digest,_,_) in w.PINS.items():
        path=Path(path); require(sha(path/'model.safetensors')==digest,'Base checkpoint changed: '+m)
        configs={f.name:sha(f) for f in sorted(path.iterdir()) if f.suffix in ('.py','.json','.txt') and f.is_file()}; require(configs==p1['config_hashes'][m],'Base config changed: '+m)
    jobs=[]
    for row in readcsv_bytes(o1['per_seed.csv']):
        m=row['model']; seed=int(row['seed']); epoch=int(row['epoch']); folder=(E0 if seed<=2028 else E1)/f'{m}_{seed}'
        rules={r['rule']:float(r['threshold']) for r in u2['thresholds'] if r['model']==m and int(r['seed'])==seed and int(r['epoch'])==epoch}
        jobs.append(dict(job=f'e1_{m}_{seed}',study='E1_E2',model=m,male_pct=50,subset_seed=0,training_seed=seed,epoch=epoch,folder=str(folder),thresholds=rules,validation_auc=float(row['auc'])))
    for row in readcsv_bytes(o3['costs.csv']):
        r,s,t=(int(row[k]) for k in ('male_pct','subset_seed','training_seed')); epoch=int(row['selected_epoch']); folder=E3/d.tag(r,s,t)
        assignment=dict(male_pct=r,subset_seed=s,training_seed=t,indices_sha256=hashlib.sha256(json.dumps(splits[r,s]).encode()).hexdigest(),protocol_sha256=sha(E3/'protocol.json'))
        require(read(folder/'assignment.json')==assignment,'E3 run assignment changed')
        rules={a['rule']:float(a['threshold']) for a in u3['thresholds'] if (int(a['male_pct']),int(a['subset_seed']),int(a['training_seed']),int(a['epoch']))==(r,s,t,epoch)}
        aucs=[float(a['auc']) for a in readcsv_bytes(o3['selected_rules.csv']) if a['rule']=='default' and (int(a['male_pct']),int(a['subset_seed']),int(a['training_seed']),int(a['epoch']))==(r,s,t,epoch)]
        require(len(aucs)==1,'Missing E3 validation record')
        jobs.append(dict(job='e3_'+d.tag(r,s,t),study='E3',model='roberta',male_pct=r,subset_seed=s,training_seed=t,epoch=epoch,folder=str(folder),thresholds=rules,validation_auc=aucs[0]))
    require(len(jobs)==len({j['job'] for j in jobs})==85,'Unexpected final run inventory')
    for j in jobs:
        f=Path(j['folder']); record=read(f/'done.json'); require(record['record']['reload_verified'] is True and record['record']['epoch']==j['epoch'] and record['record']['seed']==j['training_seed'] and record['record']['model']==j['model'],'Checkpoint receipt changed')
        require(set(j['thresholds'])==set(RULES) and j['thresholds']['default']==.5 and all(t in u2['threshold_grid'] for t in j['thresholds'].values()),'Unexpected frozen thresholds')
        j['checkpoint_sha256']=record['hashes']['best.safetensors']; j['training_receipt_sha256']=sha(f/'done.json')
    protocol=dict(source_script_sha256=sha(SCRIPT),e1_archive_sha256=d.E1_SHA,e2_archive_sha256=d.E2_SHA,e3_archive_sha256=E3_SHA,test_sha256=TEST_SHA,validation_sha256=p1['splits']['validation']['sha256'],packages=p1['packages'],jobs=jobs,test_prior_use='Original PAN18 test authors used in earlier three-model study. Held out from all current E1/E3 training and threshold selection, not a new independent dataset.',selection='No training or selection on test; apply all previously frozen validation thresholds to every selected checkpoint.',metrics=list(METRICS),uncertainty='Across fits: SD; E3 crossed subset/training-seed bootstrap; paired stratified author bootstrap conditional on fitted checkpoints/frozen rules. Separate sources of uncertainty.')
    path=OUT/'protocol.json'
    if path.exists(): require(read(path)==protocol,'Final protocol changed')
    else: save(path,protocol)
    return d,w,e,data,test,jobs,protocol


def ident(j): return {k:j[k] for k in ('job','study','model','male_pct','subset_seed','training_seed','epoch')}


def job_results(e,j,test,folder):
    import numpy as np
    receipt=read(folder/'done.json'); source=Path(j['folder']); p=folder/'private_test_scores.csv'
    require(receipt==dict(job=j['job'],protocol_sha256=sha(OUT/'protocol.json'),checkpoint_sha256=j['checkpoint_sha256'],scores_sha256=sha(p),validation_replay=True),'Test run receipt mismatch')
    require(sha(source/'done.json')==j['training_receipt_sha256'],'Source training receipt changed')
    rows=readcsv_bytes(p.read_bytes()); y=np.array([x['label'] for x in test]); require(len(rows)==600 and all(x['author']==f't{i:04d}' and int(x['label'])==int(y[i]) for i,x in enumerate(rows)),'Test score alignment differs')
    margin=np.array([float(r['logit1'])-float(r['logit0']) for r in rows]); require(np.isfinite(margin).all(),'Nonfinite test scores')
    prob=np.exp(-np.logaddexp(0.,-margin)); a=e.auc(y,margin); result=[]; choices={}
    for rule in RULES:
        t=j['thresholds'][rule]; pred=margin>0 if t==.5 else prob>t; choices[rule]=pred
        result.append(dict(**ident(j),rule=rule,threshold=t,auc=a,**e.metric(y,pred),flips=int(np.sum(pred!=(margin>0)))))
    return result,choices,margin


def run_one(w,e,data,test,j,gpu,folder):
    import numpy as np
    import torch
    from safetensors.torch import load_model
    source=Path(j['folder']); require(sha(source/'done.json')==j['training_receipt_sha256'],'Training receipt changed')
    vy=np.array([x['label'] for x in data['validation']]); record,hist,margin,ci=w.verify_run(source,j['model'],j['training_seed'],vy)
    require(record['epoch']==j['epoch'] and abs(record['auc']-j['validation_auc'])<1e-10,'Validation checkpoint selection changed')
    # Independently reproduce the validation threshold choices BEFORE scoring test.
    p=np.exp(-np.logaddexp(0.,-margin)); _,picked,_=e.analyze_run(dict(model=j['model'],seed=j['training_seed'],epoch=j['epoch'],cohort='audit'),vy,margin,p,record['auc'])
    require({x['rule']:x['threshold'] for x in picked}==j['thresholds'],'Frozen threshold reproduction failed')
    w.validate_free(gpu); tok,model,check=w.load_one(j['model'],Path(w.PINS[j['model']][0]),torch,j['training_seed'])
    require((check['weights_sha256'],check['tensors'],check['encoder_parameters'])==tuple(w.PINS[j['model']][1:]),'Base weight verification failed')
    require(sha(source/'best.safetensors')==j['checkpoint_sha256'],'Checkpoint bytes changed')
    load_model(model,str(source/'best.safetensors'),strict=True,device='cpu'); model.to('cuda')
    val,_=w.tokenize(tok,data['validation']); replay=w.evaluate(model,val)
    saved=readcsv_bytes((source/f'private_epoch{j["epoch"]}.csv').read_bytes()); original=np.array([[float(x['logit0']),float(x['logit1'])] for x in saved]); require(np.allclose(replay,original,rtol=1e-5,atol=1e-6) and np.array_equal(replay.argmax(1),original.argmax(1)),'Validation replay mismatch')
    del val; w.validate_free(gpu)
    encoded,_=w.tokenize(tok,test); z=w.evaluate(model,encoded); require(z.shape==(600,2),'Test output shape mismatch')
    # Do not change or select thresholds based on these scores.
    csvout(folder/'private_test_scores.csv',[dict(author=f't{i:04d}',label=x['label'],logit0=float(z[i,0]),logit1=float(z[i,1])) for i,x in enumerate(test)])
    save(folder/'done.json',dict(job=j['job'],protocol_sha256=sha(OUT/'protocol.json'),checkpoint_sha256=j['checkpoint_sha256'],scores_sha256=sha(folder/'private_test_scores.csv'),validation_replay=True))
    del encoded,model,tok; gc.collect(); torch.cuda.empty_cache()


def summarize(e,d,jobs,test):
    import numpy as np
    y=np.array([r['label'] for r in test]); table=[]; preds={}; margins={}
    for j in jobs:
        r,p,m=job_results(e,j,test,OUT/j['job']); table+=r; preds[j['job']]=p; margins[j['job']]=m
    require(len(table)==255,'Incomplete final results')
    rng=np.random.default_rng(43103); B=2000; bs=rng.integers(0,3,(B,3)); bt=rng.integers(0,3,(B,3)); g0=np.flatnonzero(y==0);g1=np.flatnonzero(y==1);i0=rng.choice(g0,(B,300));i1=rng.choice(g1,(B,300))
    def crossed(v): return v[bs[:,:,None],bt[:,None,:]].mean(axis=(1,2))
    def limits(v): return tuple(float(x) for x in np.quantile(v,(.025,.975)))
    # Resample the same authors across all fits and rules. AUC is recomputed
    # on each resample using sorted scores with tie handling, once per fit.
    auc_draws={}
    for j in jobs:
        margin=margins[j['job']]; negative=np.sort(margin[i0],axis=1); positive=margin[i1]
        auc_draws[j['job']]=np.array([(np.searchsorted(a,b,'left')+np.searchsorted(a,b,'right')).mean()/600 for a,b in zip(negative,positive)])
    groups=[('E1_E2',m,50,[j for j in jobs if j['study']=='E1_E2' and j['model']==m]) for m in ('ultrabert','roberta','modernbert','ettin')]+[('E3','roberta',r,[j for j in jobs if j['study']=='E3' and j['male_pct']==r]) for r in d.RATIOS]
    lookup={(r['job'],r['rule']):r for r in table}; out=[]; deltas=[]; ratio_stats={}
    for study,m,ratio,group in groups:
        require(len(group)==(10 if study=='E1_E2' else 9),'Unexpected group size')
        if study=='E3': group=sorted(group,key=lambda j:(j['subset_seed'],j['training_seed']))
        info=dict(study=study,model=m,male_pct=ratio,n=len(group)); values={}; author={}
        for rule in RULES:
            values[rule]={k:np.array([lookup[j['job'],rule][k] for j in group]) for k in METRICS}
            boot=[]
            for j in group:
                p=preds[j['job']][rule]; male=p[i1].mean(1); female=(~p[i0]).mean(1)
                boot.append(np.array([male,female,(male+female)/2,100*(male-female),100*np.abs(male-female),np.maximum(male,female),auc_draws[j['job']],(male+1-female)/2]))
            author[rule]=dict(zip(METRICS,np.mean(boot,axis=0)))
            for k,v in values[rule].items():
                al,ah=limits(author[rule][k]); cl,ch=limits(crossed(v.reshape(3,3))) if study=='E3' else ('','')
                out.append(dict(**info,rule=rule,metric=k,mean=float(v.mean()),sd=float(v.std(ddof=1)),author_lower95=al,author_upper95=ah,crossed_lower95=cl,crossed_upper95=ch))
                diff=v-values['default'][k]; dl,dh=limits(author[rule][k]-author['default'][k]); xl,xh=limits(crossed(diff.reshape(3,3))) if study=='E3' else ('','')
                deltas.append(dict(**info,rule=rule,metric=k,mean_delta=float(diff.mean()),sd_delta=float(diff.std(ddof=1)),author_lower95=dl,author_upper95=dh,crossed_lower95=xl,crossed_upper95=xh))
        if study=='E3': ratio_stats[ratio]=(values,author)
    contrasts=[]; low,la=ratio_stats[20];high,ha=ratio_stats[80]
    for rule in RULES:
        for k in METRICS:
            diff=high[rule][k]-low[rule][k]; cl,ch=limits(crossed(diff.reshape(3,3))); al,ah=limits(ha[rule][k]-la[rule][k]); contrasts.append(dict(contrast='80%-male minus 20%-male',rule=rule,metric=k,n_pairs=9,mean_delta=float(diff.mean()),sd_delta=float(diff.std(ddof=1)),crossed_lower95=cl,crossed_upper95=ch,author_lower95=al,author_upper95=ah))
    csvout(OUT/'per_run.csv',table);csvout(OUT/'summary.csv',out);csvout(OUT/'paired_threshold_deltas.csv',deltas);csvout(OUT/'paired_ratio_contrasts.csv',contrasts)
    files=('protocol.json','per_run.csv','summary.csv','paired_threshold_deltas.csv','paired_ratio_contrasts.csv'); archive=OUT/'final_test_summary.partial'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for f in files:z.write(OUT/f,f)
    with zipfile.ZipFile(archive) as z:require(z.testzip() is None,'Damaged final archive')
    archive.replace(OUT/'final_test_summary.zip');save(OUT/'FINISHED',dict(total=85,sha256=sha(OUT/'final_test_summary.zip')));log('COMPLETED 85/85 | Share final_test_summary.zip')


def complete():
    if not (OUT/'FINISHED').exists():return False
    r=read(OUT/'FINISHED');require(r['total']==85 and sha(OUT/'final_test_summary.zip')==r['sha256'],'Invalid completion receipt');return True


def worker():
    d,w,e,data,test,jobs,protocol=build_plan()
    import torch,transformers,safetensors,numpy as np
    w.torch=torch;w.np=np;w.transformers=transformers;w.safetensors=safetensors
    require(dict(torch=str(torch.__version__),transformers=transformers.__version__,numpy=np.__version__,safetensors=safetensors.__version__,python=sys.version.split()[0])==protocol['packages'],'Package versions changed')
    require(torch.cuda.is_available(),'CUDA unavailable');gpu=('0',os.environ['CUDA_VISIBLE_DEVICES']);torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    try:
        for index,j in enumerate(jobs,1):
            folder=OUT/j['job'];folder.mkdir(exist_ok=True)
            if (folder/'done.json').exists():job_results(e,j,test,folder);log(f'[{index}/85] Verified and skipped {j["job"]}');continue
            w.validate_free(gpu);log(f'[{index}/85] Evaluating {j["job"]}');run_one(w,e,data,test,j,gpu,folder);job_results(e,j,test,folder);log('Verified '+j['job'])
        summarize(e,d,jobs,test)
    except w.Pause as err:log('PAUSED | '+str(err));return 2
    return 0


def supervise(mode):
    import fcntl
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:log('Final evaluation already active');return 0
        if complete():log('Already completed');return 0
        d,w,e,data,test,jobs,protocol=build_plan();log('CHECKS PASSED | 85 checkpoints, 255 pre-frozen rules, 600 disjoint test authors. No test scoring performed by check.')
        if mode=='check':return 0
        require(shutil.disk_usage(OUT).free>2**30,'Insufficient free disk space')
        if all((OUT/j['job']/'done.json').exists() for j in jobs):summarize(e,d,jobs,test);return 0
        while True:
            gpu=d.gpu0(w)
            if gpu is None:log('GPU 0 busy or outside assignment, waiting 30 s');time.sleep(30);continue
            env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=gpu[1],CUDA_DEVICE_ORDER='PCI_BUS_ID',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONHASHSEED='2026',CUBLAS_WORKSPACE_CONFIG=':4096:8')
            rc=subprocess.run([sys.executable,'-u',str(SCRIPT),'--worker'],env=env,pass_fds=(lock.fileno(),)).returncode
            if rc==0:require(complete(),'Worker exited without completion');return 0
            if rc!=2:raise RuntimeError(f'Worker exited {rc}; completed results preserved')
            log('GPU contention, automatically retrying');time.sleep(30)


if __name__=='__main__':
    os.umask(0o077);require(len(sys.argv)==2 and sys.argv[1] in ('check','run','--worker'),'Use check or run');sys.exit(worker() if sys.argv[1]=='--worker' else supervise(sys.argv[1]))
