#!/usr/bin/env python3
"""FAIR-AIA E2: validation-only threshold analysis of the completed E1 study.
Run on the VM from pan18_project with FAIR_AIA_Stage2/.venv-stage2/bin/python.
No model imports, training, GPU allocation, or test data access.
"""
import csv
import hashlib
import io
import json
import math
import os
import statistics
import tempfile
import zipfile
from pathlib import Path

import numpy as np

os.umask(0o077)
ROOT = Path.home() / 'pan18_project' / 'FAIR_AIA_Stage2'
E0 = ROOT / 'E0_reference_model' / 'full4_v1'
E1 = ROOT / 'E1_stability' / 'four_models_v1'
OUT = ROOT / 'E2_thresholds' / 'four_models_v1'
EXPECTED = '98fa04be1ea67468c46d3ed24b4f790027be6ded3d39fae0232873b4dec4aaf0'
MODELS = ('ultrabert', 'roberta', 'modernbert', 'ettin')
SEEDS = tuple(range(2026, 2036))
RULES = ('default', 'max_balanced_asr', 'min_absolute_gap')
GRID = tuple(i / 20 for i in range(21))


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path):
    with path.open(newline='', encoding='utf8') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def close(a, b):
    return math.isclose(float(a), float(b), rel_tol=0, abs_tol=1e-9)


def auc(y, margin):
    neg, pos = np.sort(margin[y == 0]), margin[y == 1]
    return float((np.searchsorted(neg, pos, 'left') + np.searchsorted(neg, pos, 'right')).mean() / (2 * len(neg)))


def metric(y, pred):
    tp = int(np.sum((y == 1) & pred)); tn = int(np.sum((y == 0) & ~pred))
    nm, nf = int(np.sum(y == 1)), int(np.sum(y == 0))
    male, female = tp / nm, tn / nf
    return dict(male_asr=male, female_asr=female, balanced_asr=(male + female) / 2,
                accuracy=(tp + tn) / len(y), gap_pp=100 * (male - female),
                abs_gap_pp=100 * abs(male - female), worst_group_asr=max(male, female),
                predicted_male=float(pred.mean()), tp=tp, tn=tn, fp=nf-tn, fn=nm-tp)


def load_inputs():
    archive = E1 / 'E1_summary.zip'
    digest = sha(archive)
    receipt = json.loads((E1 / 'FINISHED').read_text())
    require(digest == EXPECTED == receipt['sha256'] and (receipt['total'], receipt['new'], receipt['reused']) == (40, 28, 12), 'E1 archive or completion receipt changed')
    with zipfile.ZipFile(archive) as z:
        require(z.testzip() is None, 'Corrupt E1 ZIP')
        protocol = json.loads(z.read('protocol.json'))
        per_seed = list(csv.DictReader(io.StringIO(z.read('per_seed.csv').decode())))
    require(sha(E1 / 'worker.py') == protocol['source_sha256'], 'E1 worker changed')
    require(set((r['model'], int(r['seed'])) for r in per_seed) == set((m, s) for m in MODELS for s in SEEDS) and len(per_seed) == 40, 'Unexpected run inventory')
    val = ROOT / 'data' / 'validation.jsonl'
    require(sha(val) == protocol['splits']['validation']['sha256'], 'Validation data changed')
    rows = [json.loads(line) for line in val.read_text(encoding='utf8').splitlines() if line.strip()]
    y = np.array([r['label'] for r in rows], dtype=int)
    require(len(rows) == 600 and len({str(r['id']) for r in rows}) == 600 and np.sum(y == 0) == np.sum(y == 1) == 300, 'Unexpected validation authors or labels')
    return per_seed, y


def score_run(r, y):
    model, seed, epoch = r['model'], int(r['seed']), int(r['epoch'])
    folder = (E0 if seed <= 2028 else E1) / f'{model}_{seed}'
    done = json.loads((folder / 'done.json').read_text())
    record = done['record']
    require(record['reload_verified'] is True and record['seed'] == seed and record['model'] == model and record['epoch'] == epoch, f'Checkpoint receipt differs: {model}/{seed}')
    filename = f'private_epoch{epoch}.csv'
    require(sha(folder / filename) == done['hashes'][filename], f'Changed score file: {model}/{seed}')
    scores = read_csv(folder / filename)
    require(len(scores) == len(y) and all(t['author'] == f'v{i:04d}' and int(t['label']) == y[i] and t['model'] == model and int(t['seed']) == seed and int(t['epoch']) == epoch and t['split'] == 'validation' and int(t['abstained']) == 0 for i, t in enumerate(scores)), f'Unaligned score rows: {model}/{seed}')
    margin = np.array([float(t['logit1']) - float(t['logit0']) for t in scores])
    p = np.array([float(t['p_male']) for t in scores])
    require(np.isfinite(margin).all() and np.isfinite(p).all() and np.allclose(p, np.exp(-np.logaddexp(0., -margin)), atol=1e-10, rtol=0), 'Invalid probability')
    require(np.array_equal(margin > 0, p > .5) and np.array_equal(margin > 0, [int(t['predicted']) for t in scores]), 'Default prediction mismatch')
    original = metric(y, margin > 0)
    a = auc(y, margin)
    require(close(a, r['auc']) and all(close(original[k], r[k]) for k in original), 'E1 metrics disagree with saved individual scores')
    return margin, p, a


def choose(rows):
    # Count-based keys avoid floating-point tie ambiguities on balanced data.
    default = next(x for x in rows if x['threshold'] == .5)
    best = min(rows, key=lambda x: (-(x['tp'] + x['tn']), abs(round(x['threshold'] * 20) - 10), x['threshold']))
    fair = min(rows, key=lambda x: (abs(x['tp'] - x['tn']), -(x['tp'] + x['tn']), abs(round(x['threshold'] * 20) - 10), x['threshold']))
    return dict(zip(RULES, (default, best, fair)))


def analyze_run(r, y, margin, p, a):
    base = margin > 0
    ident = dict(model=r['model'], seed=int(r['seed']), epoch=int(r['epoch']), cohort=r['cohort'])
    rows = []
    preds = {}
    for t in GRID:
        pred = p > t if t != .5 else base
        preds[t] = pred
        change = pred != base
        row = dict(**ident, threshold=t, auc=a, **metric(y, pred), flips=int(change.sum()),
                   male_flips=int((change & (y == 1)).sum()), female_flips=int((change & (y == 0)).sum()),
                   wrong_to_right=int((change & (pred == y)).sum()), right_to_wrong=int((change & (pred != y)).sum()))
        require(close(row['gap_pp'], 200 * (row['predicted_male'] - .5)), 'Balanced binary identity failed')
        rows.append(row)
    choices = choose(rows)
    picked = [dict(rule=rule, **row) for rule, row in choices.items()]
    return rows, picked, {rule: preds[row['threshold']] for rule, row in choices.items()}


def aggregate(rows, group_field):
    cols = ('male_asr', 'female_asr', 'balanced_asr', 'gap_pp', 'abs_gap_pp', 'worst_group_asr', 'auc', 'predicted_male', 'flips')
    result = []
    for m in MODELS:
        for cohort in ('all', 'new_only'):
            source = [r for r in rows if r['model'] == m and (cohort == 'all' or r['cohort'] == 'new')]
            for g in dict.fromkeys(r[group_field] for r in source):
                selected = [r for r in source if r[group_field] == g]
                result.append(dict(model=m, cohort=cohort, **{group_field:g}, n=len(selected), **{k+s: fn(float(r[k]) for r in selected) for k in cols for s,fn in (('_mean',statistics.mean),('_sd',statistics.stdev))}))
    return result


def paired_intervals(predictions, y):
    # Same 2,000 stratified resamples across seeds and threshold rules.
    rng = np.random.default_rng(81025)
    g0, g1 = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
    i0, i1 = rng.choice(g0, (2000, len(g0))), rng.choice(g1, (2000, len(g1)))
    result = []
    for m in MODELS:
        for cohort, seeds in (('all', SEEDS), ('new_only', SEEDS[3:])):
            stats = {}
            for rule in RULES:
                group = []
                for seed in seeds:
                    pred = predictions[m, seed][rule]
                    a, b = pred[i1].mean(1), (~pred[i0]).mean(1)
                    group.append(np.array([(a+b)/2, 100*np.abs(a-b), np.maximum(a,b)]))
                stats[rule] = np.mean(group, axis=0)
                delta = stats[rule] - stats['default']
                for i,k in enumerate(('balanced_asr','abs_gap_pp','worst_group_asr')):
                    lo, hi = np.quantile(delta[i], (.025, .975))
                    result.append(dict(model=m, cohort=cohort, rule=rule, delta_vs_default=k, lower95=float(lo), upper95=float(hi)))
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / 'E2_summary.zip').exists():
        raise SystemExit('E2 summary already exists. Preserve it; do not overwrite.')
    per_seed, y = load_inputs()
    grid, picked, predictions = [], [], {}
    for r in per_seed:
        margin,p,a = score_run(r,y)
        rows, choices, preds = analyze_run(r,y,margin,p,a)
        grid.extend(rows); picked.extend(choices); predictions[r['model'],int(r['seed'])] = preds
        print(f"Verified {r['model']} {r['seed']} epoch {r['epoch']}", flush=True)
    require(len(grid) == 840 and len(picked) == 120, 'Incomplete E2')
    with tempfile.TemporaryDirectory(prefix='e2_', dir=OUT) as tmp:
        p = Path(tmp)
        write_csv(p / 'threshold_grid.csv', grid)
        write_csv(p / 'selected_rules.csv', picked)
        write_csv(p / 'threshold_summary.csv', aggregate(grid, 'threshold'))
        write_csv(p / 'rule_summary.csv', aggregate(picked, 'rule'))
        write_csv(p / 'paired_author_intervals.csv', paired_intervals(predictions,y))
        # Freeze thresholds before testing; no individual data are exported.
        freeze = dict(source_e1_sha256=EXPECTED, source_script_sha256=sha(Path(__file__)), split='validation', test_used=False, threshold_grid=GRID, comparison='p_male > threshold; threshold .5 uses original strict positive logit margin', selection='Each run uses highest validation AUC checkpoint from E1. Max balanced ASR: max TP+TN; min gap: min |TP-TN|, then max TP+TN. Both break remaining ties by distance to .5 then lower threshold.', thresholds=[{k:r[k] for k in ('model','seed','epoch','rule','threshold')} for r in picked], uncertainty='2,000 paired stratified bootstrap samples; seed set, checkpoints and validation-selected thresholds fixed. Exploratory, not independent confirmation.')
        (p / 'frozen_thresholds.json').write_text(json.dumps(freeze, indent=2, allow_nan=False)+'\n')
        path = OUT / 'E2_summary.partial'
        with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED) as z:
            for f in sorted(p.iterdir()): z.write(f,f.name)
        with zipfile.ZipFile(path) as z: require(z.testzip() is None,'ZIP verification failed')
        path.replace(OUT / 'E2_summary.zip')
    print('COMPLETED | 40 runs, 840 thresholds, 120 selected rules | validation only', flush=True)
    print('Share:', OUT / 'E2_summary.zip', flush=True)


if __name__ == '__main__':
    main()
