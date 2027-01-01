#!/usr/bin/env python3
"""CPU-only HCE audit, per measuring_disparity.tex (29 Dec 2026).
Uses existing validation/test scores; never fits a cutoff on test.
Run: python FAIR_AIA_HCE.py [--root PATH] or --self-test.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import os
import statistics as st
import zipfile
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np

FINAL_SHA = "63a4b8a9cfae9c32bb8c39bf539bd0dce0a8b0a57f9e914bfe189057489fe13b"
VAL_SHA = "215ef8b3cebfafaace4e604c880af52fa064ceb1a2f0b8a979c1bfeaddd34d60"
TEST_SHA = "9f4a4650133c048c0a6ca6c8eb81859c3822810579712638cdf8bc39f4c6fd48"
MODELS = ("roberta", "modernbert", "ettin", "ultrabert")
ALPHAS = (5, 10)


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def labels(path, digest):
    require(sha(path) == digest, "Split hash mismatch: " + str(path))
    rows = [json.loads(x) for x in path.read_text(encoding="utf8").splitlines() if x.strip()]
    y = np.array([r["label"] for r in rows])
    require(len(y) == 600 and set(y) == {0, 1} and sum(y == 1) == sum(y == 0) == 300,
            "Expected 300 authors per gender")
    ids = {str(r["id"]) for r in rows}
    require(len(ids) == 600, "Duplicate authors")
    return y, ids


def scores(path, digest, y, prefix, job=None, epoch=None):
    require(sha(path) == digest, "Score hash mismatch: " + str(path))
    with path.open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == len(y), "Score row count: " + str(path))
    for i, r in enumerate(rows):
        require(r["author"] == f"{prefix}{i:04d}" and int(r["label"]) == y[i],
                "Author/label order mismatch: " + str(path))
        if job is not None:
            require(r["model"] == job["model"] and int(r["seed"]) == job["training_seed"]
                    and int(r["epoch"]) == epoch and r["split"] == "validation"
                    and int(r["abstained"]) == 0, "Epoch metadata mismatch")
    z = np.array([[float(r["logit0"]), float(r["logit1"])] for r in rows])
    margin = z[:, 1] - z[:, 0]
    require(np.isfinite(z).all() and np.isfinite(margin).all(), "Nonfinite scores")
    if job is not None:
        require(np.allclose(margin, [float(r["margin"]) for r in rows], atol=1e-10, rtol=0),
                "Saved margin mismatch")
    return margin


def cutoff(s, y, g, alpha_pct):
    """For target group g, orient scores higher = more likely g.
    Strict > excludes the entire tied boundary; no fractional interpolation.
    The (budget+1)-th largest negative is the least strict feasible cutoff.
    """
    oriented = s if g == 1 else -s
    neg = np.sort(oriented[y != g])[::-1]
    budget = len(neg) * alpha_pct // 100
    return float(neg[budget])


def evaluate(s, y, g, t):
    chosen = (s if g == 1 else -s) > t
    tp = int((chosen & (y == g)).sum())
    fp = int((chosen & (y != g)).sum())
    pos, neg = int((y == g).sum()), int((y != g).sum())
    return dict(n_target=pos, n_other=neg, tp=tp, fp=fp, confident_labels=tp+fp,
                hce=tp/pos, error_rate=fp/neg,
                precision=tp/(tp+fp) if tp+fp else None,
                coverage=(tp+fp)/(pos+neg)), chosen


def self_test():
    # Direct exhaustive search of all distinct threshold states, including ties.
    rng = np.random.default_rng(27)
    for _ in range(20):
        y = np.repeat([0, 1], 300)
        s = rng.normal(size=600).round(1)
        for g in (0, 1):
            for a in ALPHAS:
                t = cutoff(s, y, g, a)
                v, _ = evaluate(s, y, g, t)
                oriented = s if g == 1 else -s
                candidates = [evaluate(s, y, g, x)[0] for x in
                              np.r_[-np.inf, np.unique(oriented), np.inf]]
                best = max(x["hce"] for x in candidates if x["error_rate"] <= a/100)
                require(v["error_rate"] <= a/100 and v["hce"] == best, "ROC check failed")
    y = np.repeat([0, 1], 300)
    for s, expected in [(y.astype(float), 1.), (np.zeros(600), 0.)]:
        for g in (0, 1):
            for a in ALPHAS:
                r, _ = evaluate(s, y, g, cutoff(s, y, g, a))
                require(r["hce"] == expected, "Perfect or constant score test failed")
    print("SELF TEST PASS: exhaustive ROC, ties, perfect and constant scores")


def csv_bytes(rows):
    f = io.StringIO(newline="")
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    return f.getvalue().encode("utf8")


def audit_metrics(s, y, row):
    # Reproduce prior default confusion counts and AUC before computing HCE.
    p = s > 0
    tp = int((p & (y == 1)).sum())
    tn = int((~p & (y == 0)).sum())
    require(tp == int(row["tp"]) and tn == int(row["tn"]), "Default confusion mismatch")
    d = s[y == 1, None] - s[y == 0][None, :]
    auc = float(((d > 0).sum() + .5*(d == 0).sum()) / d.size)
    require(abs(auc - float(row["auc"])) < 1e-9, "AUC mismatch")


def run(root):
    final = root / "final_test/e1_e2_e3_v1"
    archive = final / "final_test_summary.zip"
    require(sha(archive) == FINAL_SHA, "Final summary differs from the audited archive")
    with zipfile.ZipFile(archive) as z:
        require(z.testzip() is None, "Damaged final archive")
        pb = z.read("protocol.json")
        proto = json.loads(pb)
        test_rows = {(r["job"], r["rule"]): r for r in
                     csv.DictReader(io.StringIO(z.read("per_run.csv").decode("utf8")))}
    ph = hashlib.sha256(pb).hexdigest()
    require(sha(final/"protocol.json") == ph and read(final/"FINISHED") ==
            {"sha256": FINAL_SHA, "total": 85}, "Final protocol or receipt mismatch")
    require(proto["test_sha256"] == TEST_SHA and proto["validation_sha256"] == VAL_SHA,
            "Unexpected split in final protocol")
    vy, vi = labels(root/"data/validation.jsonl", VAL_SHA)
    ty, ti = labels(root/"data/test.jsonl", TEST_SHA)
    require(not vi & ti, "Validation/test author overlap")
    jobs = proto["jobs"]
    expected = {f"e1_{m}_{s}" for m in MODELS for s in range(2026, 2036)}
    expected |= {f"e3_male{r:02d}_subset{u}_seed{s}" for r in (20,35,50,65,80)
                 for u in (3101,3102,3103) for s in (2026,2027,2028)}
    require(len(jobs) == len(expected) == 85 and {j["job"] for j in jobs} == expected,
            "Unexpected checkpoint inventory")
    per_run, epoch_rows, masks = [], [], {}
    for number, j in enumerate(jobs, 1):
        selected = j["epoch"]
        folder = Path(j["folder"])
        require(folder.is_relative_to(root), "Unexpected source folder")
        receipt = read(folder/"done.json")
        require(sha(folder/"done.json") == j["training_receipt_sha256"]
                and receipt["record"]["epoch"] == selected, "Training receipt mismatch")
        tf = final/j["job"]
        tr = read(tf/"done.json")
        require(tr == dict(job=j["job"],protocol_sha256=ph,
                           checkpoint_sha256=j["checkpoint_sha256"],
                           scores_sha256=tr["scores_sha256"],validation_replay=True),
                "Test receipt mismatch")
        ts = scores(tf/"private_test_scores.csv", tr["scores_sha256"], ty, "t")
        audit_metrics(ts, ty, test_rows[j["job"],"default"])
        with (folder/"epochs.csv").open(encoding="utf8", newline="") as f:
            hist = {int(r["epoch"]):r for r in csv.DictReader(f)}
        require(sha(folder/"epochs.csv") == receipt["hashes"]["epochs.csv"]
                and set(hist) == {1,2,3}, "Epoch history mismatch")
        ident = {k:j[k] for k in ("job","study","model","male_pct","subset_seed","training_seed")}
        for ep in (1,2,3):
            name = f"private_epoch{ep}.csv"
            vs = scores(folder/name, receipt["hashes"][name], vy, "v", j, ep)
            audit_metrics(vs, vy, hist[ep])
            for a in ALPHAS:
                for g in (1,0):
                    t = cutoff(vs, vy, g, a)
                    base = dict(**ident, epoch=ep, selected_checkpoint=int(ep==selected),
                                alpha_pct=a, group="male" if g else "female",
                                oriented_cutoff=t, male_margin_cutoff=t if g else -t,
                                rule="margin > cutoff" if g else "margin < cutoff")
                    vr, vmask = evaluate(vs, vy, g, t)
                    require(vr["error_rate"] <= a/100, "Validation FPR budget violated")
                    epoch_rows.append(dict(**base, split="validation", **vr))
                    if ep == selected:
                        per_run.append(dict(**base, split="validation", **vr))
                        masks[j["job"],"validation",a,g] = vmask
                        rr, mask = evaluate(ts, ty, g, t)
                        per_run.append(dict(**base, split="test", **rr))
                        masks[j["job"],"test",a,g] = mask
        if number % 10 == 0 or number == 85:
            print(f"Verified {number}/85 checkpoints", flush=True)
    require(len(per_run) == 680 and len(epoch_rows) == 1020, "Incomplete HCE inventory")

    # Conditional author bootstrap on test only, same resampled authors across
    # every fit and group. Fixed validation-selected cutoffs; no test tuning.
    rng = np.random.default_rng(29012)
    B = 2000
    ix = {g:rng.integers(0,300,(B,300)) for g in (0,1)}
    cohorts = []
    for m in MODELS:
        c = [j for j in jobs if j["study"]=="E1_E2" and j["model"]==m]
        cohorts += [("E0",m,50,[j for j in c if j["training_seed"]<=2028]),
                    ("E1_E2",m,50,c)]
    for r in (20,35,50,65,80):
        cohorts.append(("E3","roberta",r,[j for j in jobs if j["study"]=="E3" and j["male_pct"]==r]))
    lookup = {(r["job"],r["split"],r["alpha_pct"],r["group"]):r for r in per_run}
    summary, gaps = [], []
    def limits(v):
        return tuple(float(x) for x in np.quantile(v,[.025,.975]))
    for cohort, model, ratio, js in cohorts:
        for split in ("validation","test"):
            for a in ALPHAS:
                boot = {}
                for g in (1,0):
                    name = "male" if g else "female"
                    rs = [lookup[j["job"],split,a,name] for j in js]
                    if split == "test":
                        meanmask = np.mean([masks[j["job"],split,a,g] for j in js],axis=0)
                        boot[g] = dict(hce=meanmask[ty==g][ix[g]].mean(axis=1),
                                       error_rate=meanmask[ty!=g][ix[1-g]].mean(axis=1))
                    for metric in ("hce","error_rate","precision","coverage"):
                        vs = [r[metric] for r in rs if r[metric] is not None]
                        lo, hi = limits(boot[g][metric]) if g in boot and metric in boot[g] else (None,None)
                        summary.append(dict(cohort=cohort,model=model,male_pct=ratio,split=split,
                                            alpha_pct=a,group=name,metric=metric,n_runs=len(rs),
                                            n_defined=len(vs),mean=st.mean(vs) if vs else None,
                                            sd=st.stdev(vs) if len(vs)>1 else None,
                                            minimum=min(vs) if vs else None,maximum=max(vs) if vs else None,
                                            author_lower95=lo,author_upper95=hi,
                                            runs_meeting_error_budget=sum(r["error_rate"]<=a/100 for r in rs)))
                d = [100*(lookup[j["job"],split,a,"male"]["hce"]-
                          lookup[j["job"],split,a,"female"]["hce"]) for j in js]
                lo,hi = limits(100*(boot[1]["hce"]-boot[0]["hce"])) if boot else (None,None)
                gaps.append(dict(cohort=cohort,model=model,male_pct=ratio,split=split,alpha_pct=a,
                                 n_runs=len(d),mean_signed_gap_pp=st.mean(d),sd_gap_pp=st.stdev(d),
                                 min_gap_pp=min(d),max_gap_pp=max(d),mean_abs_gap_pp=st.mean(map(abs,d)),
                                 signed_author_lower95=lo,signed_author_upper95=hi))
    meta = dict(source_final_sha256=FINAL_SHA,validation_sha256=VAL_SHA,test_sha256=TEST_SHA,
                source_script_sha256=sha(Path(__file__)),n_checkpoints=85,
                n_validation_epoch_checkpoints=255,alpha_pct=list(ALPHAS),
                score="logit1 - logit0; female uses negative margin",
                threshold="strict > on oriented score, boundary = (floor(alpha*N_other)+1)-th highest other-group validation score; tied boundary excluded",
                final_test="Apply validation cutoff unchanged; report actual test recall, FPR and precision, even when FPR exceeds target. No test cutoff search.",
                e2="HCE is independent of the ordinary binary decision threshold; do not duplicate HCE for E2 rules.",
                test_prior_use=proto["test_prior_use"],
                uncertainty="Sample SD/range across fitted runs. 2000 paired stratified author bootstrap draws on test, conditional on fixed fits and validation cutoffs; intervals for HCE, FPR and signed HCE gap. No joint seed/author intervals. Validation estimates are descriptive and selected on the same authors.",
                precision="Correct confident labels / all confident labels; undefined if none. Means exclude undefined runs; n_defined reports denominator.",
                export="Only aggregate counts/metrics and cutoff values; no individual scores, IDs, tweets or model weights.")
    out = root/"HCE"/"v1"
    out.mkdir(parents=True,exist_ok=True)
    dest = out/"HCE_summary.zip"
    require(not dest.exists(), "HCE summary already exists; preserve it")
    tmp = out/"HCE_summary.partial"
    with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("protocol.json",json.dumps(meta,indent=2))
        z.writestr("per_run.csv",csv_bytes(per_run))
        z.writestr("validation_all_epochs.csv",csv_bytes(epoch_rows))
        z.writestr("summary.csv",csv_bytes(summary))
        z.writestr("hce_gaps.csv",csv_bytes(gaps))
    tmp.rename(dest)
    print("COMPLETED | Share", dest, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,default=Path.home()/"pan18_project/FAIR_AIA_Stage2")
    parser.add_argument("--self-test",action="store_true")
    args = parser.parse_args()
    self_test()
    if not args.self_test:
        run(args.root.resolve())
