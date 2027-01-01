#!/usr/bin/env bash
# FAIR-AIA E0 | run in Bash on the research VM. No edits to existing runs.
(
set -eu
cd "$HOME/pan18_project/FAIR_AIA_Stage2"
.venv-stage2/bin/python -u - <<'FAIR_AIA_E0_PY'
"""Verify the four E0 encoders, then do four disposable updates per model."""
import csv, gc, hashlib, json, os, random, subprocess, sys, tempfile, time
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
FILES = ["config.json", "model.safetensors", "configuration_ultrabert.py",
         "modeling_ultrabert.py", "tokenizer_config.json", "tokenizer.json"]
# Reference checksums from the earlier corrected Stage 2 PROTOCOL.json.
SPLITS = {
    "train": (900, 16, "03b41791a468598a63d63e241323a36ead3b08f976089c5c0ae97c51f298ae9f"),
    "validation": (300, 8, "215ef8b3cebfafaace4e604c880af52fa064ceb1a2f0b8a979c1bfeaddd34d60"),
}
SEED, LIMIT, ACCUM, LR = 2026, 256, 8, 2e-5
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
    for i, (name, (per_group, sample_n, digest)) in enumerate(SPLITS.items()):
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
        rng = random.Random(SEED + i)
        subset = []
        for y in (0, 1):
            subset.extend(rng.sample([r for r in rows if r["label"] == y], sample_n))
        rng.shuffle(subset)
        batches[name] = subset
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

def cached(*names):
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError
    for name in names:
        try:
            path = Path(snapshot_download(repo_id=name, local_files_only=True))
            if (path / "config.json").is_file():
                return path
        except (OSError, LocalEntryNotFoundError):
            continue
    raise RuntimeError("Missing cached checkpoint for " + " or ".join(names))

def sources():
    from huggingface_hub import snapshot_download
    paths = {"roberta":cached("FacebookAI/roberta-base", "roberta-base"),
             "modernbert":cached("answerdotai/ModernBERT-base"), "ettin":FIXED}
    require((FIXED / "config.json").is_file(), "Corrected Ettin folder missing: " + str(FIXED))
    print("Checking the pinned UltraBERT release. First download is about 764 MB.")
    path = Path(snapshot_download(repo_id=ULTRA, revision=REV, allow_patterns=FILES))
    require(path.name == REV and all((path / f).is_file() for f in FILES),
            "Incomplete or unexpected UltraBERT revision")
    require(sha(path / "model.safetensors") == WEIGHTS, "UltraBERT weights checksum mismatch")
    paths["ultrabert"] = path
    return paths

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

def load_one(name, path, torch):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    torch.manual_seed(SEED)
    random.seed(SEED)
    tok_path = path
    if name == "ettin" and not (path / "tokenizer.json").exists():
        tok_path = cached("jhu-clsp/ettin-encoder-150m")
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

def smoke(name, model, tok, samples, torch):
    device = torch.device("cuda:0")
    def encode(text):
        inputs = tok(text, truncation=True, max_length=LIMIT, return_tensors="pt")
        return {k:inputs[k].to(device) for k in ("input_ids", "attention_mask")}
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    model.to(device)
    torch.manual_seed(SEED)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.0, foreach=False)
    encoder = next(p for p in reversed(list(model.base_model.parameters())) if p.ndim == 2)
    head = next(p for p in model.classifier.parameters() if p.ndim == 2 and p.shape[0] == 2)
    before = [p.detach().clone() for p in (encoder, head)]
    losses = []
    model.train()
    for j in range(0, len(samples["train"]), ACCUM):
        batch = samples["train"][j:j+ACCUM]
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for row in batch:
            logits = model(**encode(row["text"])).logits
            require(tuple(logits.shape) == (1,2), "Unexpected training output")
            label = torch.tensor([row["label"]], device=device)
            loss = torch.nn.functional.cross_entropy(logits, label) / len(batch)
            require(torch.isfinite(loss).item(), "Nonfinite loss")
            loss.backward()
            step_loss += loss.detach().item()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        require(norm.item() > 0, "Zero gradient")
        opt.step()
        losses.append(step_loss)
    require(len(losses)==4 and all(not torch.equal(p.detach(), q)
            for p,q in zip((encoder,head),before)), "No change in encoder or classifier")
    require(all(torch.isfinite(p.detach()).all().item() for p in model.parameters()),
            "Nonfinite weights after update")
    model.eval()
    with torch.no_grad():
        val = torch.cat([model(**encode(r["text"])).logits for r in samples["validation"]])
        probs = val.float().softmax(dim=-1)
        require(tuple(probs.shape)==(16,2) and torch.isfinite(probs).all().item(),
                "Invalid validation probabilities")
    torch.cuda.synchronize()
    return {"updates":len(losses), "training_losses":losses, "validation_count":len(val),
            "peak_allocated_MiB":round(torch.cuda.max_memory_allocated()/2**20),
            "smoke_seconds":round(time.perf_counter()-start, 2)}

def main():
    require(ROOT.is_dir(), "E0_reference_model directory missing")
    folder = Path(tempfile.mkdtemp(dir=ROOT, prefix="smoke4_"))
    report = folder / "summary.json"
    state = {"ultrabert_revision":REV, "status":"CHECKING", "scope":"E0 smoke only, no full training or test evaluation",
             "models":{}, "seed":SEED, "max_tokens":LIMIT, "accumulation":ACCUM, "lr":LR,
             "optimizer":"AdamW", "precision":"fp32", "training_n":32, "validation_n":16}
    def save():
        tmp = report.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=2, allow_nan=False)+"\n")
        tmp.replace(report)
    save()
    print("Report:", report)
    try:
        samples = data(Path("data"))
        state["sha256"] = {k:v[2] for k,v in SPLITS.items()}
        print("Train and validation checksums, counts and author separation PASS")
        state["stage"] = "checkpoint files"
        paths = sources()
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        state["stage"] = "GPU availability"
        gpu = idle_gpu()
        os.environ["CUDA_VISIBLE_DEVICES"] = "" if gpu is None else gpu[1]
        import torch, transformers
        torch.set_num_threads(4)
        state.update(torch=torch.__version__, transformers=transformers.__version__)
        for name in SPECS:
            state["stage"] = "encoder verification"
            state["current_model"] = name
            save()
            print("\nChecking", name)
            tok, model, stats = load_one(name, paths[name], torch)
            state["models"][name] = stats
            probe = tok(["A small example.", "Another example with different words."],
                        padding=True, truncation=True, max_length=LIMIT, return_tensors="pt")
            with torch.no_grad():
                scores = model.eval()(input_ids=probe["input_ids"], attention_mask=probe["attention_mask"]).logits
                require(tuple(scores.shape)==(2,2) and torch.isfinite(scores.softmax(-1)).all().item(),
                        "Invalid CPU prediction")
            stats["preflight"] = "PASS"
            print(name, "encoder and prediction PASS | tensors", stats["tensors"])
            save()
            if name == "ultrabert":
                if gpu is None:
                    state["status"] = "PAUSED"
                    print("PAUSED: GPU busy or visibility restrictions. Check nvidia-smi and CUDA_VISIBLE_DEVICES.")
                    print("No training started. Keep existing assignments intact.")
                    return 2
                require(torch.cuda.is_available(), "CUDA unavailable")
                state.update(gpu_index=gpu[0], gpu_name=torch.cuda.get_device_name(0))
                print("Using GPU", gpu[0], state["gpu_name"])
                torch.backends.cuda.matmul.allow_tf32 = False
                torch.backends.cudnn.allow_tf32 = False
            state["stage"] = "training check"
            # Recheck for other compute processes before each model.
            jobs = query("compute-apps", "gpu_uuid,pid")
            if any(x[0] == gpu[1] and x[1] != str(os.getpid()) for x in jobs):
                state["status"] = "PAUSED"
                print("GPU in use by another job. Remaining checks paused.")
                return 2
            stats.update(smoke(name, model, tok, samples, torch))
            stats["smoke"] = "PASS"
            print(name, "training PASS | updates", stats["updates"], "| peak MiB", stats["peak_allocated_MiB"])
            save()
            del tok, model, scores, probe
            gc.collect()
            torch.cuda.empty_cache()
        state["status"] = "PASS"
        state.pop("current_model", None)
        state["stage"] = "finished"
        return 0
    except Exception as err:
        state.update(status="FAILED", error_type=type(err).__name__)
        print("Stopped at", state.get("stage","data check"), state.get("current_model",""), type(err).__name__, str(err)[:340])
        return 1
    finally:
        save()
        print("\n========== E0 SUMMARY ==========")
        for name in SPECS:
            info = state["models"].get(name,{})
            print(name, "| encoder", info.get("preflight","pending"),
                  "| smoke", info.get("smoke","pending"), "| MiB", info.get("peak_allocated_MiB","-"))
        print("Status:", state["status"], "| report:", report)
        print("Full E0 runs launched: 0. No test data used.")

if __name__ == "__main__":
    sys.exit(main())
FAIR_AIA_E0_PY
)
