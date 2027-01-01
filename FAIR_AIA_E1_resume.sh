#!/usr/bin/env bash
# Resume the existing validated E1 worker on physical GPU 0.
# This wrapper changes scheduling only. Run in the background with nohup.
set -euo pipefail
umask 077
cd "$HOME/pan18_project/FAIR_AIA_Stage2"
out=E1_stability/four_models_v1
py=.venv-stage2/bin/python
worker="$out/worker.py"
[[ -x "$py" && -s "$worker" && -s "$out/protocol.json" ]] || {
    echo 'Missing E1 worker, protocol, or Python environment.' >&2; exit 1;
}
exec 9>>"$out/lock"
flock -n 9 || { echo 'E1 is already running. See run.log.'; exit 0; }
exec >>"$out/run.log" 2>&1
note() { printf '%s SUPERVISOR | %s\n' "$(date '+%F %T')" "$*"; }
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONHASHSEED=2026
export CUBLAS_WORKSPACE_CONFIG=:4096:8

"$py" - "$worker" "$out/protocol.json" <<'PY'
import hashlib, json, sys
from pathlib import Path
worker, protocol = map(Path, sys.argv[1:])
if hashlib.sha256(worker.read_bytes()).hexdigest() != json.loads(protocol.read_text())["source_sha256"]:
    raise SystemExit("E1 worker hash differs from the recorded protocol. Stopping.")
PY

gpu=$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader,nounits)
[[ "$gpu" == GPU-* && "$gpu" != *$'\n'* ]] || { note 'GPU 0 UUID unavailable.'; exit 1; }
# Respect existing GPU assignments. Numeric assignments require PCI ordering.
if [[ ${CUDA_VISIBLE_DEVICES+x} ]]; then
    mask=",${CUDA_VISIBLE_DEVICES},"
    if [[ "$mask" != *",$gpu,"* ]]; then
        if [[ ${CUDA_DEVICE_ORDER:-} != PCI_BUS_ID || "$mask" != *,0,* ]]; then
            note 'GPU 0 is not confirmed in the current GPU assignment.'; exit 1
        fi
    fi
elif [[ ${SLURM_JOB_ID+x} ]]; then
    note 'Scheduler assignment must be visible before using GPU 0.'; exit 1
fi
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu"

complete() {
    "$py" - "$out" <<'PY'
import hashlib, json, sys
from pathlib import Path
p = Path(sys.argv[1]); done = p / "FINISHED"; archive = p / "E1_summary.zip"
if not (done.is_file() and archive.is_file()):
    sys.exit(1)
r = json.loads(done.read_text())
ok = (r.get("total") == 40 and r.get("new") == 28 and r.get("reused") == 12
      and hashlib.sha256(archive.read_bytes()).hexdigest() == r.get("sha256"))
sys.exit(0 if ok else 2)
PY
}

note "Started (PID $$) on GPU 0 ($gpu). Original worker and completed runs preserved."
while true; do
    if complete; then
        note "COMPLETED 40/40 | $PWD/$out/E1_summary.zip"
        exit 0
    else
        rc=$?
        if [[ "$rc" != 1 || -e "$out/FINISHED" ]]; then
            note 'Completion receipt is inconsistent. Inspect the existing files.'; exit 1
        fi
    fi
    if "$py" -u "$worker" run; then
        if complete; then
            note "COMPLETED 40/40 | $PWD/$out/E1_summary.zip"
            exit 0
        fi
        note 'Worker exited without a verified completion archive.'; exit 1
    else
        rc=$?
    fi
    # Retry only the two GPU-contention pauses documented in the original worker.
    # Any other error (including disk space or integrity checks) remains visible.
    if [[ "$rc" != 2 ]] || ! "$py" - "$out/STATUS.json" <<'PY'
import json, sys
from pathlib import Path
s = json.loads(Path(sys.argv[1]).read_text())
sys.exit(0 if s.get("status") == "PAUSED" and s.get("message") in (
    "No idle permitted GPU. Run the same command later.",
    "Another process is now using this GPU. Retry when available.",
) else 1)
PY
    then
        note "STOPPED | worker exit $rc. Read STATUS.json and the traceback above."; exit 1
    fi
    note 'GPU 0 is busy. Waiting automatically. Completed seeds will be verified and skipped.'
    while true; do
        sleep 30
        sample=$(nvidia-smi -i "$gpu" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits) || continue
        if [[ "$sample" =~ ^[[:space:]]*([0-9]+),[[:space:]]*([0-9]+)[[:space:]]*$ ]]; then
            if (( 10#${BASH_REMATCH[1]} < 512 && 10#${BASH_REMATCH[2]} == 0 )); then
                note 'GPU 0 appears idle. Rechecking and resuming.'; break
            fi
        fi
    done
done
