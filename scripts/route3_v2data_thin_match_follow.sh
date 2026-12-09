#!/usr/bin/env bash
# Durable coordinator. Run via nohup setsid; never signal unrelated processes.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=/root/autodl-tmp/envs/route3/bin/python
OUT=outputs/route3-v2data-thin-match-2026-12-09
TRAIN=scripts/route3_v2data_thin_match_train.py
EVAL=scripts/route3_v2data_thin_match_eval.py
export PYTHONPATH=.:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0
mkdir -p "$OUT"
exec 9>"$OUT/follow.lock"
flock -n 9 || exit 1
echo $$ > "$OUT/follow.pid"
status() {
  "$PY" - "$OUT" "$1" "${2:-}" <<'PY'
import datetime,json,sys
from pathlib import Path
out=Path(sys.argv[1]);p=out/'dispatch.json';tmp=p.with_suffix('.part')
tmp.write_text(json.dumps(dict(state=sys.argv[2],detail=sys.argv[3],updated=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()),ensure_ascii=False,indent=2)+'\n');tmp.replace(p)
PY
}
halt() { status halted "$1"; echo "HALTED: $1"; exit 1; }
alive() { [[ -n "${1:-}" ]] && ps -p "$1" -o stat= 2>/dev/null | grep -qvE '^Z|^$'; }
check_log() { [[ ! -f "$1" ]] || ! grep -q '^Traceback (most recent call last)' "$1"; }
label_pid="${1:-}"
window_pid="${2:-}"
status preparing "Exact B/C reliability and training-only 15/31 window selection"
while [[ ! -f "$OUT/labels-receipt.json" || ! -f "$OUT/window.json" ]]; do
  if [[ ! -f "$OUT/labels-receipt.json" ]] && ! alive "$label_pid"; then
    check_log "$OUT/labels.log" || halt "Label preparation failed; inspect labels.log"
    "$PY" -u "$TRAIN" labels --workers 10 >> "$OUT/labels.log" 2>&1 &
    label_pid=$!
  fi
  if [[ ! -f "$OUT/window.json" ]] && ! alive "$window_pid"; then
    check_log "$OUT/window.log" || halt "Window selection failed; inspect window.log"
    nvidia-smi >> "$OUT/gpu.log" 2>&1
    "$PY" -u "$TRAIN" window >> "$OUT/window.log" 2>&1 &
    window_pid=$!
  fi
  printf '%s labels[%s] window[%s]\n' "$(date -Iseconds)" "$label_pid" "$window_pid"
  sleep 30
done
# Let existing GPU coverage producer release its CUDA context.
while alive "$window_pid"; do sleep 2; done
nvidia-smi >> "$OUT/gpu.log" 2>&1
status training "LR and HR 10k; same batch sequence"
wait_free() {
  local need=$1 free
  while true; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    [[ "$free" =~ ^[0-9]+$ ]] && (( free >= need )) && break
    sleep 30
  done
}
start_arm() {
  local arm=$1
  if [[ ! -f "$OUT/training/$arm/receipt.json" ]]; then
    mkdir -p "$OUT/training/$arm"
    "$PY" -u "$TRAIN" train --arm "$arm" --memory 12 >> "$OUT/training/$arm/train.log" 2>&1 &
    arm_pid=$!
  else arm_pid=""; fi
}
write_eta() {
  "$PY" - "$OUT" <<'PY'
import datetime,json,sys
from pathlib import Path
out=Path(sys.argv[1]);p=out/'eta-500.json'
if p.exists():raise SystemExit
arms={}
for a in ('LR','HR'):
    f=out/'training'/a/'progress.json'
    if not f.exists():raise SystemExit
    v=json.loads(f.read_text())
    if v['step']<500:raise SystemExit
    # Use the stored 500-step receipt when available, not a later estimate.
    import json as j
    r=next((j.loads(l) for l in (out/'training'/a/'steps.jsonl').open() if j.loads(l)['step']==500),None)
    if r is None:raise SystemExit
    s=r['elapsed'];arms[a]=dict(first_500_seconds=s,seconds_per_step=s/500,steps_per_second=500/s,estimated_remaining_at_500=s*19)
now=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8)))
eta=max(v['estimated_remaining_at_500'] for v in arms.values())
row=dict(observed_at=now.isoformat(),arms=arms,estimated_training_finish=(now+datetime.timedelta(seconds=eta)).isoformat(),note='Parallel arms; measured 500-step speed, not including formal evaluation.')
p.write_text(json.dumps(row,ensure_ascii=False,indent=2)+'\n')
# Explicitly requested central progress ETA, with stable idempotent marker.
central=Path('03_实验记录/当前实验进度与方法论.md')
tag='细结构全分辨率匹配轮 500-step'
if central.is_file() and tag not in central.read_text():
    with central.open('a') as stream:
        stream.write(f"\n- {tag}（{now:%Y-%m-%d %H:%M %Z}）：LR {arms['LR']['seconds_per_step']:.3f} s/步，HR {arms['HR']['seconds_per_step']:.3f} s/步；并行训练预计 {row['estimated_training_finish']} 完成，正式评价另计。详见本轮 eta-500.json。\n")
print(json.dumps(row,ensure_ascii=False))
PY
}
wait_free 26000
start_arm LR; lr_pid="$arm_pid"
start_arm HR; hr_pid="$arm_pid"
monitor_pid=""
while alive "$lr_pid" || alive "$hr_pid"; do
  write_eta
  if [[ ! -f "$OUT/monitor-5000/done" && -z "$monitor_pid" &&
        -f "$OUT/training/LR/checkpoints/step-005000.pt" &&
        -f "$OUT/training/HR/checkpoints/step-005000.pt" ]]; then
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    if [[ "$free" =~ ^[0-9]+$ ]] && (( free >= 14000 )); then
      ( "$PY" -u "$EVAL" --step 5000 --monitor > "$OUT/monitor-5000.log" 2>&1 && touch "$OUT/monitor-5000/done" ) &
      monitor_pid=$!
    fi
  fi
  sleep 30
done
[[ -z "$lr_pid" ]] || wait "$lr_pid" || halt "LR training stopped: inspect its train.log"
[[ -z "$hr_pid" ]] || wait "$hr_pid" || halt "HR training stopped: inspect its train.log"
[[ -f "$OUT/training/LR/receipt.json" && -f "$OUT/training/HR/receipt.json" ]] || halt "Incomplete training receipt"
write_eta
if [[ -n "$monitor_pid" ]]; then wait "$monitor_pid" || halt "5k monitor failed"; fi
if [[ ! -f "$OUT/monitor-5000/done" ]]; then
  wait_free 14000
  "$PY" -u "$EVAL" --step 5000 --monitor >> "$OUT/monitor-5000.log" 2>&1 || halt "5k monitor failed"
  touch "$OUT/monitor-5000/done"
fi
for pose in provided estimated; do
  status evaluating "$pose pose: 10k EMA A/LR/HR"
  wait_free 14000
  nvidia-smi >> "$OUT/gpu.log" 2>&1
  "$PY" -u "$EVAL" --pose "$pose" --step 10000 >> "$OUT/eval-$pose.log" 2>&1 || halt "Evaluation $pose failed"
done
status awaiting-summary "Both arms and both-pose evaluation completed; aggregate, inspect panels, conditional F2/S2 and register."
if [[ -f scripts/route3_v2data_thin_match_report.py ]]; then
  "$PY" -u scripts/route3_v2data_thin_match_report.py >> "$OUT/collect.log" 2>&1 || halt "Summary failed"
fi
