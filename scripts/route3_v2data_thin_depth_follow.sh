#!/usr/bin/env bash
# Follow only this run's processes. No cancellation or other task manipulation.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
root="$PWD"
out="$root/outputs/route3-v2data-thin-depth-2026-12-08"
py=/root/autodl-tmp/envs/route3/bin/python
magic=/root/autodl-tmp/envs/conda-magicbokeh/bin/python
B310=/root/autodl-tmp/route3-existing-B310-20261201/outputs/route3-v2data-existing-methods-B310-2026-12-01
mda=/root/autodl-tmp/ext-mda
dp=/root/autodl-tmp/ext-depthpro2
export CUDA_VISIBLE_DEVICES=0 PYTHONPATH=.:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_HOME=/usr/local/cuda-12.8 TORCH_CUDA_ARCH_LIST=12.0
export PATH="$CUDA_HOME/bin:$PATH"
export TORCH_HOME=/root/autodl-tmp/route3-cache/ffgs-20261130/torch
export TMPDIR=/root/autodl-tmp/route3-cache/ffgs-20261130/tmp
export TORCH_EXTENSIONS_DIR=/root/autodl-tmp/route3-cache/torch-extensions-bokeh-dev15
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p "$out/logs"
echo "$$" >"$out/logs/follow.pid"

mark_failure() {
    local label="$1" reason="$2"
    "$py" -I -c 'import json,sys;from pathlib import Path;Path(sys.argv[1]).write_text(json.dumps({"stage":sys.argv[2],"reason":sys.argv[3]},ensure_ascii=False,indent=2)+"\n")' "$out/logs/$label.failure.json" "$label" "$reason"
}
run() {
    local label="$1"; shift
    echo "$(date -Iseconds) START $label"
    if "$@" >"$out/logs/$label.log" 2>&1; then
        echo "$(date -Iseconds) DONE $label"
        date -Iseconds >"$out/logs/$label.finished"
        return 0
    fi
    mark_failure "$label" "command failed; see logs/$label.log"
    echo "$(date -Iseconds) FAILED $label"
    return 1
}
gpu() {
    local amount="$1"; shift
    nvidia-smi --query-gpu=memory.used,memory.free,utilization.gpu --format=csv,noheader
    while (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits) < amount )); do sleep 15; done
    run "$@"
}
wait_ck() {
    local arm="$1" step="$2" file
    file="$out/training/$arm/checkpoints/step-$(printf '%06d' "$step").pt"
    while [[ ! -s "$file" ]]; do
        pid=$(cat "$out/logs/train-$arm.pid")
        if ! kill -0 "$pid" 2>/dev/null || ! tr '\0' ' ' <"/proc/$pid/cmdline" 2>/dev/null | grep -q 'route3_v2data_thin_depth_train.py'; then
            mark_failure "train-$arm-$step" "training process ended before checkpoint"
            return 1
        fi
        sleep 20
    done
}
wait_A() {
    local mode="$1" n
    for _ in $(seq 1 300); do
        n=$(find "$out/eval/$mode/A" -name report.json -o -name failure.json 2>/dev/null | wc -l)
        (( n >= 45 )) && return 0
        sleep 15
    done
    mark_failure "frozen-A-$mode" "incomplete 45-frame run after wait timeout; missing frames will be resumed"
    return 1
}
# Existing A provided/estimated chain is already progressing on this run.
if ! wait_A provided; then gpu 9000 A-provided-resume "$py" -u scripts/route3_v2data_thin_depth_eval.py --arm A || true; fi
gpu 7000 A-candidate-supplement "$py" -u scripts/route3_v2data_thin_depth_eval.py --arm A --supplement || true
if run C-prepare env CUDA_VISIBLE_DEVICES='' "$py" -u scripts/route3_v2data_thin_depth_C.py prepare; then
    for method in bokehme mpib drbokeh; do
        gpu 10000 C-same-$method "$magic" -u scripts/route3_v2data_thin_depth_specialist.py --method "$method" --output "$out/C-same-depth" --support "$B310/optical-support" || true
    done
fi
run C-score env CUDA_VISIBLE_DEVICES='' "$py" -u scripts/route3_v2data_thin_depth_C.py score || true
# 5k is monitoring only, no candidate registration.
for arm in N W WV; do
    if wait_ck "$arm" 5000; then
        gpu 8000 "monitor-$arm-5k" "$py" -u scripts/route3_v2data_thin_depth_eval.py --arm "$arm" --step 5000 || true
    fi
done
# Do not change training from 10k onward; verify the exact actual batch receipts.
for arm in N W WV; do
    if wait_ck "$arm" 10000; then
        run "finalize-$arm" env CUDA_VISIBLE_DEVICES='' "$py" -u scripts/route3_v2data_thin_depth_train.py finalize --arm "$arm" || true
    fi
done
if ! wait_A estimated; then gpu 9000 A-estimated-resume "$py" -u scripts/route3_v2data_thin_depth_eval.py --arm A --pose estimated || true; fi
for arm in N W WV; do
    if [[ -s "$out/training/$arm/checkpoints/step-010000.pt" ]]; then
        gpu 10000 "evaluate-$arm" "$py" -u scripts/route3_v2data_thin_depth_eval.py --arm "$arm" || true
        gpu 10000 "evaluate-$arm-estimated" "$py" -u scripts/route3_v2data_thin_depth_eval.py --arm "$arm" --pose estimated || true
    fi
done
# External code uses isolated Python (-I). New directories only, no formal environment changes.
external_score() {
    local arm="$1"
    gpu 9500 "score-external-$arm" "$py" -I -u -c 'import sys,runpy;from pathlib import Path;root=Path.cwd();sys.path[:0]=[str(root),str(root/"scripts")];sys.argv=["route3_v2data_thin_depth_external_score.py","--arm",sys.argv[1]];runpy.run_path(str(root/"scripts/route3_v2data_thin_depth_external_score.py"),run_name="__main__")' "$arm"
}
for arm in MDA DA3-Giant DepthPro2; do
    if [[ "$arm" == "DepthPro2" ]]; then
        if [[ ! -s "$dp/weights/depthpro2-h-eivtm5w7m5.pt" && ! -s "$dp/weights/HF-H/model.safetensors" ]]; then
            # Retry via Apple's official HuggingFace tensor release if CDN is unavailable.
            HF_HUB_OFFLINE=0 run "DepthPro2-weights-HF" "$py" -I -u -c 'from pathlib import Path;from huggingface_hub import hf_hub_download;p=Path("/root/.cache/huggingface/token");token=p.read_text().strip() if p.is_file() else False;hf_hub_download("apple/DepthPro2-H","model.safetensors",local_dir="/root/autodl-tmp/ext-depthpro2/weights/HF-H",token=token)' || true
        fi
        gpu 28000 "external-$arm" "$py" -I -u scripts/route3_v2data_thin_depth_external.py --arm "$arm" --repo "$dp/repo" --weights "$dp/weights" --dependencies "$dp/deps" --input "$B310/input" --output "$out/external" --memory-gib 27 || true
    else
        gpu 28000 "external-$arm" "$py" -I -u scripts/route3_v2data_thin_depth_external.py --arm "$arm" --repo "$mda/repo" --weights "$mda/weights" --input "$B310/input" --output "$out/external" --memory-gib 27 || true
    fi
    external_score "$arm" || true
done
# Report includes all skips and never fabricates missing arms. Do not auto-publish
# until report validation completes (root agent checks figures and commit).
run collect env CUDA_VISIBLE_DEVICES='' "$py" -u scripts/route3_v2data_thin_depth_report.py || exit 5
date -Iseconds >"$out/finished.txt"
echo "$(date -Iseconds) THIN_DEPTH_COMPLETE"
