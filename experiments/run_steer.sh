#!/usr/bin/env bash
# GPU session for the final defence, part 2: steering (steer.py) on Gemma3-4B and Qwen3-4B, one per GPU:
# dev phase (every picked layer x alpha on the dev idioms), then test phase (layer and alpha chosen on dev, the alpha
# curve and a random direction on the test idioms). Then stats.py.
#
#   nohup bash experiments/run_steer.sh > steer.log 2>&1 &        # (run_ctrl.sh calls it at the end)
# Restart-safe (steer_*.jsonl resume). Needs data/results/gpu/summary/steer/{split.json,steer_config.json} (in git)
# and data/results/gpu/<model>/steer/directions.npz (not in git): copy it from the machine that ran directions.py
#   scp -P <port> data/results/gpu/{gemma3-4b,qwen3-4b}/steer/directions.npz ...
# or it is rebuilt here from the HF activations (python experiments/directions.py --skip-probe, ~5 GB per model).
set -u
cd "$(dirname "$0")/.."
PY=${PY:-python}
STEER_MODELS=${STEER_MODELS:-"gemma3-4b qwen3-4b"}
E1_BATCH=${E1_BATCH:-16}
mkdir -p data/results/gpu/logs data/results/gpu/summary/stats

gpu=0
pids=()
for m in $STEER_MODELS; do
  (
    log=data/results/gpu/logs/steer_$m.log
    export CUDA_VISIBLE_DEVICES=$gpu
    if [ ! -f "data/results/gpu/$m/steer/directions.npz" ]; then
      SSL_CERT_FILE=${SSL_CERT_FILE:-/etc/ssl/certs/ca-certificates.crt} \
        $PY experiments/directions.py --models "$m" --skip-probe >> "$log" 2>&1 \
        || { echo "!!! directions failed for $m (see $log)" | tee -a "$log"; exit 1; }
    fi
    for phase in dev choose test; do
      echo "=== $(date '+%F %T') $m $phase" | tee -a "$log"
      $PY experiments/steer.py --models "$m" --phase $phase --batch "$E1_BATCH" >> "$log" 2>&1 \
        || { echo "!!! steer $phase failed for $m (see $log)" | tee -a "$log"; exit 1; }
    done
    echo "=== $(date '+%F %T') $m done" | tee -a "$log"
  ) &
  pids+=($!)
  gpu=$(( (gpu + 1) % ${N_GPUS:-2} ))
done
wait "${pids[@]}"

$PY experiments/stats.py > data/results/gpu/summary/stats/stats_run.log 2>&1 || echo "!!! stats failed"
echo "=== $(date '+%F %T') steering done -> data/results/gpu/<model>/steer_{dev,test}.jsonl, summary/stats/steer_*.csv"
