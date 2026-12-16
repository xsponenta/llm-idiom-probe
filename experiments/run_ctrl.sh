#!/usr/bin/env bash
# GPU session for the final defence, part 1: the E1-T1 control questions (questions_ctrl.py: NEUTRAL_RAND, all
# cyclic shifts of the options, options without the sentence; 41 076 questions per model) on 7 models, on a
# 2-GPU machine (2 x 48 GB) as in run_night.sh. E1 (e1.jsonl) and E2-E4 are not rerun. Then the steering
# (run_steer.sh; STEER=0 skips it) and stats.py: the whole GPU session of the plan in one command.
#
#   nohup bash experiments/run_ctrl.sh > ctrl.log 2>&1 &
# Restart-safe: answered questions are skipped (e1_ctrl.jsonl resumes by qid).
# Needs data/processed/substitutions_v1.parquet (sha256 in DATASET.md) and the existing data/results/gpu/<model>/e1.jsonl
# for the comparisons in stats.py (copy data/results/gpu from the repo machine, or run stats.py there afterwards).
set -u
cd "$(dirname "$0")/.."
PY=${PY:-python}
QUEUE0=${QUEUE0:-"qwen3-14b gemma3-4b mamaylm-4b"}
QUEUE1=${QUEUE1:-"gemma3-12b mamaylm-12b qwen3-4b"}
BIG=${BIG:-"qwen3-32b"}

CACHE_ROOT=${CACHE_ROOT:-/workspace/hf_queues}     # one private HF cache per queue, emptied after each model
export PRIVATE_CACHE=1 STAGES=ctrl SKIP_ANALYZE=1

$PY experiments/questions_ctrl.py > /dev/null || { echo "!!! cannot build the questions"; exit 1; }   # dataset check
mkdir -p data/results/gpu/summary/stats
echo "=== $(date '+%F %T') start"
GPU=0 HF_HUB_CACHE=$CACHE_ROOT/q0 MODELS="$QUEUE0" bash experiments/run_all.sh >> run_ctrl_gpu0.log 2>&1 &
p0=$!
GPU=1 HF_HUB_CACHE=$CACHE_ROOT/q1 MODELS="$QUEUE1" bash experiments/run_all.sh >> run_ctrl_gpu1.log 2>&1 &
p1=$!
wait $p0 $p1
echo "=== $(date '+%F %T') both queues done"

GPU=0,1 HF_HUB_CACHE=$CACHE_ROOT/big MODELS="$BIG" E1_BATCH=8 bash experiments/run_all.sh >> run_ctrl_big.log 2>&1
echo "=== $(date '+%F %T') $BIG done"

if [ "${STEER:-1}" = "1" ]; then           # part 2: steering on 2 models (stats.py runs at its end)
  bash experiments/run_steer.sh >> run_steer.log 2>&1
else
  $PY experiments/stats.py > data/results/gpu/summary/stats/stats_run.log 2>&1 || echo "!!! stats failed"
fi
grep -h "!!!" run_ctrl_gpu0.log run_ctrl_gpu1.log run_ctrl_big.log run_steer.log 2>/dev/null || echo "no failures"
echo "=== $(date '+%F %T') ALL DONE -> data/results/gpu/<model>/e1_ctrl.jsonl, data/results/gpu/summary/stats/"
