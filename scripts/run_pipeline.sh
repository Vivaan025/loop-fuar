#!/usr/bin/env bash
# Full FUAR pipeline for one config and one seed.
#
#   bash scripts/run_pipeline.sh configs/enwik8.yaml 0
#   bash scripts/run_pipeline.sh configs/wikitext103.yaml 1
#
# For a long job over SSH, keep it alive after disconnecting:
#   nohup bash scripts/run_pipeline.sh configs/wikitext103.yaml 0 > wt_s0.log 2>&1 &
#
# Every stage is restartable: training resumes from its last checkpoint, and re-running the
# script repeats only cheap or incomplete stages. Set FINETUNE=0 to skip Stage 4.
set -euo pipefail

CONFIG=${1:?usage: run_pipeline.sh <config.yaml> [seed]}
SEED=${2:-0}
FINETUNE=${FINETUNE:-1}
NAME=$(basename "$CONFIG" .yaml)
RUN=runs/${NAME}_s${SEED}
COMMON=(--config "$CONFIG" train.out_dir="$RUN" train.seed="$SEED" collect.seed="$SEED" utility.seed="$SEED" eval.seed="$SEED")

echo "=== [0] data ==="
python -m fuar.prepare_data --config "$CONFIG"

echo "=== [1] backbone: looped Transformer trained under random compute schedules ==="
python -m fuar.train "${COMMON[@]}"

echo "=== [2] counterfactual utility measurements ==="
if [ ! -f "$RUN/cf/meta.json" ]; then
  python -m fuar.collect "${COMMON[@]}"
fi

echo "=== [2b] Phase 1 analysis: is future-value real, and is it new information? ==="
python -m fuar.analyze "${COMMON[@]}"

echo "=== [3] utility estimators ==="
python -m fuar.train_utility "${COMMON[@]}"

echo "=== [4a] evaluation on the shared backbone (no policy-specific training) ==="
python -m fuar.evaluate "${COMMON[@]}"
python -m fuar.evaluate "${COMMON[@]}" eval.selection=threshold eval.out_dir="$RUN/eval_threshold"

echo "=== [4a'] benchmark numbers: the whole test split, sliding window ==="
STRIDE=$(python -c "from fuar.config import load_config; print(load_config('$CONFIG').data.seq_len // 2)")
python -m fuar.evaluate "${COMMON[@]}" eval.max_batches=0 eval.stride="$STRIDE" eval.out_dir="$RUN/eval_full"   "eval.policies=[random,entropy,self,future,fuar]"

echo "=== [4b] GPU latency ==="
python -m fuar.benchmark "${COMMON[@]}"

if [ "$FINETUNE" = "1" ]; then
  echo "=== [4c] Stage 4: fine-tune under each policy, then evaluate each with its own policy ==="
  STEPS=$(python -c "from fuar.config import load_config; print(max(load_config('$CONFIG').train.max_steps // 5, 1))")
  for POLICY in random entropy self future fuar; do
    FT=${RUN}_ft_${POLICY}
    python -m fuar.train "${COMMON[@]}" train.out_dir="$FT" train.schedule=policy train.init_from="$RUN/last.pt" \
      train.max_steps="$STEPS" train.warmup_steps=200 policy.name="$POLICY" policy.utility_ckpt="$RUN/utility/utility.pt"
    python -m fuar.evaluate "${COMMON[@]}" train.out_dir="$FT" policy.utility_ckpt="$RUN/utility/utility.pt" \
      "eval.policies=[$POLICY]"
  done
fi

echo "=== done: results under $RUN ==="
