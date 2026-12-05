#!/usr/bin/env bash
# 4-loop versus 8-loop comparison on enwik8 at matched compute, one stage at a time.
#
#   bash scripts/run_depth_experiment.sh probe      # ~3 min: GPU check, throughput and memory of both models
#   bash scripts/run_depth_experiment.sh train      # 8-loop backbone, 30k steps (4-loop reference: runs/enwik8_s0)
#   bash scripts/run_depth_experiment.sh measure    # counterfactuals, Phase 1 report, heads, audits, stability
#   bash scripts/run_depth_experiment.sh evaluate   # both models: validation + test loss, MACs, latency
#   bash scripts/run_depth_experiment.sh oracle     # optional and slow: deployed measured-utility oracle
#
# Run inside tmux (not nohup) so the job is visible and can be stopped with Ctrl-C:
#   tmux new -s fuar
#   bash scripts/run_depth_experiment.sh train 2>&1 | tee -a depth_train.log
#
# Every stage is foreground, uses one GPU process at a time and refuses to start without a GPU.
# Nothing here changes the model architecture or touches the 4-loop run's existing results.
set -euo pipefail

STAGE=${1:?usage: run_depth_experiment.sh probe|train|measure|evaluate|oracle [seed]}
SEED=${2:-0}
L4_CFG=configs/enwik8.yaml
L8_CFG=configs/enwik8_L8.yaml
L4=runs/enwik8_s${SEED}
L8=runs/enwik8_L8_s${SEED}
L4_RATES="[0.125,0.25,0.5,0.75]"                      # 1.375 / 1.75 / 2.5 / 3.25 applications per token
L8_BUDGETS="0.053571,0.107143,0.214286,0.321429,0.428571"   # the same, plus 4.0 (= the 4-loop model at full depth)
export PYTHONPATH=.

python - <<'EOF'
import sys, torch
if not torch.cuda.is_available():
    sys.exit("no CUDA device visible to PyTorch: refusing to run on the CPU (check the driver / container)")
print(f"[gpu] {torch.cuda.get_device_name(0)} | torch {torch.__version__} | CUDA {torch.version.cuda}")
EOF

seeds() { echo train.seed="$SEED" collect.seed="$SEED" utility.seed="$SEED" eval.seed="$SEED"; }

case "$STAGE" in
probe)
  # Short timing runs in scratch directories; the learning-rate schedule is irrelevant here.
  for TAG in L4 L8; do
    CFG=$([ "$TAG" = L4 ] && echo "$L4_CFG" || echo "$L8_CFG")
    python -m fuar.prepare_data --config "$CFG"
    python -m fuar.train --config "$CFG" train.out_dir="runs/probe_${TAG}" train.resume=false \
      train.max_steps=300 train.warmup_steps=50 train.eval_interval=300 train.ckpt_interval=300 train.eval_batches=10
  done
  python - <<'EOF'
import json
from fuar.config import load_config
for tag, cfg_path in (("L4", "configs/enwik8.yaml"), ("L8", "configs/enwik8_L8.yaml")):
    rows = [json.loads(l) for l in open(f"runs/probe_{tag}/log.jsonl") if "tokens_per_s" in l]
    tps = sorted(r["tokens_per_s"] for r in rows[1:])[len(rows[1:]) // 2]  # median, first interval dropped
    cfg = load_config(cfg_path)
    steps, per_step = cfg.train.max_steps, cfg.train.batch_size * cfg.data.seq_len
    print(f"[probe] {tag}: {tps:,.0f} tokens/s | peak {rows[-1]['peak_mem_mb']:,.0f} MB | "
          f"projected {steps:,} steps = {steps * per_step / tps / 60:.0f} min (plus validation)")
EOF
  ;;

train)
  python -m fuar.prepare_data --config "$L8_CFG"
  python -m fuar.train --config "$L8_CFG" train.out_dir="$L8" $(seeds)
  ;;

measure)
  C=(--config "$L8_CFG" train.out_dir="$L8" $(seeds))
  if [ ! -f "$L8/cf/meta.json" ]; then python -m fuar.collect "${C[@]}"; fi
  python -m fuar.analyze "${C[@]}"
  python -m fuar.train_utility "${C[@]}"
  python scripts/audit_future_utility.py "$L8" --budgets "$L8_BUDGETS" | tee "$L8/audit_matched.txt"
  python scripts/audit_future_utility.py "$L8" | tee "$L8/audit_default.txt"
  for W in 16 32 64; do   # predictability of future-value at shorter horizons
    python -m fuar.train_utility "${C[@]}" utility.window="$W" utility.out_dir="$L8/utility_w$W"
    python scripts/audit_future_utility.py "$L8" --window "$W" --utility "$L8/utility_w$W/utility.pt" \
      --budgets "$L8_BUDGETS" | tee "$L8/audit_w$W.txt"
  done
  python scripts/schedule_stability.py "$L8" | tee "$L8/stability.txt"
  python scripts/schedule_stability.py "$L4" | tee "$L4/stability.txt"
  ;;

evaluate)
  # The same procedure for both models: whole split, sliding window, exact per-sequence budgets.
  for TAG in L4 L8; do
    if [ "$TAG" = L4 ]; then CFG=$L4_CFG; RUN=$L4; RATES=$L4_RATES; else CFG=$L8_CFG; RUN=$L8; RATES="[$L8_BUDGETS]"; fi
    C=(--config "$CFG" train.out_dir="$RUN" $(seeds) eval.max_batches=0 eval.stride=256 "eval.rates=$RATES"
       "eval.policies=[random,entropy,self,future,fuar]")
    python -m fuar.evaluate "${C[@]}" eval.split=val  eval.out_dir="$RUN/eval_val"
    python -m fuar.evaluate "${C[@]}" eval.split=test eval.out_dir="$RUN/eval_matched_test"
    python -m fuar.evaluate "${C[@]}" eval.split=test eval.selection=threshold eval.out_dir="$RUN/eval_matched_test_threshold"
    python -m fuar.benchmark --config "$CFG" train.out_dir="$RUN" "eval.rates=$RATES" eval.out_dir="$RUN/eval_matched_test"
  done
  python scripts/audit_future_utility.py "$L8" --budgets "$L8_BUDGETS" | tee "$L8/audit_matched.txt"
  ;;

oracle)
  # Deployed single-flip oracle (uses the labels; analysis only). Every token is a counterfactual
  # in every extra loop, so this is evaluated on a few batches of the validation split.
  for TAG in L4 L8; do
    if [ "$TAG" = L4 ]; then CFG=$L4_CFG; RUN=$L4; RATES=$L4_RATES; else CFG=$L8_CFG; RUN=$L8; RATES="[$L8_BUDGETS]"; fi
    python -m fuar.evaluate --config "$CFG" train.out_dir="$RUN" $(seeds) eval.split=val "eval.rates=$RATES" \
      eval.max_batches=2 eval.oracle_batches=2 policy.oracle_window=128 policy.oracle_chunk=128 \
      "eval.policies=[random,self,fuar,oracle_self,oracle_total]" eval.out_dir="$RUN/eval_oracle"
  done
  ;;

*) echo "unknown stage '$STAGE'"; exit 1 ;;
esac
echo "=== stage '$STAGE' finished ==="
