# FUAR: Future-Utility-Aware Recurrence

**Hypothesis.** In a looped (shared-weight) Transformer, an extra loop should be given to the
tokens where it most improves *both* the token's own prediction and the predictions of later
tokens. This repository tests that hypothesis: it measures the downstream value of an extra loop
by counterfactual intervention, trains small estimators to predict it, allocates a fixed compute
budget with them, and compares against fixed-depth, random and difficulty-based allocation at
equal compute.

## Setup

```bash
pip install -e ".[data,plots,dev]"     # needs PyTorch >= 2.3 with CUDA
pytest                                  # correctness tests, a few seconds on CPU
```

## Running

Develop locally, push, then pull and run on the GPU server:

```bash
git pull
bash scripts/run_pipeline.sh configs/smoke.yaml 0          # install check, a few minutes
bash scripts/run_pipeline.sh configs/enwik8.yaml 0
bash scripts/run_pipeline.sh configs/wikitext103.yaml 0

# so the job survives an SSH disconnect:
tmux new -s fuar      # then, inside tmux:
bash scripts/run_pipeline.sh configs/wikitext103.yaml 0 2>&1 | tee wt103_s0.log
```

Run at least three seeds per benchmark, then aggregate:

```bash
for s in 0 1 2; do bash scripts/run_pipeline.sh configs/enwik8.yaml $s; done
python -m fuar.aggregate "runs/enwik8_s*/eval_full/results.json" --out runs/enwik8_summary
```

Training resumes automatically from `<run>/last.pt` if interrupted. Any config value can be
overridden on the command line, e.g. `python -m fuar.train --config configs/code.yaml train.lr=3e-4`.

## Benchmarks

All experiments use public benchmarks with their standard splits; nothing is synthetic.

| Config | Benchmark | Tokens | Reported metric |
|---|---|---|---|
| `wikitext103` | WikiText-103 (Merity et al., 2017), standard preprocessed version | GPT-2 BPE | word-level perplexity |
| `enwik8` | enwik8, 90M/5M/5M bytes | bytes | bits per character |
| `pg19` | PG-19 books (Rae et al., 2020) | GPT-2 BPE | word-level perplexity |
| `code` | CodeSearchNet-Python (Husain et al., 2019) | GPT-2 BPE | per-token perplexity |
| `smoke` | WikiText-2, tiny model | GPT-2 BPE | install check only |

How the numbers are made comparable:

- **Word-level perplexity from a subword model.** Perplexity is `exp(total NLL / number of
  words)`, with words counted by the standard WikiText protocol. `prepare_data` reproduces the
  canonical counts exactly (245,569 test, 217,646 validation). The model is open-vocabulary and
  spells out the literal string `<unk>`, the usual caveat when comparing with closed-vocabulary
  word-level models.
- **Full test split, sliding window.** `eval_full/results.json` scores every test token exactly
  once, each with at least half a window of context. These are the numbers to report. `eval/`
  uses a subset of non-overlapping windows and is for fast policy comparison only.
- **PG-19** published results use a different word vocabulary, so cross-paper comparison is
  approximate; comparisons between policies in this repository are exact.

| Stage | Command | Output (under `runs/<name>_s<seed>/`) |
|---|---|---|
| 0. Download and tokenise | `python -m fuar.prepare_data` | `data/<name>/{train,val,test}.bin`, `meta.json` |
| 1. Train backbone | `python -m fuar.train` | `last.pt`, `best.pt`, `log.jsonl` |
| 2. Counterfactuals | `python -m fuar.collect` | `cf/{train,val}/shard_*.pt`, `cf/meta.json` |
| 2b. Phase 1 analysis | `python -m fuar.analyze` | `cf/analysis.{md,json,png}` |
| 3. Utility estimators | `python -m fuar.train_utility` | `utility/utility.pt`, `utility/metrics.json` |
| 4a. Quality vs compute | `python -m fuar.evaluate` | `eval/` (subset), `eval_threshold/`, `eval_full/` (whole test split) |
| 4b. GPU latency | `python -m fuar.benchmark` | `eval/latency.json` |
| 4c. Policy fine-tuning | `python -m fuar.train train.schedule=policy ...` | `runs/<name>_s<seed>_ft_<policy>/` |

## Depth experiment: 4 loops versus 8 loops at matched compute

`scripts/run_depth_experiment.sh` runs the comparison one stage at a time (`probe`, `train`,
`measure`, `evaluate`, optional `oracle`); each stage is a foreground job meant for tmux and
refuses to start without a GPU. `configs/enwik8_L8.yaml` lists every difference from the 4-loop
config. The 8-loop model trains for half as many steps (equal executed training compute, so it
sees half as much text) and is evaluated at budgets giving the same block applications per token.
`scripts/schedule_stability.py` re-measures the same tokens under re-drawn later schedules to
bound how predictable the utility targets can be.

## What is implemented

**Model** (`fuar/model.py`). One pre-norm Transformer block applied `R = 4` times with rotary
positions and a tied output head. A schedule `M[r, i]` says whether token `i` is updated in loop
`r`; unselected tokens keep their state. The first `min_loops` loops are applied to every token.
`share_weights: false` gives the standard (untied) Transformer baseline. There are two execution
paths that are tested to agree: a dense masked path (training, measurement) and a sparse path
that computes only the selected tokens and caches attention keys/values for tokens whose state
did not change (latency).

**Counterfactual value** (`fuar/counterfactual.py`). For a base schedule and a pair (loop `r`,
token `i`), the model is run with and without the update of `i` in loop `r`, everything else
held fixed and later loops replayed. `delta[j] = loss_j(without) - loss_j(with)`; offset 0 is the
self-value and the weighted sum over the following `W` tokens is the future-value.

**Estimators** (`fuar/utility.py`). Two small MLPs (self-value, future-value) on the token's
current state, its most recent update, the loop index and the budget. All inputs are causal.

**Policies** (`fuar/policies.py`).

| Name | Allocation rule |
|---|---|
| `fixed<k>` | every token gets `k` loops (`fixed4` = conventional looped Transformer) |
| `random` | uniformly random tokens |
| `entropy` | most uncertain current prediction (difficulty-based routing) |
| `self` | predicted self-value only |
| `future` | predicted future-value only |
| `fuar` | predicted self-value + future-value |
| `oracle_{self,future,total}` | measured single-token value (uses the labels; analysis only) |

A budget `rate` is the fraction of tokens updated in each extra loop, so compute is
`min_loops + rate * (R - min_loops)` block updates per token. `topk` selection spends the budget
exactly per sequence; `threshold` selection uses one calibrated cut per loop and is causal, so it
is the rule that could run during generation.

**Data** (`fuar/data.py`, `fuar/prepare_data.py`). Benchmark corpora as flat token streams with
the token-to-word (or character) ratio recorded per split. Any Hub dataset with a text column
works by editing a config.

## Design decisions that affect interpretation

1. **Future-value is zero in the final loop.** Every token reads the previous loop's states, so
   an update in the last loop can only change that token's own output. With `R = 4` and
   `min_loops = 1`, future-value can be non-zero in loops 1 and 2 only (0-indexed). The future
   head is not trained or queried for the final loop.
2. **The backbone is trained under random schedules** (`train.schedule: random`). A model trained
   only at full depth has never seen partially refined sequences, which would confound both the
   counterfactual measurements and the policy comparison. Random-schedule training gives one set
   of weights on which every policy is in-distribution. Stage 4c additionally fine-tunes one model
   per policy; report both regimes.
3. **Counterfactuals are sampled from all tokens**, selected or not (add the update if absent,
   remove it if present), so the measured states are an unbiased sample of what the schedule
   produces. Only tokens with a complete future window are sampled.
4. **Measurement precision.** Collection runs in float32 with TF32 off and records no-op
   counterfactuals; their magnitude (`null_abs_max` in `cf/meta.json`) is the noise floor that
   real effects must exceed.
5. **Policy cost is charged.** Reported compute includes the cost of scoring every token in every
   extra loop. Entropy routing needs a vocabulary readout per token per loop, which on a 50k
   vocabulary costs more than the block itself.
6. **Statistics.** Tokens in one sequence are not independent, so all confidence intervals
   resample sequences. Policies are compared on the same sequences with a paired bootstrap.
7. **No budget loss term.** Top-K spends exactly the budget, so the `L_budget` penalty in the
   plan is unnecessary; the estimators are trained separately from the language model.

## What the Phase 1 report tells you

`cf/analysis.md` is the go/no-go for the hypothesis. Read it in this order:

- *Existence*: is mean future-value positive with a confidence interval excluding zero, and well
  above the noise floor?
- *Novelty*: is the rank correlation between self-value and future-value low, and does ranking by
  future-value capture total value that ranking by self-value or entropy misses? If self-value
  already ranks tokens the same way, future-awareness adds nothing.
- *Additivity*: `joint / sum` near 1 means single-token values add up and Top-K is justified;
  a ratio far from 1 means token interactions matter.

## Known limitations

- The oracle uses the labels and assumes a full-depth continuation; it is an analysis tool and an
  optimistic reference, and is evaluated on fewer sequences than the other policies
  (`n_sequences` in the results).
- After Stage 4c fine-tuning the estimators are slightly stale, because they were trained on the
  original backbone. A second collect + train_utility round on the fine-tuned model
  (`collect.schedule=policy`) is supported but not automated.
- The sparse path pads to the largest per-sequence selection count and uses a masked attention
  call; it is a faithful reference for latency, not a tuned kernel. On small models it is slower
  than the dense path.
- Mixture-of-Recursions and similar published baselines are not implemented.
- The reference model is small (one 512-wide block, four loops), so absolute benchmark numbers
  will be well behind published state of the art; the claim under test is the relative
  quality-versus-compute trade-off between allocation policies on standard data.
- `torch.compile` is not used.
