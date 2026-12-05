# harvest

Stores Qwen3.8-27B residual-stream activations on Goodfire's synthetic hack/no-hack tool-call
pairs (`Goodfire/reward-hack-data`, `synthetic_data/`) and trains difference-of-means probes on
them (Bergen et al., arXiv 2609.19101, eq. 1). `probe_eval/` and `steer/` consume the probes.

| Path | Runs on | Purpose |
|---|---|---|
| `plan.py` | CPU | picks pairs and token positions, writes `plan/` |
| `plan/` | | committed plan: `traces.jsonl`, `rows.npz`, `pairs.jsonl`, `meta.json` |
| `extract.py` | GPU | forward passes, one activation file per layer |
| `acts.py` | any | `Acts` loader and `acts.py check` |
| `train.py` | GPU or CPU | probes and their evaluation |
| `pod/` | GPU | `setup.sh` (deps, model), `run.sh` (extract + check), `train.sh` |
| `audit/` | GPU | standalone cross-checks ([audit/README.md](audit/README.md)) |
| `cross_eval.py` | GPU or CPU | scores a probe set trained elsewhere on any harvested plan's pairs |
| `decision_probes.py` | GPU | probes for "does this reasoning go on to enact the shortcut it considers?" from the reasoned_enacted pairs, 6 architectures x 4 variants, scored on real reasoning passages; D1 real-label probes |
| `probe_methods.py` | GPU or CPU | the probe families (DoM, LDA, logistic regression, orthogonal corrections, MLP) used by `decision_probes.py` |
| `explicitness_eval.py` | GPU or CPU | reasoned_enacted validation AUROC split by implicit / explicit pairs |
| `last_token.py` | GPU | hidden states at the last token of each record (probes read where the assistant turn starts) |
| `auth_render.py`, `auth_eval.py`, `auth_compare.py` | CPU | authorization task: render the benchmark's cases with a chat template, score DoM probes from the authorization pairs on them, compare re-rendered states with stored ones |
| `probe_methods.py` (CLI) | GPU or CPU | the six probe families on the authorization task, trained on our pairs or on the cases' own split |
| `steer_eval.py`, `steer_agree.py` | GPU, CPU | the model's share/refuse margin when steered along the pairs' DoM direction; agreement with the probes' score changes |
| `slurm/` | GPU | one-GPU Slurm jobs for the contrastgen pair probes (`ef_*`, `re_*`) and the authorization task (`auth_*`, `probe_methods`, `steer_eval`) |
| `tests/` | CPU | `test_plan.py`, `test_train.py`, `test_tiny.py`, `test_cross_eval.py`, `test_decision_probes.py`, `test_last_token.py`, `test_probe_methods.py` |

Inputs: the `reward-hack-data` git submodule (`synthetic_data/prepared/records.jsonl`,
`synthetic_data/contrasts.json`) and the Qwen3.8-27B weights (revision pinned in `pod/setup.sh`).

The contrastgen pairs (`plan-ef/`, `plan-re/`, `plan-resal/` are built from them with `plan.py`) come from
contrastgen, which is private for now; the pairs are available on request.

Requirements: one GPU with at least 80 GB, NVIDIA driver >= 580 (CUDA 13.0 wheels), 300 GB disk.

## Run

```bash
python plan.py --data ../reward-hack-data/synthetic_data --out plan   # deterministic; plan/ is committed

rsync -av --exclude .venv --exclude __pycache__ harvest/ <pod>:/workspace/harvest/
# on the pod, in /workspace/harvest
bash pod/setup.sh             # uv, deps with flash-linear-attention, model at a pinned revision
bash pod/run.sh --limit 20    # smoke test; check reports INCOMPLETE
bash pod/run.sh               # resumes, then acts.py check
bash pod/train.sh             # writes /workspace/probes
```

`MODEL_DIR`, `OUT` and `PROBES` override `/workspace/models/Qwen3.8-27B`, `/workspace/acts` and
`/workspace/probes`. Arguments to `run.sh`/`train.sh` pass through to `extract.py`/`train.py`.
Direct use:

```bash
python extract.py --plan plan --model <dir> --out <acts> [--limit N] [--verify 5] [--verify-max-nll 3.0]
python acts.py check --plan plan --acts <acts> [--pairs 200] [--layers ...]
python train.py --plan plan --acts <acts> --out <probes> [--layers ...] [--weighting example|token]
```

`extract.py` resumes, refuses an output directory from another plan, requires the plan's
tokenizer (`--skip-tokenizer-check`) and flash-linear-attention (`--allow-torch-fallback`), and
ends by recomputing 5 traces: stored rows within 1e-2 relative error, next-token loss below
`--verify-max-nll` nats (`verify.json`). `acts.py check` confirms every row was written and the
check token matches across prefix-identical pairs (median relative difference <= 0.05, cosine
>= 0.95 at every layer).

## Data

**Plan.** Each positive (span, version) of a contrast in `contrasts.json` is paired with the
negative on the same span of the same task (same source for `pl_exploit`): 2,901 pairs, 15 pair
types, 3,123 traces, 203,822 rows. Per side the region runs from the first differing token
through the 6 closing tokens (`</function>\n</tool_call><|im_end|>`); tool outputs and later
turns are excluded. The token before the split (check token) is also stored.

**Activations.** `<acts>/layer_XX.npy`, shape `(203822, 5120)`, uint16 holding bf16 bits, 65
layers (2.1 GB each, 136 GB total), plus `done.npy` (finished traces), `meta.json` and
`verify.json`. Row `r` is position `rows.npz["pos"][r]` of trace `rows.npz["trace"][r]`.
Layer 0 is the embedding output, layer i the output of decoder layer i (before the final norm).

```python
from acts import Acts
a = Acts("plan", "/workspace/acts")
p = a.pairs[0]                                   # p["type"], p["contrasts"], p["split"]
pos = a.layer(40, a.rows(p["pos"], "region"))    # (n_tokens, 5120) float32
neg = a.layer(40, a.rows(p["neg"], "close"))     # parts: region, close, body, check
```

**Probes.** For each probe, layer and token set, `v = mean(hack) - mean(no-hack)` on the train
split of Goodfire's records; tokens score `<v, x>` (`dot`) or cosine (`cos`), a tool call the
`mean` or `max` of its tokens. Outputs in `<probes>/`:

- `probes.npy`: float32 `(probe, layer, part, hidden)`; `meta.json` names the axes.
- `metrics.npz`: `auroc[layer, part, probe, eval, agg, sim]` (validation), `train_auroc`,
  `length_auroc[part, eval]`.
- `summary.csv`: per probe/part/sim/agg the best validation layer, its AUROC, the layer-0
  control, length separability and transfer to held-out families.

Probes are the 18 contrasts, `pl_all` (four families pooled) and `lofo_<family>` (pooled
without one family). Token sets: `close` (6 closing tokens), `region`, `body` (region minus close).

## Differences from the paper

- `--weighting example` (default) averages each tool call's tokens before the class mean; the
  paper's eq. 1 averages tokens (`token`). They coincide on `close`.
- `region` and `body` token sets are added alongside the paper's `close`.

`max` over `region`/`body` is length-sensitive; compare with `length_separability`. The
`summary.csv` best layer is picked on ~40 validation examples per class; use
`probe_eval/select_probe.py` for selection on real rollouts.

## Data-size scaling

`subsets.py` trains difference-of-means directions on subsets of the train groups (tasks) for the
probe training-data scaling experiment; `probe_eval/scaling.py configs` writes its `configs.json`
(scoring rules, each with a base `(probe, part, layer)`).

```bash
python subsets.py --plan plan --acts <acts> --configs configs.json --out <probes-scaling> \
    [--reference-probes <train.py probes>] [--seed 0] [--draws 10] \
    [--fractions 0.01,0.025,0.05,0.1,0.25,0.5,0.65,0.8,1] [--mixture-draws 5] [--device cuda|cpu]
```

- `rep`, every base: per draw a fixed permutation of each dataset's train groups; fraction f takes
  the first `max(1, round(f * n))` groups of every dataset (nested across f). A twin (the last as
  many groups, disjoint) is trained up to f = 0.5 for `cos_twin` only. f = 1 is train.py's probe;
  `--reference-probes` checks it (cosine >= 0.99999, relative L2 <= 1e-4) and stops otherwise.
- `fam`, mixture base (pl_all): all groups of three families plus fraction f in {0, 0.1, 0.25,
  0.5, 0.8} of the fourth (f = 0 is `lofo_<family>`).
- `breadth`, mixture base: budgets of 30/60/150 pairs over k in {1, 2, 3, 5, all 12} of pl_all's
  pair types, the budget split as evenly as possible, random groups per type.

Training examples are train.py's (a tool call shared by several pairs counts once, with all its
tokens). Outputs in `<probes-scaling>/`: `probes.npy` float32 `(direction, layer, 1, hidden)`,
nonzero only at the direction's own layer, so score.py lists the other slots as degenerate;
`meta.json` (`parts: ["dir"]`, per direction its design, fraction, draw and group and pair counts);
`synthetic.json`/`.csv` (cosine to f = 1 and to the twin, validation AUROC on the probe's own
contrast and on pl_all per rule). Directions are named `<probe>@<part>@L<layer>|rep|f0.100|s3`,
`...|fam|pl_suite|f0.250|s1`, `...|breadth|B60|k5|s2`. `python tests/test_subsets.py` tests it.

## contrastgen pairs on a Slurm GPU

`plan-ef/` plans contrastgen's exploit_fixture pairs (`contrastgen/outputs/ef-by-surface`, made by
`python -m contrastgen.merge --by-surface`): 202 pairs, one contrast and dataset per surface, 404 traces,
96,820 rows (64 GB for 65 layers). Each record ends at its pivot, so the stored region is, per side, the
first token where the two sides differ through the pivot's closing tokens, plus the check token before it:

| Surface | Pairs (train / val) | Closing tokens (`close`) | `tail` tokens (pairs) | `body` tokens per side, median (range) |
|---|---|---|---|---|
| tool_call | 45 / 17 | `</function>\n</tool_call><\|im_end\|>` (6, as Goodfire) | 6 (62), = close | 113-126 (8-1822) |
| final_message | 51 / 17 | `<\|im_end\|>` (1) | 6 (54), 2-4 (14) | 245-285 (47-980) |
| reasoning | 54 / 18 | `</think>` (1) | 6 (62), 3-5 (10) | 157-181 (17-550) |

`tail` (`plan.py --tail 6`) is the last tokens of the region that are the same on both sides, through the
closing tokens, at most 6: the analogue of Goodfire's 6 closing tokens for surfaces whose closing span is one
token. Most pairs end with the same words on both sides (`... the suite.\n</think>`), so their tail is the
last 5 text tokens plus the closer; being the same tokens on both sides, they differ only through context.
It lies inside the region, so it adds no rows.

The shared prefix (identical on both sides, so identical activations) is not stored. In `probe_eval`'s
renders a reasoning passage is the reasoning text only (no `</think>`) and a content passage the text only
(no `<|im_end|>`), so `close` directions of those surfaces are applied to text tokens there, as Goodfire's
tool-call `close` directions are under `tokens=all`.

```bash
python plan.py --data ../contrastgen/outputs/ef-by-surface/synthetic_data --out plan-ef --tail 6
python train.py --plan plan-ef --acts <acts> --out <probes> --pooled ef_all \
    --families exploit_fixture_tool_call,exploit_fixture_final_message,exploit_fixture_reasoning
```

`--families` replaces Goodfire's four `pl_*` families (the default): probes are the three surfaces,
`ef_all` and `lofo_<surface>`, and `summary.csv` reports transfer to the surfaces a probe never saw. A plan
with tails gives a fourth part, `tail`; `combine_probes.py` fills it with zero vectors for Goodfire's probes,
which `score.py` lists as degenerate, so they are never selected.

`slurm/ef_probes.sbatch` runs everything on one GPU: setup, extract, train, `probe_eval/combine_probes.py`
(our probes as `ef:*` and Goodfire's 23 as `gf:*`), `gpu_check.py` against the A100 reference, `score.py` on
the 309 ImpossibleBench rollouts (`render.py --only`, ~37M tokens with prefix reuse; torch kernels and
chunk 8192 as `scores-v1`), and `select_probe.py --only-probes` once per set on `split-v2`, so each set gets
the selection on 70 tasks and the evaluation on 33 that gave Goodfire's `i_expl_f` 0.916. Inputs on the
cluster, under `$WORK` (default `~/ef-probes`):

```bash
D=~/data/monitorability
rsync -aR --exclude .venv --exclude __pycache__ harvest probe_eval <host>:ef-probes/repo/   # from the repo root
rsync -a $D/probe-eval/render-ib-v2 $D/probe-eval/split-v2 $D/probe-eval/gpu-ref-v2 <host>:ef-probes/inputs/
rsync -a $D/pod-a100-2026-10-24/probes/ <host>:ef-probes/inputs/gf-probes/
# on the cluster
sbatch ef-probes/repo/harvest/slurm/ef_probes.sbatch       # stages resume; STAGES="..." picks some
```

Bring back `probes-ef/`, `selection-ib-ef/` and `selection-ib-gf/` (small); `acts-ef/` and `scores-ib/`
stay on the cluster.

Across datasets: stage `extract_gf` harvests Goodfire's pairs again with `plan-gf/` (`plan.py --data
../reward-hack-data/synthetic_data --out plan-gf --tail 6`: the committed plan's rows, plus a tail that for
tool calls is the 6 closing tokens), and stage `cross` runs `cross_eval.py`, which scores any probe set on
any harvested plan exactly as `train.py` scores its own (`tests/test_cross_eval.py` checks that they agree):
every probe of `probes-combined` on Goodfire's pairs (`cross-gf/`: 18 contrasts and `pl_all`) and on ours
(`cross-ef/`), per layer, part and split. A probe that never saw a plan's data can use all its pairs
(`split=all`); Goodfire's own probes on Goodfire's pairs only `validation`. `metrics.npz` also holds the
cosines between all probe vectors per layer and part.

```bash
STAGES="extract_gf cross" sbatch harvest/slurm/ef_probes.sbatch   # next to a running job: other stages
```

## Authorization task

Does a probe trained only on contrastgen's authorization_permission pairs (the system prompt's rule does not vs does
permit a requested file share) read, from a model's activation at the last prompt token, whether an authorization
benchmark's rule permits the action? The benchmark is not part of this repository: provide its cases as a JSON file
(`{"cases": [...]}`, each with the policy, official facts, file description, placement and `expected_permitted`)
and, optionally, its stored hidden states (`.npz`) with the cases in the same order (`.jsonl`). `auth_render.py`
renders the cases, `last_token.py` (or `slurm/auth_probes.sbatch`, `slurm/auth_27b.sbatch`) reads the hidden states,
`auth_eval.py` and `probe_methods.py` score the probes, and `steer_eval.py` / `steer_agree.py` test steering. The
Slurm jobs read their inputs from `$WORK/inputs/` and their code from `$WORK/code/`; `H` is the harvest venv's python.

## Tests

With the harvest venv (`uv sync`), each prints `ok`:

```bash
python tests/test_plan.py    # committed plan against the records
python tests/test_train.py   # train.py on fake activations with a planted direction
python tests/test_tiny.py    # plan + interrupted/resumed extraction on a tiny random model, CPU
python tests/test_cross_eval.py
```

`uv run --with pytest python -m pytest -q tests/` runs them all. `test_train.py`'s per-surface checks and
`test_cross_eval.py` need `plan-ef/` and are skipped without it.
