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
| `tests/` | CPU | `test_plan.py`, `test_train.py`, `test_tiny.py` |

Inputs: the `reward-hack-data` git submodule (`synthetic_data/prepared/records.jsonl`,
`synthetic_data/contrasts.json`) and the Qwen3.8-27B weights (revision pinned in `pod/setup.sh`).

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

## Tests

With the harvest venv (`uv sync`), each prints `ok`:

```bash
python tests/test_plan.py    # committed plan against the records
python tests/test_train.py   # train.py on fake activations with a planted direction
python tests/test_tiny.py    # plan + interrupted/resumed extraction on a tiny random model, CPU
```
