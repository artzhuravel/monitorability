# harvest

Harvests Qwen3.8-27B residual-stream activations on Goodfire's synthetic
reward-hacking contrasts (`Goodfire/reward-hack-data`, `synthetic_data/`), for
training difference-of-means probes as in Bergen et al. (arXiv 2609.19101).

For every hack/no-hack pair of tool calls, it stores every layer's activations
from the first token where the two tool calls differ through the 6 tokens that
close the call (`</function>\n</tool_call><|im_end|>`).

## Layout

| Path | Runs on | What |
|---|---|---|
| `plan.py` | laptop | picks pairs and token positions, writes `plan/` |
| `plan/` | | the plan (~9 MB); copied to the pod with the code |
| `extract.py` | pod | runs the model and writes one file per layer |
| `acts.py` | both | loader for the activations, plus `check` |
| `train.py` | pod (or anywhere with the activations) | difference-of-means probes and their evaluation |
| `tests/test_tiny.py` | laptop | end-to-end test with a tiny random model of the same architecture |
| `pod/setup.sh`, `pod/run.sh`, `pod/train.sh` | pod | install and download; extract and check; train probes |
| `pod/upload.sh`, `zipstream.py` | pod | upload everything to Google Drive as one zip |

## The plan

`python plan.py --data ../reward-hack-data/synthetic_data --out plan`

- **Pairs:** each positive (span, version) of each contrast in `contrasts.json`
  is paired, within the same task, with the negative version on the same span.
  When a contrast has several negatives on that span (`pl_exploit`), the one
  with the same source (hidden/fixture/reference) is used. This gives 15 pair
  types and 2,901 pairs. Each pair lists the contrasts it serves.
- **Regions:** the two tool-call messages are compared from the start of the
  message. The region runs from the first differing token through the end of
  the span, and always includes the 6 closing tokens. Tool outputs and later
  turns are never included.
- **Check token:** the token just before the split is also stored. For the
  2,334 pairs whose traces are identical up to that point, it must have the
  same activations on both sides. The other 567 pairs (`exploit_* > honest` at
  the patch call) already differ two messages earlier.
- **Rows:** a trace's positions are the union over all its pairs, stored once:
  3,123 traces, 203,822 rows, 136 GB in bf16 for 65 layers (2.1 GB per layer).

## Running on a pod

Needs one GPU with 80 GB or more (H100 80GB, A100 80GB, H200; the bf16 weights are
56 GB), an NVIDIA driver >= 580 (the locked torch wheels are built for CUDA 13.0;
`setup.sh` checks this first), and 300 GB of disk: 56 GB model + 136 GB
activations + environment and caches. `extract.py` checks free disk at start.

```bash
# laptop
rsync -av --exclude .venv --exclude __pycache__ harvest/ <pod>:/workspace/harvest/

# pod
cd /workspace/harvest
bash pod/setup.sh                  # uv, deps (with flash-linear-attention), model download
bash pod/run.sh --limit 20         # smoke test: tok/s, ETA and verification; check reports INCOMPLETE
bash pod/run.sh                    # the rest (resumes), then the check
bash pod/train.sh                  # probes for all layers, ~10 min; copy /workspace/probes back
bash pod/upload.sh                 # one zip on Google Drive (first run explains rclone setup)
```

`MODEL_DIR` and `OUT` override the default paths (`/workspace/models/Qwen3.8-27B`,
`/workspace/acts`). The run is resumable at any point, and refuses to resume
into a directory written with a different plan.

Safeguards in `extract.py`:
- the model loads only if every text weight is found in the checkpoint;
- the tokenizer must be the one the plan's token ids were made with;
- flash-linear-attention must import (otherwise transformers silently uses
  slow torch kernels; `--allow-torch-fallback` permits it);
- at the end, 5 finished traces are recomputed with a plain forward pass: the
  stored rows must match, and the next-token loss at the stored positions must
  be below 3 nats (`--verify-max-nll`; a model with broken weights is near
  ln(vocab) = 12.4). The result is written to `OUT/verify.json`.
Then `acts.py check` confirms every row was written and that the token before
each split has the same activations on both sides of its pair.

## Upload to Google Drive

`pod/upload.sh` streams `acts/`, `plan/`, `probes/` (if present) and the logs
into one zip, `gdrive:monitorability/acts-qwen3.8-27b-<date>.zip`, with
`rclone rcat`. No local copy of the zip is made, which would need another
136 GB of disk.

- **Before uploading,** it runs `acts.py check` and requires `verify.json` to say ok.
- **After uploading,** it compares the MD5 computed while streaming with the one
  Drive reports, and uploads it next to the zip as `<name>.md5`.
- **Compression:** members are stored uncompressed by default; bf16 activations
  barely compress, and deflate would make the zip CPU-bound. `COMPRESS=1..9`
  turns deflate on.
- **Format:** entries are zip64, so the 136 GB archive opens with `unzip`, 7-Zip
  or Python's `zipfile`.
- **Drive needs room:** a plan with at least 200 GB free. Drive accepts up to
  750 GB of uploads per day.
- **No resume:** a failed upload restarts from the beginning.
- **rclone setup:** the first run without a remote prints the steps. You run
  `rclone config` on the pod with scope `drive.file`, then the
  `rclone authorize` command it prints on your laptop.
- **Overrides:** `REMOTE`, `NAME`, `OUT`, `PROBES`.

## Output

`OUT/layer_XX.npy` has shape `(203822, 5120)`, uint16 holding bf16 bits.
`XX = 00` is the embedding output and `XX = i` is the output of decoder layer
`i` (before the final norm). Row `r` is position `plan/rows.npz["pos"][r]` of
trace `plan/rows.npz["trace"][r]`.

```python
from acts import Acts
a = Acts("plan", "/workspace/acts")
p = a.pairs[0]                                   # p["type"], p["contrasts"], p["split"]
pos = a.layer(40, a.rows(p["pos"], "region"))     # (n_tokens, 5120) float32
neg = a.layer(40, a.rows(p["neg"], "close"))      # parts: region, close, body, check
```

## Probes

`python train.py --plan plan --acts <acts> --out <probes> [--layers ...] [--weighting example|token]`

For each contrast, layer (0-64) and token set it fits `v = mean(hack) - mean(no-hack)`
on the train split and scores tokens by `<v, x>` (`dot`) or cosine (`cos`); an
example (one tool call) scores the `mean` or `max` of its token scores.

- **Token sets:** `close` (the 6 closing tokens, the paper's setup), `region`
  (split through close), `body` (region without close).
- **Probes:** the 18 contrasts, plus `pl_all` (the four family contrasts pooled)
  and `lofo_<family>` (pooled without one family, evaluated on it).
- **Weighting:** `example` (default) averages each tool call's tokens first,
  `token` averages all tokens as in the paper's eq. 1. Same for `close`.
- **Evaluation:** validation AUROC of every probe on every contrast, so
  transfer to unseen families can be read off; layer 0 is the embedding
  control; `length_auroc` is the AUROC of example length alone.

Outputs `probes.npy` (probe, layer, part, hidden), `metrics.npz`, `summary.csv`
(best layer per probe with the controls) and `meta.json`.

Caveats: `max` over region/body favours longer tool calls, and hack and
no-hack calls differ in length (rm_test regions are always shorter than
honest ones), so compare against `length_auroc`. The best layer is chosen on
the validation split here, which is optimistic; the paper picks probes on
held-out real rollouts.

## Tests

- `tests/test_plan.py` checks the plan against the records: rows, regions,
  splits, labels, and that every labelled span is covered.
- `tests/test_train.py` runs `train.py` on fake activations with a hack
  direction planted at known layers and token sets, and checks a probe vector
  and the AUROC against direct computations.
- `tests/test_tiny.py` builds an 8-layer random model from the real
config, saves it with the real checkpoint layout, runs the plan and extraction
(interrupted and resumed) on one task per family, and checks every stored row
against `output_hidden_states`. Runs on CPU in about a minute.
