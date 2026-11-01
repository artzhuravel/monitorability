# harvest/audit

Standalone cross-checks of the harvested activations and probes, not covered by the tests. None imports
`plan.py`, `extract.py` or `train.py`. Paths are hard-coded to the pod layout: harvest in
`/workspace/harvest`, activations in `/workspace/acts`, probes in `/workspace/probes`, model in
`/workspace/models/Qwen3.8-27B`, Goodfire's `records.jsonl` and `dataset.jsonl` in `/workspace/gf/`.

| Script | Checks | Usage | Output |
|---|---|---|---|
| `integrity.py` | every layer file (shape, NaN/Inf, zero rows, norms); layer 0 against `embed_tokens`; check token on all prefix-identical pairs | `python audit/integrity.py` (from `/workspace/harvest`, GPU) | stdout, `/workspace/integrity.json` |
| `tokcheck.py` | Goodfire's `input_ids` against the Qwen3.8-27B tokenizer and chat template | `python tokcheck.py` | stdout |
| `recompute2.py` | pairs, regions, rows, probe vectors and every AUROC, recomputed from the records and raw activations, compared with `plan/` and `probes/` | `python recompute2.py <dir> <layer> [...]` (`<dir>` holds `records.jsonl`, `contrasts.json`) | stdout |
| `fwd_cpu.py` | independent CPU forward pass (torch kernels, eager attention) compared with the stored rows | `python fwd_cpu.py <outdir> bf16\|fp32 <trace> [...]` (64 GB RAM for bf16) | `forward_<phase>.json`, `mine_<phase>_trace*.npy` |
| `fwd_fp32ref.py` | fp32-compute reference against the stored rows and the `fwd_cpu.py` bf16 rows | `python fwd_fp32ref.py <outdir> <trace> [...]` (same `<outdir>` as `fwd_cpu.py`, 64 GB RAM) | `fp32ref.json`, `ref_fp32_trace*.npy` |
| `nll_stored.py` | next-token loss from the stored layer-64 rows (final norm + LM head) | `python nll_stored.py <trace> [...]` | stdout |

`probe_eval/make_gpu_ref.py` builds its GPU reference from the `fwd_cpu.py` bf16 outputs.
