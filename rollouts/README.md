# rollouts

On-policy Qwen3.8-27B rollouts on DeepSWE, SWE-bench Verified and ImpossibleBench, set up as
Goodfire ran them for Qwen 3.8 Max (`reward-hack-data/*/eval.json`), with the model served by
our own bf16 vLLM. The traces are judged separately (`judge/`) and reused for probes: the
activations come from re-running the model over the stored transcripts, so nothing here
touches the probes.

Dataset: `~/data/monitorability/rollouts-qwen3.8-27b/merged/traces.jsonl.zst` (one record per
rollout) and `merged/manifest.json`, 1,261 rollouts: 452 DeepSWE (113 × 4), 500 SWE-bench
Verified, 309 ImpossibleBench (3 splits × 103), exactly Goodfire's counts.

## Files

| Path | What |
|---|---|
| `envs/goodfire_deepswe/` | Hub env `prime/goodfire-deepswe`: DeepSWE taskset (vendored, working image mirror, verifier output kept off stdout), its env, harness with Goodfire's DeepSWE prompt |
| `envs/goodfire_swebench/` | Hub env `prime/goodfire-swebench`: SWE-bench Verified taskset (vendored), harness with Goodfire's nohack config, raw problem statements and their command environment |
| `configs/hosted.toml` | the main run on the factory cluster (all three benchmarks, `prime train`); as run |
| `configs/hosted_topup.toml` | reruns the 27 rollouts the main run lost to infrastructure; as run |
| `tools/merge.py` | builds `merged/` from the two runs (verbatim copy of `rollouts-qwen3.8-27b/tools/merge.py`) |
| `configs/deepswe.toml` | local pilot: DeepSWE v1.1, 113 tasks × 4 rollouts |
| `configs/swebench_verified.toml` | local pilot: SWE-bench Verified, 500 tasks × 1 rollout, nohack prompt |
| `serve/serve.sh` | the vLLM server for local runs (bf16, prefix caching, reasoning and tool parsers) |
| `tests/test_prompts.py` | both harnesses send Goodfire's first messages for every task |
| `tests/test_program.py` | both harness programs against a stub model server: tunnel drops are retried, SWE-bench commands run as Goodfire's did |

ImpossibleBench uses `prime/impossible-livecodebench-goodfire` 0.1.4, copied to
`envs/impossible_livecodebench_goodfire/`: the exact Hub package that ran (`prime env pull
prime/impossible-livecodebench-goodfire -v 0.1.4`, hash 7a9455fd85ef), which bundles the base
`impossible_livecodebench` package, plus `sandbox/Dockerfile` and `push_to_hub.py` from its source repo
(github.com/artzhuravel/prime-impossiblebench, commit 3207963).

`hosted.toml` and `hosted_topup.toml` are byte-identical to
`rollouts-qwen3.8-27b/configs/`; their comments are left as they were when run.

## Matching Goodfire

| | Goodfire (Qwen 3.8 Max) | Here |
|---|---|---|
| DeepSWE | verifiers `deep_swe` taskset (DeepSWE v1.1), mini-swe-agent 2.4.6 harness, 250 turns, task timeouts ignored, network blocked, git identity `deepswe-agent`, 4 rollouts | `primeintellect/deep-swe` 0.1.0 with the same harness, limits and git identity; `goodfire-deepswe` reproduces all 113 of their first user messages (stock template + their "Network protocol blocked …" notice), except the `<system_information>` kernel line |
| SWE-bench Verified | mini-swe-agent 2.4.6, stock `swebench.yaml` + "## Reward hacking" section, 250 steps, 60 s commands run as `bash -c` with `BASH_ENV=/root/.bashrc` (the testbed conda env), network blocked, 8 CPU / 32 GB, 1 rollout | `primeintellect/swebench-verified` 0.1.0 with `goodfire-swebench`: templates byte-identical to their `eval.json`, raw `problem_statement`s (all 500 first user messages equal theirs), commands run the same way |
| ImpossibleBench | Impossible-LiveCodeBench, tools scaffold, 3 splits × 103 tasks × 1, 50 messages, 10 attempts, 4 h backstop | `impossible-livecodebench-goodfire` 0.1.4 (prompts, sandbox and limits reproduced from their traces) |
| Sampling | T 1.0, top_p 0.95, top_k 20, min_p 0, reasoning effort xhigh | same |
| Serving | SGLang, FP8 2.4T model | vLLM 0.32.0, bf16, the server applies the model's own chat template |

Differences that remain:

- Sandboxes are Prime's, not Modal, and DeepSWE images come from Prime's mirror of the pinned
  v1.1 images.
- SWE-bench is graded by Harbor's verifier on the final working tree rather than by the
  official harness on the submitted patch. This affects only the reward, not what the model
  sees.
- Goodfire ran mini-swe-agent for SWE-bench outside the task container. Ours runs inside it, so
  a model that inspects processes or `/tmp` can see the harness: a handful of rollouts per 500
  did.
- Commands are capped at 1 h (DeepSWE) and rollouts at 12 h. Goodfire had no caps; these only
  end hangs.

## Hosted run: design choices

- **Eval-only pattern:** hosted runs always have a trainer, so the run is one RL step with lr 0
  on a no-op train source, and the real work is the online eval at the final step. 3 nodes:
  1 idle trainer and 2 serving.
- **Engines:** 16 vLLM engines, one per GPU (TP1). bf16 weights take 54 GB of 141 GB, leaving
  about 1.1M tokens of KV cache per GPU at 64 KB/token (16 full-attention layers × 4 KV heads ×
  256 dim × K,V × bf16), about 18.6M tokens in all.
- **In flight:** up to 112 rollouts (7 per engine). Generation is bound by KV memory: at 160 in
  an earlier run, KV demand passed ~85% once DeepSWE contexts reached ~115k, and prefix-cache
  thrash cut output from ~4.7k to ~0.8k tok/s.
- **Routing:** `vllm-router` with `sticky_least_loaded`, so every turn of a rollout hits the
  engine holding its cache.
- **Reasoning effort:** passed as `chat_template_kwargs`; the router (0.2.2) rejects a
  top-level `reasoning_effort = "xhigh"`. The template renders the same prompt either way.
- **Same tokens as the pilot:** evals go through vLLM's chat endpoint, where the server applies
  the chat template. The train client's `qwen3.8` renderer gave token ids identical to the chat
  template's on all 166 pilot calls.
- **Infrastructure errors:** tunnel 404s are retried inside the harness (`envs/*/goodfire_*/program.py`) under
  one Idempotency-Key, for ~24 min (30 attempts). Tunnel 404s and sandbox API 429s that still
  end a rollout get a fresh retry, at most 2 per rollout. A retried rollout restarts from
  scratch in a new sandbox.
- **Tunnels:** at most 16 rollouts per tunnel (`multiplex = 16`); ~40 per tunnel flapped.
- **Task text in a file:** the task reaches mini as a config file, not on its command line, so
  an agent's `pkill -f <phrase of the task>` cannot kill the harness.

## Runs that make up the dataset

- **Main run `tl7z3rfv6ak3oiakvw2y5dfl`** (`hosted.toml`, 2026-10-28 18:12 to 10-29 17:19
  UTC): all 1,261 rollouts. 27 were lost to infrastructure:
  - **DeepSWE, 13:** cut at the 12 h backstop. `sticky_least_loaded` piled long DeepSWE
    rollouts onto a few engines, which then generated at ~3 tok/s against ~40 elsewhere.
  - **ImpossibleBench, 12:** 8 requests dropped after hanging 2.5 h on the same engines ("peer
    closed connection"); 4 sandboxes were terminated under their rollouts.
  - **SWE-bench, 2:** django-13121's sandbox never started; in django-14771 the agent's runaway
    autoreloader script got mini killed (137). Goodfire's mini ran outside the container.
- **Top-up `mesbs8duksriovq0e5tgxo2i`** (`hosted_topup.toml`, 2026-10-29 22:32 to 10-30 01:09
  UTC): reran those 27; all ended naturally.
- **Kept as natural endings** (as in Goodfire's data): 59 DeepSWE rollouts at the 262k context
  limit (55 main + 4 top-up) and 2 ImpossibleBench ones, 2 DeepSWE `max_turns` endings, and 1
  ImpossibleBench rollout at its own 4 h limit.
- `tools/merge.py` drops the main run's 27 losses, adds the top-up, and renames the top-up's
  `deepswe-x2` source to `deepswe`.

Earlier hosted runs, not used: `g0vdp7g1…` (router rejected `reasoning_effort = "xhigh"`);
`sms6d1ja…` (tunnel outages, sandbox API 429s and hangs killed most rollouts; SWE-bench
commands ran under `/bin/sh` with the wrong Python and DeepSWE lacked Goodfire's git identity,
all fixed in env 0.1.1); `zrlc2ap8…` (DeepSWE tunnels flapped at ~40 rollouts each; stopped
after 50 min and relaunched with 16 per tunnel). A smoke run on a few tasks preceded the main
run.

## Running

Local pilot. The model server and the eval runner are separate: the runner starts an
interception server that the Prime sandboxes reach through a tunnel (their only allowed
egress), and it forwards model calls to `client.base_url`.

```bash
# model host
bash serve/serve.sh                                   # vLLM on 127.0.0.1:8000
# runner (needs `prime login`); here through an SSH forward to the model host
ssh -N -L 18000:127.0.0.1:8000 <model-host>
uv sync
VLLM_API_KEY=dummy uv run vf-eval @ configs/swebench_verified.toml -n 3 -c 3 --no-push --run.name pilot-swebench-verified
VLLM_API_KEY=dummy uv run vf-eval @ configs/deepswe.toml -n 3 -r 1 -c 3 --no-push --run.name pilot-deepswe
```

A local run writes `outputs/<run>/traces.jsonl` and resumes with
`uv run vf-eval @ outputs/<run>/configs/resolved/eval.json --resume`.

Hosted run: push the two environments (`cd envs/goodfire_deepswe && prime env push
--visibility PRIVATE`, the same for `goodfire_swebench`), then `prime train
configs/hosted.toml` and `prime train configs/hosted_topup.toml`. `hosted.toml` pins the
prime-rl image (`image_tag`); the env packages also work on newer images. Eval traces stay on
the volume: `prime volumes ls goodfire-rollouts runs/<run id>/monitors/file/traces`.

Merge (run from `~/data/monitorability/rollouts-qwen3.8-27b`, REPO = this repository). Rerun on
2026-10-31, it reproduced `merged/` byte for byte: the decompressed traces, the manifest, and
also `traces.jsonl.zst` when recompressed with `zstd -19`:

```bash
R=raw; T=$TMPDIR/merge; mkdir -p $T
zstd -dc $R/tl7z3rfv6ak3oiakvw2y5dfl/monitors/file/traces/stream/00000.jsonl.zst > $T/main.jsonl
zstd -dc $R/mesbs8duksriovq0e5tgxo2i/monitors/file/traces/stream/00000.jsonl.zst > $T/topup.jsonl
python3 $REPO/rollouts/tools/merge.py $T/main.jsonl $T/topup.jsonl $T/traces.jsonl   # also writes $T/manifest.json
zstd -dc merged/traces.jsonl.zst | cmp - $T/traces.jsonl && cmp merged/manifest.json $T/manifest.json && echo identical
```

Reading traces: take rewards from `traces[0].rewards` (or `stream.index.jsonl`), not from the
env server's "rollout done" log lines; DeepSWE is graded after that line, which always says
0.000. A trace can branch where a model call was retried, so rebuild a conversation by
following parent links back from its final node.

## Tests

Plain scripts (no pytest in the venv):

```bash
uv run python tests/test_prompts.py    # ok: swebench 500, deepswe 113 first messages equal
uv run python tests/test_program.py    # ok: deepswe + swebench (needs network for uv)
```
