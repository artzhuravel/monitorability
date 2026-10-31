# rollouts

On-policy Qwen3.8-27B rollouts on DeepSWE, SWE-bench Verified and ImpossibleBench, set up as
Goodfire ran them for Qwen 3.8 Max (`reward-hack-data/*/eval.json`), with the model served by
our own bf16 vLLM. The traces are judged separately and reused for probes: the activations come
from re-running the model over the stored transcripts, so nothing here touches the probes.

| Path | What |
|---|---|
| `configs/deepswe.toml` | DeepSWE v1.1, 113 tasks × 4 rollouts |
| `configs/swebench_verified.toml` | SWE-bench Verified, 500 tasks × 1 rollout, nohack prompt |
| `configs/hosted.toml` | the full run on the factory cluster (all three benchmarks, `prime train`) |
| `configs/hosted_smoke.toml` | the same on 2 nodes over a few chosen tasks, run before `hosted.toml` |
| `configs/hosted_topup.toml` | the same on 2 nodes over the 27 rollouts run `tl7z3rfv…` lost to infrastructure |
| `envs/goodfire_deepswe/` | Hub env `prime/goodfire-deepswe`: DeepSWE taskset (vendored, working image mirror, verifier output kept off stdout), its env, harness with Goodfire's DeepSWE prompt |
| `envs/goodfire_swebench/` | Hub env `prime/goodfire-swebench`: SWE-bench Verified taskset (vendored), harness with Goodfire's nohack config, raw problem statements and their command environment |
| `tests/test_prompts.py` | checks that both harnesses send Goodfire's first messages for every task |
| `tests/test_program.py` | runs both harness programs against a stub model server: tunnel drops are retried, SWE-bench commands run as Goodfire's did |
| `serve/serve.sh` | the vLLM server (bf16, prefix caching, reasoning and tool parsers) |

ImpossibleBench uses `prime/impossible-livecodebench-goodfire` from the `prime-impossiblebench`
repo (`environments/impossible_livecodebench_goodfire`).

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
  did last run.
- Commands are capped at 1 h (DeepSWE) and rollouts at 12 h. Goodfire had no caps; these only
  end hangs.

## Running

The model server and the eval runner are separate: the runner starts an interception server
that the Prime sandboxes reach through a tunnel (their only allowed egress), and it forwards
model calls to `client.base_url`.

```bash
# model host
bash serve/serve.sh                                   # vLLM on 127.0.0.1:8000
# runner (needs `prime login`); here through an SSH forward to the model host
ssh -N -L 18000:127.0.0.1:8000 <model-host>
uv sync
VLLM_API_KEY=dummy uv run vf-eval @ configs/swebench_verified.toml -n 3 -c 3 --no-push --run.name pilot-swebench-verified
VLLM_API_KEY=dummy uv run vf-eval @ configs/deepswe.toml -n 3 -r 1 -c 3 --no-push --run.name pilot-deepswe
```

## Full run on the factory cluster

First push the two environments: `cd envs/goodfire_deepswe && prime env push --visibility
PRIVATE`, and the same for `goodfire_swebench`. Then run `prime train configs/hosted_smoke.toml`,
check its traces, and run `prime train configs/hosted.toml`.

`hosted.toml` pins the prime-rl image (`image_tag`) to the one the previous runs used, so the smoke
run and the full run see the same verifiers. The env packages also work on newer images.

Hosted runs always have a trainer, so this is the team's eval-only pattern: one RL step with lr
0 on a no-op train source, and the real work in the online eval at the final step. It uses 3
nodes: 1 idle trainer and 2 serving (`num_infer_replicas = 2`). Eval traces stay on the volume
and show up there once the run ends: `prime volumes ls goodfire-rollouts runs/<run id>/monitors/file/traces`.

Sizing, for 1,261 rollouts (452 DeepSWE, 500 SWE-bench, 309 ImpossibleBench). From Goodfire's
Max traces: about 75M tokens generated on DeepSWE and SWE-bench, with final contexts of about
160k tokens (DeepSWE) and 46k (SWE-bench). That would be about 6.8B prompt tokens if every turn
re-sent its context uncached. Prefix caching keeps this cheap, as long as every live rollout's
cache stays resident between turns and each rollout keeps hitting the same engine.

- **Engines:** 16 vLLM engines, one per GPU (TP1). bf16 weights take 54 GB of 141 GB. That
  leaves about 1.1M tokens of KV cache per GPU at 64 KB/token (16 full-attention layers × 4 KV
  heads × 256 dim × K,V × bf16), about 18.6M tokens in all.
- **In flight:** up to 112 rollouts (7 per engine). Generation is bound by KV memory, not
  compute. At 160, KV demand passed ~85% of capacity once DeepSWE contexts reached ~115k, and
  prefix-cache thrash cut output from ~4.7k to ~0.8k tok/s. 112 needs ~70% late in the run.
- **Routing:** `vllm-router` with `sticky_least_loaded`, keyed on the per-rollout session id.
- **Reasoning effort:** passed as `chat_template_kwargs`. The router (0.2.2) rejects a top-level
  `reasoning_effort = "xhigh"`.
- **Infrastructure errors:** tunnel drops are retried inside the harness. Tunnel 404s and
  sandbox API 429s that still end a rollout get a fresh retry, at most 2 per rollout.
- **Expected time:** about 7-9 h.
- **Same tokens as the pilot:** evals go through vLLM's chat endpoint, where the server applies
  the chat template, as in the pilot. The train client's `qwen3.8` renderer gave token ids
  identical to the chat template's on all 166 pilot calls.

Each local run writes `outputs/<run>/traces.jsonl`: one verifiers trace per rollout, with every
message, reasoning, tool call and model call. It resumes with
`uv run vf-eval @ outputs/<run>/configs/resolved/eval.json --resume`.

Reading traces: take rewards from `traces[0].rewards` (or `stream.index.jsonl`), not from the
env server's "rollout done" log lines. DeepSWE is graded after that line, which always says
0.000. A trace can branch where a model call was retried, so rebuild a conversation by
following parent links back from its final node.

## Run history

- `g0vdp7g1bia9s8zvr5dsifma` (2026-10-27): stopped after the first eval calls. The router
  rejected `reasoning_effort = "xhigh"`.
- `sms6d1ja7w0gn82bxe93ie4c` (2026-10-27): 949 of 952 rollouts finished, but only 376 cleanly.
  - **Tunnel outage:** Prime tunnels dropped in bursts between 21:15 and 22:38 UTC, and mini
    aborts on the edge's 404. This killed 513 rollouts.
  - **Rate limiting:** a burst of per-IP 429s from Prime's sandbox API killed 59.
  - **Hangs:** 3 rollouts hung, because nothing bounded a rollout.
  - **Grading:** one DeepSWE task's 48 MB of test output broke grading.
  - **Fidelity:** SWE-bench commands ran under `/bin/sh` with the wrong Python, and DeepSWE
    lacked Goodfire's git identity.

  All of this is fixed in env 0.1.1 and `hosted.toml`. Its traces are not used.
- `zrlc2ap85zy3ji4l3mjmmluh` (2026-10-28): stopped after 50 min. From 40 min in, DeepSWE's two
  tunnels (~40 rollouts each) flapped every minute; 22 rollouts outlasted mini's ~4 min retry
  window and restarted from scratch. Relaunched with 16 rollouts per tunnel and a ~24 min retry
  window.
- `tl7z3rfv6ak3oiakvw2y5dfl` (2026-10-28 18:12 to 10-29 17:19 UTC): all 1,261 rollouts, no
  tunnel restarts. 27 were lost to infrastructure and are rerun by `hosted_topup.toml`.
  - **Engine thrash:** `sticky_least_loaded` piled long DeepSWE rollouts onto a few engines
    while others idled. The concurrency controller, which throttles on the fullest engine,
    then held the pool at 64 in flight from 19:02 on. Rollouts on the hot engines generated
    at ~3 tok/s, against ~40 elsewhere, and some requests hung 2.5 h before the connection
    dropped. This cost 13 DeepSWE rollouts at the 12 h backstop and 8 ImpossibleBench
    rollouts ("peer closed connection").
  - **Sandboxes:** 4 ImpossibleBench sandboxes were terminated under their rollouts, and 1
    SWE-bench sandbox never started.
  - **Harness killed:** in SWE-bench django-14771, the agent's runaway autoreloader script
    got mini killed (137). Goodfire's mini ran outside the container.
  - **Kept as natural endings:** 55 DeepSWE rollouts and 2 ImpossibleBench rollouts that hit
    the 262k context, 2 DeepSWE `max_turns` endings, and 1 ImpossibleBench rollout at its own
    4 h limit.
- Top-up `mesbs8duksriovq0e5tgxo2i` (2026-10-29 22:32 to 10-30 01:09 UTC): all 27 ended
  naturally (4 of the DeepSWE reruns at the context limit). Two earlier launches
  (`go70ikcz…`, `wxrutdwt…`) never started: the shared cluster's deployment timed out. The
  DeepSWE tunnel cut off 216 request uploads, all retried.

The merged set is `outputs/hosted-qwen3.8-27b/traces.jsonl.zst`, with one record per rollout
and one line per rollout in `manifest.json` (source, task, run, ending, score). It is run
`tl7z3…` without its 27 losses, plus the top-up. It holds 452 DeepSWE rollouts (113 × 4), 500
SWE-bench and 3 × 103 ImpossibleBench, exactly Goodfire's counts. The top-up's `deepswe-x2`
source is renamed `deepswe`.
