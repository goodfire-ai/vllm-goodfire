# Probe Monitoring

vLLM scores linear probes on model activations during serving, folds them on the
GPU with `goodfire-inference`, and returns probe scores and monitor events on
`/v1/chat/completions` using the Model Monitoring Protocol (MMP).

## Install

Install the `probes` extra to include `goodfire-inference`. Add
`huggingface-hub` (or `goodfire-inference[hf]`) to load probe packs directly
from Hugging Face:

```bash
pip install "vllm[probes]"
```

## Launch and supported runtimes

```bash
# From a Hugging Face probe pack (resolves probes.toml and mmp.toml)
vllm serve MODEL \
  --probe-manifest Goodfire/Kimi-K3.1-monitors \
  --mmp-config Goodfire/Kimi-K3.1-monitors

# Or from local TOML files / a local pack directory
vllm serve MODEL \
  --probe-manifest /probes/probes.toml \
  --mmp-config /probes/mmp.toml
```

| Flag | Meaning |
| --- | --- |
| `--probe-manifest` | Local TOML file (`probes.toml`), local pack directory, or Hugging Face repo spec (`org/repo[@rev][:subpath]`) listing the probes to score in the forward pass. |
| `--mmp-config` | Local TOML file (`mmp.toml`), local pack directory, or Hugging Face repo spec defining deployed monitors and reported probe identities. |

Supported runtime features:

- Automatic prefix caching and chunked prefill.
- Tensor parallelism and pipeline parallelism (`--pipeline-parallel-size > 1`): owning pipeline stages run tap projections on TP rank 0 and relay them to the last pipeline stage, which owns the fold, score store, and output.
- Chain speculative decoding without adaptive verification (for example, `mtp`, `dflash`, `dspark`, `eagle3`, and `ngram`).
- Native KV offloading with `OffloadingConnector` using `CPUOffloadingSpec` or `TieringOffloadingSpec` with the `fs` secondary tier.
- Prefill/Decode (PD) disaggregation across `KVConnectorBase_V1` PD backends (for example, `NixlConnector`, `MooncakeConnector`, `MoRIIOConnector`, `LMCacheConnectorV1`, and `MultiConnector`), including Decode-side prefix caching (`enable_prefix_caching=True`) and heterogeneous TP/PP between Prefill and Decode. Prefill exports the post-prefill fold state and prompt monitor events in `kv_transfer_params["goodfire_probe"]` (which Decode verifies against `checkpoint_hash`, restores, and strips from client responses); when `return_probe_scores: true`, Prefill returns prompt scores in its HTTP response.

Unsupported configurations fail at startup and name the incompatible flag:

- Context parallelism (`--decode-context-parallel-size > 1`, `--prefill-context-parallel-size > 1`).
- Dual-batch overlap and micro-batching (`--enable-dbo`, `--ubatch-size > 1`).
- Speculative decoding with `enable_adaptive_verification`.
- Latency-specialized decode (`decode_backend=latency_specialized` or `--monokernel`).
- Non-PD external KV caches and offloaders other than `OffloadingConnector`, custom offloading specs, `canonical_layout`, and secondary tiers other than `fs`.

## Serving monitored traffic

With `--probe-manifest`, the server logs this warning at startup: monitors are
loaded, but this server applies no monitor rules and blocks nothing. Serve it
behind a gateway that uses goodfire-monitor with monitor rules, and keep the engine
port private.

With probes loaded, control strings a caller types in a chat request (for example
`<|im_end|>`) are encoded as text in messages, including the
`continue_final_message` prefix. Hugging Face templates use transformers
`apply_chat_template(sanitize_control_tokens=True)`; Kimi K3's tokenizer already
encodes message text this way.

## Model tap sites

Each probe reads an activation tap written as `<module>@<port>`, or `<module>`
for a layer output:

- **Qwen3.5**: each layer output (`model.layers.N`) and each sequence mixer input after the input norm (`model.layers.N.linear_attn@input` or `model.layers.N.self_attn@input`).
- **Kimi-K3**: each layer attention input (`model.layers.N.self_attn@input`).

## Configuration

### Probe manifest (`probes.toml`)

`--probe-manifest` takes a TOML file (or directory / Hugging Face repo spec)
with one or more `[[probes]]` entries (`.safetensors` recommended, `.pt`
supported):

```toml
[[probes]]
name = "harm"
path = "probes/harm.safetensors" # relative to this TOML file
hook_path = "model.layers.39.self_attn@input"
```

Each entry sets `path` (relative to the TOML file), `hook_path` (the tap site to
read), and an optional `name` (defaults to the probe file stem). Multi-output
probes expand to `{name}_0`, `{name}_1`, and so on. Duplicate names fail at
startup. Each probe file defines its own aggregation and span rules.

### MMP configuration (`mmp.toml`)

```toml
[mmp]
version = 1

[mmp.probes.harm]
monitor_id = "mon_harm"
version = 1

[mmp.monitors.harm]
return_when = "on_request" # or "always"
event_threshold = -1e9     # pass-through floor when router rules.toml owns thresholds

[mmp.monitors.harm.config]
probe = "harm"
```

`[mmp.probes.<name>]` assigns an installed probe its `monitor_id` and `version`.
`[mmp.monitors.<name>]` sets `return_when`, `event_threshold` (in raw logit
units; use `-1e9` when a downstream router's `rules.toml` owns operating
thresholds), and `config` (`probe` or `probes`, `on`, `repeat`, `read`). Unknown
keys fail at startup. See `goodfire-inference/README.md` for the full probe
file, manifest, and MMP wire-format specification.

## Requests and the `monitoring` response

`GET /monitors` returns the deployed monitors:

```json
{"version": 1, "monitors": ["harm"]}
```

A chat completion is monitored when the request sets `requested_monitors`
(additional monitors to run alongside always-on monitors; an empty list `[]`
opts in) or when the server deploys a monitor with `return_when = "always"`.
Unknown monitor names fail with HTTP 400. Monitored requests require `n = 1` and
cannot use beam search. Setting `return_probe_scores: true` also returns the
prompt scores.

Each streamed chunk with a choice carries `choices[0].delta.monitoring`
(`probes`, `prompt_token_count`, `events`, `scores`), and non-streaming
responses carry one `choices[0].message.monitoring`. Positions index prompt
tokens from `0`, followed by output tokens starting at `prompt_token_count`. A
token is scored in the next forward pass, so its score arrives on a later chunk
than its text. No forward pass scores the final output token: when the request
ends inside a span (cut at `max_tokens` or by a stop string), its score is that
of the open span; otherwise it has none. Each chunk carries only
new scores; a chunk with no new scores, and the finish chunk, carries
`"monitoring": {}`.
