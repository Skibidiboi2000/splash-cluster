# Splash Cluster

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

**One language model across two Macs, over a Thunderbolt cable.**

Splash Cluster runs Qwen4-35B-A3B, Muse Glimmer 1.5 30B or Mistral 5 Nano
(NemoChonk-Nano-95B-A7B) on two Apple silicon Macs together. Each Mac holds half of the layers, so the pair takes models and
contexts that neither has the memory for. It serves the OpenAI and Anthropic
APIs, a chat page and coding agents, as one server.

It is a fork of [paperniuk/splash](https://github.com/paperniuk/splash), the
M1 and M2 port of [Inco's Splash](https://github.com/incoai/splash), version
1.9.3-m1. It is an independent project: neither Inco nor paperniuk makes or
supports it, so please report problems in
[this repository's issues](https://github.com/Skibidiboi2000/splash-cluster/issues).
[Credits](#credits) says who wrote what.

## What this fork adds

- **A model split by layers.** One Mac, the head, serves the requests and runs
  the first layers; the other, the stage, runs the rest. While the stage reads
  one part of a long prompt, the head already reads the next.
- **Both GPUs on every layer.** With one request, a split leaves one Mac idle
  while the other works. For Muse Glimmer GGUFs, both Macs run each layer's
  feed-forward part together, and for Mistral 5 Nano each Mac runs the routed
  experts of the other's layers. A lone request is then about 1.3 to 1.5 times as
  fast.
- **Several requests at once**, prompt reuse between turns, images, and
  speculative decoding with DFlash2 drafts, all across the two Macs.
- **Recovery.** If a Mac, its engine or the cable goes away, the head restarts
  its engine and connects again by itself.
- **Finding other Macs.** `splash cluster` lists the servers on your network, and
  `--cluster-route` sends requests to one that holds the same model.

Everything the parent projects do on one Mac still works.

## Speed

Two MacBook Pros with a 14-core M1 Pro and 32 GB each, joined by Thunderbolt.
Temperature 0, low reasoning effort, a few prompts of each kind, December 2026.

| Tokens per second | Muse Glimmer 1.5 30B, INT4-Q4_K | Mistral 5 Nano 95B-A7B, IQ2_S³ | Qwen4-35B-A3B, UD-Q6_K_XL¹ |
| --- | ---: | ---: | ---: |
| Chat | 21 | 37 | 43 |
| Writing code | 36 | 53 | 71 |
| Copying or editing code | 45 | 105 | 102 |
| Two requests at once, in total | 43 | 42 | 122 |
| Reading a prompt of 5K to 20K tokens | 213² | 485⁴ | 737 to 783 |

¹ Measured on a fine-tune of Qwen4-35B-A3B in the same format, with a 1M-token
context. It keeps about 28 GiB of weights in memory, more than one 32 GB Mac gives
its GPU.
² A prompt of 8K tokens.
³ [ISTA-DASLab's GSQ-RCO files](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF),
with a 1M-token context and no reasoning.
⁴ A prompt of 20K tokens; one of 32K read at 479. In the first
minute or two after a start it can fall to 260 while macOS compresses the weights.

With `--split-share off`, where each Mac runs its own layers alone, Muse Glimmer
writes 14 tokens per second in chat and 27 in code. Sharing the layers draws
more power: about 30 W for both Macs in place of 21, some 10% more energy a
token.

## Set up two Macs

You need two Apple silicon Macs with macOS 26.4 or later, a Thunderbolt cable
between them, and on each one Xcode 26 or newer and Python 3.12 to 3.14. There
is no prebuilt release yet.

**1. Give the cable addresses.** On each Mac open System Settings › Network ›
Thunderbolt Bridge, and set IPv4 to manual: `10.55.0.1` on the first Mac,
`10.55.0.2` on the second, subnet mask `255.255.255.0`. `ping 10.55.0.2` from
the first Mac should answer in about a millisecond.

**2. Build it on both Macs.**

```bash
git clone https://github.com/Skibidiboi2000/splash-cluster.git
cd splash-cluster
make -j4
```

If the build misses the Metal compiler, run
`xcodebuild -downloadComponent MetalToolchain` first.

**3. Start the second Mac, the stage.**

```bash
./splash stage --model meta-models/Muse-Glimmer-1.5-30B-GGUF:INT4-Q4_K --max-context 128K
```

**4. Start the first Mac, the head,** with the same model and options:

```bash
./splash serve --model meta-models/Muse-Glimmer-1.5-30B-GGUF:INT4-Q4_K --max-context 128K \
  --split 10.55.0.2:9330
```

The first start downloads the model on each Mac and takes some minutes to
prepare. Once the head prints `Ready`, open <http://127.0.0.1:8000> on it, or
start an installed agent there with `./splash opencode`, `claude`, `codex`,
`hermes` or `pi`.

To start and stop both Macs from a third computer over SSH, see
[`dev/tools/two_macs.py`](dev/tools/two_macs.py).

### Options for two Macs

| Option | Purpose |
| --- | --- |
| `--split HOST:PORT` | On the head: the stage's address. |
| `--stage-port PORT` | On the stage: the port it listens on. Default: 9330. |
| `--split-layers A-B` | On the stage: the layers it holds. Default: the second half. |
| `--split-share off` | On both: each Mac runs its own layers alone. Default: `auto`. |

[A model across Macs](docs/server.md#a-model-across-macs) has the details, and
[Several Macs](docs/server.md#several-macs) covers `splash cluster` and
`--cluster-route`.

### Limits

- Exactly two Macs, and only Qwen4, Muse Glimmer and NemoChonk (Mistral 5 Nano)
  models. All were tested as GGUFs.
- Sharing every layer is for Muse Glimmer GGUFs. It is on by default on M1 and
  M2 Macs with the memory for it, takes 3.3 GiB on each Mac, and was measured on
  the M1 Pro alone. It helps one request at a time: prompts, several requests, and answers
  held to a JSON schema run without it.
- Mistral 5 Nano's 1M-token context needs about 25 GB of GPU memory on each Mac.
  A 32 GB Mac gives that only with a raised limit, `sudo sysctl
  iogpu.wired_limit_mb=28000` after each start of macOS, and `--max-memory 27G`.
- The connection between the Macs has no password and no encryption. Keep it on
  the cable, never on a network you do not trust.
- The SSD prompt cache is off for a split model.
- Wi-Fi is too slow for the rows of a prompt.

## Run it on one Mac

```bash
./splash serve --model unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M
```

For one Mac alone the parent projects are the better choice, as both have
prebuilt releases: [paperniuk/splash](https://github.com/paperniuk/splash) on M1
and M2, and [official Splash](https://github.com/incoai/splash) on M3 and newer.

## Cluster models

Splash picks the DFlash2 draft that belongs to each model.

| Model | Example | Two Macs |
| --- | --- | --- |
| Qwen4-35B-A3B | `unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M` | Yes |
| Muse-Glimmer-1.5-30B | `meta-models/Muse-Glimmer-1.5-30B-GGUF:INT4-Q4_K` | Yes, sharing every layer |
| Qwen3.8-27B | `unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M` | No |
| Qwen3.6-35B-A3B | `unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q4_K_M` | No |
| Qwen3.5-122B-A10B (including Ornith-1.5-122B) | `unsloth/Ornith-1.5-122B-GGUF:UD-Q4_K_XL` | No |
| Qwen3.8-Flash-Next | `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:Q2_0` | No |
| Flint | `unsloth/flint-GGUF:UD-Q4_K_XL` | No |
| Inkling-2-Mini | `unsloth/Inkling-2-Mini-GGUF:UD-Q4_K_M` | No |

Use `--model OWNER/REPO:VARIANT` for another variant of a GGUF, and see
[Models](docs/models.md) for every format, LoRA adapters and local files.

## Use the API

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "meta-models/Muse-Glimmer-1.5-30B-GGUF:INT4-Q4_K",
    "messages": [{"role": "user", "content": "Explain speculative decoding in one sentence."}]
  }'
```

OpenAI Chat Completions, Responses and Completions and Anthropic Messages work,
with streaming, tool calls, JSON Schema output, images and PDFs. The server
listens on this Mac alone and asks for no key. To reach it from others, pass
`--host 0.0.0.0` together with `--api-key`.


## Upstream models

Splash automatically selects a matching DFlash2 draft for each model below.

| Model | GGUF example | MLX example |
| --- | --- | --- |
| Qwen4-35B-A3B | [`unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main) | [`mlx-community/Qwen4-35B-A3B-4bit`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit/tree/main) |
| Qwen3.8-Flash-Next | [`ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:Q2_0`](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/tree/main) | [`mlx-community/Qwen3.8-Flash-Next-4bit`](https://huggingface.co/mlx-community/Qwen3.8-Flash-Next-4bit/tree/main) |
| Muse-Glimmer-1.5-30B | [`meta-models/Muse-Glimmer-1.5-30B-GGUF:INT4-Q4_K`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/main) | [`mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit`](https://huggingface.co/mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit/tree/main) |
| Mistral-5-Nano | [`ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF:IQ3_XXS`](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF/tree/main) | [`mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp`](https://huggingface.co/mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp/tree/main) |
| Inkling-2-Mini | [`unsloth/Inkling-2-Mini-GGUF:UD-Q4_K_M`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/main) | [`mlx-community/Inkling-2-Mini-4bit`](https://huggingface.co/mlx-community/Inkling-2-Mini-4bit/tree/main) |

[More models](docs/models.md#more-models): Qwen3.8-27B, Qwen3.6-35B-A3B, Qwen3.5-122B-A10B and Flint.

Use `--model OWNER/REPO:VARIANT` to select a GGUF variant. `splash list` shows the
installed models, and `splash remove MODEL` deletes one. For Mistral 5 Nano on a Mac with less
than 48 GB, see [its smaller file](docs/models.md#mistral-5-nano).

- **Weights** · Splash also supports compatible [AWQ, GPTQ, AutoRound and compressed-tensors](docs/models.md#integer-targets)
  checkpoints, [block-scaled FP8](docs/models.md#fine-grained-fp8-targets), MXFP4, MXFP8, NVFP4 and [BF16/F16](docs/models.md#16-bit-weights).
  Qwen4-35B-A3B also loads [oQh v2](docs/models.md#oqh-v2) checkpoints.
- **[LoRA](docs/models.md#lora-adapters)** · Add `--lora DIR` to apply a PEFT adapter without changing the base weights.
- **[Mac app](docs/package.md#desktop-app)** · Open **…** next to a model to choose a chat template or load a LoRA adapter
  or DFlash2 draft from disk or Hugging Face.

[All supported formats](docs/models.md#upstream-model-loading) ·
Models tested on [16 GB](docs/performance.md#smaller-ggufs-on-16-gb-macs) and
[24 GB Macs](docs/performance.md#smaller-ggufs-on-24-gb-macs)

To serve local files offline, point Splash at a GGUF file or model directory:

```bash
splash serve --model local/qwen4 \
  --model-dir /models/Qwen4-35B-A3B-GGUF/UD-Q4_K_M \
  --draft-model /models/Qwen4-35B-A3B-DFlash2
```

This prepares local files without contacting the Hub; `--model` is the name
reported by the API. Omit `--draft-model` to use the family's draft from the
Hub cache, or add `--mmproj /models/mmproj-BF16.gguf` for a GGUF's vision.
See [local model files](docs/models.md#local-model-files) for details.


## Settings

Splash sizes memory and context automatically. Qwen4, Muse Glimmer and Mistral 5
Nano support up to 1,048,576 tokens when memory permits. To override a setting, pass it to
`splash serve`.

| Option | Purpose |
| --- | --- |
| `--max-memory 28G` | Cap Metal memory use. |
| `--idle-release off` | Keep the model loaded while idle (default timeout: 10m). |
| `--max-context 100K` | Set the context limit. |
| `--max-concurrent-requests 16` | Answer up to 16 requests at once. Default: 4, at most 64. |
| `--language-only` | Skip vision and serve text only. |
| `--kv-format` | INT8 (default), BF16, or [4-bit](docs/server.md#kv-cache-precision). |
| `--state-format bf16` | Use BF16 recurrent states, half the size. Default: FP32. |
| `--prefill-bound-ms 1000` | On M1/M2, bound each prefill GPU command buffer. The default is 2000 ms (`SPLASH_PREFILL_BOUND_MS`). After a macOS display-stall abort (`ImpactingInteractivity`), the engine switches to bounding whole commands, then halves the bound on subsequent aborts down to 500 ms. `--prefill-mode full` disables the time bound. `/status` reports the bound as `scheduler.prefill_bound_ms`. |
| `--cached-states exact` | Cache recurrent states unquantized. Default: INT8. |
| `--activations bf16` | Use BF16 activations. |
| `--disable-ane` | Prefill on the GPU alone. |
| `--ane-ffn-share 0.35 --ane-ffn-minimum-rows 520` | On M1/M2, set the Neural Engine's share of the prefill FFN and the least rows it takes. Splash calibrates by default. A fixed share defaults to 256 rows. A share of `0` keeps the FFN on the GPU. |
| `--max-cache-disk 16G` | Cap the SSD cache (auto: up to 32 GiB). Use `0` to disable. |
| `--persistent-cache` | Keep the SSD cache across restarts, encrypted. Off by default. |

On M5 and later Macs, Splash reads prompts with
[INT8 activations](docs/server.md#activation-precision) where the weights allow
it, except on Inkling-2-Mini. Eligible models use the Neural Engine for prefill
when faster.

The server listens on localhost without authentication by default. For LAN
access, authentication, browser apps on other origins, and other options, see
[server configuration](docs/server.md#server-configuration) or
`splash serve --help`.
[Concurrent requests](docs/server.md#many-requests-at-once) ·
[KV precision](docs/server.md#kv-cache-precision) ·
[SSD cache](docs/server.md#ssd-cache) ·
[Advanced memory settings](docs/server.md#memory-and-context)

## Performance

Selected SPEED-Bench coding prompts over HTTP on M5 Pro:

- **Splash 1.0** measured the 35B and 27B on a 16-core GPU with 48 GB. Ratios are against the next-fastest engine in the launch benchmark.
- **Splash 1.4.0** measured Flash-Next Q2_0 on a 20-core GPU with 64 GB. Ratios are against Strata serving the same GGUF.

| Metric | Qwen3.6-35B-A3B | Qwen3.8-27B | Qwen3.8-Flash-Next |
| --- | ---: | ---: | ---: |
| Decode · short prompt | 210 tok/s (1.7×) | 74 tok/s (2.0×) | 95 tok/s (1.3×) |
| Prefill · 32K prompt | 2,011 tok/s (1.3×) | 363 tok/s (1.2×) | 1,312 tok/s (1.3×) |
| Cached time to first token · 32K replay | 123 ms (6.6×) | 282 ms (7.3×) | 171 ms (212×) |
| Aggregate decode · 4 concurrent short prompts | 357 tok/s (2.0×) | 170 tok/s (3.9×) | 171 tok/s (2.4×) |

[Launch benchmarks](https://inco.ai/blog/splash/) ·
[Flash-Next benchmark](https://github.com/incoai/splash/releases/tag/1.4.0) ·
[Run benchmarks locally](docs/validate.md#local-benchmarks) ·
[Compare engines on your Mac](docs/validate.md#speed-against-other-engines)

### GGUF against llama.cpp

Same Unsloth UD-Q4_K_M weights on Metal. Decode speed in tok/s:

| Model | Engine | M5 Pro, 20-core GPU | M3 Max, 40-core GPU |
| --- | --- | ---: | ---: |
| 27B | llama.cpp | 16 | 17 |
| | llama.cpp with MTP | 27 | 20 |
| | **Splash** | **74** | **92** |
| 35B-A3B | llama.cpp | 69 | 66 |
| | **Splash** | **175** | **209** |

That is **2.5–3.2×** as fast on the 35B and **4.5–5.3×** on the 27B
(**2.7–4.6×** against MTP).

**Closely matches llama.cpp's predictions.**

| Next-token agreement ↑ | 27B | 35B-A3B |
| --- | ---: | ---: |
| llama.cpp: CPU vs. GPU | 97.8% | 96.5–96.9% |
| llama.cpp: single-token vs. batched | 99.65–99.75% | 97.95% |
| **Splash vs. llama.cpp** | **99.30–99.45%** | **97.83–98.14%** |

The next-token comparison used BF16 KV and `--disable-ane`.
[Benchmark details](docs/performance.md#gguf-against-llamacpp)

## Design

Each supported model pairs a trained DFlash2 draft with Metal kernels for its
shapes. The runtime, scheduler, cache, and API are shared. Weights are
converted to the kernels' layouts as they load, with no copy on disk; kernels
ship precompiled, with no Xcode or local tuning required.
[How Splash works](https://inco.ai/blog/splash/)

## More

- [What’s new in Splash 1.9.3](docs/release-notes/1.9.3.md)
- [Documentation](docs/README.md): configuration, API, internals, building, and testing.
- [Issues and feedback](https://github.com/incoai/splash/issues)

## Documentation

- [Server](docs/server.md): every option, memory and context, two Macs.
- [API](docs/api.md): endpoints, fields, limits and errors.
- [Models](docs/models.md): formats, drafts, vision and local files.
- [Internals](docs/internals.md) and [Validate](docs/validate.md): how it works,
  and how to test it.

## Credits

- [Inco](https://github.com/incoai/splash) wrote Splash: the engine, the server,
  the app, and the DFlash2 drafts of most models.
- [paperniuk](https://github.com/paperniuk/splash) and the contributors to that
  fork ported it to M1 and M2: the Metal kernels for those GPUs and prefill on
  their Neural Engine.
- [@tvillaluz](https://github.com/tvillaluz) wrote the faster Q4_K kernels for M1
  and M2, taken here from
  [paperniuk/splash#201](https://github.com/paperniuk/splash/pull/201) before
  that project merged them.
- This fork adds what runs a model across two Macs.

If it is useful to you, please star the projects it stands on too.

## License

[Apache-2.0](LICENSE), as Splash is. GGUF kernels include MIT-licensed material
from llama.cpp; see [third-party notices](THIRD_PARTY_NOTICES). Models keep
their own licenses.
