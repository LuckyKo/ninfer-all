# HTTP serving

Start `ninfer-serve` with a [launch recipe](https://iamwavecut.github.io/ninfer-all/docs/recipes.html) for your model.
The default address is `http://127.0.0.1:8080`. [Check readiness](https://iamwavecut.github.io/ninfer-all/docs/server-endpoints.html#startup-readiness) before sending a request.
For [Mistral 5 Nano](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html), use `configs/nemochonk-nano-host.ini`. Enable `--vision` for image input. Requests can select low, high or max reasoning effort, call tools and, with `--structured-output`, ask for a JSON response format. Video is unavailable.
For [Dexter-1](https://iamwavecut.github.io/ninfer-all/docs/dexter.html#endpoints), use its WebSocket or step endpoint.

```bash
ninfer-serve --config configs/bonsai2.5-27b-mtp.ini
```

[Send a first request](https://iamwavecut.github.io/ninfer-all/#quick-start) · [Troubleshoot startup](https://iamwavecut.github.io/ninfer-all/docs/troubleshooting.html)

## Interfaces and server settings

| Reference | Use this page to |
|---|---|
| [Flash-Next expert cache](https://iamwavecut.github.io/ninfer-all/docs/flash-experts.html#the-expert-cache) | Limit expert slots on each GPU and interpret the startup memory report. |
| [Model routing and replicas](https://iamwavecut.github.io/ninfer-all/docs/routing.html) | Route requests to different models or run several copies of one model. |
| [Structured output](https://iamwavecut.github.io/ninfer-all/docs/structured-output.html) | Constrain JSON, match a schema or exclude words and scripts. |
| [Server endpoints](https://iamwavecut.github.io/ninfer-all/docs/server-endpoints.html) | Check readiness, inspect slots, monitor usage or suspend a model. |
| [OpenAI Chat Completions API](https://iamwavecut.github.io/ninfer-all/docs/chat-completions.html) | Send messages, use tools and control reasoning or token probabilities. |
| [Images and video](https://iamwavecut.github.io/ninfer-all/docs/media.html) | Submit media, allow remote URLs and control image reuse. |
| [Text completion and reranking](https://iamwavecut.github.io/ninfer-all/docs/completion.html) | Send a raw prompt, count tokens or rank documents. |
| [Typed decision API](https://iamwavecut.github.io/ninfer-all/docs/decisions.html) | Read probabilities for up to 255 choices per question, rotate and calibrate choices and limit the share that starts a reasoning pass. |
| [OpenAI Responses API](https://iamwavecut.github.io/ninfer-all/docs/responses.html) | Create a response, stream events and continue a conversation. |
| [Anthropic Messages API](https://iamwavecut.github.io/ninfer-all/docs/messages.html) | Pass messages and tools to the Anthropic endpoint. |
| [Grafts and adapters](https://iamwavecut.github.io/ninfer-all/docs/adapters.html) | Load a prompt prefix or set per-request LoRA scales, including [OpenUncensored edits](https://iamwavecut.github.io/ninfer-all/docs/adapters.html#openuncensored-direction-adapters). |
| [Server command reference](https://iamwavecut.github.io/ninfer-all/docs/server-options.html) | Set startup limits, storage, sampling and network options. |
| [Server logs](https://iamwavecut.github.io/ninfer-all/docs/request-logs.html) | Interpret startup memory, request timing and errors. |
| [Server context cache](https://iamwavecut.github.io/ninfer-all/docs/context-cache.html) | Select a cache tier and control prefix reuse. |
| [Request scheduling](https://iamwavecut.github.io/ninfer-all/docs/scheduling.html) | Plan concurrent work, queue capacity and output limits. |
| [Drafting and vision memory](https://iamwavecut.github.io/ninfer-all/docs/server-drafting.html) | Tune MTP drafts, attention windows and vision placement at startup. |

## Start the server

See [CUDA synchronization](https://iamwavecut.github.io/ninfer-all/docs/memory.html#cuda-synchronization) for the shared `NINFER_CUDA_SYNC` setting.
The options can also come from a file: `--config FILE` reads them, the command line overrides the
file, and `configs/` holds one for each [launch recipe](https://iamwavecut.github.io/ninfer-all/docs/recipes.html)
([launch configuration files](https://iamwavecut.github.io/ninfer-all/docs/configuration.html#launch-configuration-files)). A Hugging Face repository,
`OWNER/REPO` or `OWNER/REPO:FILE`, may stand for the artifact's path: the server fetches the file
into the Hub's cache before it starts ([artifacts from the Hub](https://iamwavecut.github.io/ninfer-all/docs/configuration.html#artifacts-from-the-hugging-face-hub)).

```bash
./build/apps/ninfer-serve models/qwen3_8_27b.ninfer \
  --host 127.0.0.1 \
  --port 8080 \
  --max-context 240000 \
  --kv-capacity 240000 \
  --max-concurrency 2 \
  --kv-dtype rk4v4 \
  --device-state-slots 2 \
  --host-state-slots 8 \
  --host-kv-mib 8192 \
  --spec mtp --draft-tokens 3 \
  --lm-head-draft \
  --preserve-thinking
```

The command uses the official Qwen3.8-27B `groupwise-int` artifact. Each request has a
240,000-token logical ceiling. A shared
240,000-token Main Text KV pool serves admitted requests; either request may use the full capacity
when running alone, and two requests run concurrently when their complete reservations fit.

With `C=2` and two extra Device checkpoint slots, the process owns two active StateImage guarantees
plus a global pool of two Device-resident checkpoints. Eight pinned Host State slots and 8 GiB of
pinned Host KV retain inactive continuations under Device pressure. Active request capacity is two.

`--host-state-slots` and `--host-kv-mib` are independent allocations, so their sum — not
`--host-kv-mib` alone — is the Host RAM the process pins: a Host StateImage costs one
`memory.host_state_image_bytes` regardless of the prefix depth it resumes. `--host-cache-mib N`
replaces both with a single ceiling: the engine sizes the Host state pool from the checkpoint
inventory the capture path creates, `(2 + max-long-anchors-per-continuation) * private
continuations + shared prefixes` images, then, with `--auto-long-anchors` and a nonzero anchor
count, spends the remaining state headroom under the half-budget cap on **more long anchors per
continuation** — up to the count whose re-prefill gap still outweighs one StateImage — re-sizes the
pool for the grown count, gives Host KV the remaining bytes, and refuses to start if that state
footprint would exceed half the budget. A budget therefore never lowers the configured anchor
count, and the count it resolves is the one the frontend grid, the ResourceManager and the Program
all use; without automatic anchoring only client markers and the engine's endpoint and branch
anchors create anchors, so the count stays as configured. Both unit costs and the derived split are reported in the `server_start` memory
ledger.

Other artifacts use the same command shape with their own path. For 35B-A3B DFlash, replace the MTP
selection with `--spec dflash --draft-tokens 7 --lm-head-draft`. Qwen3.8-27B
artifacts with DFlash2 companion weights also support `--spec dflash2 --draft-tokens 7`. DFlash2
accepts draft counts 1..15 and supports the same sampling, concurrency, prefix reuse, and
image/video request surfaces. It may remain combined with
`--vision`.

When `--model-id` is omitted, the server advertises and accepts the artifact's `metadata.name`,
falling back to its architecture name when no name is stored. An explicit `--model-id` is a public
HTTP alias override and does not select or alter model execution.

Vision is disabled by default: its weights and Vision-specific unified-workspace extent are not
allocated, and media requests and token-count requests fail with HTTP 400 `vision_disabled`. Add
`--vision` when the server must accept image or video input. Speculative residency is likewise
frozen by `--spec mtp|dflash|dflash2` and `--draft-tokens`; omitting `--spec` loads no speculative backend,
except for the artifacts that draft by default ([`--spec`](https://iamwavecut.github.io/ninfer-all/docs/server-options.html#server-options); `--spec none` turns that off).
[Muse Glimmer](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#drafts-with-several-slots) with its drafter takes up to 7
DFlash2 drafts a request at `--max-concurrency` 1 to 8 on a single Volta or newer GPU and up to 4 on
other setups; with GGUF blocks 1 to 15 drafts, adapting, on Ampere and newer, and 3 on an older GPU.
A selected backend also loads the artifact's optimized proposal head when it stores one
(`--full-draft-head` keeps the full output head instead). DFlash on 35B-A3B and DFlash2 on
Qwen3.8-27B can be combined with `--vision`; each accelerates generated-text decode after multimodal prefill, while Vision encode
and prefill remain outside speculative acceleration. A later request cannot enable a capability
omitted at startup. The artifact need only contain the Text backbone and the optional components
selected for this process.

On Qwen4 and Flash-Next, [`--qsa-indexer-dtype`](https://iamwavecut.github.io/ninfer-all/docs/flash-memory.html#pooled-index-keys)
sets the storage format of the sparse-attention index independently of the KV cache.

## Stop the server

Press Ctrl+C twice to stop the server. The first press only shows a prompt on the console's bottom
line, beneath the statistics panel: `Press Ctrl+C again within 5 s to save the prefix cache and
close` (`… to close` without `--prefix-cache-file`). Without an interactive console, the prompt is
logged as a warning. A second press within those 5 seconds stops the server; otherwise the prompt
disappears and serving continues. Ctrl+Break (also what a parent process sends with
`GenerateConsoleCtrlEvent`), closing the console window and `SIGTERM` stop at once.

Stopping refuses new connections, and every running and queued request ends with an HTTP 503
`service_unavailable` error, or an error event on a stream that has already started. The Engine
then saves the prefix cache when `--prefix-cache-file` is set, while the bottom line shows
`Closing: saving the prefix cache | Press Ctrl+C again to exit without saving`. The process exits
after logging `server stopped` and the save result. One more Ctrl+C during the stop exits at once
(exit code 130) without saving: an unfinished save stops, its temporary file is deleted, and the
previous file is kept. Ctrl+C with console text selected only copies the text. Windows ends the
process about 5 seconds after its console window is closed, so stop with Ctrl+C when a large Host
tier must be saved. Before the server is ready, one Ctrl+C ends startup at once.

With `--admin-token TOKEN` the same stop is reachable over HTTP as `POST /shutdown`, a route
that exists only while the token is set -- without it the port answers 404. The request carries
`TOKEN` as a bearer or `x-api-key` header, and with `--api-key` set it carries that key too, since
the route is an API route: the engine key as the bearer, the token as `x-api-key`:

```bash
curl -X POST http://127.0.0.1:8080/shutdown \
  -H 'Authorization: Bearer local-secret' \
  -H 'x-api-key: stop-token'
```

A wrong or missing token is a 401. A correct one is acknowledged with 202 and
`{"status":"stopping",...}`; the stop itself runs moments later, off the request's own thread,
because stopping closes the listener that would flush the response. From then on it is the stop
above: new connections are refused, every running and queued request ends with a 503, the prefix
cache saves when `--prefix-cache-file` is set, and the process exits after the save. A repeated
request finds the route already gone, and one more Ctrl+C during the stop exits at once without
saving, as with the console stop. The route is not on `--stats-port`, and like every route it
answers 503 `model_loading` while the model is still loading.

An Engine-wide failure (an error the Engine's worker cannot attribute to one request) fails every
queued request and refuses every new one, and the Engine never recovers from it. A single-model
server then stops on its own and exits with status 2, distinct from startup failures (1), so a
supervisor such as a container restart policy reloads the model instead of keeping a dead endpoint
up. A router instead unloads the failed model once its requests are gone and reports it as failed in
`GET /models`; its next request loads it again.

A device that stops finishing work raises no CUDA error: a thread that waits for it stays in the
driver, while `/health` and the other endpoints keep answering. The process watches for this in two
ways, each with a limit of 120 s while no host service of the device (host or disk experts, the CPU
share of expert products) answers it:

- Every thread's waits for the device. A wait past the limit prints
  `ninfer: the <name> (thread <TID>) has waited <N> s for CUDA device <D> (<wait>) ...` on stderr;
  a thread without a name, such as the startup thread that loads the model, is `thread <TID>`.
- Every device in use. Every 5 s the process copies 4 bytes to the device, runs a one-thread
  kernel and copies the word back, on a stream of its own. A probe past the limit prints
  `ninfer: CUDA device <D> has not finished a probe ...`. This also covers a device that no thread
  waits for, such as one whose thread is held inside a kernel launch or a copy from pageable memory.
  The probe does not see one stream stop while the device still runs the others; the waits do.
  The probes end 30 s after the last wait for the device and start again when a request arrives.
  An idle server therefore lets a GeForce card drop its clocks: an RTX 3090 that holds
  Qwen4-35B-A3B or Gemma 4 26B-A4B goes from about 95 W to 16 W within a minute. A device that
  stops while the server is idle is found at the next request.

Either message is followed by `abort()`, as on a CUDA error: the process ends with `SIGABRT`, or,
as a container's PID 1, which ignores its own `SIGABRT`, with the fault glibc's `abort()` raises
next (a general-protection fault in libc on x86-64). Only a new process recovers the device, so run
the server under a supervisor that restarts it, such as a container restart policy. Time the process
stands still (a stop signal, a debugger, a paused container) does not count toward the limit.
[`NINFER_DEVICE_STALL_SECONDS`](https://iamwavecut.github.io/ninfer-all/docs/memory.html#device-stall-watch) changes the limit or turns both watches
off.

## Authentication and CORS

Pass `--api-key VALUE` to require the same value as an OpenAI bearer token or Anthropic
`x-api-key` header. `GET /health` and CORS preflight requests remain unauthenticated; `GET /v1/load`,
`GET /stats` and `GET /metrics` require the key, on `--stats-port` too. Registered, `POST /shutdown`
requires the key like every API route, and its own `--admin-token` on top of it (see
[Stop the server](#stop-the-server)).

```bash
curl http://127.0.0.1:8080/v1/models \
  -H 'Authorization: Bearer local-secret'
```

`--cors` adds permissive browser CORS headers. It is disabled by default. A preflight's
`Access-Control-Request-Headers` are allowed on top of the fixed list, so browser clients that send
their own headers (a WebUI's `x-conversation-id`) pass the preflight.

After the listening line, startup prints the URLs to open: the API base (`/v1`) and the WebUI when
one is served. A wildcard bind address (`0.0.0.0`, `::`) is announced through loopback, since a
browser does not accept it as a destination.

## Active LoRA adapters

When the selected model has [LoRA adapters](https://iamwavecut.github.io/ninfer-all/docs/adapters.html)
loaded, the server sends `X-NInfer-LoRA` on generation responses for Chat Completions,
Responses, Anthropic Messages, text completions and llama.cpp completion.
Read the HTTP header once, including for a stream. The JSON array lists the adapters
with nonzero scales in load order.

```http
X-NInfer-LoRA: [{"id":0,"name":"Muse-Glimmer-1.5-30B-OpenUncensored.gguf","scale":1.0,"source":"default"}]
```

Each entry gives the adapter ID, filename without directories, effective scale and source.
`default` means the request inherited the server settings. `request` means the request supplied
its own list. If an ID occurs more than once, its last scale wins. The header value is `[]`
when all loaded adapters are off, including after `"lora": []`. The server omits the header
when the model has no external LoRA adapters. An embedded ablation has no adapter ID.
## Server options

The table lists executable defaults. The startup example selects a long-context INT8/MTP3 profile.

| Option | Meaning | Default |
|---|---|---:|
| `--host H` | listen address | `127.0.0.1` |
| `--port N` | listen port | `8080` |
| `--stats-port N` | also serve `GET /health`, `/stats`, `/v1/load` and `/metrics` on port `N` of the same address, with one worker of their own, so a dashboard or watchdog is never queued behind the connections the request pool serves; the readiness and API-key rules are the main listener's | off |
| `--api-key KEY` | required bearer or `x-api-key` value | unset |
| `--admin-token KEY` | the admin credential; register the admin routes, of which `POST /shutdown`, the HTTP form of the Ctrl+Break graceful stop, is the first; the request carries `KEY` as a bearer or `x-api-key` (with `--api-key` set, that key as the other header) (see [Stop the server](#stop-the-server)) | unset |
| `--model-id ID` | override the public OpenAI model alias | artifact `identity.model_id` |
| `--max-context N` | logical context ceiling of each sequence | `8192` |
| `--rope-yarn` | past the model's native window, YaRN at factor `--max-context` / native instead of plain RoPE, for every family: the Qwen3.5 text and MTP layers, Qwen3.8-Flash-Next's sparse attention with its indexer and MTP block, Gemma 4's full-attention blocks (its sliding-window blocks never leave their window); Flint, whose full-attention blocks carry no rotation, and Inkling 2, whose attention carries none, refuse it. Qwen documents the extension for its models; for Gemma 4 it is the same mathematics without a published or measured quality ([Gemma 4](gemma4.md#running)). The `server_start` record's `engine.rope` names the rotation the Engine resolved | off |
| `--rope-yarn-factor F` | YaRN at a fixed factor in `[1,4]` for every position whatever `--max-context` is, as Qwen documents one factor per deployment; it grows neither the default context nor the KV pool, and long-context extrapolation is not a quality guarantee | `1` (as `--rope-yarn` decides) |
| `--rope-scaling-factor F` | instead of YaRN, linear position interpolation for the Qwen3.5 text and MTP layers: a position past `--rope-scaling-original-context` rotates at original + (position - original) / F, so positions up to it keep their exact angles; `[1,32]`, excludes `--rope-yarn` and `--rope-yarn-factor`, and raises neither the four-times-native window cap nor the KV pool. The DFlash adapter keeps its plain RoPE; Qwen3.8-Flash-Next and Gemma 4 refuse it and take YaRN only, Flint and Inkling 2 refuse both | `1` (off) |
| `--rope-scaling-original-context N` | the interpolation threshold | the native window |
| `--kv-capacity N\|auto` | explicit shared Main Text KV capacity, or maximize it from remaining GPU memory; omitted means `auto` with the hybrid prefix cache and `--max-context` with the checkpoint catalog up to 8 requests; past 8 the catalog's pool is `auto` too, since one window of 2048 tokens holds 32 pages of 64 tokens and every request needs one | `auto`; `--max-context` with the checkpoint catalog up to `--max-concurrency 8` |
| `--kv-headroom-mib N` | device memory in MiB that `--kv-capacity auto` leaves free after sizing the KV pool; requires `auto`. `--vram-headroom-mib` is accepted as an alias | `1024` |
| `--kv-host-mib N\|auto` | Qwen3.5 family on one device under Linux: continue the KV pool into N MiB of pinned host memory that the GPU reads in place, exact but slower for the part of a context there ([KV host tier](cli.md#kv-host-tier)); `auto` sizes it for every request to reach `--max-context` | `0` (off) |
| `--max-concurrency N\|auto` | maximum admitted requests, `1..64`; `auto` admits as many as fit once the weights are loaded, each with its recurrent state and one `--max-context` KV window (with an explicit `--kv-capacity`, as many as its pages hold whole windows), and logs the count with each request's state and KV. With `--spec mtp` up to 64: a round of more than 8 requests decodes without drafts (a Qwen3.5-core model runs MTP over each request's new token, so it keeps pace) and drafting resumes once 8 or fewer remain; with a block drafter (`dflash`, `dflash2`, `dspark`, `dspine`), at most 8 (`auto` stops there); Gemma 4, Flint, DeepSeek-V4.1, Inkling 2 and Qwen3.8-Flash-Next refuse `auto` | `1` |
| `--max-pending-requests N` | additional requests allowed to wait for admission | `max(16, --max-concurrency)` |
| `--pending-timeout-ms N` | maximum preparation-plus-admission wait | `600000` |
| `--recover-invariant-failures` | a broken internal invariant in the Engine worker fails the active and materializing requests and leaves the waiting ones queued, as recovery from out of memory does, instead of failing the Engine; eight consecutive recoveries without a completed unit still fail it | off |
| `--prefill-chunk N` | text-prefill chunk; with an `int8` or `rk*` KV cache a Qwen3.5-core model runs the nearby multiple of 128 that best fills the GPU's prompt-attention waves, up to 256 tokens more (see [device profiles](device-profiles.md)) | `1024`; `4096` for native MoE experts in host memory or files; `2048` for Qwen3.8-Flash-Next with `--tensor-parallel` when every device has room ([prompt pieces](maintainer/pipeline-stages.md#tensor-parallelism-of-qwen38-flash-next)); `2048` for DeepSeek-V4.1, which takes at most `4096` and a narrower chunk where the card lacks room ([its prompt chunks](deepseek-v41.md#prompt-spans)) |
| `--prefill-tail exact\|full\|N` | DeepSeek-V4.1: the prompt rows that blocks 21 to 39, which keep no compressed cache, run: `exact` runs those the kept state and the last token's logits depend on, from the prompt chunk at or below them, so the output is `full`'s; `full` runs every row; `N` (at least 128) runs the last `N` rows before each kept state, a lossy mode: the output changes ([the prefill tail](deepseek-v41.md#the-prefill-tail)) | `exact` |
| `--decode-rounds-per-prefill N` | Decode rounds that run before each prefill chunk while other requests generate, so a long prompt does not leave them one token per chunk; proportionally fewer, at least one, before a shorter prefill unit, so a short prompt gets in after one round; `1` alternates strictly, a larger value keeps streams responsive and makes the prompt finish later. Qwen3.8-Flash-Next counts a speculative round as the tokens its requests fed on average | `0` (`--prefill-chunk` / 64) |
| `--prefill-stall-budget-ms N\|round` | While other requests generate, cut each prefill step to the largest multiple of 128 tokens, at least 512, that the prefill cost model predicts to take at most N ms; the model's costs are scaled by the ratio of observed to predicted step times. Every token of the other streams then waits about N ms instead of a whole chunk, and the new prompt prefills slower; a lone prompt keeps the whole chunk. `round` takes the decode rounds' measured time as the budget and cuts down to 256 tokens, so a stream waits for one decode round and one step of at least 256 prompt tokens ([measured](#execution-behavior)). Qwen3.5-family models only | `round` past `--max-concurrency 8`, else `0` (off) |
| `--fast-prefill-kernel` | prefill an `int8` or `rk*` KV cache with the fast prompt-attention kernel (FP16 PV accumulation per 64-key tile), an `fp8` cache with its in-register dequant kernel, and, on Blackwell, an `nvfp4` cache past 2048 visible keys with its fast kernel (QK on block-scaled FP4 Tensor Cores); a small perplexity cost (see [perplexity](perplexity.md)). Without the flag the [device profile](device-profiles.md)'s `attn_prompt_fast` decides for the `int8`/`rk*` and `nvfp4` caches, and the built-in profiles turn the kernel on where it measured faster; the `fp8` cache never takes the fast kernel from the profile, because that key was measured on the INT8-family kernel only and the fast kernel changes the output, so a default `--kv-dtype fp8` run keeps the standard kernel and the flag (or `NINFER_PROMPT_FAST=1` for diagnosis) is the only route to it | the device profile for the `int8`/`rk*` and `nvfp4` caches; the standard kernel for `fp8` |
| `--log-stats-interval-ms N` | aggregate throughput report interval; `0` disables it | `5000` |
| `--log-colours on\|off` | `on` colours the console log's levels and gives every statistic of the operational lines a stable colour; `off` keeps the log plain; a redirected stderr is always plain | levels coloured on a console |
| `--log-stats-panel on\|off` | pin the session statistics panel beneath the console log on an interactive terminal | off |
| `--log-level trace\|debug\|info\|warning\|error\|critical\|off` | pretty stderr verbosity | `info` |
| `--device N` | CUDA device index | `0` |
| `--devices A,B,...` | one pipeline stage per listed CUDA device (2 to 8; the cards may differ where the build runs on each; see [pipeline stages](maintainer/pipeline-stages.md)); on the Qwen3.5 family MTP, DFlash, DFlash2 and resident or CPU Vision run across the stages (the Vision tower stays on the first device; `--vision-residency overlay` is refused); overrides `--device` | none |
| `--stage-layers A,B,...` | layers per stage, in `--devices` order; omitted means a split chosen from each device's free memory | memory-balanced |
| `--tensor-parallel` | the `--devices` share every layer instead of dividing the layers: GDN heads, KV heads with their query heads and cache, and dense FFN rows or MoE experts per device, the head, the shared expert and MTP on the first; Qwen3.5-core models in every weight format, MoE experts on the devices ([tensor parallelism](maintainer/pipeline-stages.md#tensor-parallelism)); Qwen3.8-Flash-Next by GDN key heads, sparse-attention KV heads and GGUF expert banks on the devices ([its tensor parallelism](maintainer/pipeline-stages.md#tensor-parallelism-of-qwen38-flash-next)); Gemma 4, Flint and Inkling 2 divide only their routed experts on the devices, DeepSeek-V4.1-Flash its host or disk experts ([expert parallelism](maintainer/pipeline-stages.md#expert-parallelism-of-the-other-moe-families)) | off |
| `--tensor-split A,B,...` | with `--tensor-parallel`, the relative size of each device's share, one positive number per `--devices` entry; shares end on whole stored blocks, so the split is the nearest one the weights allow; on a Qwen MoE divided by whole experts the first device's share includes the shared expert it runs, so it takes fewer routed experts | by each card's measured copy bandwidth (cards of one model take the mean of theirs), capped by its free memory beside the Engine's reservation |
| `--tensor-attention heads\|positions` | with `--tensor-parallel` on a Qwen3.5-core model, how attention divides: `heads` gives each device a range of KV heads with their query heads and cache planes, the devices past the KV heads holding none; `positions` gives every device every head of the cache pages `p % devices == device`, and the devices merge their partial outputs ([attention by positions](maintainer/pipeline-stages.md#attention-by-positions)) | `heads` |
| `--expert-placement contiguous\|hot` | with `--tensor-parallel` over Gemma 4, Flint or Inkling 2 device experts, which routed experts each device holds: `contiguous` a run of consecutive experts per device, the same for every layer; `hot` each layer's most routed experts on the first device, the next most routed on the next, by the `--expert-profile` counts or the family's built-in profile. Each device holds as many experts either way (`--tensor-split`), and the results do not change; `hot` decodes faster where the split gives the first device a small share and slower at an even split ([measurements](maintainer/pipeline-stages.md#expert-parallelism-of-the-other-moe-families)) | `contiguous` |
| `--tensor-parallel-transport auto\|host\|peer-read\|peer-write` | with `--tensor-parallel` on a Qwen3.5-core model or Qwen3.8-Flash-Next, how the devices exchange their partial sums: through pinned host memory (`host`, any cards), by reading or by writing each other's memory (`peer-read`, `peer-write`, which need peer access between every pair of devices), or `auto`: each exchange size takes whichever route was fastest when the engine timed them on these devices at startup, which the startup log lists ([choosing a route](maintainer/pipeline-stages.md#tensor-parallelism)) | `auto` |
| `--tensor-parallel-prompt-partials fp32\|bf16\|int8` | with `--tensor-parallel` on a Qwen3.5-core model or Qwen3.8-Flash-Next, how a prompt chunk's partial sums cross between the GPUs: as computed (`fp32`), rounded to BF16 (`bf16`, half their bytes) or to 8-bit blocks of 32 values with a scale (`int8`, 9/32 of their bytes). Rounding speeds up prefill where host transfers bound it, but rounds each device's partial, so prompt outputs and perplexity differ slightly ([rounded prompt partials](maintainer/pipeline-stages.md#tensor-parallelism)); decode and verification keep FP32 | `fp32` |
| `--invariant-attention` | Qwen3.5-core models: every text attention call of 1 to 16 columns per sequence (64 for one sequence verifying a lookup window longer than 15) reduces its keys in fixed segments of the context, so a column's attention output is the same bytes at any decode width, verification window and batch ([invariant attention](maintainer/qwen3_5-model.md#invariant-attention)); MTP attention keeps its tuned splits | off |
| `--expert-residency device\|host\|disk` | routed MoE experts on GPU, in pinned host memory, or in artifact files: [native Qwen](maintainer/qwen3_5-model.md#routed-expert-residency), [Gemma 4](gemma4.md#expert-residency), [Flint](flint.md#expert-residency), [Inkling 2](inkling2.md#expert-residency), [DeepSeek-V4.1](deepseek-v41.md#expert-residency) and [Flash-Next](qwen3-8-flash-next.md#run). Native Qwen, Gemma 4, Flint, Inkling 2 and DeepSeek-V4.1 bring misses into whole-layer device banks | `device` |
| `--embedding-residency auto\|device\|host` | Qwen3.5 family: the input token embedding in the GPU's weight arena, or in pinned host memory mapped into the GPU, which the gather reads in place over the bus each step. The table's VRAM goes to the KV cache (Qwen3.8-27B: 388 MiB for an IQ2_S table, 1.26 GiB for Q8); output is unchanged. `host` excludes `--embedding-q4/q6` and is refused for an artifact whose embedding is tied to the output head and for the other families. `auto` selects `host` where the freed VRAM goes to a pool that takes all free memory (`--kv-capacity auto` with the hybrid prefix cache, both defaults, or the device cache of host or disk experts: Qwen3.6-35B-A3B NVFP4 with host experts on an RTX 5070 Ti decoded 0.3–1.2% and prefilled 0.9–3.5% faster with the same answers), no drafting reads the table or more than eight requests may run (`--spec none` without `--lookup-ngram`, the default, or `--max-concurrency` above 8: a draft step gathers its token's row over the bus on the round's critical path, and MTP with 3 drafts decoded 0.15–0.39% slower; rounds of more than eight requests run without drafts, and Qwen3.8-27B with MTP 3 at `--max-concurrency 64 --max-context 2048` on an RTX 5090 held 106,368 tokens of KV against 57,728 with the table on the device, at 210.8, 883.9 and 1,369.7 tok/s for 1, 8 and 64 requests against 200.1, 877.9 and 1,374.2), the table is untied and not transcoded, no Vision overlay borrows it, the driver is a Linux one (not Windows or WSL2, where WDDM charges pinned memory to the GPU's shared segment) and the host keeps 4 GiB available beside it and every routed expert that is off the GPU; `device` otherwise, and always for the other families. The startup log names a host table | `auto` |
| `--expert-cache-mib N\|auto` | with host or disk experts, device memory for the most used experts; native Qwen, Gemma 4, Flint, DeepSeek-V4.1 and Inkling 2 allow `0` and then keep only their layer banks, and Flash-Next disk mode needs a cache. With automatic KV, native Qwen gives the cache priority over KV beyond one request's context | `auto` (what is free after startup) |
| `--expert-host-mib N` | Host experts: pin at most `N` MiB of them, in the artifact's order; the rest are read from the artifact's files as disk experts are, with the same results. By default the pinned block holds as many as fit the host's available memory and, on Windows and WSL2, what the GPU's shared memory segment can still lock (WDDM's budget, about half of Windows' memory however much WSL2 is given) less 4 GiB for what startup pins later. `N` replaces that segment estimate: the block then ends at `N` MiB, the available memory or the first part the host refuses, and a block that takes the whole segment can make a later startup pin fail. A part the host refuses ends the block and gives up to 4 GiB of the parts before it back for what startup pins later; the startup line names what ended it. Qwen3.8-Flash-Next GGUF experts that do not all fit run as disk experts, each copied from its pinned bytes where the block holds it ([Flash-Next](qwen3-8-flash-next.md#host-experts-that-do-not-all-fit)). Needs `--expert-residency host` | as many as fit |
| `--expert-misses staged\|mapped` | Qwen3.8-Flash-Next only, GGUF host experts: copy each missing expert to the device while the cached experts run, into a cache slot when the [expert tier](qwen3-8-flash-next.md#the-expert-cache) admits it (`staged`), or let the expert kernels read the missing ones across the bus (`mapped`) | `staged` |
| `--expert-dma-share F\|auto` | Host or disk experts: the GPU's share of a call's cache misses, `0..1`; the CPU computes the rest (GGUF and Qwen3.5/3.6 MoE experts: the GPU's results bit for bit); `auto` splits each such call by the copy and CPU times measured on earlier calls and copies every miss of Flash-Next native experts. Flash-Next host experts' calls of 9 to 64 tokens give the CPU only missing experts with at most eight pairs, Gemma 4, Flint, DeepSeek-V4.1 and Inkling 2 decode and verification calls of 9 to 64 tokens only when their experts take the vector kernels ([GGUF products](gguf.md#products)); wider Flash-Next calls, other Gemma 4, Flint, DeepSeek-V4.1 and Inkling 2 calls of more than eight tokens, and Qwen3.5/3.6 prompt calls at or past the codec's prefill frontier and calls of more than 64 tokens always use the GPU ([the CPU share](qwen3-8-flash-next.md#the-cpu-share)); DeepSeek-V4.1's `auto` copies every miss of disk experts ([its CPU share](deepseek-v41.md#the-cpu-share)) | `auto` |
| `--iq1m-experts matrix\|vector` | DeepSeek-V4.1 and Qwen3.8-Flash-Next: IQ1_M routed experts of calls past eight tokens on the integer matrix kernel once a call routes more than 16 rows to each expert on average for their gate and up products and 6 for their down products (the vector kernel below), or always on the vector kernel in groups of eight columns; the two round the sums differently, so outputs differ slightly ([IQ1_M experts](deepseek-v41.md#iq1_m-experts-in-prompt-chunks)) | `matrix` |
| `--expert-tail-skip N` | Qwen3.8-Flash-Next only, GGUF host experts with staged misses: a decode or verification call leaves out each routed expert its device cache lacks when every token of the call ranks it past place `N` (`1..9`) of its top ten; the other experts keep their router weights, so results change | off |
| `--expert-route-bias B` | Host or disk experts: `0..1` added to the routing score of each expert the GPU holds when a decode or verification call chooses a layer's experts, so more of them are cache hits; the chosen experts keep the weights of their unbiased scores. Lossy: which experts a call takes, and so its output, depend on what the cache holds; prompts route as trained. Not with `--tensor-parallel` or Flash-Next native host experts ([route bias](cli.md#route-bias-toward-held-experts)) | `0` (off) |
| `--expert-prefill-buffers 1\|2` | Qwen3.8-Flash-Next only, GGUF host experts: device buffers a long prompt's uncached experts are copied into; `2` copies the next layer's while the current layer's experts run, when half the free memory holds both. With the automatic cache the buffers hold expert cache slots between prompts ([the expert cache](qwen3-8-flash-next.md#the-expert-cache)) | `2` with the automatic expert cache, else `1` |
| `--expert-cpu-threads N` | Host or disk experts with a CPU share: `1..256` CPU threads, the calling one included, pinned one to a physical core | `min(physical cores, usable CPUs / 2)`, at least one. Usable CPUs: the process's affinity mask, bounded by a container's CPU quota; physical cores: those in the mask. A 30-CPU container quota gives 15 threads, a 16-core/32-thread desktop 16 |
| `--expert-cache-adaptive` | Qwen3.8-Flash-Next only: replace cold cached experts between calls; changes the CPU/GPU arithmetic partition | off |
| `--expert-profile PATH` | host or disk experts: fill the expert cache from counts recorded for the same artifact and bank geometry; with `--expert-placement hot`, the counts that rank each layer's experts | the model family's built-in profile, where the build has one |
| `--expert-profile-out PATH` | host or disk experts: record expert counts for this artifact after requests | none |
| `--expert-mirror DIR` | disk experts: `DIR` on a second drive holds copies of the artifact's files under the same names; reads alternate between the two drives by 1 MiB stripe of the file offset, and results do not change ([disk expert reads](expert-disk-reads.md)) | none |
| `--expert-direct auto\|on\|off` | disk experts on Linux: the NVMe drive writes the experts straight into device memory through NInfer's kernel modules (`kernel/ninfer-direct`); `auto` uses that when the modules are loaded and a self-test read passes, `on` fails startup otherwise; results do not change. Not yet run on hardware ([disk expert reads](expert-disk-reads.md)) | `auto` |
| `--ngram-table PATH` | Qwen3.8-Flash-Next: the n-gram table artifact of a model published without its table, or any table of the model's shape in any row format in place of its own ([another table of the same shape](qwen3-8-flash-next.md#another-table-of-the-same-shape)); DeepSeek-V4.1: its Engram table artifact | the model's own table |
| `--ngram-residency disk\|ram\|ram-hot` | Qwen3.8-Flash-Next: where the n-gram rows come from: the table's file, 16 rows per token; all of the table in RAM; or the rows a hot-row profile ranks first in RAM and the rest from the file (see [the n-gram rows](qwen3-8-flash-next.md#the-n-gram-rows)); DeepSeek-V4.1 reads its Engram rows the same three ways (24 per token in each of its two Engram blocks; [the Engram table](deepseek-v41.md#the-engram-table)) | `disk` |
| `--ngram-io buffered\|direct\|mmap` | Qwen3.8-Flash-Next: how rows are read from the file: through the OS page cache, past it, or out of a mapping | `buffered` |
| `--ngram-io-depth N` | Qwen3.8-Flash-Next: row reads in flight, `1..1024` | `64` |
| `--ngram-dedupe on\|off` | Qwen3.8-Flash-Next and DeepSeek-V4.1, rows read from the file: a pass that addresses one row several times (a repeated n-gram) reads it once and copies it to the others; the rows are the same either way | `on` |
| `--ngram-read-ahead on\|off` | DeepSeek-V4.1, rows read from the file: while a prompt step computes, read the Engram rows of the sequence's next prompt step into a second pinned buffer ([the Engram table](deepseek-v41.md#the-engram-table)); the rows are the same either way | `on` |
| `--ngram-hot-profile PATH` | `ram-hot`: override the selected table's embedded profile with a `ninfer-ngram-profile` file | selected table's embedded profile |
| `--ngram-ram-mib N` | `disk`: budget for cached rows and their index (`0` disables); `ram-hot`: budget for the profile's resident rows and index | `0` for disk; `4096` for ram-hot |
| `--ngram-lock` | `ram`, `ram-hot`: lock the resident rows in physical memory (`mlock`, `VirtualLock`) | off |
| `--no-ngram-table` | Qwen3.8-Flash-Next: run without the n-gram table, a non-standard experimental mode (the Q2_0 release's WikiText-2 perplexity rises from 2.66 to 5.01) | off |
| `--device-profile auto\|off\|calibrate` | the per-GPU [route profile](device-profiles.md): `auto` uses the stored or built-in one and calibrates a device that has none, `off` keeps the compiled routes, `calibrate` measures anew | `auto` |
| `--device-profile-path FILE` | profile file instead of the user cache | the user cache |
| `--context-cost-presets FILE` | optional runtime context-cost preset registry | generic + compiled defaults |
| `--max-request-mib N` | body-size limit before JSON parsing | `384` |
| `--media-cache-mib N` | LRU-retained prepared BF16 media payloads; `0` disables retention | `1024` |
| `--media-urls SIZE` | fetch the HTTP(S) image and video URLs of requests, each up to SIZE (`512K`, `20M`, at most `256M`; [Media URLs](#media-urls)); `0` refuses them | `0` |
| `--media-live-mib N` | all live prepared BF16 media payloads | `2048` |
| `--media-preprocess-threads N` | bounded media preprocessing workers; `0` selects at most 16 from host concurrency | `0` |
| `--request-log-jsonl FILE` | append full-precision server/request records | disabled |
| `--request-log-max-mib N` | rotate the request log once it reaches N MiB: the file is renamed to `FILE.1`, older copies move up to `FILE.<keep>` and the oldest is dropped, and the new file starts with the `server_start` record; requires `--request-log-jsonl` | `0` (one unbounded file) |
| `--request-log-keep N` | rotated request logs kept; `0` keeps none | `4` |
| `--response-store-max-records N` | maximum locally retained Responses objects | `1024` |
| `--response-store-max-mib N` | total local Response envelope/Item/context budget | `256` |
| `--kv-dtype bf16\|fp16\|int8\|fp8\|rk8v4\|rk4v4\|rk4v4-e8\|rk2v4-e8\|nvfp4\|k8v4\|bf16p\|mxfp8` | KV-cache storage. `fp16` is [native FP16 for Flash-Next and Edge0](qwen3-8-flash-next.md#native-fp16-kv), with FP32 K/V production and one FP16 rounding; other families retain their existing profiles. `rk8v4` is opt-in RotorQuant, `rk4v4` opt-in Lloyd-Max 4-bit keys, `rk4v4-e8` opt-in E8-lattice INT4 keys and `rk2v4-e8` opt-in E8 root-code keys; those nine are accepted on every build target; `bf16p` is opt-in BF16 packed losslessly into 23% fewer bytes, for Qwen3.5 and Qwen3.8-Flash-Next from sm_75, without `--tensor-attention positions` (see [Context and memory](cli.md#context-and-memory)); for Qwen3.8-Flash-Next it is the storage of the sparse-attention layers' KV; Flint stores its full-attention blocks in `int8`, `rk8v4` or `rk4v4` (its keys Hadamard-rotated), or keeps F16 (`bf16`, `fp16`), its sliding rings F16 in each ([Flint](flint.md#kv-cache)); Inkling 2 stores its full-attention visits in `mxfp8` (its default, and no other family's format), `int8`, `rk8v4` or `rk4v4`, or keeps F16 (`bf16`, `fp16`), its windowed rings F16 in each ([Inkling 2](inkling2.md#kv-cache)) | `bf16`; `mxfp8` for Inkling 2 |
| `--kv-resident N\|all\|auto` | Qwen3.8-Flash-Next: positions of each sparse-attention layer's KV a sequence keeps in device memory; past them the layers' KV streams from pinned host memory (see [streamed KV](qwen3-8-flash-next.md#streamed-sparse-attention-kv)) | `auto`: 32,768 with host or disk experts, all with device experts |
| `--loop-kv per-pass\|last-full\|last-all` | Inkling 2: the keys and values of its looped core's three passes. `per-pass` keeps every pass's own; `last-full` keeps only the last pass's for the core's two full-attention layers, which the earlier passes read for the positions before a call, half the KV that grows with the context in every `--kv-dtype`; `last-all` also shares the core's windowed rings, transformers' `last_loop`. Both raise the perplexity (+0.85% and +2.23% on WikiText, more for decoded tokens), depend on how the tokens are split into calls, so DSpark changes the reply, and other families refuse them (see [Inkling 2](inkling2.md#shared-loop-kv)) | `per-pass` |
| `--loop-adapter PATH\|OWNER/REPO[:FILE]` | a [loop adapter](looped-qwen.md#running) overlay attached to a Qwen3.5-core dense, Qwen3.8-Flash-Next or DeepSeek-V4.1 artifact of its geometry: its `loop`, and its `mtp` when it has one, replace the artifact's own | unset: the artifact's own `loop`, if any |
| `--loop-passes N` | a model with a [loop adapter](looped-qwen.md#running): passes over its core layers, 1 to the adapter's 8; 1 runs the base model | the adapter's: 3 for Looped Qwen3.8-27B, 2 for [Looped Qwen3.8-Flash-Next](looped-qwen.md#looped-qwen38-flash-next) and [Looped DeepSeek-V4.1](looped-qwen.md#looped-deepseek-v41) |
| `--loop-cd-mode hidden\|logits\|adaptive` | LoopCD's form: `hidden` extrapolates the last pass's state before the coda; `logits` (Inkling 2) runs the coda and head a second time from the reference pass's core output and extrapolates the logits from those, `adaptive` with the weight scaled by one less the top-2 probability margin ([LoopCD-Logits](inkling2.md#loopcd-logits)); a loop adapter refuses `logits` and `adaptive` ([why](looped-qwen.md#loopcd-logits)) | `hidden` |
| `--loop-cd-omega X\|auto` | LoopCD weight (`adaptive`: its largest), 0 off; a [loop adapter](looped-qwen.md#running) runs a request with thinking off without it; Inkling 2 ([LoopCD-Hidden](inkling2.md#loopcd-hidden), [LoopCD-Logits](inkling2.md#loopcd-logits)) applies it to every request, and `logits` and `adaptive` need it | `auto`: the adapter's with three or more passes (0.15 for Looped Qwen3.8-27B, 0 for Looped Qwen3.8-Flash-Next), a DeepSeek-V4.1 adapter's from two (0 for `r5a-000300`, 0.3 for `r5a-000250`), else 0; Inkling 2 off |
| `--loop-cd-ref prev\|first` | LoopCD's reference: the pass before the last or the first | the adapter's (`prev`); Inkling 2 `first` |
| `--spec none\|mtp\|dflash\|dflash2\|dspark\|dspine` | speculative backend; Qwen3.8-Flash-Next takes `mtp` from an artifact converted with its MTP block (see [MTP speculative decoding](qwen3-8-flash-next.md#mtp-speculative-decoding)) and `dflash2` from one carrying its DFlash2 drafter (see [DFlash2 speculative decoding](qwen3-8-flash-next.md#dflash2-speculative-decoding)), Gemma 4 from one converted with its assistant, and the 31B `dflash` or `dspark` from one converted with that drafter (see [DFlash and DSpark drafters](gemma4.md#dflash-and-dspark-drafters-for-the-31b)); DeepSeek-V4.1 takes `dspark` from an artifact converted with its DSpark drafter (see [the DSpark drafter](deepseek-v41.md#the-dspark-drafter)), as Inkling 2 does (see [Inkling 2](inkling2.md#what-runs)), which also takes `dflash2` from an artifact converted with incoai's DFlash2 drafter (see [DFlash2 on Inkling 2](maintainer/dflash.md#inkling-2)); every family takes `dspine` with `--draft-model` (see [DSpine](maintainer/dspine.md)); Flint has no drafter of its own and takes `--lookup-ngram` without `--spec` | for Flash-Next artifacts with host experts `dflash2` with 4 drafts (with `--draft-min-p 0.7`) on one device when they carry the DFlash2 drafter, else (over pipeline stages too) `mtp` with 3 drafts (with `--draft-min-p 0.5`) when they carry the MTP block, a round of several requests with a CPU share verifying at most 64 tokens ([MTP with several requests](qwen3-8-flash-next.md#mtp-with-several-requests)); for [Edge0](edge0.md#drafting) artifacts also with device experts and `--max-concurrency 1`; `mtp` with 3 drafts for Gemma 4 artifacts with their assistant and host or disk experts; `dspark` with 3 drafts adapting (`--adaptive-mtp`, with `--draft-min-p 0.5`) for Inkling 2 artifacts with their drafter at `--max-concurrency 1`; otherwise off |
| `--draft-model PATH` | DSpine only: the drafter artifact, trained for the model | unset |
| `--draft-tokens N` | `1..15` for MTP, DFlash and DFlash2; `1..7` for the DFlash2 drafters of Qwen3.8-Flash-Next and Inkling 2 (their block of 8), Gemma 4's assistant and its DFlash and DSpark drafters, and the context lookup of Flint, DeepSeek-V4.1 and Inkling 2; DSpark up to its block, `1..5` on DeepSeek-V4.1 and `1..7` on Inkling 2 and Gemma 4; for DSpine up to its block less one and at most 15, or 7 on Gemma 4, Flint, DeepSeek-V4.1 and Inkling 2 | unset (their lookup: 3; DSpark: its block, 5 or 7; Inkling 2's DFlash2: 7) |
| `--draft-min-p P` | Flash-Next MTP and DFlash2, Inkling 2's DSpark and DFlash2, the Gemma 4 31B's DSpark, and DSpine on every family but the Qwen3.5 core: verify a round's drafts through the first at or below this probability (MTP: its absolute probability, which also ends the drafting; DFlash2 and DSpine: the drafter's confidence; Inkling 2's DSpark: the drafter's probability of its draft; the Gemma 4 31B's DSpark: the drafter's confidence; Inkling 2's DFlash2: the selector's confidence, as Flash-Next's); see [MTP](qwen3-8-flash-next.md#mtp-speculative-decoding), [DFlash2](qwen3-8-flash-next.md#dflash2-speculative-decoding) and [DSpine](maintainer/dspine.md#verification-by-family) | `0` (off) with `--spec`; `0.5` when the engine chooses MTP or Inkling 2's DSpark and `0.7` when it chooses DFlash2 (no `--spec`), unless set |
| `--draft-experts N` | DSpark only: each drafter block keeps its `N` most routed experts on the GPU and routes among them, the rest in pinned memory; `0` keeps all ([details](deepseek-v41.md#the-drafters-experts)) | `64` with the STQ drafter and host or disk experts, otherwise all |
| `--draft-confidence C` | DSpark only: verify a round's drafts up to the first its confidence head scores below `C` (`0..1`); `0` verifies every draft | `0.5` |
| `--lm-head-draft` | require the optimized proposal head | used when the artifact stores it |
| `--full-draft-head` | draft through the full output head even when the artifact stores a proposal head | off |
| `--adaptive-mtp` | MTP, and DFlash/DFlash2/DSpark/DSpine on Qwen3.8-Flash-Next and Gemma 4: each round verifies 3..`--draft-tokens` drafts (Qwen3.8-Flash-Next and Gemma 4: 1..`--draft-tokens` for a lone request, drafting only those, and up to three in a round of several on Flash-Next), the width favored by the drafts' measured survival and the measured round cost; DFlash, DFlash2 and DSpine on Qwen3.5-core models: each round without a copy drafts and verifies `--draft-tokens` or half of them, chosen the same way; Inkling 2's DSpark and DFlash2: a lone request's round drafts 1..`--draft-tokens`, and the request decodes plainly while its measured rounds commit tokens slower; see [Adaptive MTP](#adaptive-mtp) | off |
| `--mtp-attention-window auto\|N` | MTP only: the draft head attends to the first 64 keys and the newest `N` before its query; verification keeps full attention; `0` reads the whole history; see [MTP attention window](#mtp-attention-window) | `auto` (Qwen3.5-core models: 4096 from position 32768) |
| `--lookup-ngram N` | context-lookup drafting alongside `--spec` (Qwen3.8-Flash-Next: `--spec mtp` or `dflash2`; Flint, which has no drafter, and Inkling 2 without it): the last `N` tokens are matched against the sequence so far and what followed is proposed, from the occurrence the sequence was already copying while it still matches, else from the newest; exact, since verification rejects a wrong guess | `0` (off) |
| `--ngram-draft-tokens N` | copy drafting alongside `--spec`: up to `N` tokens (1..63; above 15 only at `--max-concurrency 1`; with DFlash, DFlash2 or DSpine at least `--draft-tokens`) copied from earlier prompt, tool-result or output text that the last `--ngram-min-match` tokens match, verified by the target; `0` disables it; see [Ngram copy proposals](ngram.md) | `15` with `--spec`, else `0` |
| `--ngram-min-match N` | shortest match a copy is drawn from, `4..64` | `12` |
| `--ngram-archive-mib N` | RAM archive that keeps finished requests' copy sources for later requests naming the same `X-NInfer-Draft-Session` | `0` (off) |
| `--ngram-session-mib N` | per-session share of that archive, 1 MiB up to the archive size | `128` |
| `--ngram-native-sessions` | with the archive, also recognize the session identities Kilo, Codex and Claude send | off |
| `--prefill-cublas` | hand wide prefill GEMMs to cuBLAS: a large prefill speedup for a small perplexity cost, and it wants a larger `--prefill-chunk` to pay (see [quality trades](maintainer/quality-trade-experiments.md)) | off |
| `--nvfp4-w4a8-int` | run NVFP4 weights on the int8 tensor cores (W4A8), prefill and decode alike: activations are quantised to int8 with one scale per token and 32 columns, the stored E2M1 codes widen to int8 exactly, and their E4M3 group scales apply in FP32. About 1.2-1.4% relative error from the activation quantisation; on an RTX 50-series card it replaces the W4A4 routes, and GGUF NVFP4 routed experts (Inkling 2, Edge0's NVFP4 builds) take their int8 activations as on other cards. The device profile's `nvfp4_int8/*` keys choose the wide kernel | off: BF16 activations (W4A16) before Blackwell, W4A4 on it |
| `--nvfp4-w4a16` | on an RTX 50-series card, run NVFP4 weights on the dequantising BF16-activation routes (W4A16) instead of W4A4, more precise and slower; GGUF NVFP4 routed experts, which have no A16 matrix route, keep int8 activations as on other cards. Other cards run them so by default, so there it changes nothing. Wins over `--nvfp4-w4a8-int` | off |
| `--no-prefill-cublas-projections` | with `--prefill-cublas`, keep the attention and GDN input projections off that route | projections on |
| `--no-prefill-a8` | prefill every projection on the A16 routes instead of the integer-activation ones | integer routes |
| `--mlp-a8-decode` | integer-activation MLP gate_up at decode and verify widths | off |
| `--lm-head-q4`, `--lm-head-q6` | store the output head as Q4 or Q6 while loading (Q4 costs +0.69% perplexity, Q6 +0.01%) | off |
| `--embedding-q4`, `--embedding-q6` | store the token embedding as Q4 or Q6 while loading | off |
| `--mtp-experts-q4` | Qwen3.6-35B-A3B: store the MTP layer's routed experts in the text layers' formats | off |
| `--gdn-state-fp16` | keep the GDN recurrent state in FP16, which halves each Host StateImage ([quality trades](maintainer/quality-trade-experiments.md)) | FP32 |
| `--default-max-tokens N` | output limit when omitted by a request; see [default output limit](#default-output-limit) | largest budget that keeps every lane admissible |
| `--default-thinking-budget N` | positive thinking cap inherited by thinking-enabled requests | unset |
| `--no-webui` | stop serving a WebUI built in with `NINFER_WEBUI_DIR` | served when built in |
| `--webui-mcp-proxy` | relay the WebUI's MCP traffic at `/cors-proxy` (http and https targets) | off |
| `--ui-config-file PATH` | a JSON object of WebUI settings, reported as `/props` `ui_settings` ([WebUI](#webui)) | none |
| `--structured-output` | enforce response formats (JSON, JSON Schema, regex, choice, GBNF) and strict tool arguments (see [Structured output](#structured-output)) | off |
| `--unconstrained-response-format` | without `--structured-output`, generate a constrained request or strict tools unconstrained instead of refusing them | off |
| `--no-structured-output-instruction` | keep a constrained request's messages as sent, without the format instruction; the grammar alone enforces the format (see [Structured output](#structured-output)) | instruction added |
| `--assistant-prefill` | continue a Chat Completions request's trailing assistant message in place, as `/v1/messages` does | off |
| `--lenient-assistant-history` | accept Responses input whose assistant message content or reasoning follows `function_call` Items in one run: it joins that run's assistant turn, as Messages flattens content blocks, and the template renders it before the calls. Without it such input fails with `invalid_assistant_history` rather than being silently reordered | off |
| `--lenient-image-detail` | read an OpenAI image `detail` other than `auto`, `low` or `high` as `auto` instead of failing with `image_detail_not_supported`, for clients that send values NInfer does not know (see [image detail](#image-detail)) | off |
| `--thinking-budget-message TEXT` | message a thinking-enabled request receives at its thinking budget instead of the built-in notice; the canonical `</think>` close is appended when missing | built-in |
| `--reasoning-loop off\|stop\|conclude` | reasoning-loop guard for thinking-enabled requests: end the reply or close the thinking when it keeps repeating itself (details under [OpenAI Chat Completions](#openai-chat-completions)) | `off` |
| `--default-reasoning-effort E` | effort for requests that name none: `none`, `off`, `minimal`, `low`, `medium`, `high`, `xhigh` or `max` | unset |
| `--vision` | enable media input and load Vision GPU allocations | off |
| `--vision-residency resident\|overlay\|cpu` | `overlay` keeps the Vision tower in pinned host memory and encodes each image inside a window borrowed from the evict-ranked text weight tail, so `--vision` no longer reserves device memory and `--kv-capacity auto` resolves the no-vision capacity; requires `--vision` and CUDA virtual memory management; Gemma 4 keeps its tower's blocks pinned and streams them through a two-block device window instead. `--vision-offload on\|off` is accepted as an alias for `overlay\|resident`. `cpu` decodes the tower to host FP32 and encodes on CPU threads with no device Vision memory (see [Vision residency](#vision-residency)); it caps `--vision-max-merged` at 256 unless given. Qwen3.8-Flash-Next keeps its tower resident | `resident` |
| `--vision-cpu` | `--vision` with `--vision-residency cpu` | off |
| `--vision-max-merged N` | merged-token budget of one media item, `[64, 16384]`; larger images and video frame pairs are downscaled at preprocessing instead of being rejected, and the overlay window is sized for it. Gemma 4 (at least 70): the most soft tokens an image or video frame takes, rounded down to its budgets 70, 140, 280, 560, 1120; an image takes 280 (70 at `detail: low`, this bound at `detail: high`), a video frame 70 | 16384 |
| `--no-cuda-graph` | disable CUDA Graph decode; Gemma 4, Flint, DeepSeek-V4.1 and Inkling 2 then keep 256 MiB free for kernel loading instead of their 320 MiB graph reserve | graphs on, except host or disk experts under WDDM |
| `--cuda-graph` | CUDA Graph decode also where it is off by default: Qwen3.5 MoE, Gemma 4, Flint, DeepSeek-V4.1 and Inkling 2 with host or disk experts on Windows and under WSL2, where such graphs hung ([Windows](build-windows.md#build)) | see `--no-cuda-graph` |
| `--gpu-clock-floor MHZ` | hold the graphics clock of the model's GPUs at MHZ or more while requests run and for 2 s after the last one (NVML locked clocks; an idle card then returns to the driver's clocks and idle power), so the stages of a layer pipeline do not wait at idle clocks (four RTX 3060 under Windows idled at 210 MHz between stages; two RTX 4090 under Linux kept their boost clocks without it, and decode stayed within 0.6 %). Giving the clocks back resets the cards' locked clocks, including a lock set before the start; a killed process leaves them locked until `nvidia-smi -rgc`. Needs administrator rights on Windows and root on Linux (a container usually lacks them); without them the start reports it and keeps the driver's clocks | off |
| `--cuda-graph-allowance-mib N` | total CUDA Graph driver-state allowance in MiB, subtracted from the KV sizing budget | computed |
| `--wddm-evictable-budget` | Windows builds: budget the KV cache against dedicated memory less the weights and a 512 MiB desktop floor, committing the device arenas at startup; another process taking memory can then slow generation | off |
| `--no-prefix-reuse` | disable compatible-prefix caching | prefix reuse on |
| `--use-alt-prefix-caching` | the hybrid prefix cache ([spec](maintainer/hybrid-prefix-cache-spec.md)), the default: content-addressed 64-token KV blocks shared across requests plus sparse state snapshots. It configures itself: `--kv-capacity` defaults to `auto` (free VRAM becomes Device block cache) and `--host-cache-mib` sizes the one pinned Host pool that blocks and snapshots share. Without this flag or `--use-original-prefix-caching`, an option only the checkpoint catalog serves selects the catalog instead: its capacities (`--device-state-slots`, `--host-state-slots`, `--host-kv-mib`, `--max-private-continuations`, `--max-shared-prefixes`, `--max-long-anchors-per-continuation`), its anchors and policies (`--auto-long-anchors`, `--long-anchor-spacing`, `--branch-anchors`, `--no-endpoint-anchors`, `--progress-anchor-tokens`, `--auto-prefix-grid`, `--derive-session-keys`, `--context-cache-policy`, `--release-diverged-checkpoints`, `--thorough-admission-search`, `--recency-eviction`, `--value-aware-demote`), the disk tier, slot files, several `--devices`, `--no-prefix-reuse` or a `--graft`. Named, the flag keeps the hybrid cache over several `--devices` (pipeline stages or `--tensor-parallel`) and rejects the other options instead. Gemma 4, Flint, DeepSeek-V4.1, Inkling 2 and Qwen3.8-Flash-Next keep their own context caches, which the catalog options configure; they refuse this flag, the hybrid options below other than `--prefix-cache-file`, and `--graft` at startup. Requests that share a new prefix with one still prefilling wait for its snapshot instead of prefilling the prefix again, which needs `--concurrent-prefill` to admit them meanwhile. On an RTX 3090 with Qwen3.8-27B (`rk4v4`, 131K context) the agentic replay of `bench/agentic_ab` (seed 42, half scale) ran with an average time to first token of 55.6 s instead of 97.9 s on the catalog, served 84 % of prompt tokens from the cache instead of 46 %, and finished in 43.6 instead of 60.2 minutes; its one history-edit turn took 389 s instead of 183 s, and decode ran 1.4 % slower | default |
| `--use-original-prefix-caching` | select the checkpoint catalog in place of the hybrid prefix cache. Rejected together with `--use-alt-prefix-caching` and with the hybrid options below | off |
| `--device-snapshot-slots N` | hybrid: Device state snapshot slots (`1..64`). Left at its default, the count drops, to one at the least, when the `--kv-capacity` asked for (or under `auto` one `--max-context` window beside the headroom) would not fit beside it, and startup logs `device snapshot slots 3 -> 1 to fit the requested KV capacity`; a given count is kept, and a capacity that does not fit beside it fails naming this option and the size of one slot | `min(max-concurrency, 8) + 2`, fewer where the KV capacity needs their memory |
| `--cache-taps-per-request N` | hybrid: new prefill state snapshots per request (`0..64`) | `8`; `2` without a Host tier |
| `--cache-tap-ladder N` | hybrid: history-snapshot ladder base G; flexible taps at `prompt − G·2^k` | `max(4096, 2 * prefill-chunk)` |
| `--cache-tap-min-gap N` | hybrid: minimum tokens between ladder snapshots | `max(1024, prefill-chunk)` |
| `--prefix-cache-file PATH` | hybrid: at startup, restore the Host tier from `PATH` if the file exists; when the server stops ([Stop the server](#stop-the-server)), save it there once running and queued requests are cancelled (every Host-backed snapshot and the block path it resumes through). A save cut short is abandoned and the previous file kept: one more Ctrl+C during the stop also deletes the unfinished `PATH.tmp`, while Windows ending a closed console's process about 5 s after the close leaves it until the next save, so stop large caches with Ctrl+C. `PATH` may be relative (resolved against the launch directory) or absolute, e.g. `--prefix-cache-file "e:\NInfer-Deploy-V3\file.cache"`. Its directory must exist, and the flag needs a Host tier (not `--host-cache-mib 0`). A file written for another artifact, KV format, speculative backend, RoPE scaling or `ninfer-serve` binary is ignored and replaced at shutdown. The startup log reports what was restored. Saving writes up to `--host-cache-mib` of data. Gemma 4, Flint, DeepSeek-V4.1, Inkling 2 and Qwen3.8-Flash-Next save and restore the images of their [context cache](#context-cache-of-the-other-families) instead, also beside the checkpoint catalog's options (`--host-kv-mib`, `--disk-kv-path`, `--slot-save-path`); the other families refuse it beside them at startup. | off: nothing is saved or restored |
| `--device-state-slots N` | extra Device checkpoint StateImages beyond the active-lane guarantee | `min(max-concurrency, 8)` |
| `--host-state-slots N` | pinned Host StateImage capacity | `8` |
| `--host-kv-mib N` | shared pinned Host Main/Backend KV byte capacity in MiB | `8192` |
| `--host-cache-mib N\|auto` | single pinned Host RAM ceiling for the whole retention tier in MiB. Hybrid mode: the slab pool KV blocks and state snapshots share, split at run time by eviction value; `0` keeps the cache on the Device only, and a nonzero budget below one snapshot is rejected. Default cache: the engine derives the Host StateImage slot count from the checkpoint inventory the capture path creates, spends the remaining state headroom on more long anchors per continuation when `--auto-long-anchors` is on, and gives Host KV the remainder. `auto` sizes it once the weights are loaded (and, for Qwen3.8-Flash-Next, its experts pinned) from the host memory still available, the smaller of the system's available memory and what the process's memory cgroup allows, less `--host-cache-reserve-mib` and, with Vision, the media caches, and never above `--host-cache-max-mib` or `--host-cache-percent` of the machine's memory; for a machine that serves this one process, since pinned pages cannot be reclaimed. Replaces `--host-state-slots` and `--host-kv-mib`, which are rejected alongside it. Qwen3.8-Flash-Next and Gemma 4 keep their sequences' state images within this budget (or `--host-kv-mib`). | hybrid `8192`; otherwise unset (component flags used) |
| `--host-cache-reserve-mib N` | with `--host-cache-mib auto`: host memory left free for what grows after startup (request buffers, the response store, graph instantiation) | `3072` |
| `--host-cache-max-mib N` | with `--host-cache-mib auto`: the largest budget it may choose, for a host whose memory other processes share | none |
| `--host-cache-percent N` | with `--host-cache-mib auto`: the largest budget as a percentage (1..100) of the machine's memory (physical, or the lower cgroup limit) | none |
| `--max-private-continuations N` | private continuation descriptor capacity | `2 * max-concurrency` |
| `--max-shared-prefixes N` | Engine-wide shared stable-prefix descriptor capacity | `max(max-concurrency, 7)` |
| `--max-long-anchors-per-continuation N` | private long-anchor limit per continuation; with `--auto-long-anchors`, `--host-cache-mib` raises it within the state inventory it funds and never lowers it | `2`, `4` with `--auto-long-anchors` |
| `--derive-session-keys` | a request that names no session -- Chat Completions and Messages carry none -- gets a key derived from its instruction messages and first user message, which stay fixed for the conversation's life. The conversation then keeps a session lineage and live-session retention for its checkpoints, as a Responses conversation does. A client compaction rewrites the first user message and starts a new key | off |
| `--auto-long-anchors` | the engine anchors up to that many message boundaries of every request itself, so a later request that rewrites earlier history -- a compacted or edited transcript -- resumes from the nearest retained anchor instead of root; each anchor costs a prefill split and a StateImage whether or not the client ever rewrites | off |
| `--branch-anchors` | before a request is planned, the engine finds the deepest point its prompt matches a retained conversation or shared prefix token for token; when that owner's checkpoints all end at least 1024 tokens below it, the request captures a private long anchor there, so the next request that diverges at the same point (an agent branching off a long shared history) resumes from it instead of re-prefilling the matched tail. Costs a catalog scan per planned request and, where it fires, a prefill split and a StateImage; it uses the long-anchor capacity. Setting it selects the checkpoint catalog. | off |
| `--no-endpoint-anchors` | do not keep endpoint anchors. By default a request that resumes a retained conversation at its endpoint and extends it keeps that endpoint as a private long anchor, taken from the resumed state before the new turn is prefilled (no prefill split), so a later request that diverges right there -- another reply to the same answer, an edited last message -- resumes from it instead of re-prefilling the conversation from root. Such a request keeps the conversation where the cache holds the branch beside it, and otherwise rewrites the conversation from the anchor, as a regenerated reply does from its turn checkpoint. On an RTX 4090 with Qwen3.8-27B (IQ3_S) and the default cache, the first token of such a branch of a 30.7K-token conversation came after 108-110 ms instead of 9.4-9.5 s; the continued turn that takes the anchor paid 7-8 ms more (110-111 ms instead of 102-104 ms), a Host copy of the 147 MiB state because both Device slots were taken. It fires where the endpoint lies at least 1024 tokens above the conversation's deeper long anchors, costs a StateImage per firing and uses the long-anchor capacity. Setting it selects the checkpoint catalog. | kept |
| `--progress-anchor-tokens N` | every prompt offers a private long anchor at each multiple of `N` tokens strictly inside it, so a prompt with no message boundary (one very long user message) holds checkpoints while it prefills. A client that times out or disconnects part way through such a prefill and retries resumes where the cancelled prefill stopped when its live state can be kept, and otherwise (under MTP until the last chunk) from the deepest anchor, instead of token zero. The anchors share `--max-long-anchors-per-continuation` with every other long anchor; each costs a StateImage and may split a prefill chunk. `0` disables; a nonzero value must be at least `256`. Setting it selects the checkpoint catalog; the hybrid prefix cache's ladder snapshots cover the same case. | `16384` |
| `--long-anchor-spacing N` | with `--auto-long-anchors`, the minimum token gap between automatic anchors, doubling per anchor walking back from the prompt end (anchor k sits at least `N * 2^k` tokens below the previous grid point), so short tool-loop turns do not each cost an anchor and deep history stays covered; `0` anchors every one of the last boundaries | `1024` |
| `--max-cache-markers-per-request N` | caller marker input-complexity bound | `4` |
| `--slot-save-path DIR` | enable `POST /slots/{id}` save/restore/erase with files in `DIR` (created at startup); see [Slots](#slots) | disabled |
| `--auto-save-evicted` | write an evicted session back to its bound slot file; requires `--slot-save-path` | off |
| `--disk-kv-path DIR` | disk tier under the Host tier; see [Disk tier](#disk-tier) | off |
| `--disk-kv-gib N` | disk tier budget in GiB | `64` |
| `--disk-kv-restore` | seed a new request's matching prefix from the disk tier | write-only |
| `--disk-kv-directstorage` | read restores through Microsoft DirectStorage; Windows builds with `-DNINFER_DIRECTSTORAGE=ON` only, untested | mapped reads |
| `--context-cache-policy default\|rolling` | `rolling`: within one cache session (a Responses `prompt_cache_key`), a capture that extends a resident checkpoint the request matched exactly inherits that resident's demand, so a conversation whose prompt only grows keeps rolling its frontier forward; with conversations sharing a prefix, one conversation's extension can evict the prefix the others use | `default` |
| `--concurrent-prefill` | admit waiting requests to free lanes while other requests prefill, instead of holding admission until the staged prefill finishes; without it a staged prefill whose last chunk can share a pass with others still admits them ([Execution behavior](#execution-behavior)) | off |
| `--kv-lease-growth` | admission reserves the prompt plus a 4096-token output window (or `--prefill-chunk` when larger) instead of the whole `max_tokens` budget and extends it at decode-round boundaries, releasing idle retained cache owners least recently used first when the pool is short, then [parking](#parking) a request; an answer whose smallest step does not fit and that nothing can be parked for ends with `finish_reason=length` before `max_tokens`; `--no-kv-lease-growth` turns it off | on past `--max-concurrency 8`, else off |
| `--recency-eviction` | pressure ranks private conversations and shared prefixes in one least-recently-used order (latest hit or publication): a request that does not fit gives up the fewest oldest owners that make it fit and spares those it does not need, instead of clearing every owner it cannot reuse; kept owners, shared prefixes included, are demoted to Host where it has room, and the search may fully evict only inside that tail and only an owner Host cannot take. A private checkpoint that finds the state pools full reclaims the idle conversation that is oldest in this order, not the oldest publication | off |
| `--value-aware-demote` | pressure search charges evicting a private conversation its rank by rebuild cost among the request's victims, so among otherwise equal plans it keeps the conversations most expensive to rebuild, demoted to Host, and evicts the cheapest; it only reorders a bounded search, which can then settle on a different plan | off |
| `--thorough-admission-search` | a new request's admission searches up to 250 ms for its reuse plan at every boundary, even while other requests decode (otherwise 50 ms idle, 10 ms busy), and a request whose plan saves more earns a longer base grant; every eligible option with an uncertain forecast gets its own short discovery grant (otherwise one per search), an option already generated for a candidate is always assessed, and the gain a search may spend against is the request's own re-prefill rather than a share of it per runnable request; a running decode can then pause up to that long when a request arrives | off |
| `--release-diverged-checkpoints` | a private checkpoint of one cache session whose next request diverges from it at the checkpoint's frontier keeps no retention value, so it is the first to go when the cache needs room; a checkpoint that merely cannot serve the request, another session's or a shared prefix, keeps its value. A client that switches back to an earlier branch of the conversation loses that branch's cache | off |
| `--no-thinking` | disable thinking by default | thinking on |
| `--preserve-thinking` | preserve closed-turn assistant reasoning by default | off |
| `--graft NAME=PATH` | load a [prompt graft](#prompt-grafts) a request may select by name; repeatable | none |
| `--default-graft NAME` | apply a loaded graft to requests that state none; `"graft": ""` opts out | none |
| `--lora FNAME[,FNAME...]` | load llama.cpp [LoRA adapters](#lora-adapters-and-control-vectors) that remove a residual direction, at scale 1; repeatable, at most 8 | none |
| `--lora-scaled FNAME:SCALE[,...]` | load adapters at the given startup scales | none |
| `--lora-init-without-apply` | start every adapter at scale 0, so only requests that name it run it | off |
| `--control-vector FNAME[,...]` | add llama.cpp [control vectors](#lora-adapters-and-control-vectors) to the residual at scale 1; repeatable | none |
| `--control-vector-scaled FNAME:SCALE[,...]` | add control vectors at the given scales | none |
| `--control-vector-layer-range START END` | add only the control vectors of layers START to END | every layer a file names |
| `--cors` | permissive browser CORS headers | off |
| `--usage-chunk-choice` | give the streamed usage chunk a zero-delta choice, for strict client parsers that reject the OpenAI-conformant empty `choices` array | off |
| `--temperature F` | process-level temperature override | unset |
| `--top-p F` | process-level top-p override | unset |
| `--top-k N` | process-level top-k override (`0..64`; zero selects the top-64 cap) | unset |
| `--min-p F` | process-level min-p override | unset |
| `--presence-penalty F` | process-level presence-penalty override | unset |
| `--frequency-penalty F` | process-level frequency-penalty override | unset |
| `--seed N` | fixed seed when a request omits one | fresh random seed per request |
| `--gumbel-sampling` | draw sampled tokens by Gumbel-max over keyed noise, and MTP-style and DSpark drafts as the drafter's own draws under that noise ([the CLI's coupled draws](cli.md#speculative-decoding)); a seed gives other tokens than the default draw | off |
| `--greedy` | force exact argmax for all requests | off |
| `--post-thinking` | sample the answer of every thinking request with the post-thinking preset once its reasoning closes | off |
| `--post-thinking-temperature F`, `--post-thinking-top-p F`, `--post-thinking-top-k N` | post-thinking overrides; each implies `--post-thinking` | preset |
| `--post-thinking-sampler temp=F,top_p=F,top_k=N[,min_p=F,presence=F,frequency=F]` | the same overrides in one flag | preset |

Context-cost coefficients resolve once at startup from generic defaults, matching compiled values,
and optional transfer or prefill entries from `--context-cost-presets FILE`. Prefill entries match
the hardware and a signature derived from the actual Text/Vision configuration, bindings and Uses.
A new representation without a matching measurement uses generic prefill coefficients. A malformed
file aborts startup; the operational context-cost record and JSONL `server_start` identify the
selected source.

Engine selects sampling defaults from the loaded architecture and the request's resolved thinking mode.
Qwen3.6-27B, Qwen3.8-27B and the artifacts built from it, and Qwen3.8-Flash-Next use
`1.0/0.95/20/0/0` for temperature/top-p/top-k/min-p/presence penalty in thinking mode and
`0.7/0.80/20/0/1.5` in non-thinking mode. Qwen3.6-35B-A3B differs only in its thinking presence
penalty, which is `1.5`.
Frequency penalty is `0` for all registered presets. Process flags override registered values,
request fields override process flags, and `--greedy` finally forces temperature `0`.
A request that offers tools (`tools` with a `tool_choice` other than `none`, on every protocol)
samples without the presence penalty unless the request or `--presence-penalty` sets one: a second
tool call repeats the first call's markup and function name, and under `1.5` the model drops calls
it would otherwise make. The request log records the resolved value.

### Post-thinking sampling

A thinking request samples its reasoning and its answer with one preset. Post-thinking sampling
switches the device sampler once, at the first decode round after the model closes its reasoning
block, to a second preset: the thinking preset with temperature `0.2`. A model that opens its
reasoning itself (Inkling 2, and Flint and Gemma 4 while thinking is on) switches when it closes its
first reasoning block, or at its first answer byte when it answers without reasoning. Gemma 4,
Flint, Inkling 2, DeepSeek-V4.1 and Qwen3.8-Flash-Next decode such a request without drafts until
the switch; on the other models, tokens that a speculative round accepts together with the close
keep the reasoning sampler. It is off by default. The server enables
it for every thinking request with `--post-thinking` or any `--post-thinking-*` override; a single
request enables it with a `post_thinking` object on Chat Completions, Responses or Messages:

```json
{"post_thinking": {"temperature": 0.1, "top_k": 10}}
```

The object accepts `temperature` (`0` or more), `top_p`, `top_k`, `min_p`,
`presence_penalty`, `frequency_penalty` and `seed`; an empty object selects the preset. Request
fields override the server's post-thinking flags, omitted fields come from the preset, an omitted
seed continues the request's seed, and `--greedy` forces temperature `0` in both phases. A request
without thinking (a raw completion prompt included), or one whose reasoning never closes, keeps its
original sampler. The JSONL
`request_done` record reports `post_thinking_sampling` when the switch happened.

For `C=--max-concurrency` and `H=--device-state-slots`, total Device StateImage capacity is `C+H`:
`C` slots guarantee active requests and `H` is a global checkpoint pool. A running request keeps
its own checkpoints (its prompt's rewrite checkpoint, its long anchors) until it finishes, so a
capture that would leave fewer free images than free request lanes goes to Host State, or without
Host State is skipped: with `H` smaller than `C` (the default past eight requests) every lane is
still admitted, and a request that skipped its capture resumes its next turn from an earlier
checkpoint. A Qwen3.5-core model keeps
`min(C, 8)` more images beside the catalog: the state where a stop string's match began, which a
turn returns to when the stop string ends it rounds later, so the next turn resumes there. Up to
eight requests each have one; past eight a request takes a free one when a stop string's match
begins, and a request that finds none free resumes such a turn's next turn from the prompt's
checkpoint. A start whose KV capacity does not fit beside them drops them and logs it; such a
turn's next turn then resumes from the prompt's checkpoint. Host State and Host KV are independent startup-fixed
pinned-memory capacities; Host KV is shared by Main and the selected Backend pool and is consumed in
physical page extents. `--no-prefix-reuse` selects root-only Engine mode and cannot be combined with
any of the seven explicit context-cache capacity flags, including zero-valued flags.

Run `./build/apps/ninfer-serve --help` for the exact option contract.

Serve writes human-readable operational records to stderr using
`YYYY-MM-DD HH:MM:SS.mmm  LEVEL  message`. Normal output covers material startup milestones,
readiness, request lifecycle, fixed-interval throughput, and shutdown; `--log-level debug` exposes
internal startup and resource-planning detail. FFmpeg's media-decoding messages are records
prefixed `media |`, so they never write inside the statistics panel: FFmpeg errors are warnings,
and its warnings and notices, such as swscaler's `deprecated pixel format` notice for each JPEG,
are `debug`. A terminal may use one transient line during startup, but Serve throughput is always a
persistent record. Redirected stderr contains no terminal control
sequences.

With `--log-stats-panel on`, on an interactive terminal that accepts VT cursor control and at `info`
verbosity or more, Serve pins a session statistics panel beneath the scrolling records.
Records scroll above it and remain in the scrollback; the panel is redrawn after each record and
left on screen as ordinary output at exit. It has one row over every completed request and, once
more than ten have completed, one over the last ten:

| Column | Aggregate |
|---|---|
| TTFT | mean time to first token |
| cached | prefix-cache hit tokens / prompt tokens |
| prefill | computed (non-cached) prompt tokens / prefill seconds, in tok/s |
| decode | output tokens after the first / decode seconds, in tok/s (per-request rate, not batch throughput) |
| `<DRAFTER>`, acc/rnd | model-drafter (MTP or DFlash) accepted / drafted tokens, and accepted tokens per model-drafted round; n-gram rounds are excluded |
| ngram, ng rnds | n-gram accepted / drafted tokens and verification rounds |
| archive | n-gram archive accepted / drafted tokens, shown once the archive has drafted |

The table is 77 columns wide, 86 with the archive column, so it fits a console window snapped to
half of a 1920-pixel screen; a narrower window cuts the rows at its edge.

Ratios and rates divide summed tokens by summed seconds, so each request weighs by its size. The
title counts completed, failed, cancelled, and rejected requests and, while throughput reporting is
enabled, the current running and waiting requests. The panel only reads the same outcomes as the
`req#N done` records; it changes no request behavior.

Pretty values use readable units and rounded rates; use the independent request JSONL for complete
fields and full precision. Operational records never contain prompts, generated text,
request bodies, credentials, or arbitrary client error messages.
If a tool marker is returned to text because its structure or tool identity cannot be represented,
Serve emits one warning with only the failure classification, never the generated markup.

## Structured request log

`--request-log-jsonl FILE` enables the machine-readable measurement log. The server opens `FILE`
in append mode and flushes every event, so successive model or MTP blocks may share one campaign
file. The parent directory must already exist. Failure to open the file aborts startup; the log path
is also rejected if it resolves to the model artifact.

Add `--request-log-jsonl profiles/bench/run/server.requests.jsonl` to the startup command to write
the log at that path.

Every line is one `ninfer_serve_request_log` schema-v30 JSON object. All events carry
`timestamp_unix_ms` and a process-unique `server_instance_id`; request IDs are monotonic only within
that server instance. Successful request-start records include request-scoped acquisition,
media-preprocessing wall/work, tokenizer, cache hit/miss/single-flight, and payload-size fields;
they do not infer request behavior from process-global counter deltas.

| Event | Contents |
|---|---|
| `server_start` | build version, artifact path, architecture, public name, actual formats and prefill signature; resolved Engine and context-cache capacities and switches, the rotation past the native window the Engine resolved (`engine.rope`: type `none` or `yarn`, factor, native window; Qwen3.8-Flash-Next reports it, the other families `null`), n-gram drafting options, thinking/non-thinking sampler defaults plus process overrides, thinking-history and thinking-budget defaults, Device arenas, the optional non-additive Vision layout inside the unified workspace, Host State/KV capacity and occupancy, KV sizing ledger, CUDA Graph allowance and measured cost, CUDA/GPU environment, redacted argv, and `arguments`: the redacted options the server runs with, its `--config` files merged under the command line ([launch configuration files](cli.md#launch-configuration-files)) |
| `request_start` | protocol, resolved sampler and seed, requested reasoning effort, actual initial thinking mode and optional budget, Responses semantic-change flag, output budget, stream/message/tool shape, the number of distinct banned words (`bad_word_count`) |
| `request_rejected` | parsed request shape, requested reasoning effort, media-item count, `phase: "prepare"`, and the exact HTTP status/type/code/parameter/message for a synchronous preparation rejection |
| `request_done` | finish reason, prompt/completion/cache/computed-prefill tokens, prefix reuse path, tool-call parse diagnostics, request-owned materialization cost/search diagnostics, thinking-budget application counters, reasoning-loop guard firing, answer-now closes, banned-word rewinds (`bad_words_rewinds`, `bad_words_dropped_tokens`, `bad_words_rewind_seconds`), [parks](#parking) (`kv_parks`), unrounded request-stage seconds, per-request Engine Host exposure, and complete speculative-decoding counters including n-gram and draft-archive counters |
| `request_error` | the resolved request configuration and the generation, cancellation, or pre-outcome transport terminal message |
| `throughput` | interval token/decode/context-cache pressure counter deltas, authoritative worker Host-work deltas, current scheduler/resource gauges, and decode-round batch statistics |

`requested_reasoning_effort` and `preserve_thinking` record the explicit options, or `null` when
unspecified. `enable_thinking` records whether the response starts in thinking mode.

`request_done.materialization` is the context-cache decision committed for that request: predicted
immediate, future-loss and total nanoseconds (`predicted_now_ns`, `predicted_future_loss_ns`,
`predicted_total_ns`, and `initial_predicted_total_ns` before search); `targets_evaluated`,
`projection_work`, `planning_elapsed_ns` and `search_elapsed_ns`; `stop_reason`; `budget_exhausted`;
`selected_degradation_units` and `selected_maximal_fallback`; `best_reuse_prompt_tokens`, the most
prompt reuse any admission candidate offered regardless of the plan chosen (beside a `root` plan, 0
means no reusable prefix was found and a large value means the planner priced reuse out); and the
optional-search accounting
`first_improvement_ns` (or `null`), `incumbent_improvements`, `search_work`, `search_granted_ns`,
`search_renewals`, `search_discovery_used`, `search_overshoot_ns`, `search_stop_phase` and
`search_boundary_limited`. Stop reasons are `no_pressure`, `queue_exhausted`, `target_budget`,
`expansion_capacity`, `time_budget`, `insufficient_expected_gain` and `work_budget`; `time_budget`
means the wall or control allowance ran out, while a request too cheap to justify optional search
reports `insufficient_expected_gain`. Search phases are `none`, `setup`, `construction`,
`assessment`, `expansion` and `refinement`. Search is bounded and heuristic; these diagnostics do not
claim model or global optimality, and aborted planning attempts are not published. With the
environment variable `NINFER_MAT_DEBUG` set, admission also writes its raw inputs to stderr: a
`[candgen]` line for each catalogued checkpoint it did or did not turn into a candidate, and
`[mat-debug]` lines for each identity cost, fast selection, assessed target and denied search step,
the last with the gain and economic bound behind the denial.
`cached_prefix_tokens` and `restored_host_bytes` describe a hybrid prefix-cache admission and are `0`
with the checkpoint catalog. `cached_prefix_tokens` is the longest prompt prefix held as cached KV
blocks, whether or not it was reusable: reuse also needs a state snapshot inside it, so a gap to
`prefix_cache_hit_tokens` is prefix lost to snapshot placement. `restored_host_bytes` is what the
admission copied back from the Host tier; those copies overlap the request's first prefill pass, so
their time is part of its prefill.

`request_done.result.tool_call_parse` records whether a complete marker was seen, the structured
call count, empty non-string arguments omitted during normalization, schema-mismatched arguments
preserved for consumer validation, `duplicate_parameters_repaired`, and a stable fallback reason. A
parameter named more than once in one call keeps its last value, as in JSON object syntax, and
counts once in `duplicate_parameters_repaired` for each repeat instead of demoting the call to text.
`forced_call_closed` reports a forced call whose closing tag (`</tool_call>`, or `<tool_call|>` for
Gemma 4) the decoder supplied. When the strict
pass rejects a region, `recovered` reports that a recovery pass still produced calls from it (with
`recovered_call_count` the calls only that pass kept), `malformed_call_reported` that an unreadable
call became a call to the reserved error tool, and `trailing_content_dropped` that text after the
last call was dropped. `recovered_from_reasoning` is true when the structured calls came from a
turn that ended inside its unclosed thinking. Fallback reasons are `none`, `malformed_structure`,
`invalid_tool_name`, `undeclared_tool`, and `trailing_content`. These counters contain no tool
arguments or generated text.

`request_done.timings_seconds` contains `prepare`, `ttft`, `vision`, `prefill`, `decode`, and `total`
as full-precision JSON numbers. Its `speculative` object contains `backend`, `draft_window`, `rounds`,
`drafted_tokens`, `accepted_tokens`, `fallback_steps`, and `accepted_per_position`, and under
`--adaptive-mtp` also `window_transitions` and `rounds_per_window`. Rates can be derived downstream
from raw token counts and seconds instead of rounded stderr strings. `ngram_rounds`,
`ngram_drafted_tokens`, and `ngram_accepted_tokens` are the part of `rounds`, `drafted_tokens`, and
`accepted_tokens` whose proposal came from n-gram copy drafting, and `ngram_archive_rounds`,
`ngram_archive_drafted_tokens`, and `ngram_archive_accepted_tokens` the part of those whose copy
source was the retained draft archive (see [n-gram drafting](ngram.md)). The
`speculative.ngram_archive` object reports that archive at the end of the request: `enabled` when
the server has one (`--ngram-archive-mib`), `bound` when the request was bound to a draft session,
`published` when its input and output were published into it, `generation` as the session's latest
completed generation, `sources` and `session_bytes` as the bound session's retained source count and
bytes, `total_bytes` as the whole archive's bytes, and `sampling_seed` as the effective seed after
request-domain separation for a request that named a session, otherwise `null`.

For `server_start.memory`, `workspace.capacity_bytes` is the only physical workspace allocation.
When Vision is enabled, `vision_workspace` reports the `residency` (`resident`, `overlay` or `cpu`),
the aggregate prompt and maximum-item token bounds plus encode peak and handoff layout/usage within
that same allocation; these bytes must not be added to `workspace.capacity_bytes`. The field is
`null` when Vision is disabled.
`cuda_graph_allowance_bytes` is the CUDA Graph memory the KV sizing reserved, and
`cuda_graph_measured_bytes` the Device memory graph preparation actually took at startup (`0`
without CUDA Graphs, `null` when no free Device memory was left to measure it by, as under WDDM
with the card full); the startup log warns when the second exceeds the first.

`server_start.engine` records `ngram_draft_window` and `ngram_min_match` (`--ngram-draft-tokens`,
`0` when n-gram drafting is off, and `--ngram-min-match`), the draft-archive budgets
`ngram_archive_bytes` and `ngram_session_bytes` (`--ngram-archive-mib`, `0` keeps drafting
request-local, and `--ngram-session-mib`), and `ngram_native_sessions`. Its `context_cache` object
records the resolved capacities and the `rolling_retention`, `release_diverged_checkpoints`,
`thorough_admission_search`, `recency_eviction`, `value_aware_demote`, `kv_lease_growth`,
`automatic_long_anchors`, `branch_anchors`, `endpoint_anchors` and `long_anchor_min_spacing_tokens` settings, the
cache `mode` (`legacy` or `hybrid`), the
`host_cache_budget_bytes`, and with the hybrid prefix cache a `hybrid` object with the resolved
snapshot slots, taps per request, tap ladder and minimum gap and whether the Host tier persists.

`request_done.engine_timing` separates FIFO `queue_wait_seconds`, blocking
`device_wait_exposed_seconds`, and five mutually exclusive Host-active exposure phases under
`host_exposed_seconds`: `engine_boundary`, `program_submit`, `program_post`,
`engine_commit_output`, and `engine_maintenance`. `total` is exactly their sum and excludes Device
wait. The nested `decode` object reports the request's decode-class Host exposure, Device wait, and
round count; `units` reports its prefill/control unit counts. In a compact batch every participating
request is delayed by the full round, so these values explain request latency but **must not be
summed across concurrent requests**.

The JSONL file contains no generated response text and never records an API-key value; `argv`
replaces that value with `<redacted>`. The existing stderr summaries remain available for operators
but are rounded and are not the aggregation source. Console lines use local
`[YYYY-MM-DD HH:MM:SS.mmm] [level]` timestamps. Engine runtime diagnostics are ordinary records
prefixed `engine |` that `--log-level` filters: the device route profile the Engine installs and a
calibration it runs are `info`; an ignored or unsaved profile, recovery from out of memory or,
with `--recover-invariant-failures`, from a broken invariant, and context stores rebuilt after it
are warnings; a worker crash or repeated recoveries that fail every pending request are errors. OpenAI Responses, OpenAI Chat, and Anthropic
generation requests receive a request ID when they enter synchronous preparation. Successful
preparation produces `request_start`; a preparation failure produces `request_rejected` without a
matching start. Later generation failures produce `request_error`. Schema/model validation
rejections before preparation and token-count-only calls are not measurement requests and do not
receive request IDs.

By default the server persistently reports aggregate activity every five seconds. `prefill` counts
prompt suffix tokens actually computed during the interval, excluding prefix-cache hits, as each
Engine step ends. Qwen3.8-Flash-Next on one GPU computes a span of up to 16 prompt chunks (eight
with device experts) layer by layer in one step, and counts each layer's share of the span's tokens
as the layer is queued, so the intervals inside a span show its rate; Gemma 4, Flint and
Inkling 2 count a prompt span of host or disk experts (up to eight chunks) when it ends. `decode`
counts tokens finally committed by decode rounds, excluding the first token produced by prefill.
For MTP, DFlash and DFlash2 this is the accepted committed output, not draft or rejected tokens.
Pretty `batch` and JSONL `average_size` are decode row-rounds divided by decode rounds during the
same interval. The
`running`, `prefilling`, `decode_ready`, `waiting`, `materializing`, `capture_pending`, and
`terminal_pending` fields are the Engine scheduler snapshot at the end of the interval. The JSONL
`context_cache` object reports selection, capture, transfer, COW, pressure spill, private/shared
owner degradation and eviction, private owner demotion to Host (`pressure.private_owners_demoted`, a
subset of `private_owners_degraded`), checkpoint drop, pressure search, budget exhaustion, maximal fallback, and historical-fork
counters as interval deltas; `occupancy` and `last_selection` are end-of-interval gauges. Materialization predictions are
request-owned and appear only on the corresponding `request_done` event. The top-level
`engine_recoveries` field is the interval delta of the worker-recovery counter described above; it
is not part of `context_cache` because a recovery is an engine-wide event, not a context-cache
operation.
`pressure.searches` counts plans accepted into Program resource transactions, including a transaction that later ends in
request-local abort; committed victim counters likewise report the resulting stable cache changes.
`salvage.published` counts cancelled requests whose live state was published as a continuation
endpoint at its last committed frontier, or, for a prefill whose live state cannot be (under MTP
before its last chunk), whose anchors were published as a continuation without an endpoint.
`captures.skipped` counts capture offers the Program declined because they were not physically
feasible: unlike `captures.aborted` it has no other trace, so it is the counter for silent retention
loss. `occupancy.device_main_kv_lease_pages` and `device_backend_kv_lease_pages` are the part of
`device_main_kv_pages` and `device_backend_kv_pages` that active requests hold as reservation but
have not yet written. `occupancy.device_kv_tokens` is the device KV's tokens of an Engine without KV
pages (0 where pages count it).

With the hybrid prefix cache, `context_cache.hybrid` is present once the cache has inserted a
block or holds a snapshot. `device_blocks` (Device-resident 64-token KV blocks), `evictable_blocks`
(those Device eviction may drop now), `tree_blocks` (blocks on the Device or Host), `snapshots`,
`host_capacity_bytes` and `host_used_bytes` are end-of-interval gauges; the rest are interval
deltas. `snapshot_hits` counts admissions that resumed from a snapshot and `reused_tokens` the
prompt tokens they reused. `blocks_inserted` counts new tree blocks, `blocks_reattached` blocks whose
existing tree entry took a request's Device pages, and `blocks_duplicate` committed blocks the tree
already held on the Device, whose pages were released. `taps_created` and `taps_skipped` count
planned prefill snapshots published and dropped, and `endpoints_created` end-of-answer snapshots.
`host_image_writes`, `host_block_writes`, `host_image_restores`, `host_block_restores`,
`host_write_bytes` and `host_restore_bytes` count Host-tier write-through and restores.
`evicted_blocks` counts Device block evictions, `host_snapshot_evictions` snapshots evicted from the
Host tier, `host_dead_reclaims` Host slabs reclaimed from KV that no snapshot can reach, and
`unbacked_node_losses` Device evictions of blocks with no Host copy, which remove them and the
blocks after them from the cache.

With Qwen3.8-Flash-Next and its n-gram table, `ngram_table` reports the interval's row reads:
`rows` the rows the passes addressed (16 a token), `resident_rows` those RAM served
(`ram`, `ram-hot`, or the `disk` row cache), `batches` the passes and `read_seconds` their read time
summed, `read_latency_us` the `p50` and `p99` of a pass's read as the upper bound of its
power-of-two histogram bucket, and `stalls` and `stall_seconds` the passes whose PLE layer waited
for its rows after the layers before it and the device time it waited.

With host- or disk-resident experts (Flash-Next, native Qwen3.5/3.6 MoE, Gemma 4), `experts`
reports the interval's routed (token, expert) pairs as `routes`, those served from a device slot as
`hits`, the pairs the CPU computed as `cpu_routes`, the experts copied into device slots as
`admitted`, the expert bytes copied to the devices as `transferred_bytes`, and the current number
of device `slots`. For native Qwen and Gemma, `admitted` and `slots` include the slots of layer
banks lent to the cache between prompts.

The JSONL `throughput.host_work` object is the aggregation authority: the Engine worker counts each
wall-time segment once, independent of batch size. `elapsed_seconds` contains the same five
mutually exclusive Host phases and their `total`; `device_wait_seconds` is separate.
`work_class_seconds` splits Host and Device-wait time into decode, prefill, and control classes.
`detail_subset_seconds` and `detail_invocations` expose admission, context-transaction, replica, and
stats-publication slow paths; these detail values are already contained in a top-level Host phase
and must not be added to `total`. Per-round, per-row-round, and per-invocation normalized values are
`null` when their denominator is zero. The stderr interval line shows only total Host milliseconds,
decode Host/device-wait microseconds per round, boundary, and maintenance; use JSONL for analysis.
Intervals with context materialization or retention activity are retained even when they contain no
token execution; only fully idle intervals are omitted. Downstream measurement should prefer the
raw counters and seconds over rounded stderr rates.

### Disk tier

`--disk-kv-path DIR` adds a disk tier under the Host tier. When a private continuation is evicted,
by pressure or by the catalog limit, it is written there before its memory is released: its KV pages
as a prefix chain, the StateImage at its endpoint, and the tail page and StateImage of its rewrite
seam and of its three earliest long anchors. The continuations still resident at shutdown are
written the same way. Pages are keyed by the prefix digest at their last token and by the execution
profile, so an identical prefix is stored once, and the files survive restarts. Each artifact (and
each [DSpine](maintainer/dspine.md) drafter beside it) gets its own subdirectory and each KV format,
stride and YaRN setting its own files, so one model or profile never restores another's KV. `--disk-kv-gib` (default 64) is the total budget, split
65/25/10 across Main KV, Backend KV and StateImages (85/15 without a backend); the least recently
used page goes first. The files are sparse until written, and a torn page fails its CRC and reads as
a miss. Gemma 4, Flint, DeepSeek-V4.1, Inkling 2 and Qwen3.8-Flash-Next keep a disk tier of their
own ([below](#context-cache-of-the-other-families)).

With `--disk-kv-restore`, a request with no resident prefix looks for the longest frontier `E` on
disk whose StateImage and KV chain match its own prompt, is admitted as reusing `E`, and has `[0, E)`
copied into its sequence before prefill starts at `E`; under MTP the StateImage's hidden state
extends the draft KV to `E`. A restore is abandoned after 8 seconds, and any miss or failure falls
back to recomputing the prompt, so a result never depends on the disk contents. Restores read with
eight threads and run on the engine thread, so other lanes pause during one; media prompts are never
restored. Without the flag the tier only writes. Writes of an evicted owner during admission proceed
a batch at a time between decode rounds; an owner released elsewhere is written within 20 seconds,
and shutdown writes for at most 60.

On Windows, a build configured with `-DNINFER_DIRECTSTORAGE=ON` fetches the DirectStorage 1.3
runtime and offers `--disk-kv-directstorage`: a restore then reads its pages into host memory
through a DirectStorage queue, every page of a staging batch in flight at once, instead of copying
from the mapped files. Each page is still checked against its CRC, and a batch that fails or does
not complete within 10 seconds falls back to the mapped reads. This path has been checked to compile
against Windows headers but has not been run.

### Context cache of the other families

Gemma 4, Flint, DeepSeek-V4.1, Inkling 2 and Qwen3.8-Flash-Next (with [dense Qwen4](qwen4-dense.md))
keep a context cache of their own: images of a sequence's whole state in pinned host memory, within
`--host-kv-mib` (or `--host-cache-mib`, 8 GiB by default). A sequence's state goes to an image
before another request takes the sequence, and so does the state where the frontend marks a prefix
that requests share, when copying it back costs less than computing it again; each family's guide
says what an image holds ([Gemma 4](gemma4.md#prefix-reuse), [Flint](flint.md#prefix-reuse),
[DeepSeek-V4.1](deepseek-v41.md#prefix-reuse), [Inkling 2](inkling2.md#prefix-reuse),
[Qwen3.8-Flash-Next](qwen3-8-flash-next.md#sequences-kv-and-the-context-cache)). A prompt on any
sequence resumes from the longest image it starts with. An image larger than the budget is not
kept, on disk either: Gemma 4 31B's of a 6,434-token prompt takes 3.1 GiB. Where a chat request's
last message ends, a sequence keeps a snapshot on the device instead of an image, which a repeat of
the prompt resumes from, and so does the next turn when the template renders what followed
differently; it goes to an image when another request takes the sequence. A next turn that keeps
what the template put after that message resumes past it: Gemma 4, Flint and Inkling 2 take the
sequence back to where the new prompt departs from what it read, when their sliding-window rings
still hold that position's window; DeepSeek-V4.1, whose images take about 1 KB a position, keeps an
image where the last message ends and its snapshot where the prompt ends. Beyond that:

- **A document, then another question.** A prompt whose last message holds at least 768 tokens
  also keeps an image inside it, at the last multiple of 256 tokens at least 512 tokens before the
  message ends; with a shorter last message after one that long, at the boundary between them;
  never inside an image or video, and none within 64 tokens of another state the prompt keeps. A
  later prompt with the same document and a different question of up to 512 tokens resumes there,
  in the same message or the next. Inkling 2 on an RTX 3090, a record table and a question in one
  5,130-token user message: a different question reused 4,608 tokens, and its prompt took about
  480 ms instead of 2,565 ms. With experts in host memory or the artifact's files each prompt step
  copies or reads the experts it routes to, so a checkpoint between two step ends would cost every
  such prompt one more pass of them; the checkpoint then moves down to the end of a prompt step,
  counted from where the prompt resumes (every span of up to eight chunks, 16,384 tokens with host
  experts on an RTX 3090 or RTX 4090, every chunk where the device cache holds every expert, and
  the prompt's other kept states), and a prompt with no such end in reach keeps none. A prompt
  chunk's rows round with the chunk, so a prompt whose checkpoint lies off that grid can get
  another reply with its experts off the GPU than on it (a 2,305-token Gemma 4 prompt cut at 1,792
  tokens against 2,048). On
  DeepSeek-V4.1 with host experts, a checkpoint inside the span had made a 4,808-token prompt take
  7.4 s instead of 5.2 s, and a different question then 2.0 s instead of 4.6 s; Gemma 4, Flint and
  Inkling 2 measured the same trade ([prompt
  spans](performance.md#prompt-spans-with-host-and-disk-experts)). Qwen3.8-Flash-Next keeps the state inside its
  span and needs no move. The prompt that keeps a checkpoint pays for it: Inkling 2's first
  question above took 2,597 ms instead of 2,472 ms without one (its last chunk runs in two steps
  and the image is copied), and on DeepSeek-V4.1 a 20,459-token prompt with its checkpoint at
  16,384 took 17.0 s instead of 14.9 s, since the state kept there makes blocks 21 to 39 run the
  two chunks before it ([the prefill tail](deepseek-v41.md#the-prefill-tail)); a different question
  then took 4.6 s instead of 13.7 s.
- **An edit before the last message.** A prompt that departs from what a sequence or an image
  read before its last message (an earlier message edited or dropped) resumes before that
  departure, and also keeps an image at the last multiple of 256 tokens at or before it, past where
  it resumed and at least 1,024 tokens in (128 on Qwen3.8-Flash-Next); never inside an image or
  video, and none within 64 tokens of another state the prompt keeps. The conversation's next
  prompt, which keeps that edit and departs after it, resumes there instead of at the shared
  prefix. Inkling 2 with host experts on an RTX 3060, three requests of a conversation whose
  fourth and then sixth message changed
  ([#547](https://github.com/iamwavecut/ninfer-all/issues/547)): the third, 60,444 tokens, reused
  30,464 instead of 11,162 and took 31.9 s instead of 49.3 s; the second, which keeps the image,
  took 48.7 s against 49.0 s.
- **Disk tier.** With `--disk-kv-path DIR` the least recently used images go to files, one each,
  in a directory per artifact, KV format and drafter beneath `DIR`, within `--disk-kv-gib`;
  without it they are dropped. A clean stop writes the images still only in host memory there too.
  With `--disk-kv-restore` a prompt also resumes from a file, also one a previous run left; without
  it the tier only writes. Inkling 2 with a 400 MiB host budget: the
  different question read its 320 MiB image back from disk, and its prompt took about 690 ms.
- **Prefix cache file.** With `--prefix-cache-file PATH` the server writes every image to `PATH` at
  a clean stop, the most recently used first, and reads them back at startup while the host budget
  holds them; a file another build wrote is not read. Inkling 2 after the probe above: 29 images in
  8.46 GB.
- **Session slots.** `POST /slots/{id}` saves and restores a sequence's session through the same
  images ([Slots](#slots)).

A prompt resumed from an image read back from the disk tier, the prefix cache file or a slot file
gets the same greedy tokens and log probabilities as one resumed from the image the live server
kept (Inkling 2, four questions after a restart, each way).

## Execution behavior

The server owns one resident Engine with a startup-fixed capacity of `1..64` active generation
requests (`1..8` with a block drafter). At each decode boundary, every decode-ready request is
compacted into one batch and processed by one model traversal and, when graphs are enabled and the
batch has at most eight requests, one exact-batch CUDA Graph replay; a batch of more launches its
kernels directly. Rounds of drafts verify at most eight requests. With MTP, a batch of more decodes
without drafts; a Qwen3.5-core model runs the MTP layer over each request's sampled token, so MTP's
KV keeps pace and the next round of eight or fewer drafts again.
A request joins that batch only after its staged prefill finishes; when it completes or is
cancelled, the next boundary rebuilds the batch without an empty row. A staged prefill holds
admission back until it finishes, unless every staged prefill has only a last chunk left that can
share a pass (below). With `--concurrent-prefill` waiting requests are still admitted to free lanes
while others prefill, so a new request's admission and prefill overlap the prefill and decode of
the others. Whenever admission is open, every waiting request a free lane can take is admitted at
once. Each prefill unit advances one chunk of the staged lane with the shortest remaining prompt,
so a short or prefix-cached request is not held behind a long prompt for its whole prefill; a lane
passed over eight times runs next, so a long prompt is not starved. On a Qwen3.5-core model, when
that chunk is the last of a text prompt, the last chunks of other staged lanes ride along in the
same pass, up to `--prefill-chunk` tokens together: one pass over the model instead of one per
request; a request under a grammar samples its row with its own first mask. A last chunk
shares a pass unless the prompt has media, an exact cache tap or capture lies in the chunk,
the speculative drafter works over it (a request that drafts runs its drafter over its prompt; a
decision read does not), or the model is split over several devices. `/v1/load` and `/stats` count
these passes as `shared_prefill_passes`. Requests that arrive together share them best:
`submit_group` puts several requests in the queue at once, so the first does not start alone before
the others arrive. A branched read, the decision and rerank endpoints' reads of one request, runs
its state's last chunk and its branches as blocks of these passes, up to 64 blocks a pass.

Gemma 4, Flint, Inkling 2 and DeepSeek-V4.1 share prompt passes too. The prompt step of the
request with the shortest remaining prompt takes the next steps of other text prompts that are
prefilling, shortest remaining first, while they fit `--prefill-chunk` tokens together; a step that
does not end its prompt may take the room that is left, 64 tokens at least. Every layer's products,
norms, routers and experts take the rows of all the prompts in one call, so the weights are read
(and missing host or disk experts are copied) once a pass instead of once a prompt, and the first
tokens of a burst of short prompts come after one pass instead of one pass and its decode rounds
each. Each prompt keeps its own keys, values, windows, recurrent states and Engram history. A row's
arithmetic follows the width of its pass, as in a decode step of several requests, so a prompt in a
shared pass and the same prompt alone may round differently. A prompt runs alone when it has media
or branches, when the model drafts with a DSpine drafter (on Inkling 2 also a DFlash2 drafter), for
a prompt span of host or disk experts (a step of several chunks run block by block), on
DeepSeek-V4.1 for a step in which its prefill tail skips rows of blocks 21 to 39 (the early
chunks of a long prompt), and when a prompt it could start from the stored prefix of a prompt in
the pass waits for that prefix.

On a Qwen3.5-core model the waiting one-token requests (decision reads) are ordered by remaining
work, as PrefillOnly (arXiv 2505.07203) schedules prefill-only jobs: they trade the queue positions
they hold, the fewest prompt tokens (branches included) first, less 4,096 tokens per second waited,
so a long read is not starved. Other requests keep their positions, and while the scheduler protects
a blocked head nothing moves. Gemma 4 and Flash-Next admit in arrival order.

`--max-pending-requests` bounds the requests waiting behind the active set. The total generation
request lifetime capacity is `max_concurrency + max_pending_requests`, including requests still in
CPU/media preparation and completed model results whose response has not yet been released. A full
capacity returns HTTP 429 with code `server_overloaded`. Token-count requests (Anthropic
`count_tokens`, Responses `input_tokens`) run the same preparation without generating; a separate
capacity of the same size bounds how many run at once, and beyond it they are rejected as
overloaded, as generation requests are. The absolute
`--pending-timeout-ms` deadline starts before preparation, covers media acquisition and Engine FIFO
waiting, and returns HTTP 503 with code `request_queue_timeout` if admission does not occur in time.
There is no admission ETA or unbounded overflow queue. Because there is no preemption, a queued
request waits out the generations ahead of it, so the deadline has to be scaled to the longest
response the deployment allows rather than to a connection timeout: at C1 on an RTX 3090 a single
6,500-token response occupies the engine for about 106 seconds. The 600,000 ms default admits a
queued caller behind roughly ten such responses; lower it only to fail fast on purpose.

Without `--concurrent-prefill` one request owns the staged prefill at a time (or several whose last
chunks share a pass), and before each prefill chunk the executor runs
`--decode-rounds-per-prefill` decode rounds while other requests generate (by default the chunk
over 64: 8 at chunk 512, 16 at 1024; proportionally fewer, at least one, before a shorter prefill
unit such as a short prompt's), so `--prefill-chunk` sets the worst-case pause every active
stream sees while a new prompt is ingested, and the decode rounds set how much of the GPU the
streams keep meanwhile. With strict alternation (`1`) a stream got one token per chunk. The
following measurements predate the decode rounds and used strict alternation: on an RTX 3090
ingesting a 4,900-token prompt behind four active streams, the largest inter-token gap measured
1,043 ms at chunk 1024, 515 ms at 512, and 312 ms at 256, against an 82 ms median decode interval;
the ingesting request's own prefill rate fell only from 1,135 to 1,130 to 1,110 tok/s. Prefill is
not batched across requests at any chunk size, so a smaller chunk trades almost no ingestion
throughput for a proportionally smaller stall. The shipped concurrent launcher uses 512.

A large chunk pays off where a prefill step reads the weights once for all its tokens, as the cuBLAS
prefill route does (`--prefill-cublas`). `--prefill-stall-budget-ms` keeps that chunk for a prompt
that prefills alone and cuts a step only while other requests generate: to the largest multiple of
128 tokens, at least 512, that the prefill cost model, scaled by the observed to predicted step
times, expects to fit the budget. A deeper prefix costs more attention per token and is cut harder.
`ninfer:paced_prefill_steps_total` counts the steps it cut and
`ninfer:paced_prefill_deferred_tokens_total` the prompt tokens they left to later steps. On an RTX
3090 with Qwen3.8-27B (DFlash2, chunk 2048, cuBLAS prefill), a 15.6K-token prompt arriving next to
a generating stream paused that stream for up to 0.83 s per step without a budget, 0.35-0.36 s at
250 ms and 0.59-0.62 s at 500 ms; the new prompt's first token came 11% and 2% later.

Past `--max-concurrency 8` the budget is `round`: the decode rounds' measured time, with steps
down to 256 tokens. A step of 256 tokens still takes several rounds, so the pause stays above two
rounds; it is the step that bounds it. On an RTX 3090 (`--kv-dtype rk8v4`), clients that each send
a 2,000-token document and read 256 tokens (`serve_load.py --profile document`), November 28, one
run each; the shortest step is set at 128, 256 and 384 tokens to show the trade:

| Model, requests | Prefill steps | Inter-token p50 / p99 | First token p50 | Output |
|---|---|---:|---:|---:|
| Ternary Bonsai 2, 64 | whole chunks (`--prefill-stall-budget-ms 0`) | 17.6 / 438.0 ms | 35.5 s | 219.4 tok/s |
| Ternary Bonsai 2, 64 | `round`, steps down to 384 tokens | 15.5 / 160.8 ms | 37.2 s | 211.3 tok/s |
| Ternary Bonsai 2, 64 | `round`, steps down to 256 tokens (the default) | 15.8 / 122.1 ms | 38.5 s | 206.1 tok/s |
| Ternary Bonsai 2, 64 | `round`, steps down to 128 tokens | 17.7 / 100.9 ms | 42.9 s | 184.1 tok/s |
| Qwen3.8-27B, 32 | whole chunks | 30.5 / 752.5 ms | 32.7 s | 110.3 tok/s |
| Qwen3.8-27B, 32 | `round`, steps down to 384 tokens | 26.5 / 393.3 ms | 33.8 s | 109.5 tok/s |
| Qwen3.8-27B, 32 | `round`, steps down to 256 tokens (the default) | 26.4 / 267.5 ms | 33.9 s | 108.1 tok/s |
| Qwen3.8-27B, 32 | `round`, steps down to 128 tokens | 29.9 / 200.1 ms | 38.9 s | 94.7 tok/s |

Qwen3.8-27B ran its default drafts with `--max-concurrency 32 --max-context 2560` (64 requests'
recurrent state does not fit a 24 GB card beside its weights); one of its 32 documents exceeded
2,560 tokens and was refused, so its rows count 31. Streams that decode beside new prompts pause
a third (Qwen3.8-27B) to a quarter (Bonsai 2) as long at the 99th percentile as with whole chunks,
and the GPU delivers 2.0% and 6.1% fewer tokens: each cut step adds a decode round that reads the
weights for the few requests then generating. Steps down to 128 tokens pause 25% and 17% shorter
for 12.5% and 10.7% fewer tokens than 256. `--prefill-stall-budget-ms 0` gives the throughput back.

Input memory is bounded by the outstanding-request count and the per-request
`--max-request-mib` limit. Media requests additionally share one preparation permit, so a waiting
media request retains the same cancellation and timeout deadline. Model output is bounded by the
same finite request count and each request's effective output-token limit; output callbacks and
network serialization run outside the GPU executor and do not delay formation of the next batch.

`--max-context` is each sequence's logical ceiling. `--kv-capacity` fixes the shared Main Text KV
pool used by active requests and retained prefixes. `auto` accounts for the complete enabled runtime
and leaves 1 GiB of sizing headroom; omitting the option makes it follow `--max-context`. An
explicit capacity leaves 64 MiB of each device free: CUDA loads a kernel on its first launch, and a
request can reach kernels that startup did not launch, such as the last chunk of a long prompt. The
CUDA Graph driver-state allowance reserved against that budget is computed from the enabled
graph profiles and concurrency unless `--cuda-graph-allowance-mib` supplies an explicit total; a
too-small value risks CUDA out-of-memory at graph capture and a too-large one shrinks the KV pool.
Capacity resolves once at startup. The reservation also holds the Device state slots beyond one per
lane: the hybrid cache's `--device-snapshot-slots` (about 75 MiB each for Qwen3.8-27B with
`--gdn-state-fp16`) or the catalog's `--device-state-slots`. A default snapshot slot count gives
way to the capacity: when an explicit `--kv-capacity`, or under `auto` one `--max-context` window
beside the headroom, does not fit beside them, startup keeps the most slots that let it fit, down to
one, and logs the change. A start that still does not fit fails with the bytes it needs and names
what to lower: `--kv-capacity` or `--max-context` (`--kv-headroom-mib` under `auto`) and, while
more slots are held than the cache needs, the slot option with the size of one slot.

Admission reserves the full prompt-plus-effective-output page entitlement through request
completion. A request remains queued until a legal resource plan can satisfy that entitlement.
With `--kv-lease-growth` admission instead reserves the prompt plus a bounded Device KV window over
the remaining output (4096 tokens, or `--prefill-chunk` when larger) and extends it at each
decode-round boundary, so a client that asks for far more output than it generates does not hold
the prefix cache out of the pool. When the pool cannot extend the window, idle retained cache
owners are released least recently used first; if that is not enough, a request is parked.

### Parking

A parked request's sequence ends after its current decode round, its state goes to the prefix
cache as a finished turn's does, and the request queues again at the head of the queue with its
generated tokens as part of its prompt. Its client's stream stays open and pauses; when the pool
has room again the cache resumes the request from the deepest state it holds (the Device blocks
that are left, or the Host pool `--host-cache-mib` sizes) and the stream continues where it stopped.
A parked request does not expire in the queue (`--pending-timeout-ms`). The request whose window
cannot grow parks itself, except the oldest active request (by arrival), which is never parked:
the youngest decoding request parks for it, and it sits out the rounds until the pages come back.
The pool holds at least one `--max-context` window (a page per lane where that is more), so the
oldest request alone always reaches its end. Only when nothing can be parked (the oldest request is
the only one decoding, or the others prefill) does the request complete at the frontier its window
covers and report `finish_reason=length` before reaching `max_tokens`. A branched read
(`Engine::submit_branches`) is never parked. Parks show in `/metrics`
(`ninfer:kv_lease_parked_requests_total`, `ninfer:parked_requests`) and in the request log
(`kv_parks`).

On an RTX 3090 with Ternary Bonsai 2 (`--max-concurrency 64 --max-context 8192 --kv-capacity
173760 --kv-dtype rk8v4 --spec none`), 64 clients that each ask for 7,000 tokens at once need
448,000 tokens of KV, 2.6 times the pool. Without parking 38 of the 64 answers ended at 4,053 to
5,396 tokens, 351,021 tokens in all, in 521 s. With parking 25 requests parked once each, every
answer reached 7,000 tokens, 448,000 in all, in 691 s: 648 against 673 tok/s (-3.7%); the
inter-token p99 was 120.8 against 121.4 ms, and the last request's first token came at 462 s
against 235 s.

### Default output limit

A request that omits its output limit (`n_predict`, `max_completion_tokens` and `max_tokens` on Chat
Completions, `max_output_tokens` on Responses, `max_tokens` on Messages) receives the largest budget
that still lets every configured lane be admitted at the same time. Once its prompt is prepared, the
Engine finds the largest output whose admission entitlement -- Main KV pages for the prompt and
output, plus the MTP draft-window or DFlash backend KV pages when speculation is on -- fits one
lane's share (`1/--max-concurrency`) of each KV pool, and clamps it to the remaining context
(`--max-context` minus the prompt). With the prefix cache on, a Qwen3.5-core lane also keeps pages
of its share free for the cache's snapshot copies: one per snapshot a request may capture (the
hybrid cache's `--cache-taps-per-request`, 8 with a Host tier; the catalog's 7 prompt candidates)
plus one. A snapshot whose frontier falls inside a 64-token page copies that page, and a repeat of
the prompt that resumes there keeps the copy pinned while it takes its own. Neither page is part of
a request's entitlement, so an entitlement that fills the pool leaves a repeated prompt no such
snapshot to resume from. With one lane, or a pool of at least `--max-concurrency` times
`--max-context` plus those pages, the budget is the whole remaining context, so long reasoning runs
are not cut at an arbitrary count; with one lane and `--kv-capacity` equal to `--max-context` it is
the remaining context less those pages (576 tokens with a Host tier). With several lanes over a
smaller pool, each limitless request stays inside its share and they all run concurrently. A prompt
that leaves no output beside the spare pages is sized without them, and one that alone overruns one
lane's share can never run beside full-share lanes, so it keeps the whole remaining context.

A `max_tokens` value is a KV **reservation** — the engine allocates Main KV pages for prompt + output
plus speculative backend pages against `1/--max-concurrency` of each pool before the request starts.
A client that requests the whole remaining context (`max_tokens = context_window - prompt_tokens`)
therefore reserves essentially the entire pool for that turn; when the request completes, its
retained checkpoint still owns those pages, and the next turn's admission depends on evicting or
demoting that retained state.

A run that exhausts the budget finishes with `finish_reason:"length"`, Responses `incomplete` with
reason `max_output_tokens`, or Anthropic `stop_reason:"max_tokens"`, or
`stop_reason:"model_context_window_exceeded"` when the budget was the remaining context. An explicit
request limit always wins, and `--default-max-tokens N` replaces the derived default with a fixed
cap (still bounded by the remaining context). An explicit limit whose entitlement fills the pool
runs, but publishes no snapshot inside a page and resumes from none. Chat Completions
`max_tokens: -1`, llama.cpp's "no limit" that its WebUI sends by default, always receives the
derived budget, even with `--default-max-tokens`. The JSONL request record reports the budget actually submitted as
`requested_output_tokens`.

Each reusable checkpoint contains KV and complete continuation state. At admission, capture, and
finish boundaries, resource pressure may keep it on Device, move its StateImage and/or KV replicas
to pinned Host memory, or evict it. The planner compares incoming-request work with the later
recovery cost imposed on retained checkpoints. Active requests retain their state and completion
reservations, and placement choices preserve model semantics. The full policy and invariants are
defined in [Resource scheduling and context cache](maintainer/resource-scheduling-and-context-cache.md).

Compatible prefixes are reused for both text and multimodal histories unless the server starts with
`--no-prefix-reuse`. A multimodal hit additionally requires matching token types, three-axis MRoPE
positions, encoded-media digest, grid, and consumer spans. Media wholly inside a matched prefix
skips Vision execution, while new suffix media is encoded normally. The completion log reports the
reused token count as `cache=`.

The completion log reports one of six reuse paths: `root`, `private_endpoint`,
`private_turn_closure`, `private_response_replay`, `private_long_anchor`, or
`shared_stable_prefix`. Reuse validation covers KV, recurrent state, hidden state, selected-backend
state, and the exact prompt frontier. With stable `preserve_thinking=true`, the auxiliary checkpoint
rolls to the message frontier immediately before the current response's deterministic generation
prologue. A normalized response, compact-summary instruction, or replacement user suffix therefore
replays the small generation prologue and only the changed suffix while retaining the complete
stable conversation prefix. Stable `false` places the turn-closure checkpoint before the first
assistant opener in the open turn, so closing that turn can recompute its opener and omit its
reasoning without discarding the preceding conversation.

`preserve_thinking` selects the capture frontier for newly created checkpoints. Existing exact
checkpoints remain reusable across a mode change. If the desired boundary is behind the selected
reuse frontier and has no snapshot, the Engine keeps the valid hit and defers the new checkpoint. A
later request that diverges before every retained checkpoint starts from root. The JSONL completion
record exposes the restored checkpoint as `prefix_reuse_path`. Reasoning-effort changes participate
in rendered-token identity and exact-prefix selection.

An appended mid-conversation system message is an ordinary prompt suffix, so an unchanged prior
history remains eligible for `private_endpoint`. If the client modifies, removes, or moves a
historical system message, the token prefix genuinely differs and a miss/reset is correct.

Speculative backends preserve protocol output shapes, stop behavior, and usage accounting. If a stop
truncates a multi-token MTP, DFlash or DFlash2 round, the Engine commits the exact accepted target prefix so
a following compatible turn can reuse it. Output-limit and context-capacity finishes map to
`length`/ `max_tokens`; ordinary model or string stops map to `stop`/ `end_turn`.

Function tools are rendered into the model prompt and generated calls are parsed into protocol
responses. NInfer does not execute tools or constrain their arguments. Final JSON responses can
use [structured output](#structured-output).

Prompt-token usage includes chat-template and expanded media tokens. Generated-token usage comes
from accepted output token IDs, including a stop token whose decoded text may be withheld.
