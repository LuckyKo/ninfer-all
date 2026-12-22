# Video engine capability + topology map (ninfer-all / basalt / llama-autoloader)

Date: 2026-12-15. Author: ninfer-video-map (researcher). Mode: factual mapping, no plan.
Confidence labels: **CONFIRMED** = read the artifact myself this session; **HIGH** = sub-agent
read verbatim and I spot-checked; **INFERRED** = derivation/argument, not directly observed.

---

## Executive summary

1. **The task's premise about ports is wrong in an important way.** Port **9018 is served by
   `basalt.exe`, not ninfer**. Port **9027 is `ninfer-serve.exe`**. Port **1234 is the autoloader's
   own client-facing forwarder**, not an LMS-omni/LFM3 endpoint. CONFIRMED.
2. **The two served qwen checkpoints have different video stories, and neither is image-only.**
   - 9018 `Swift-Qwen4-35B-A3B-NVFP4` (basalt): image encoder **on**, video path **code-complete but
     disabled at runtime because FFmpeg DLLs are missing** — an environment miss, not a checkpoint limit.
   - 9027 `qwen3_8_27b_swift15_nvfp4full-dflash2` (ninfer): the `.ninfer` bundle **contains a
     `qwen3_5_vision` tower with `temporal_patch_size: 2`** and ships a
     `video_preprocessor_config.json` resource. ninfer itself accepts and decodes whole video files
     natively with an in-tree FFmpeg decoder. CONFIRMED by reading the bundle manifest bytes.
3. **Embeddings never leave basalt's process.** Basalt computes vision embeddings itself and feeds
   them to *its own* forward pass via an `SVE1` file/handle — it does not send frames or embeddings
   to ninfer or llama.cpp. ninfer likewise projects internally: **ninfer has no pre-computed-embedding
   input API at all** (0 hits for `precomputed|external_embeddings|"embeddings"` as an input field).
   Therefore "how does a basalt ENCV embedding reach the ninfer engine process" has the answer:
   **it doesn't — the two engines are independent backends behind one launcher.** CONFIRMED.
4. **Native whole-clip time-aware video exists on both sides**, with hard budgets:
   ninfer: 600 s / 100k source frames / ≤768 sampled frames @ 2 fps / ≤32768 aggregate vision
   tokens per prompt (16384 per item). basalt: same 600 s / 768 frames @ 2 fps, aggregate video
   budget 12288 tokens (qwen4 dialect) / 16384 (A3B vision geometry). Frame-sequencing is **not**
   the ceiling; **token budget + downscaling** is.

---

## 1. TOPOLOGY — CONFIRMED

### Which binary serves which port (live argv echo)
Launcher tree: **`N:\work\stuff\Beta\llama-autoloader`** (branch master, HEAD `10715d3`, clean).
Note the task's path `N:\work\WD\stuff\Beta\llama-autoloader` **does not exist**.

- **9018 = basalt**, model `basalt-swift-qwen4-35b-a3b-nvfp4`
  `logs/console.log:50149` (and 33189 for the older `basalt-qwen4-35b-a3b-nvfp4` card):
  ```
  Launching basalt for basalt-swift-qwen4-35b-a3b-nvfp4 on port 9018
  argv: N:/work/WD/basalt/bin/basalt.exe serve --config ...\temp\basalt\basalt-swift-qwen4-35b-a3b-nvfp4.json
        --port 9018 --host 127.0.0.1 --max-context 131072 --kv int8 --ple-io ram --gpu 0 --vision dynamic ...
  ```
  (later launches additionally carry `--temperature/--top-p/--top-k/--min-p/--thinking-temperature`;
  `--vision dynamic` is constant.)
- **9027 = ninfer**, model `qwen38-27b-swift15-nvfp4full-dflash2`
  `logs/console.log:33041` / `:49899`, full argv at `console.log.4:33042`:
  ```
  Launching ninfer for qwen38-27b-swift15-nvfp4full-dflash2 on port 9027
  argv: ...\backends\ninfer-win-x86_64-nvidia-cuda13.4-120a-custom-9f4ed21e\ninfer-serve.exe
        N:/work/stuff/Beta/NInfer/qwen3_8_27b_swift15_nvfp4full-dflash2/qwen3_8_27b_swift15_nvfp4full-dflash2.ninfer
        --port 9027 --host 127.0.0.1 --model-id qwen38-27b-swift15-nvfp4full-dflash2
        --slot-save-path ... --vision --max-context 131072 --devices 0,1 --gdn-state-fp16 --kv-dtype rk8v4
        --max-concurrency 1 --default-max-tokens 32768 --spec dflash2 --draft-tokens 7 --lm-head-draft ...
  ```
- **Engine exclusivity per port (evidence of absence):** across all rotated logs, port 9018 has
  **0** `Launching ninfer|strata|llama` lines; port 9027 has **0** `Launching basalt|strata|llama`
  lines. Each port belongs to exactly one engine family.

### Port 1234
- `start.bat:1` verbatim: `python server.py --port 1234`; `restart.bat:78` same.
- CLI `--port 1234` **overrides** `config.yaml:91 launcher.port: 9124`.
- `--port` is the autoloader's single **client-facing MAIN port**, owned by a RawTCPForwarder that
  relays `/v1/chat/completions`, `/completions`, `/embeddings` straight to whichever backend is
  loaded (`server.py:7513-7515`, `:7753-7758`; `tcp_forwarder.py:753-754`). uvicorn/FastAPI binds a
  separate internal port **1235** (`server.py:7543`). Engines take `base_port: 9001` + n
  (`config.yaml:89`).
- **No `lms`/`LFM`/`lfm` string appears anywhere in autoloader source.** A `N:\work\stuff\Beta\LFM\`
  dir exists but is not wired to the autoloader. HIGH that 1234 is not an LMS-omni/LFM3 endpoint.

### Who calls whom at inference time
Client → **autoloader :1234** → raw TCP relay → **one loaded backend** (basalt :9018 **or**
ninfer :9027 **or** strata etc.). Engines are **siblings, never chained**. Basalt is a standalone
engine that runs its own CUDA prefill kernels (`src/prefill/i8_gemm.cu`) and per-arch model runners
(`src/models/qwen4exp/`, `glm5next/`, ...), printing its own `READY <max_context>` banner
(`program/serve/session_engine.cpp:116`). There is no HTTP/socket client from basalt to ninfer
anywhere in the video path. CONFIRMED.

The autoloader **does not parse or gate multimodal content**: `supports_video` = 0 hits,
`image_url` = 0 hits in its source. It only derives a `multimodal` metadata flag for the model list
from tags/`model_type`/`has_mmproj` (`server.py:6795-6800`). So capability is owned entirely by the
engine. CONFIRMED.

### Where video embeddings go — the key structural answer
Two entirely separate mechanisms, neither of which crosses the engine boundary:

**A. Inside basalt (9018), embeddings are produced and consumed by basalt itself:**
- Sidecar/in-engine encode: `session_swap.cpp:227` `session().encode_patches(...)` runs the vision
  encoder → embedding rows → `write_record` `session_swap.cpp:198-202` serializes
  `hdr[5] = {kEmbeddingsMagic(0x31455653 = "SVE1"), n, grid.nx, grid.ny, width}` + `n*width` floats,
  one record per 2-frame group. CONFIRMED.
- Engine-side consumption: `session_request_read.cpp:68` reopens the `.sve`, validates the magic, and
  splices the float rows at each **pad-token run** (`image_pad_id`/`video_pad_id`,
  `session_request_read.cpp:51-53`), asserting `hdr[1] == run` (`:73`). There is also an
  `SVM1\n<handle>` manifest variant (`serve/engine/vision.py:496`; read at
  `session_request_read.cpp:48`) for the cached-media path — still embeddings, via handles.
- The request body carries **token ids + an embeddings file path/handle, never pixel frames**.
- ENCV wire command: `f"ENCV {video} {out} {words}\n"` (`serve/engine/vision.py:547`), parsed by
  `parse_encv` (`src/vision/video.cpp:145-168`). **Recognized options are exactly three:**
  `fps` (0<fps≤60, `video.cpp:162`), `max_frames` ([4,768], `:163`), `max_tokens` ([16,1<<20], `:164`);
  anything else is rejected (`:165`). Reply line: `OK <groups> <nx> <ny> <ms> <time,time,...>`
  parsed at `vision.py:174-177`; errors `ERR <msg>` → `ValueError` (`vision.py:531-534`).
  So: **no `sample_indices`/`grid_thw`/`pixel_values`/`features` fields exist on the ENCV wire** —
  those names do not appear in the protocol at all (they are internal C++ helpers or HF-python names).

**B. Inside ninfer (9027), there is no external-embedding input at all:**
- grep for `precomputed|pre_computed|external_embeddings|embeddings_injected|image_embeddings|
  media_embeddings|"embeddings"` over `N:\work\WD\ninfer-all\src` → **0 matches**. CONFIRMED negative.
- ninfer takes **video bytes** (`video` / `video_url` request parts, `product/prompt_input/prompt_input.cpp:127-128`)
  and projects them internally through its own FFmpeg decode + vision tower.

---

## 2. ENGINE VIDEO ACCEPTANCE

### ninfer-all — CONFIRMED, native video, not images-only
- CLI: `--vision` = *"accept images and video and load the Vision GPU allocations"*
  (`src/serve/serve_options.cpp:615`). Residency modes `resident|overlay|cpu` (`:617-622`).
  `--media-urls SIZE` fetches HTTP(S) **image and video** URLs (`:628-630`).
- Request-side modality dispatch accepts `video` / `video_url` explicitly
  (`product/prompt_input/prompt_input.cpp:29-30,127-129`) and refuses when `!vision_enabled` (`:129`).
- Real FFmpeg video decode in-tree: `src/media/decode/decode.cpp` — `av_find_best_stream(...,
  AVMEDIA_TYPE_VIDEO, ...)` (`:202`), `make_video_plan` (`:497`), `sample_indices` (`:459`),
  `decode_video` (`:733`), `inspect_video` (`:686`).
- Qwen-VL-style video preprocessing: `src/models/qwen3_5/frontend/processor.cpp` —
  `kPatch=16`, **`kTemporal=2`**, `kMerge=2`, `kFactor=32`,
  `kPatchFeatures = 3*kTemporal*16*16` (`:42-46`), `kVideoPad = "<|video_pad|>"` (`:49`),
  `smart_resize_video` (`:102`), `video_timestamps` (`:453`, per temporal-group mean time
  `(idx[2t]+idx[2t+1])/(2*fps)`, `:464`), temporal padding of odd frame counts (`:456`, `:491`).
- **The served 9027 model's vision tower is temporal:** bundle manifest component `vision` =
  `{model_type: "qwen3_5_vision", depth: 27, hidden_size: 1152, patch_size: 16,
  **temporal_patch_size: 2**, spatial_merge_size: 2, num_position_embeddings: 2304}`, and its
  `resources` include **`video_preprocessor_config.json`**
  (read from the `.ninfer` manifest JSON at byte offset ~2112/2356/2426 of
  `N:/work/stuff/Beta/NInfer/qwen3_8_27b_swift15_nvfp4full-dflash2/qwen3_8_27b_swift15_nvfp4full-dflash2.ninfer`,
  19,782,447,364 B). CONFIRMED.
- The `qwen4_exp` arch in ninfer reuses the same vision engine and also handles video:
  `src/models/qwen4_exp/executor.cpp:28` includes `models/qwen3_5/execution/vision.h`; comments and
  code at `:1140`, `:4626`, `:5347`, `:7903` and `executor.h:318-321` describe a media prompt's
  "images or video" whose tokens take the tower's merged embeddings, plus **`mrope` = `[T,3]`
  three-axis RoPE positions** (`executor.cpp:895`, `:1354`, `:2599`) and `media_runs` (`:3909-3910`,
  `:3944`). `model.cpp:43` loads `video_preprocessor_config.json` when vision is present. CONFIRMED.
- M-RoPE three-axis positions are built from the **grid**: `vision_control.cpp:50-53` reads
  `item.grid.temporal/height/width`. `timestamps` are used for **prefix/cache identity**
  (`prefix_identity.cpp:28,91-94`; `prefix/block_keys.cpp:40-42`; `qwen4_exp_core.cpp:147`) and for
  Gemma's `mm:ss` text markers (`processor.cpp:792-795`) — **not** for temporal position scaling.
  `second_per` / `second_per_grid_ts`: **0 hits anywhere in `ninfer-all/src`**. CONFIRMED.
  **INFERRED:** temporal M-RoPE position is *ordinal* per temporal group (HF-Qwen-VL-like without
  `second_per_grid_ts` scaling); real wall-clock timing enters only as decoded timestamps for cache
  keys / (Gemma) prompt text.

### llama.cpp — not in the video path for these two models
- The only real mmproj wiring in the launcher stack is the llama.cpp bridge
  (`bridge_adapter.py:97-100` → `mgr.mmproj_paths` → `to_launch_args(..., mmproj_full_path=...)`).
  Neither target model uses it; both are monolithic bundles with vision baked in. CONFIRMED.

### basalt — CONFIRMED, video code-complete for qwen/qwen4
- Dialect dispatch: `serve/models/__init__.py:105-133`; qwen vs qwen4 split at `:127-132`
  (arch ∈ `("qwen4exp","qwen35","qwen35moe",None)` + QWEN4 protocol/template → `Qwen4`, else `Qwen`).
- `qwen`: `video_pad="<|video_pad|>"` (`serve/models/qwen.py:16`), wrapper
  `<|vision_start|><|video_pad|><|vision_end|>` (`:17`), and
  `video_text = "".join(f"<{t:.1f} seconds><|vision_start|>{video_pad*rows}<|vision_end|>" for t in times)`
  (`qwen.py:33-36`) — **a wall-clock timestamp string per 2-frame group**.
- `qwen4`: inherits markers, `video_max_tokens = 12288` (`qwen4.py:118`),
  `video_text = "<|vision_start|>" + super().video_text(...) + "<|vision_end|>"` (`qwen4.py:123-125`).
- Prompt splice call site: `serve/service_prompt.py:202-203`
  (`spliced = [dialect.video_text(r.times, r.rows) ...]` → `encode_prompt(..., spliced)`).
- Engine gate: `reads_patches()` true when the model has a vision encoder / `vision_in_engine`
  (`src/dense/session_internal.hpp:101`; `src/models/qwen4exp/serve/vision.cpp:341`) enabling the
  ENCV branch in `session_swap.cpp:203-237`; `encode_patches` implemented for qwen4exp
  (`vision.cpp:359`).
- M-RoPE temporal (`src/vision/mrope_positions.cpp:33-35`): for a pad run
  `put(i+j, t=p, h=p+y, w=p+x)` with **`t = p` constant across a grid's rows**, `p += max(nx,ny)`
  after each media. No `second_per_grid_ts` scaling (those HF names appear **0** times tree-wide).
  Record layout documented at `src/models/qwen4exp/serve/verify.cpp:284-288`.
- `glm5next`: declares `<|video|>` markers (`glm5next.py:227-228,259-261`) but is a "nope" model
  (no M-RoPE) and per sub-agent has no vision-encoder/ENCV hits in its engine dir — **INFERRED
  cannot encode video end-to-end**. `hy4flash`: `video_pad` never assigned (base `""`,
  `serve/models/__init__.py:33`), a dead `<｜hy_video▁pad…｜>` token (`hy4flash.py:37`),
  `in_engine_vision = True` (`:253`) → **reads no video**.

---

## 3. DO THE SERVED CHECKPOINTS CARRY A VISION ENCODER? (temporal?)

| Model / port | Bundle shape | Vision encoder | Temporal (video)? |
|---|---|---|---|
| `Swift-Qwen4-35B-A3B-NVFP4.basalt` @9018 | monolithic **32.0 GB**, mtime 2026-12-12 05:58, sole file in dir; **no separate mmproj `.gguf`** | **ON at runtime**: `vision=gpu0`, `weights loaded, ctx=131072 images=on` | **Yes by code**; runtime says `video off, no FFmpeg libraries found (tried avformat-63.dll, avformat-62.dll, avformat-61.dll, avformat-60.dll)` — env miss, not checkpoint |
| `qwen3_8_27b_swift15_nvfp4full-dflash2.ninfer` @9027 | monolithic **19,782,447,364 B (18.4 GiB)**, mtime 2026-11-06; **no `.gguf`/mmproj** | **YES — explicit manifest component** `model_type: qwen3_5_vision`, depth 27, hidden 1152, `patch_size 16`, **`temporal_patch_size 2`**, `spatial_merge_size 2`, `num_position_embeddings 2304` | **Yes**: ships a `video_preprocessor_config.json` resource = `{size:{longest_edge 25165824, shortest_edge 4096}, patch_size 16, temporal_patch_size 2, merge_size 2, image_mean/std 0.5, processor_class "Qwen3VLProcessor"}` and it contains **no `fps`/`min_frames`/`max_frames` keys**, so ninfer's registered sampling defaults apply (2 fps, 4..768). The separate *image* preprocessor is `{longest_edge 16777216, shortest_edge 65536}`. |

Runtime status evidence (autoloader relayed stderr):
- basalt images: `images=on` — **314 occurrences** across 4 log files; `video on` — **0**;
  `no FFmpeg` — **313** occurrences. Every basalt load logs `video off` for the same FFmpeg reason.
  CONFIRMED. (This is why the naive `video off` count was 0 for the pattern as anchored: the lines
  are `video off, no FFmpeg libraries found ...`.)
- ninfer: prints `media | 16 preprocess workers | cache 1.00 GiB | live 2.00 GiB` on every load with
  `--vision` (e.g. `console.log:539`, 1033, 1154). ninfer emits **no** `video on/off` status line at
  all — so its image-vs-video split is **not observable from the launcher log**; absence is
  inconclusive, not negative. The bundle manifest above is what settles it. CONFIRMED both facts.
- Trap avoided: the 86 `loading the vision encoder` lines in `console.log.1` all belong to the
  **strata** model `qwen3.8-flash-next-unsloth-ud-iq1_m` (port 9026) — not to either target.

Note: `qwen4exp` A3B shape gets a special vision geometry in basalt:
`include/basalt/models/qwen4exp/vision_geometry.hpp:14` (`if shape == kA3bShape → g.max_tokens = 16384`).

---

## 4. TOKEN / BUDGET LIMITS

### ninfer (9027)
| Limit | Value | file:line |
|---|---|---|
| video sampling fps | **2.0** | `frontend/frontend.cpp:63` (`kVideoFps`), `processor.h:191` |
| min frames | **4** | `frontend.cpp:64`, `processor.h:192` |
| max frames | **768** | `frontend.cpp:65`, `processor.h:193` |
| config override | **rejected if different from these defaults** — `"video_preprocessor_config.json does not match registered sampling defaults"` | `frontend.cpp:184-193` |
| max video duration | **600 s** | `media/decode/decode.h:36`; `processor.h:188`; enforced `decode.cpp:511-513` ("video duration exceeds processor limit") |
| max source frames | **100,000** | `decode.h:35`, `processor.h:187`; enforced `decode.cpp:450-452`, `:516-517` |
| decoded video pixel budget | **128 Mi pixels** (all retained frames) | `decode.h:34`; enforced `decode.cpp:524-526`, `:553-555` |
| image pixel budget | 64 Mi pixels | `decode.h:33` |
| aggregate prompt vision tokens | **32,768** (also clamped by `min(max_context, …)`) | `frontend/prepared_prompt.h:29`; applied `frontend/frontend.cpp:1092-1094`, `program/program_impl.cpp:1302-1304` |
| per-item vision tokens | **16,384** | `prepared_prompt.h:32`; `--vision-max-merged N` range 64..16384, **default 16384**, "larger media is downscaled" (`serve_options.cpp:624-625`); cpu residency caps it at 256 unless given (`:621-622`) |
| media cache / live | `--media-cache-mib` default 1024; `--media-live-mib` default 2048; `--media-preprocess-threads` default auto ≤16 | `serve_options.cpp:626-633` |
| URL media | `--media-urls SIZE` (512K, 20M; ≤256M), **default 0 = refuse every URL** | `serve_options.cpp:628-630` |
| token math | factor 32 = patch 16 × merge 2; temporal group = 2 frames → merged tokens/group = `(H/32)*(W/32)` | `processor.cpp:42-46` |

**Practical ceiling for ninfer 9027, derived from the above (INFERRED — formula, not runtime-measured):**
- A whole clip longer than 384 s at 2 fps hits the 768-frame cap → **384 temporal groups max**.
- 32,768 aggregate vision tokens ÷ 384 groups ≈ **85 tokens/group** → merged grid ≈ 11×8 →
  canvas ≈ **352×256 px** for the whole clip.
- To keep ~720p-class resolution (~286 tokens/group at 704×416) you get 32768/286 ≈ **114 groups
  = 228 frames ≈ 114 s** at 2 fps.
- So the binding constraint is **32,768 vision tokens per prompt**, which forces aggressive
  downscaling for long clips; it is *not* the decoder (600 s / 100k frames) and *not* frame count
  (silently capped at 768).

### basalt (9018, qwen/qwen4 dialect)
| Limit | Value | file:line |
|---|---|---|
| fps default | 2.0 | `include/basalt/vision/video.hpp:20`; wire key `fps`, range (0,60] `video.cpp:162`, guard `serve/service_prompt.py:124` |
| min / max frames | 4 / **768** | `video.hpp:21`; clamp `video.cpp:33`; parse `video.cpp:163`; guard `service_prompt.py:125` |
| aggregate video tokens | default **8192** (`VIDEO_MAX_TOKENS`), **qwen4 12288**, **A3B vision geometry 16384** | `video.hpp:22`; `serve/engine/vision.py:32`; `serve/models/qwen4.py:118`; `include/basalt/models/qwen4exp/vision_geometry.hpp:14`. Precedence: `a.video_max_tokens or dialect.video_max_tokens or VIDEO_MAX_TOKENS` (`serve/server.py:451`) |
| per-group tokens | 4096 | `video.hpp:24` |
| max source duration | **600 s** | `video.hpp:25`; refusal `"the video is N s long; the limit is 600 s"` (`video.cpp:540-541`) |
| max source frames | 100,000 | `video.hpp:26`; refusal `video.cpp:557-558` |
| per-video / per-request bytes | 1 GiB each | `serve/engine/image_source.py:31`; `serve/engine/vision.py:31` (enforced `service.py:120-121`) |
| NVDEC surface budget | `px*3/2*40*2 + 64 MiB` | `video.cpp:24` |
| merged cell | 32 px (patch × merge) | `video.cpp:44`; `spatial_merge_size` ← GGUF `clip.vision.spatial_merge_size` (`src/vision/mmproj.cpp:205-207`), `patch_size` ← `clip.vision.patch_size` (`:200`) |
| CLI | `--video-max-tokens` range 64..262144 | `data/flags.toml:644-646` |
| `--vision` modes | `off\|GPU#\|cpu\|dynamic`; `dynamic` = encode inside the engine borrowing expert-cache slots, no standing VRAM (`sidecar = vision != "dynamic"`) | `data/flags.toml:467-468`; `serve/engine/modelfile.py:90,117-119,122-123,125,134-136` |
| overflow | **hard refusals → HTTP 400**, except `fit_video` silently rescales the canvas within budget | refusals `video.cpp:515,524-525,540-541,556-558`; rescale loop `video.cpp:42-82` (`:69`), aspect>200 refused `:51` |

**basalt practical ceiling (derived, INFERRED):** qwen4 dialect's 12288-token aggregate over 384
groups ≈ **32 tokens/group** (merged grid ≈ 6×5 → ~192×160 px) for a 600 s clip; the A3B
geometry's 16384 gives ≈ 42 tokens/group. **basalt's video token budget is roughly half ninfer's** —
it is the tighter constraint of the two at the same clip length.

---

## 5. IS THERE A NATIVE WHOLE-CLIP TIME-AWARE PATH? — Yes on both engines

**ninfer (9027): CONFIRMED native.** ffmpeg decode → plan/sample (`make_video_plan`,
`sample_indices`) → `smart_resize_video` → temporal patchify (`kTemporal=2`,
`kPatchFeatures = 3*2*16*16`) → `qwen3_5_vision` tower (`temporal_patch_size: 2`) → merged
embeddings spliced at `<|video_pad|>` runs → `[T,3]` M-RoPE. A single whole video object is one
vision item with a `t` axis, not N images. Evidence: §2 + the bundle manifest in §3.

**basalt (9018): CONFIRMED native, currently disabled by environment.** ffmpeg/NVDEC → `sample_indices`
→ `patchify_video` → `encode_patches` → SVE1 embedding records → pad-token splice → M-RoPE, with
per-group wall-clock timestamp text in the prompt (`qwen.py:33-36`). Gated only on `--vision` (already
passed) **plus FFmpeg DLLs**: `load_ffmpeg` (`src/vision/ffmpeg_api.cpp:81-128`) loads `avformat /
avcodec / avutil / swscale` **all from the same major**, newest-first, per `include/basalt/vision/ffmpeg_abi.hpp:117-122`
(FF9: avformat-63/avcodec-63/avutil-61/swscale-10; FF8: 62/62/60/9; FF7: 61/61/59/8; FF6: 60/60/58/7).
Missing → `"no FFmpeg libraries found (tried ...)"` (`ffmpeg_api.cpp:126`) surfaced as the startup line
`video off <why>` (`ffmpeg_api.cpp:140-144`) — exactly the 313 observed log lines. No env-var bypass
found; docs only say pass `--vision`.

**Test coverage exists** (so the path is exercised, at least up to the encode boundary):
`serve/tests/test_video.py` (API-shape mapping `:78,89,96`; splice `:103,121,139`; budget `:148`;
refusals incl. no-FFmpeg `:163`; byte cap `:177`; **ENCV round-trip `:209`**),
`serve/tests/test_encode_timeout.py:50-70`, C++ `tests/vision/video_test.cpp` (incl. the 768 cap `:46`,
`group_times` `:47-49`, `fit_video` `:79`, `patchify_video` `:85,159,168`),
`tests/vision/ffmpeg_abi_test.cpp`, `ffmpeg_load_test.cpp`, `mrope_positions_test.cpp`,
`serve/tests/test_vision_cache.py`. **Gap:** no end-to-end whole-clip video test against a live
engine with FFmpeg loaded.

---

## Confidence summary
- CONFIRMED: port↔engine↔model↔argv quadruple; port 1234 = autoloader forwarder (launch scripts +
  source); autoloader pass-through; basalt SVE1 embedding mechanics + ENCV wire options; basalt
  qwen/qwen4 video dialect code; basalt caps + refusal strings + FFmpeg ABI; ninfer `--vision`
  semantics, request-side `video/video_url` handling, FFmpeg decoder + temporal preprocessing +
  token budgets; ninfer 9027 bundle carries a `qwen3_5_vision` tower with `temporal_patch_size: 2`
  **and** `video_preprocessor_config.json` (manifest read from the artifact bytes); `second_per_grid_ts`
  absent from both engines; basalt `images=on` / `video off no-FFmpeg` log statistics.
- HIGH: basalt is a standalone engine (kernels + runners + READY banner, no ninfer client);
  port 1234 is not LMS/omni/LFM (no source references).
- INFERRED: ninfer temporal M-RoPE is ordinal rather than time-scaled (timestamps appear only in
  cache keys and Gemma text markers); basalt glm5next cannot actually encode video (engine dir not
  personally traced); all per-frame token numbers are formula-derived, not runtime-measured;
  the ~352×256-px-at-600s and ~114s-at-720p ceilings are arithmetic on the documented budgets.

## Open questions
1. **Which ninfer arch does the 9027 artifact report at load** — the manifest says `Qwen3_5ForCausalLM`
   / `qwen3_5_text` + `qwen3_5_vision`, i.e. it goes through `models/qwen3_5`, not `qwen4_exp`. Both
   share the video path, so the mapping does not change the conclusion.
2. **No positive runtime proof of ninfer video**: ninfer emits no `video on/off` line and no whole-clip
   request has been driven against 9027. A single `video_url` request to 9027 would convert §3/§5 from
   "manifest + code" to "observed".
3. **No basalt video token measurement** — token counts per group at real resolutions are derived.
4. Are there per-request **text** caps that would bind before the vision cap? `--max-context 131072`
   on both, `--default-max-tokens 32768` (ninfer). Not analyzed.
