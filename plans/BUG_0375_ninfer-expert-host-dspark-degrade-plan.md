# BUG_0375 — Implementation Plan: graceful degrade for `--expert-residency host` + `--spec dspark` on a single GPU

**Ticket:** `N:\work\WD\AgentWorkspace\.bug_tracker\BUG_0375_ninfer-dspark-expert-offload-cuda-watchdog-timeout.md`
**Crash log:** `N:\work\WD\AgentWorkspace\logs\dspark_t0_1gpu.log.err` (fatal line 46)
**Precedent (pattern to mirror):** `N:\work\WD\AgentWorkspace\.bug_tracker\fixed\BUG_0372_...all-cpu-path-hard-asserts-not-degrades-gracefully.md` (commit `21f785a28`)
**Type:** graceful degradation (NOT a fix of the underlying stall). Status: PLAN ONLY — do not implement in this deliverable.
**Tree/SHA at citation time:** `ninfer-all` working tree, build line `96eb6e2d` (the buggy build). All file:line below are from the live working tree, verified by `grep`/`read_file` on `src/` (no scratch `_base_*` copies exist in this tree — see *Tree hygiene*).

---

## 1. Confirmed detection seam — single source of truth

**File:** `src/runtime/engine/inkling2_core.cpp`, the `Inkling2` engine startup function.
**Insertion point:** immediately after the device / tensor-parallel validation block, i.e. after line **165** (the `throw` that ends at `inkling2_core.cpp:165`), before `StartupPhaseScope inspect(...)` at `:166`.

At this point the engine startup function holds **all three** signals simultaneously as its authoritative `options`:

| Signal | Source (live) |
|---|---|
| pinned-host expert offload | `options.expert_residency` — read at `:156` (`== Device`), `:180`, `:269` (`!= Device`), `:330` (the only existing `== ExpertResidency::Host` read). The guard below introduces the `== Host` comparison. |
| DSpark drafter active | local `dspark = speculative.backend == SpeculativeBackend::DSpark` — `:119` |
| single-GPU (NOT the 2-GPU tensor-parallel path) | `options.tensor_parallel` — `:162` |

### Why this is THE single source of truth (not `model.cpp`)
There are two candidate seams. Both see all three signals, but only the engine drives the *decision*:

- `src/models/inkling2/model.cpp:load_model` sees `options.experts` (`:203`), `options.dspark` (`:196/:382`), `device.size()` (`:211/:216`). But `load_model` only controls **weight binding** (`model->dspark_` set at `:456`). The executor's actual spec behaviour is decided separately by `executor.dspark` at `inkling2_core.cpp:235`. Degrading in `model.cpp` would leave `executor.dspark == true` with no bound drafter — a mismatch — so `model.cpp` is **not** single-source for the degradation.
- `inkling2_core.cpp` owns the **local `dspark` bool** that feeds *both* consumers: `LoadOptions.dspark = dspark` (`:182`) and `executor.dspark = dspark` (`:235`). The guard resets it once (the `dspark = false;` statement in the inserted block, not at the `:119` declaration — `:119` is only the `const`→non-`const` edit), which makes the model skip binding the drafter *and* the executor skip the speculative round. One line of truth drives both. **This is the seam.**

`LoadOptions` is populated here from `options` at `:179-182` and the model is then loaded at `:194`; placing the guard before `:179` means the degradation is decided once and consumed consistently everywhere downstream.

---

## 2. Exact fallback mechanism + message string

**Mechanism: disable the drafter (run without spec). NOT shrinking the draft block.** Reasoning in §4.

Two edits, both in `src/runtime/engine/inkling2_core.cpp`:

**(a)** Make the local `dspark` non-const (it is currently `const`):
```cpp
// inkling2_core.cpp:119  (before)
const bool dspark = speculative.backend == SpeculativeBackend::DSpark;
// after: drop the `const` so the degrade below can reset it.
bool dspark = speculative.backend == SpeculativeBackend::DSpark;
```
`dspine` stays `const`. The local `dspark` is read at `:120`, `:133`, `:139`, `:172`, `:182`, `:235`, `:236`, `:374`; every one is a read-only predicate, so setting it `false` at the guard is consistent. `:374` is an `if (dspark)` around the "DSpark drafter …" Info log that also derefs `model->dspark_config()` at `:375` — the degrade neutralizes this second deref too and suppresses that startup line. (`:120`, `:133`, `:139` run BEFORE the guard and validate the *requested* flags against the original `dspark=true`.)

**(b)** Insert the guard right after the device/TP validation (`inkling2_core.cpp:165`):
```cpp
    // BUG_0375: with the routed experts resident in pinned host memory, the host expert
    // delivery service (src/core/expert_delivery.cu) cannot keep pace with DSpark's dense
    // per-round expert traffic on a single device: the GPU stream stalls on the GPU<->host
    // handshake and the device watchdog ends the process after 120 s (src/core/device_wait.cu).
    // The --tensor-parallel path keeps the experts on the devices (model.cpp:207-210 forces
    // --expert-residency device for it), so it never reaches this path and stays unchanged.
    if (dspark && options.expert_residency == ExpertResidency::Host && !options.tensor_parallel) {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Warning,
                           "Inkling 2: --expert-residency host + --spec dspark is unsupported on a "
                           "single device; falling back to no speculative decoding");
        dspark = false;
    }
```

**Message string (exact):**
`Inkling 2: --expert-residency host + --spec dspark is unsupported on a single device; falling back to no speculative decoding`

- House style: the `"Inkling 2: ..."` prefix and the `publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Warning, fmt, ...)` call are already the established warning pattern in this exact function (`inkling2_core.cpp:265-267`). No new include; `DiagnosticLevel` and `publish_diagnostic` are in scope.
- Placing the guard **after** the request-validation blocks (`:119-165`) is deliberate: those blocks validate the *requested* flags (e.g. `--adaptive-mtp` requires dspark at `:139`), so a user passing dspark-only flags with `--spec dspark` is still validated against the original request *before* we silently turn spec off. A genuinely missing drafter is moot once we degrade (we won't use it), so the `has_dspark` throw at `:172` correctly becomes unreachable for the degraded combo.

---

## 3. 2-GPU / tensor-parallel path stays byte-for-byte unchanged — PROOF

The guard predicate is
`dspark && (options.expert_residency == Host) && (!options.tensor_parallel)`.

Two independent reasons make it provably `false` on any `--tensor-parallel` run, so the `if` body (the warning + `dspark = false`) never executes and `dspark` retains its requested value:

1. **Self-contained at the engine (sufficient):** a tensor-parallel run has `options.tensor_parallel == true` ⇒ `!options.tensor_parallel` is `false` ⇒ the whole predicate short-circuits to `false`. Therefore `dspark` is untouched; `LoadOptions.dspark` (`:182`), `executor.dspark` (`:235`), the `if (dspark)` block (`:236-249`), and the `has_dspark` throw (`:172`) all behave exactly as today. No new code path executes on the 2-GPU route.
2. **Mutual exclusion of the inputs (reinforcing):** tensor-parallel forces expert-split, and offloaded experts + split are rejected at load. The engine sets `load.expert_split` whenever `options.tensor_parallel` (`inkling2_core.cpp:187-192`); `model.cpp:207-210` then throws `"...it needs --expert-residency device"` if residency ≠ Device with a non-empty split. Hence any tensor-parallel run necessarily has `expert_residency == Device`, so the predicate's `== Host` clause is `false` as well. The predicate can never be true on the TP path even if `tensor_parallel` were not checked.

Corollary: because `residency == Host` + multi-device already implies the user must NOT be tensor-parallel (`model.cpp:216-218` throws otherwise), the guard's `!options.tensor_parallel` is belt-and-suspenders for clarity; the predicate cleanly captures exactly `{Host} ∩ {dspark on} ∩ {not TP}` — the bug — and nothing else. `--expert-residency host` together with `--tensor-parallel` remains an explicit user error (rejected at `model.cpp:207-210`), and is **not** silently degraded.

---

## 4. Bounded root-cause summary (justifies the degradation; does NOT fix the stall)

**What stalls.** The pinned-host expert path (`--expert-residency host`) services MoE experts from pinned host RAM through the host delivery service in `src/core/expert_delivery.cu` / `src/models/inkling2/cpu_experts.{h,cpp}`. The handshake is:

1. **GPU issues the call's expert traffic.** `begin()` publishes each call's CPU-operand ranges (pair expert ids + the device inputs copied to mapped host memory) to a device mailbox: `handshake::publish(mailbox, tag, pairs, flags)` (`expert_delivery.cu:241`, the `kCpuCall` flag at `:42-43`; operands described at `expert_delivery.h:48-66`).
2. **Host service thread services it.** A dedicated `std::thread service` (`expert_delivery.cu:400`) plus a `CpuSpinPool` of pinned workers (`expert_delivery.h:65` "the service thread and its pinned workers") drain the mailbox, copy the operands, and run `compute()` — which "Runs on the delivery's service thread, after the call's copies are issued" (`expert_delivery.h:75-77`) — then post completion via the `finished` counter (`expert_delivery.cu:399`). The sync primitive is `CudaHostHandshake` + `handshake::DeviceMailbox` (`expert_delivery.cu:380`, `:140`).
3. **GPU stream awaits the host result.** The decode/verify stream depends on the service publishing; the watchdog is armed on that wait.

**Why DSpark makes it fatal on one device.** The DSpark drafter runs `block_size` forward passes per speculative round (crash log line 12: "DSpark drafter, 3 layers over a block of 8, up to 7 drafts a round"; block + verify path at `executor.cpp:982-1145`, verify/commit at `executor.cpp:2713-2775`). Every one of those passes is a full MoE, so a single round emits a *dense burst* of wide per-round expert requests through the `begin()`→mailbox→service→`finished`→`await` handshake. On a single device with the experts in pinned host RAM, the copy+compute pipeline cannot drain the round's burst; the GPU→host→GPU round-trip does not resolve (a synchronization stall on the stream ↔ host service), so the stream never finishes while CUDA reports "no error". The armed watchdog then aborts at `device_wait.cu:162-171` (`end_waiting_process`), producing the exact fatal line 46 ("has waited 120 s … no host service answered it … CUDA reports as no error"). Throughput collapse is visible first: decode at 0.2 tok/s (log line 22) vs ~27 tok/s device-resident.

**Why the 2-GPU route is fine.** On `--tensor-parallel`, experts are device-resident (`model.cpp:207-210` forces `--expert-residency device`); there is no pinned-host delivery service mailbox round-trip inside the decode loop at all, so the stall path is unreachable.

**Why "disable the drafter", not "shrink the block".** The failure is a stream↔host *synchronization* stall (the stream never finishes), not merely a throughput/latency overrun. Shrinking the DSpark block only reduces expert traffic *volume per round*; it leaves the same `begin()`/`await` handshake structure on a single device, so it does not remove the stall source and would still trip the watchdog (just later). Disabling the drafter removes the speculative-round loop — the thing that drives the dense per-round host expert traffic — entirely, falling back to the ordinary host-resident decode that is known to *complete* (the lesson `dspark-inkling2-low-acceptance.md` records non-spec host decode at 0.2 tok/s; a 16-token request fits inside the 120 s window). Degrading at startup, up front, is also strictly better than the current mid-request `abort()` (the BUG_0372 lesson: log a clear message and fall back rather than die).

> Note on scope: this is a bounded, direction-level confirmation sufficient to justify the degrade. A true fix (making the host service keep pace, or a deadlock-free handshake under dense round traffic) is a separate, larger change — out of scope here, matching BUG_0372's "degrade, don't fix the deep cause" posture.

---

## 5. Verification strategy (live + compile)

**Both artifacts needed by the repro exist** (verified on disk):
- Built `ninfer-serve.exe` — `N:\work\stuff\Beta\llama-autoloader\backends\ninfer-win-x86_64-nvidia-cuda13.4-120a-custom-96eb6e2d\ninfer-serve.exe` (461.6 MB, mtime 2026-11-22 01:56). This is the **buggy `96eb6e2d` build** — it predates any fix.
- Model — `N:\work\stuff\Beta\NInfer\Inkling-2-Mini\Inkling-2-Mini-UD-IQ4_XS-ninfer-v3.ninfer` (15.4 GB).

Therefore the bar is **compile-first, then live repro against a rebuilt binary**:

1. **Compile (mandatory).** Apply §2, then build the target:
   ```
   cmake --build build-win-120a --target ninfer-serve
   ```
   (or `rebuild.bat`; the C++ change is in `inkling2_core.cpp` — no new TU, no new include. Acceptance: clean compile + link.)
2. **Deploy the rebuilt `ninfer-serve.exe`** to the autoloader backend dir the repro points at (`$exe` in `dspark_t0_1gpu_test.ps1`), or repoint `$exe` to the freshly built exe. (The repro's command + model path are lines 1-7 of `dspark_t0_1gpu_test.ps1`.)
3. **Live repro — single GPU (the degraded path).** Run in **safe mode** (`shell_cmd execution_mode: "safe"`, frees/ restores local-model VRAM; do not hand-kill the production model — see the lesson's gotcha):
   ```
   powershell -File N:\work\WD\AgentWorkspace\dspark_t0_1gpu_test.ps1
   ```
   **PASS criteria** (all must hold):
   - Server starts and logs the degradation warning at startup: `Inkling 2: --expert-residency host + --spec dspark is unsupported on a single device; falling back to no speculative decoding`.
   - The request (`req#1`) **completes** — a `req#N done` line appears. No `ninfer: ... has waited 120 s ...` abort (no `device_wait.cu` watchdog kill).
   - No `dspark accepted ...` line is emitted (spec is off) — correct and expected.
   - Note: with experts host-resident and spec off, decode is slow (~0.2 tok/s); `--default-max-tokens 16` keeps the request within the 120 s window. If 120 s is still tight, lower `--default-max-tokens` / `max_tokens` in the repro body (log line 22 measured 0.2 tok/s, 16 tokens ≈ 80 s).
   - **FAIL = regression.** Any `120 s` watchdog abort, a request that never finishes, or the warning being absent.
4. **Live regression guard — 2-GPU (must stay unchanged).** Run `N:\work\WD\AgentWorkspace\dspark_t0_2gpu_test.ps1` (safe mode) against the rebuilt binary. **PASS:** it still runs DSpark on the tensor-parallel route (acceptance line present, e.g. ~13% at T=0 per the lesson), **no** degradation warning, and behaves as before. This proves the guard is inert on the TP path (§3).
5. **Negative compile proof (cheap).** Optionally add a self-contained startup-config assertion only if the house keeps such unit tests; otherwise rely on steps 3-4. The guard needs no new unit test if 3+4 cover both branches, matching BUG_0372's "compile + one bounded model-backend repro" bar.

---

## 6. Quality bar

- **Minimal diff:** 2 hunks in one file — drop `const` at `:119`, add one `if` block (~10 lines incl. comment) after `:165`. No new files, no new includes, no dead code.
- **Single source of truth:** the degradation is decided once (reset the local `dspark`), consumed by `LoadOptions.dspark` and `executor.dspark`; do not duplicate the predicate in `model.cpp`.
- **House style:** `"Inkling 2: ..."` warning via `publish_diagnostic(..., DiagnosticLevel::Warning, ...)` (cf. `:265-267`); 4-space indent, `//` comment above the block, `ExpertResidency::Host` / `options.tensor_parallel` spelled as used elsewhere in the function; comment names the bug id and the two cited files (delivery service, watchdog).
- **No new failure modes:** the guard is the only behavior change, gated on a predicate that is provably `false` on the TP path and on all device-residency / non-dspark configs; a genuine missing drafter, a genuine Host+TP misuse, and every other combo are untouched.
- **Tree hygiene (citation integrity):** the tree has no `_base_*` / scratch source copies under `src/` (verified); every file:line above was read from the live working tree, not from a `git show` hunk header. `plans/` was absent and is created by this document.

---

## 7. Open questions / risks

1. **Deploy step (§5.2).** Whether the test harness rebuilds+deploys the exe into the autoloader backend dir automatically, or a manual copy / `$exe` repoint is needed. Confirm before trusting a "PASS" from a stale exe.
2. **Message wording.** Confirm the exact string against `docs/inkling2.md` flag-doc style if a docs note is desired (the degrade is user-facing; a one-line docs mention of `--spec dspark` + `--expert-residency host` being unsupported on 1 GPU would be consistent with BUG_0372's fix note, but is optional).
3. **`DiagnosticLevel::Warning` vs the startup observer.** Confirm warnings routed via `diagnostic_observer` land in the server `.err` log the repro inspects (the existing `:265` max-context warning uses the same channel, so this is expected — verify against the repro log).

---

## 8. Handoff summary

- **Detection seam:** `src/runtime/engine/inkling2_core.cpp`, after line 165 — the single place `expert_residency`, `dspark`, and `tensor_parallel` coexist and `dspark` is the one bool feeding both model load and the executor.
- **Fallback:** set `dspark = false` (disable the drafter; run without spec) + a one-time `DiagnosticLevel::Warning`. Shrinking the block is rejected because the stall is a sync structure, not traffic volume.
- **Message:** `Inkling 2: --expert-residency host + --spec dspark is unsupported on a single device; falling back to no speculative decoding`
- **2-GPU proof:** `!options.tensor_parallel` makes the predicate `false` on any TP run (plus residency-Host ⊥ TP via `model.cpp:207-210`); no new code executes on the TP route.
- **Verification:** compile (`cmake --build build-win-120a --target ninfer-serve`) + redeploy + run `dspark_t0_1gpu_test.ps1` (safe mode) expecting the warning + completed request + no 120 s abort; regression-guard `dspark_t0_2gpu_test.ps1` (safe mode) must show no warning + unchanged DSpark.
- **Confidence:** High (code paths read live; root cause direction-supported, not a measured deadlock trace — explicitly out of scope).
