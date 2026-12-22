# BUG_0378 — STAGE 1 verification dig (read-only)

**Analyst:** `researcher_bug0378-stage1-dig` · 2026-12-16
**Tree verified:** `ninfer-all` @ `b3107d67ebf5c0d793f094fec4362a04eda82d3f` (`b3107d67e`, 2026-12-16)
**Plan verified:** `plans/BUG_0378_ninfer-incremental-tool-call-streaming-plan.md` (untracked scratch)
**Plan cited at:** `35d08b893` (2026-12-05) · **built tree:** `cc2071d6d` (2026-12-05)
**No source, build, or test-tree file was modified.** All investigation was `git log/diff --stat/ls-files/show`, `grep`, and `read_file`. The only files *created* by this dig are: this report (`plans/`, itself untracked scratch) and two memory files under `.agent_lessons/`.

---

## 0. Executive summary

**Feasibility verdict: GREEN.** Stage 1 as scoped in §8.1 is a behavior-neutral, purely additive
change set, and every symbol the plan names **exists and behaves as described** in the live tree —
only the *line numbers* are stale (drift of +5 to +198 lines). The no-behavior-change argument
holds because `OutputChannel::ToolCall` appears **zero times** in production code, so every new arm
is unreachable by construction.

Two conditions attach (neither blocks stage 1):
1. The plan's line citations must be re-anchored (table in §2) — the symbols are all right.
2. The **binary-channel assumption** — `channel_index` feeding a fixed 2-slot array, plus the
   last-resort `else` arms enumerated in §5 R2 — is the real risk of this design, and there is **no
   compile-time enforcement** anywhere that would catch a missed site. It is **dormant in stage 1**
   because nothing produces a `ToolCall` delta. It becomes mandatory at stage 2 and must land
   *together* with the producer, not after it. See §5.

---

## 1. Baseline and drift

| Item | Value |
|---|---|
| Live HEAD | `b3107d67ebf5c0d793f094fec4362a04eda82d3f` |
| Plan's citation commit `35d08b893` | **is** an ancestor of HEAD; **522 commits** of drift |
| Plan's built tree `cc2071d6d` | **is** an ancestor of HEAD |
| `git status --short` | 5 modified + 8 untracked paths. **None** of the stage-1 files are modified — every stage-1 citation resolves to committed HEAD. Caveat: one file cited only as *supporting* evidence for §4(d) (`session_snapshot.cpp`) **is** dirty; its lines are re-anchored to HEAD there. |

`git diff --stat 35d08b893..HEAD` on the cited files (this is the drift the plan could not see):

```
 include/ninfer/request.h                       |  7 ++++
 src/runtime/engine/engine_core.h               |  9 +++-
 src/serve/generation_service.cpp               | 14 +++++--
 src/models/qwen3_5/frontend/output_session.cpp | 58 ++++++++++-------
```
And relative to the **built** stamp `cc2071d6d`, `flint_core.cpp` alone drifted **263 lines**.
The plan's line "built test tree `cc2071d6d` … whose serve/frontend path is identical to HEAD" was
true of *that* HEAD; as of today's HEAD it no longer is. All citations below are re-derived.

Every stage-1 file is **git-tracked** (`git ls-files` confirmed all 12, including
`src/runtime/engine/request_record.h`). The `?? serve/` untracked dir is repo-root scratch and is
**not** the tracked `src/serve/` — no citation in this dig resolves to untracked scratch.

---

## 2. Citation re-anchoring table

| # | Plan claim | Plan cited | **Actual at `b3107d67e`** | Verdict |
|---|---|---|---|---|
| 1 | `OutputChannel` enum | `request.h:87` | `request.h:87-90` — `{ Content, Reasoning }`, `std::uint8_t`-backed | **CONFIRMED exact** |
| 2 | `OutputDelta` struct | `request.h:643` | `request.h:650-656` | **PARTIAL** — symbol exact, line +7 |
| 3 | `OutputSink` | `request.h:678` | `class OutputSink` at `request.h:685` | **PARTIAL** — line +7 |
| 4 | `append_output` | `engine_core.h:1318-1334` | `:1323-1339`; ternary at `:1332-1333` | **PARTIAL** |
| 5 | `attach_streaming_logprobs` | `engine_core.h:1291-1315` | `:1298-1307` | **PARTIAL** — range 25 lines vs actual 10 |
| 6 | `deepseek_v41_core.cpp` `push_events` | `:1852-1867` | def `:1880`; ternary `:1900` | **PARTIAL** (+28…33) |
| 7 | `flint_core.cpp` `push_events` | `:1449-1464` | def `:1480`; ternary `:1500` | **PARTIAL** (+31…36) |
| 8 | `gemma4_core.cpp` `push_events` | `:1693-1708` | def `:1731`; ternary `:1751` | **PARTIAL** (+38…43) |
| 9 | `hy4_flash_core.cpp` `push_events` | `:1447-1462` | def `:1468`; ternary `:1488` | **PARTIAL** (+21…26) |
| 10 | `inkling2_core.cpp` `push_events` | `:1737-1752` | def `:1813`; ternary `:1833` | **PARTIAL** (+76…81) |
| 11 | `qwen4_exp_core.cpp` `push_events` | `:1911-1926` | def `:2489`; ternary `:2509` | **PARTIAL** (+178…183) |
| 12 | `StreamSink` | `generation_service.h:94-105` | `:94-105` | **CONFIRMED exact** |
| 13 | `ServiceOutputSink::publish` | `generation_service.cpp:287-294` | `:287-294` | **CONFIRMED exact** |
| 14 | "six core `push_events`" — exhaustiveness | 6 named | `grep -c "(delta.channel == OutputChannel::Reasoning ? r.reasoning : r.content)"` over `src/` → **exactly 6 files, 1 hit each**. No 7th core. | **CONFIRMED** |
| 15 | "same ternary" in all six | asserted | Byte-identical one-liner `(delta.channel == OutputChannel::Reasoning ? r.reasoning : r.content) += delta.text;` in all six. **The 7th site is the same shape but not the same syntax**: `engine_core.h:1332-1333` binds the ternary to a named `std::string& full`, accumulated separately at `:1334`. | **CONFIRMED** (semantics), syntactically distinct at site 7 |

**No WRONG rows.** Every symbol, path, and behavioral description checks out; the six `*_core.cpp`
files are all present at `src/runtime/engine/` (the plan gave bare basenames — directory inferred by
grep, not guessed). Drift is uniform line-shift only.

---

## 3. Current shape vs. the plan's proposed contract

### `OutputChannel` (`request.h:87-90`) — current
```cpp
enum class OutputChannel : std::uint8_t { Content, Reasoning };
```
Adding `ToolCall` appends value `2` on a `std::uint8_t`-backed scoped enum. Safe: no explicit
numeric values are used anywhere, no `to_underlying`, no `switch`, no cast that depends on cardinality.

### `OutputDelta` (`request.h:650-656`) — current, complete member list (3 members)
```cpp
struct OutputDelta {
    OutputChannel channel = OutputChannel::Content;   // in-class default
    std::string text;                                 // default-constructs empty
    std::vector<TokenLogprob> logprobs;               // default-constructs empty
};
```
All three are default-initializable; **every** existing construction site uses designated
initializers and sets a subset — **9 sites** (8 setting a `Content` literal, plus
`output_session.cpp:40` which is parameter-valued):
`engine_core.h:1306`, `flint_core.cpp:1491`, `deepseek_v41_core.cpp:1891`, `gemma4_core.cpp:1742`,
`hy4_flash_core.cpp:1479`, `inkling2_core.cpp:1824`, `qwen4_exp_core.cpp:2500`,
`output_session.cpp:40`, `output_session.cpp:2145`. `grep "OutputDelta\s*\{"` tree-wide returns
**zero positional aggregate inits** — so four new defaulted members (`tool_call_index`, `tool_name`,
`tool_call_begin`, `tool_call_end`) compile unchanged at every site. Reuse of `text` for argument
bytes needs no struct change. This matters because the tree *does* use positional brace-init
elsewhere (commit `ba96eb939` *"Fix ExecutionCore brace-init arity after origin/master merge"*) —
so the grep, not an assumption, is the proof.

### Sink
`StreamSink` (`generation_service.h:94-105`) currently exposes **`on_content(text, span<TokenLogprob>)`**
and **`on_reasoning(text)`** — i.e. already-destructured text, *not* an `OutputDelta`. The plan's
proposed `std::function<void(const ninfer::OutputDelta&)> on_tool_call` is therefore a genuinely new
member, and the only one. It is safe to add: all four protocol sites default-construct a local and
assign members individually — `anthropic_messages_http.cpp:194`, `llamacpp_http.cpp:455`,
`openai_chat_http.cpp:169`, `openai_responses_http.cpp:422` — with **no aggregate `StreamSink{...}`**
anywhere. An unset `std::function` is empty, so `if (sink_->on_tool_call)` is the required guard.

`ServiceOutputSink::publish` (`generation_service.cpp:287-294`) verbatim:
```cpp
void publish(ninfer::OutputDelta delta) override {
    if (delta.channel == ninfer::OutputChannel::Reasoning) { ...; return; }        // :288
    if (delta.text.empty() && delta.logprobs.empty()) { return; }                  // :292
    if (sink_->on_content) { sink_->on_content(delta.text, delta.logprobs); }      // :293
}
```
The plan's ordering requirement is **correct and load-bearing**: the guard at `:292` is an
`empty-text AND empty-logprobs` guard (the plan calls it "the empty-text guard" — slightly
imprecise, same effect), and a `begin` fragment with no argument bytes would be silently swallowed
if routed after it. Routing must precede `:292`.

---

## 4. The no-behavior-change proof

**(a) The `ToolCall` arm is dormant — proven by absence of producer, not by reading branches.**
```
grep -rn "OutputChannel::ToolCall" --exclude=third_party/* --exclude=eval/corpora/* .
→ 0 hits in production/tests; the ONLY textual occurrences are in the plan file itself.
```
Complete writer inventory of `OutputDelta::channel` (whole-tree grep of `channel\s*=\s*OutputChannel::`):
the in-class default at `request.h:651`, the 9 designated-init sites above, and
`output_session.cpp:40` (`append_delta`, parameter-valued). `append_delta`'s **direct** callers are
`output_session.cpp:386,387,404,415,450`; it is also reached via the forwarders `feed_channel`
(`def :366`) and `close_channel` (`def :413`), whose own call sites are
`:473,502,512,521,563,566,577,598,601,623,626,638` — and **every** channel argument in that whole
chain is a `Content` or `Reasoning` literal.
⇒ **Nothing in the tree can produce a `ToolCall` delta today.** The ternary→switch arms in the 6
cores + `engine_core` + the sink `publish` are unreachable in stage 1. `request->content` /
`request->reasoning` are therefore byte-for-byte unchanged, and so is the event stream.

**(b) New fields are read by nobody.** They do not exist yet; `grep "OutputDelta\s*\{"` shows no
site touches members beyond `{channel, text, logprobs}`.

**(c) `on_tool_call` defaults to a no-op.** All 4 protocol adapters leave it empty; the routing arm
in `publish` is guarded, and — per (a) — never even reached.

**(d) No ABI / persistence boundary** (verified, not assumed):
- **No shared library carries the output contract.** All `add_library(... SHARED/MODULE ...)` sites
  in the whole non-third-party, non-build tree are **4**: `ninfer_runtime`
  (`cmake/NinferRuntime.cmake:41`, generated dispatch shim), `ninfer_kernels`
  (`src/ops/CMakeLists.txt:181`, gated on `if(NINFER_WINDOWS_KERNEL_DLL)`; exports only CUDA launch
  instantiations, links `ninfer_core` PRIVATE), and two test-only helpers
  `ninfer_delayed_peer_copy` / `ninfer_delayed_memset` (`tests/models/qwen4_exp/tests.cmake:81,88`).
  Every other `ninfer_*` target is `STATIC`/`OBJECT`/`INTERFACE`. **None of the four exposes
  `request.h` types.** `include/` is attached **PRIVATE** (`cmake/NinferTargets.cmake:3-7`) and there
  are **zero `install(...)` rules** in the repo — no public prebuilt SDK header. `sizeof(OutputDelta)`
  changes ⇒ ordinary whole-tree recompile.
- **No external consumer.** `N:\work\WD\Strata` and `N:\work\WD\basalt` have **0** hits on
  `ninfer::OutputDelta` (Strata's 27 `OutputChannel` hits are miniaudio's unrelated symbol).
- **No serialization.** `OutputDelta` holds `std::string` + `std::vector`, so it cannot satisfy the
  `std::is_trivially_copyable_v` gate the snapshot writer requires — at committed HEAD those asserts
  are `session_snapshot.cpp:67,97,122` *(note: this one file is **dirty** in the working tree, +377
  uncommitted insertions, where the same asserts sit at `:69,99,124`; the only citation in this
  report that is working-tree rather than HEAD).*
  `OutputDelta` also appears in a variant — `using StreamEvent =
  std::variant<GenerationTimingObservation, OutputDelta>` (`request_record.h:156`). `StreamEvent`
  occurs **3 times** (`request_record.h:156` typedef, `request_record.h:295` and `engine_core.h:1184`
  as `std::vector<StreamEvent> events`) and is **destructured by type, never visited** —
  `std::get_if<GenerationTimingObservation>` / `std::get<OutputDelta>` at `engine_core.h:1209-1212`,
  with `:1211`'s `else` a catch-all that publishes any non-timing event. Adding a *member* to
  `OutputDelta` leaves the variant's alternative set untouched, so exhaustiveness cannot break.
  Whole-tree grep of `std::visit|StreamEvent` (`exclude=third_party/*,eval/corpora/*`) confirms every
  `std::visit` in the tree is on unrelated types (artifact schema, `ProjectionWeights`, dexter
  `ClientMessage`).

**(e) Existing tests stay green, and here is the concrete guarding set** (real glob, not memory):
| File | Role | Stage-1 effect |
|---|---|---|
| `tests/test_openai_schema.cpp` | `test_stream_response` present; 31 `tool_calls` lines; `OutputChannel` only at `:1269-1270` (a `StopString`-channel assertion) | Unchanged — exercises Content/Reasoning + terminal `tool_calls` |
| `tests/test_openai_responses.cpp` | exists | Unchanged |
| `tests/test_anthropic_schema.cpp` | exists | Unchanged |
| `tests/models/qwen3_5/test_frontend.cpp` | 61 `OutputChannel` uses, all via helper `channel_text(output, channel)` (`:366`) which **filters by exact channel equality** | A hypothetical ToolCall delta would be *ignored*, never asserted |
| `tests/models/{qwen3_5/test_deepseek_frontend,test_gemma_output,test_flint_frontend,test_inkling_frontend}.cpp`, `tests/models/hy4_flash/test_frontend.cpp` | dialect frontend suites | Unchanged |
| `tests/test_engine_logprobs_real.cpp` | `:127` early-returns on `channel != Content` | Unchanged |
| `tests/models/qwen4_exp/test_engine_real.cpp`, `tests/models/gemma4/test_residency_real.cpp` | sink doubles with `void publish(OutputDelta) override {}` | Unchanged (by-value override; signature untouched) |

None of these contain a `switch` on channel, an array sized by channel count, or an exhaustive enum
check — so nothing fails to compile or assert on a third enum value.

---

## 5. Risks

### 🔴 R1 — `channel_index` is a binary mapper over a fixed 2-slot array (HIGH for stage 2, DORMANT in stage 1)
```cpp
std::size_t channel_index(OutputChannel channel) noexcept {   // output_session.cpp:31-33
    return channel == OutputChannel::Reasoning ? 0 : 1;       // else swallows everything else
}
```
Its result indexes `std::array<std::string, 2> stop_pending` (`output_session.cpp:224`), at
`:370` / `:405` / `:414`, with hard-coded inspection at `:328`
(`!stop_pending[0].empty() || !stop_pending[1].empty()`). A `ToolCall` delta maps to index **1** and
**silently collides with `Content`** in the stop-string hold buffer — not out-of-bounds, which is
why it is dangerous: it is mis-bucketing, not a crash, and `:328` can never see a third channel's
held bytes. **This site is absent from the plan's §3.5/§8 stage list.** It is behavior-neutral in
stage 1 (no producer), but it MUST be fixed in the same commit that first produces a `ToolCall`
delta (stage 2), not in a later one. Recommend adding it explicitly to stage 2's change set.

### 🟡 R2 — 7 more last-resort `else` arms the plan does not enumerate
Same binary assumption, would append tool-argument bytes to visible text once a producer exists:
`apps/cli/main.cpp:162` (`Reasoning ? cerr : cout`) + `:165-170` content/reasoning bookkeeping;
`test double` `tests/models/hy4_flash/test_frontend.cpp:230`; the per-core logprob `== Content`
filters (`engine_core.h:1301` and each core, e.g. `qwen4_exp_core.cpp:2497`);
`output_session.cpp:391,407,417,2085-2095`. Harmless in stage 1. `apps/cli` is **not** in §3.5's
"7 cores" list — flag as an unenumerated consumer of the same assumption so stage 2 does not miss it.

### 🟡 R3 — Fan-out of `push_events` is larger than "7 cores"
Each of the six `push_events` has **5 call sites** (30 total, e.g.
`qwen4_exp_core.cpp:2739,3537,3607,3612`), all fed by `commit_preview()`. The switch inside
`push_events` covers all callers, so this does not increase stage-1 work — but it does mean the
stage-2 producer must be correct for *all* commit paths, including speculative/preview ones.

### 🟢 R4 — Exhaustiveness enforcement: **none found** (this is a *fact*, and cuts both ways)
Whole-tree grep for `switch(...channel...)`, `static_assert.*OutputChannel`, `to_underlying`, and
`std::visit`/`std::variant` over `StreamEvent`: **zero**. So stage 1 gets no compile-time warning
that the switch was missed somewhere — and equally, **nothing will fail to compile** when the enum
grows. Combined with R1, the safety property is entirely "no producer exists", not the type system.

### 🟢 R5 — `StopString::channel` (`request.h:94`) shares the enum
Written at `apps/cli/options.cpp:784` and `src/serve/translate.cpp:500,505` (designated init,
`Content`/`Reasoning` only). No tool-call semantics; unaffected. Nit only.

### 🟢 R6 — Plan citation lines are stale (documented in §2)
Symbols all correct; drift +5 to +198. The plan's own §7 claim that its `file:line`s are "from the
live tree" was true at `35d08b893` and is now false. Re-derive from the symbols above; prefer
symbol-anchored citations in any patch notes.

---

## 6. Exact minimal stage-1 change set (verified against live tree)

| # | File | Where (symbol-anchored) | Add |
|---|---|---|---|
| 1 | `include/ninfer/request.h` | `OutputChannel` `:87-90` | `, ToolCall` third enumerator |
| 2 | `include/ninfer/request.h` | `OutputDelta` `:650-656` | 4 members, all with in-class defaults: `std::uint32_t tool_call_index = 0;` `std::string tool_name;` `bool tool_call_begin = false;` `bool tool_call_end = false;` — no change to `text` |
| 3 | `src/runtime/engine/engine_core.h` | `append_output` `:1323-1339` (ternary `:1332-1333`) | switch on `delta.channel`; `ToolCall` arm must not append to `request->content`/`request->reasoning` |
| 4 | `src/runtime/engine/engine_core.h` | `attach_streaming_logprobs` `:1298-1307` | **No stage-1 change required, and the plan must NOT be followed here.** ⚠️ The plan (§3.5, plan line 127) says "pick the **last** Content delta", but the live code picks the **first** and returns (`:1300-1304`). A commit can legitimately hold more than one `Content` delta, because `append_delta` merges only with the *immediately preceding* same-channel delta (`output_session.cpp:37-41`). Implementing the plan's "last" here would therefore be a real behavior change inside a stage that must be additive. **Code is authoritative: leave this function untouched in stage 1.** Only revisit it when a ToolCall producer exists and the "empty Content delta before any ToolCall delta" rule from plan §3.5 actually applies. |
| 5–10 | `src/runtime/engine/{deepseek_v41,flint,gemma4,hy4_flash,inkling2,qwen4_exp}_core.cpp` | `push_events` at `:1880`, `:1480`, `:1731`, `:1468`, `:1813`, `:2489` respectively (accumulate line at `:1900`, `:1500`, `:1751`, `:1488`, `:1833`, `:2509`) | identical switch replacing the identical ternary in each |
| 11 | `src/serve/generation_service.h` | `StreamSink` `:94-105` | `std::function<void(const ninfer::OutputDelta&)> on_tool_call;` (defaults empty) |
| 12 | `src/serve/generation_service.cpp` | `ServiceOutputSink::publish` `:287-294` | route `OutputChannel::ToolCall` to `on_tool_call` (guarded) **before** the `:292` empty guard |

That is **4 files, 11 actual edit sites** (12 listed, minus row 4 which requires no change). Nothing in
`output_session.cpp`, the frontend decoder, the dialect headers, the three protocol encoders, the CLI,
or any test is touched — those are stages 2–5.

---

## 6a. Independent review

An independent Reviewer agent re-derived every load-bearing claim from the tree. **Verdict: PASS —
stage-1 GREEN endorsed.** It confirmed verbatim: HEAD/ancestry/clean-ness, the enum and 3-member
struct, exactly 6 accumulate sites (all inside `push_events`) + the 7th in `engine_core.h`, all 9
designated-init sites with zero positional inits, the `channel_index`→`array<std::string,2>` hazard
with every index site, zero switch/static_assert/to_underlying on the enum, `include PRIVATE` + zero
`install()`, all 4 `StreamSink` default-construct sites with no aggregate init, the `publish`
structure and the `:292` guard semantics, and all §2/§6 citations plus all §4(e) test paths (incl.
`channel_text` filtering by exact equality at `test_frontend.cpp:366-371`).

It found **8 defects in my report**, all re-verified by me against the tree and all now applied:
4 documentation errors (a misattributed `tool_calls` count; the "StreamEvent occurs once" quantifier
drawn from truncated grep output — it occurs **3** times; a blanket "all targets STATIC" quantifier
with 2 test-DLL counterexamples; a conflated `append_delta` caller list), 1 nit (the `engine_core.h`
ternary is not literally one line), 1 stale citation (`session_snapshot.cpp` is a dirty file —
re-anchored to HEAD `:67,97,122`), and — most importantly — **the plan-vs-code contradiction at
`attach_streaming_logprobs`** now surfaced in §6 row 4. None of the 8 invalidated the verdict; they
were the kind of errors a single reader makes and an independent one catches.

---

## 7. Confidence and open questions

**Confidence: Confirmed** for all §2 rows (each verified by `grep` on the symbol **and**
`read_file` of the behaving code), and for the no-behavior-change argument (the dormancy proof is a
whole-tree negative grep with the command recorded, not an inference).

**Open / not established:**
1. **Not built, not run.** Per task scope, no compilation and no test execution. The strongest
   remaining falsification is a build of `build-win-120a` after applying rows 1–12: it would catch
   any brace-init or switch-exhaustiveness surprise that static reading can miss, and re-run
   `test_openai_schema`, `test_openai_responses`, `test_anthropic_schema`, and the five frontend
   suites. Static analysis says green; a build is what would make it verified.
2. Whether `--max-pending-requests`/preview-rollback paths (`Impl::clone()` in `output_session`)
   hold any *stale* `OutputDelta` that a future stage-2 producer could replay with `ToolCall` — not
   investigated; out of stage-1 scope, worth one look at stage 2.
3. R1's `stop_pending` semantics under a third channel (what *should* a tool call's stop-hold be?)
   is a design question for the owner, not answerable from the tree.

**Recommendation:** proceed with stage 1 as scoped; it is a 4-file / 12-site additive change with
zero reachable behavior change. Immediately on landing stage 2's first producer, fix R1
(`channel_index` + `stop_pending`) and R2 (`apps/cli`) in the **same commit**, and treat the
absence of any compile-time exhaustiveness enforcement (R4) as a standing hazard for this enum.

**Memories saved** (ninfer-all vault): `outputchannel-is-binary-channel-mapper`,
`ninfer-outputdelta-is-static-only-no-public-abi`.
