# BUG_0378 — Implementation Plan: incremental tool-call streaming (llama.cpp-style partial `arguments`)

**Ticket:** `.bug_tracker/BUG_0378_incremental-tool-call-streaming.md` (open)
**Origin:** `.bug_tracker/fixed/BUG_0377_ninfer-streaming-stops-during-tool-call-generation.md` — "Residual behavior" (the atomic terminal `tool_calls` delta is deliberate today; partial `function.arguments` deltas are a separate product change)
**Type:** product change (streaming protocol behavior), NOT a data-loss recovery
**Status:** PLAN ONLY — no source change made. Decisions in §1 are locked by the owner; implementation not yet approved.
**Tree at citation time:** `ninfer-all` @ `35d08b893` (`dev/prefill-microchunk`); built test tree `build-win-120a` @ `cc2071d6d`, whose serve/frontend path is identical to HEAD. All `file:line` below are from the live tree.

---

## 0. Target behavior — what llama.cpp does

Verified against `N:\work\WD\llama.cpp` (not a recollection):

| Behavior | Citation |
|---|---|
| `common_chat_session::feed` re-parses the accumulated text with `is_partial=true` | `common/chat.cpp:1921-2005` |
| The PEG mapper appends argument text as the AST yields it, holding it in `args_buffer` until the tool **name** is known, then writes to that call's `arguments` | `common/chat-peg-parser.cpp:282-299`, `352-372` |
| An open JSON object/string is auto-closed at the end of the partial parse, so a frame may carry `{"arg1": ` or an unterminated string | `common/chat-peg-parser.cpp:448-453` |
| The server diffs the new partial message against the previous one | `common/chat.cpp:244-300` |
| `string_diff` **throws** unless the new value extends the old one; a re-interpretation is a hard error, never a retraction | `common/chat.cpp:59-72` |
| Per call: header (`index`, `id`, `name`) as soon as the name exists, then argument diffs | `tools/server/server-task.cpp:159-222` |
| Anthropic: `content_block_start`/`tool_use` at first sight, `input_json_delta` per diff, `content_block_stop` at end | `tools/server/server-task.cpp:887-906` |

Property to reproduce: **header first, arguments as a monotonically growing byte string, nothing ever retracted.**

NInfer today: `ToolCallOutputDecoder::feed` (`src/models/qwen3_5/frontend/tool_call_parser.cpp:1284-1409`) publishes only provably non-call content and buffers the call region; parsing and recovery run in `finish` (`:149`); all three protocol encoders emit `tool_calls` only from `finish()` (`openai_chat_response.cpp:451-457`, `openai_responses_response.cpp:553-627`, `anthropic_messages_response.cpp:400-414`). During a long call the client sees only `: keep-alive` comments.

## 1. Locked decisions

1. **Argument granularity: parameter granularity.** Each parameter is normalized through the existing `normalize_declared_parameter` (`tool_call_parser.cpp:526`) and emitted as one fragment when its terminator arrives. Concatenation of a call's fragments equals `GeneratedToolCall::arguments_json` by construction. Within-value byte streaming (llama.cpp's chunkiness for a large string value) is deferred to the optional stage 2 in §9.
2. **Pathological output: the committed stream wins.** On `stream: true`, the first region whose first call is syntactically complete is the turn's call region. A later marker does not replace it; a recovery rewrite never touches a published call; a call truncated mid-parameter closes at its last complete parameter. The `stream: false` path keeps today's `find_accepted_region` + recovery semantics unchanged.
3. **Duplicate parameter names are streamed as written.** The concatenation stays valid JSON; JSON's last-wins then yields the same object the aggregate path produces via `normalize_raw_tool_call` (`tool_call_parser.cpp:778-830`), so the two modes agree semantically even though their bytes differ.

Why (2) is unavoidable: three terminal behaviours cannot coexist with append-only SSE.

| Terminal behaviour | Streamable? | Resolution |
|---|---|---|
| `find_accepted_region` accepts only the first region that consumes the text to its **end** (`tool_call_parser.cpp:1151-1206`) | no — acceptance depends on the tail | commit the first region whose first call completes |
| strict-failure recovery replaces an unreadable call with the reserved error tool (`recover_tool_calls`) | no — replaces bytes already sent | recovery only before that call's first fragment is published |
| duplicate parameters, last-wins (`normalize_raw_tool_call`) | yes, if kept as written | stream duplicates verbatim (§1.3) |
| declared-type normalization / escaping | yes, at parameter granularity | reuse `normalize_declared_parameter` |

**Cost, stated plainly:** pathological turns (prose quoting a marker followed by a real call; a call cut mid-parameter) produce different tool calls with `stream:true` than with `stream:false`. This is the same asymmetry llama.cpp has (it errors instead). It is documented in `docs/serving.md`.

## 2. Public contract — `include/ninfer/request.h`

`OutputChannel` (`:87`) gains a third value; `OutputDelta` (`:643`) gains the call identity:

```cpp
enum class OutputChannel : std::uint8_t { Content, Reasoning, ToolCall };

struct OutputDelta {
    OutputChannel channel = OutputChannel::Content;
    std::string text;                     // ToolCall: the argument bytes this delta appends
    std::vector<TokenLogprob> logprobs;
    std::uint32_t tool_call_index = 0;
    std::string  tool_name;               // set on begin only
    bool tool_call_begin = false;         // first delta of a call
    bool tool_call_end   = false;         // last delta of a call
};
```

Contract: for one `tool_call_index`, concatenating `text` in delta order equals `GeneratedToolCall::arguments_json` byte for byte. `tool_call_id` is deliberately absent — protocol IDs (`call_…`, `toolu_…`, `fc_…`) stay in the protocol layer, assigned at `begin` and kept for the item.

`PublishedOutput::append` (`output_session.cpp:967-978`) joins same-channel deltas; it must never join a `begin`/`end` delta and never join across indices.

## 3. Frontend

### 3.1 Decoder return type

`tool_call_parser.h` (`ToolCallOutputDecoder`, `:134-169`) and the five dialect headers (`gemma_output.h`, `flint_output.h`, `deepseek_output.h`, `inkling_output.h`, `hy4_output.h`):

```cpp
struct ToolCallFragment { std::uint32_t index; bool begin, end; std::string name, arguments; };
struct ToolCallOutput   { std::string content; std::vector<ToolCallFragment> tool_calls; };
[[nodiscard]] ToolCallOutput ToolCallOutputDecoder::feed(std::string_view text);  // was std::string
```

`finish()` keeps `Terminal{content, tool_calls, diagnostics}` (`tool_call_parser.h:136-139`) but the calls are the accumulated ones; it no longer re-parses what it already published.

### 3.2 Shared incremental encoder

New `IncrementalToolCallEncoder` in `tool_call_parser.{h,cpp}`, used by all six dialects so stream and terminal cannot drift:

```cpp
ToolCallFragment begin_call(std::string_view name);                       // "{\"name\":"
ToolCallFragment parameter(std::string_view name, std::string_view raw);  // "\"key\":" + normalized
ToolCallFragment end_call();                                              // "}"
```

It calls `normalize_declared_parameter` / `encode_json_string` — the same functions `normalize_raw_tool_call` uses — so a parameter's streamed bytes are its terminal bytes.

### 3.3 Commit points per dialect

Each dialect's existing scanner already finds these delimiters (`gemma_output.cpp:190-233`, `flint_output.cpp:92-136`, `deepseek_output.cpp:194-247`, `inkling_output.cpp:216-269`, `hy4_output.cpp:106-148`); the change is to run the encoder at the delimiter instead of only at `close`.

| Dialect | name available | parameter final | call final |
|---|---|---|---|
| Qwen (`QwenToolRegionParser`, `tool_call_parser.cpp:565-720`) | `>` of `<function=…>` (+ seeded forced opener) | `</param>` | `</tool_call>`, or lenient `</function>` |
| Gemma | `kGemmaCallOpen` + first key | quoted value end | `kGemmaCallClose` |
| Flint / DeepSeek / Inkling / Hy4 | their name-tag close | their parameter close | their call close |

Qwen specifics:

- the forced-call seeded opener (`seeded_prefix_bytes_`, `tool_call_parser.h:161-163`) means the first call's `begin` is emitted with no marker in the stream;
- the region still gates on `region_opens_function`; a first call whose name never completes publishes no fragment, so `finish()` can still fall back to recovery/text for it;
- a committed call that later fails to close is closed at the last complete parameter with a new `ToolCallParseFallbackReason::TruncatedCall` diagnostic — no recovery call;
- `MarkdownCodeTracker` is untouched: a marker inside code stays content.

### 3.4 `OutputSession::commit_tokens`

`output_session.cpp:2052-2137`:

- `feed` returns `ToolCallOutput`; `delta.text = out.content` (replacing the current `:2074-2080` chain);
- append one `ToolCall` `OutputDelta` per fragment, immediately after the content delta that produced it, so turn order is preserved;
- terminal (`:2089-2135`): `finish()` yields only residual content; `impl_->tool_calls` is assembled from the encoder (one `GeneratedToolCall` per index), not re-parsed;
- `Impl::clone()` already snapshots the decoders, so preview rollback and speculative replay stay consistent — fragments are produced inside `commit_tokens`, i.e. only for accepted previews.

**Bad words** (`output_session.cpp:980-1132`, `1600-2050`): the hold/rewind machinery tracks Content/Reasoning text only, and a rewind of a published call would be a retraction. Rule: after the first tool fragment, `allow_bad_words_rewind` reports false for the rest of the turn (mask-only path) and the hold is dropped. A banned word can still not be emitted; it just cannot be rewound.

### 3.5 Engine cores

A `ToolCall` delta must never be treated as content:

- `engine_core.h:1318-1334` `append_output`: `delta.channel == Reasoning ? request->reasoning : request->content` would append argument bytes to `request->content`; switch on the channel.
- `engine_core.h:1291-1315` `attach_streaming_logprobs`: pick the last **Content** delta; the synthetic empty Content delta must be inserted before any ToolCall delta.
- the six core `push_events` with the same ternary: `deepseek_v41_core.cpp:1852-1867`, `flint_core.cpp:1449-1464`, `gemma4_core.cpp:1693-1708`, `hy4_flash_core.cpp:1447-1462`, `inkling2_core.cpp:1737-1752`, `qwen4_exp_core.cpp:1911-1926`.

`request->content` must remain visible text only; `in_tool_call()` / `ToolCallGuard` semantics are unchanged.

## 4. Serving

`StreamSink` (`generation_service.h:94-105`) gains `std::function<void(const ninfer::OutputDelta&)> on_tool_call;`. `ServiceOutputSink::publish` (`generation_service.cpp:287-294`) routes `OutputChannel::ToolCall` there before the empty-text guard, because a `begin` may carry no argument bytes.

`parallel_tool_calls=false`: drop fragments with `index != 0` at the sink, so nothing for call 1 reaches the client. The existing terminal truncation (`generation_service.cpp:1033-1039`) stays as the guard for the body.

### 4.1 OpenAI Chat — `openai_chat.{h,cpp}`, `openai_chat_response.cpp`

`std::string tool_call_delta(const ninfer::OutputDelta&)`:

- begin → `{"tool_calls":[{"index":i,"id":"call_…","type":"function","function":{"name":N,"arguments":""}}]}`
- continuation → `{"tool_calls":[{"index":i,"function":{"arguments":"…"}}]}`
- end → nothing (llama.cpp also emits no terminator frame)

`finish` (`:429-469`) emits the whole-call chunk (`:451-457`) **only for calls that were not streamed**, then `finish_reason`, usage and `[DONE]` as today. `require_prefix` (`:434-435`) gains the analogue: per index, `outcome.tool_calls[i].arguments_json == accumulated` and the name matches, else `std::logic_error`.

### 4.2 Responses — `openai_responses.{h,cpp}`, `openai_responses_response.cpp`

New `function_call` `StreamedItem` alongside the existing `StreamedItem` (`:146`):

- begin → `response.output_item.added` with `{type:"function_call", id:"fc_…", call_id:"call_…", name, arguments:""}`
- continuation → `response.function_call_arguments.delta` with `{item_id, output_index, delta}`
- end → `response.function_call_arguments.done` + `response.output_item.done`

`finish` (`:553-652`) reuses the streamed items for `output` (the pattern already exists at `:194-204`) instead of re-materializing calls.

### 4.3 Anthropic — `anthropic_messages.{h,cpp}`, `anthropic_messages_response.cpp`

- begin → `content_block_start` `{type:"tool_use", id:"toolu_…", name, input:{}}` at the next block index
- continuation → `content_block_delta` `{type:"input_json_delta", partial_json: bytes}`
- end → `content_block_stop`

`finish` (`:384-414`) only closes open blocks for streamed calls; `materialize_tool_calls` (`:41-50`) still builds the non-stream body. `partial_json` concatenates to a valid object by construction.

### 4.4 Ordering, finish and usage

Unchanged tail: any content/reasoning suffix, then `finish_reason`, usage / `message_delta`, `[DONE]`. `finish_reason` becomes `tool_calls` / `tool_use` at the terminal chunk as today. Streaming calls do not change keep-alive behavior.

## 5. Tests

- **Frontend, per dialect** (`tests/models/qwen3_5/test_frontend.cpp` and the dialect suites): feed the same text at every byte boundary and assert
  (a) concatenated fragments == terminal `arguments_json`,
  (b) no fragment is retracted (prefix-monotone),
  (c) content is unchanged,
  (d) duplicate parameters kept as written and parsing to the aggregate object,
  (e) truncated call closes at the last complete parameter with `TruncatedCall`,
  (f) forced call with a seeded opener,
  (g) marker in Markdown code stays content,
  (h) prose-then-call commits the first complete region.
- **Schema** — `tests/test_openai_schema.cpp` (`test_stream_response`, `:1398-1537`; existing shape assertions ~`:1438`, `:1477-1490`), `tests/test_openai_responses.cpp` (`:786`, `:1384`), `tests/test_anthropic_schema.cpp` (`:928`, `:960`, `:1107`): exact event order and shape for a two-call turn, `parallel_tool_calls=false` (only index 0), and the accumulation invariant at `finish`.
- **Interaction**: bad words + tools (no rewind after a fragment); cancellation / `OutputLimit` mid-call keeps a closed call.

Oracle: the already-qualified terminal `GeneratedToolCall::arguments_json` (declared-type normalization is qualified by the existing frontend cases); no new numerical oracle is needed.

## 6. Docs

`docs/serving.md` stream / tool-call sections (`:576-649`): header-then-arguments, no retraction, ordering relative to content/reasoning, `parallel_tool_calls`, bad-words masking-only inside calls, and the §1 pathological-output rule. No CLI or `--help` change.

## 7. Verification

- Build `build-win-120a` (`cmake --build build-win-120a -j`); run `build-win-120a\tests\ninfer_tests.exe <case>` for the cases in §5.
- Live SSE capture on a serving model with tools, confirming header → argument frames → `finish_reason` → `[DONE]`. **Deferred:** both RTX 5060 Ti cards were busy with the owner's agent traffic when this plan was written.
- Not yet verified in this plan: the exact Responses/Anthropic event names above are matched to the existing `StreamedItem` / `content_block_*` machinery in this checkout, not re-checked against the protocol spec.

## 8. Staging and costs

1. Contract (`OutputDelta`) + cores + sink, no behavior change; existing tests must stay green.
2. Qwen only, full tests, no feature flag.
3. Other five dialects through the shared encoder.
4. Three protocol encoders + `parallel_tool_calls`.
5. Docs.

Costs accepted up front: a public `OutputDelta` change rippling through 7 cores, 3 encoders and the sink; two parse semantics for pathological output; narrowed bad-words rewind inside calls; one extra copy per fragment. Parameter granularity means a large string argument still arrives in one frame at its `</param>` unless §9 lands.

## 9. Optional stage 2 — within-value streaming

For a parameter whose final JSON kind is already determined (declared type string and the value does not start with `"`, or a non-string type whose raw text is final), emit escaped bytes as they arrive; JSON string escaping is per-character and therefore prefix-stable. This covers the big payloads (code/file bodies) that parameter granularity still batches. Excluded from the first delivery because it needs its own oracle cases across six dialects.

## 10. Reference index

- `include/ninfer/request.h:87` (`OutputChannel`), `:643` (`OutputDelta`), `:678` (`OutputSink`), `:719` (`GenerationResult`).
- `src/models/qwen3_5/frontend/tool_call_parser.h:134-169` (decoder), `:145` (`feed`).
- `src/models/qwen3_5/frontend/tool_call_parser.cpp:526` (`normalize_declared_parameter`), `:778` (`normalize_raw_tool_call`), `:1151` (`find_accepted_region`), `:1239` (`parse_qwen_tool_call_output`), `:1284-1409` (decoder `feed`/`finish`).
- `src/models/qwen3_5/frontend/output_session.{h,cpp}`: `:2052` (`commit_tokens`), `:967` (`PublishedOutput::append`), `:980-1132`/`:1600-2050` (bad words), `:244` (`ToolCallGuard`).
- `src/runtime/engine/engine_core.h:1291-1334`.
- `src/serve/generation_service.h:94` (`StreamSink`), `src/serve/generation_service.cpp:287` (`ServiceOutputSink::publish`), `:1033-1039` (`parallel_tool_calls`).
- `src/serve/openai_chat_response.cpp:160-182` (`materialize_tool_calls`, `tool_calls_json`), `:429-469` (`finish`).
- `src/serve/openai_responses_response.cpp:146` (`StreamedItem`), `:553-652` (`finish`).
- `src/serve/anthropic_messages_response.cpp:41-50`, `:384-414`.
- llama.cpp: `common/chat.cpp:59-72`, `:244-300`, `:1921-2005`; `common/chat-peg-parser.cpp:282-299`, `:352-372`, `:448-453`; `tools/server/server-task.cpp:159-222`, `:887-906`.
