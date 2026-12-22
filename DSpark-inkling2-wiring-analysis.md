# DSpark on Inkling-2-Mini: wiring audit and acceptance analysis

Audit of the `inkling2` DSpark drafter at `dev/prefill-microchunk`, `96eb6e2d`.
Sources: the NInfer tree, the reference wiring spec fetched to `/tmp/inkling-dspark.md`
(SGLang `inkling-2-small-support` @ `ea3742849fa4`, cross-checked against
`0xSero/inkling2-exl3` @ `d98291637e55`), the release config
(`thinkingmachines/Inkling-2-Mini/config.json`), the release drafter GGUF header
(`unsloth/Inkling-2-Mini-GGUF/dspark-Inkling-2-Mini-Q8_0.gguf`), and the two prior
`.agent_lessons` notes. No GPU was run for this audit; the measurements quoted are the
prior audit's and `docs/inkling2.md`'s.

## 1. Verdict

No tensor-parallel hidden-state/gather bug, no drafter-target layer mismatch, and no
material `inkling2` wiring bug was found. The wiring matches the reference at every
semantic boundary that decides acceptance.

The acceptance numbers are low but not anomalous for this drafter:

- Greedy (`T=0`) 13.0% per draft is close to the same drafter's measured
  **133/850 = 15.6%** in llama.cpp (`docs/inkling2.md:230-231`), and is consistent with
  NInfer's own measured **1.46-1.90 tokens/round with 3 drafts** on the essay
  (`docs/inkling2.md:228`).
- `T=1.0` 9.8% is further bounded by NInfer's acceptance rule: the engine keeps a draft
  only when a **fresh target sample equals the draft**, not by rejection sampling
  `min(1, p/q)` (`src/ops/kernel/speculative_round.cuh:529-531`). That bound is
  approximately `p_target(draft)` and is independent of drafter quality.
- The 45-95% figure cited in the prior audit is not reproduced by the same drafter in
  llama.cpp or by NInfer's own docs. It appears to describe a different target/model (or
  accepted-length ratio, not per-draft probability), so it is not a valid baseline here.

Root cause: **(d) something else** -- calibration/workload, the engine's sample-collision
acceptance rule at `T>0`, and the default 7-draft width. The operational fix is the
documented recipe, not a wiring change (section 9).

## 2. Q1: Are the target hidden states fed to the drafter correctly?

Yes. The tap path is:

1. `plan_spark` reads `mtp_config.target_layer_ids` into `DSparkConfig::target_visits`
   (`src/models/inkling2/config.cpp:191-210`; `src/models/inkling2/config.h:106-131`).
2. `plan_spark` maps tap `j` to the output of visit `target_visits[j] - 1`:
   `d->tap_after[v - 1] = j` for `v = target_visits[j]`, for all but the last tap
   (`src/models/inkling2/executor.cpp:785-793`).
3. `run_with_taps` runs the target visits in order, and after visit `v` copies
   `c.states.buffers[c.states.cur]` into `c.spark_taps[j]` when `tap_after[v] == j`
   (`src/models/inkling2/executor.cpp:2622-2633`).
4. The last tap is not a visit state: `spark_inject` sets
   `ma.taps[d.taps - 1] = c.ffn_f32` (`src/models/inkling2/executor.cpp:925-927`), the
   final-normed hidden produced by `output_mix_args`
   (`src/models/inkling2/executor.cpp:1895-1905`).

That is exactly the reference semantics: for a tap id `k < visit_count`, the feature is
`state.partial` at the **entry** of visit `k`; the sentinel `k == visit_count` is the
post-final-norm hidden (reference spec section 2.1).

For Mini the config is `target_layer_ids = [5, 23, 41, 48]`
(`thinkingmachines/Inkling-2-Mini/config.json`). Visits 5, 23 and 41 are all at
`visit % 6 == 5`, i.e. the entry of the last layer of a six-layer attention-residual
block. NInfer's `states.cur` is exactly the reference's `state.partial`: it is reset at
`layer % block_size == 0` and otherwise accumulated
(`src/models/inkling2/executor.cpp:2259-2270`; `src/models/inkling2/kernels.h:230-253`).
So tap 5 is the sum of the block's layers 0..4, tap 23 is layers 18..22, tap 41 is layers
6..10 of pass 2, and tap 48 is the final normed hidden. The mapping is correct, including
the looped passes.

The taps are FP32 in NInfer while the reference casts them to BF16 (reference spec section
2.1, numerical detail 11). NInfer also keeps the drafter residual stream in FP32, while
the reference stores it BF16 and norms the unrounded sum (reference spec Q5). Both are
small numerical differences, not a wiring error, and neither is large enough to explain a
5x acceptance gap (section 7).

## 3. Q2: Does tensor parallelism corrupt the drafter's hidden states?

No. `--tensor-parallel` for Inkling 2 is **expert parallelism only**:

- The executor accepts more than one device only when `model.expert_parallel()` is true
  (`src/models/inkling2/executor.cpp:294-296`).
- The loader sets `load.expert_split` from `--tensor-split` (or a measured split), and
  comments that "everything else [is] on the first" device
  (`src/runtime/engine/inkling2_core.cpp:187-191`).
- Each MoE call packs the routed input, sends it to the other ranks, runs each rank's
  expert range there, and sums the parts as an exact fixed-point value on rank 0
  (`src/models/inkling2/executor.cpp:1620-1660`).
- The dense attention, shared experts, controller, final norm and the DSpark drafter all
  run on rank 0 (`src/models/inkling2/executor.cpp:307-308`, `:911-1115`). There is no
  sharded hidden state and therefore no all-gather for the drafter to miss.

The drafter's input taps are computed on rank 0 from the complete residual stream after
the fixed-point expert sum, so the rank split cannot change them. A rank-1 tap transfer
would be required only if the target's dense path were sharded; it is not.

The one unverified point is empirical: the single-GPU isolation run is blocked by
BUG_0375 (CUDA watchdog with `--expert-residency host` + DSpark). That blocks a
measurement, not the code argument: the drafter sees the same rank-0 hidden states with
one or two devices.

## 4. Q3: Is the drafter calibrated? Are the acceptance numbers expected?

The drafter itself is the release's Q8_0 `dspark-Inkling-2-Mini-Q8_0.gguf`; the converter
keeps its matrices as stored and validates the geometry against `mtp_config`
(`tools/convert/inkling2.py:406-470`, `:637-700`). It loads correctly ("3 layers over a
block of 8, up to 7 drafts a round... 99 MiB").

The relevant acceptance evidence:

| Measurement | Per-draft / round | Source |
|---|---|---|
| NInfer greedy, 2-GPU TP | 13.0% (60/461) | prior audit |
| NInfer `T=1.0`, 2-GPU TP | 9.8% (207/2115) | prior audit |
| llama.cpp, same drafter, greedy, 7 drafts | 133/850 = 15.6% | `docs/inkling2.md:230-231` |
| NInfer greedy, 3 drafts adaptive, floor 0.5 | 1.46-1.90 tokens/round (essay), 2.34-2.68 (Python), 2.36 (document) | `docs/inkling2.md:223-228` |

13% per draft with 7 drafts implies about `1 + 0.13 + 0.13^2 + ... ~= 1.15`
tokens/round, which is the same order as the documented 1.46-1.90 with 3 drafts (the
docs' rounds accept 0.46-0.90 drafts plus the bonus). The greedy number is therefore not
evidence of a broken drafter.

At `T=1.0` the engine uses sample-collision acceptance, not rejection sampling:
`t = cand_idx[sampling_pick(...)]; if (i < extent && t == row_drafts[i])`
(`src/ops/kernel/speculative_round.cuh:529-531`). A draft survives with probability
`p_target(draft)`, which is roughly 10% at the release temperature on this model. The
reference instead verifies with `u * q(d) < p(d)` and samples from `normalize(max(p-q,0))`
on rejection (reference spec section 6), which is lossless and can accept much more. This
is an engine design choice, not a DSpark wiring defect, and it explains the `T=1.0` drop
relative to `T=0`.

The default `--spec dspark` width is `block - 1 = 7` (`src/runtime/engine/inkling2_core.cpp:236-248`).
The docs' measured-good configuration is `--draft-tokens 3 --adaptive-mtp --draft-min-p
0.5` (`docs/inkling2.md:73-84`, `.agent_lessons/dspark-inkling2-default-config-acceptance.md`).
The prior audit's 9.8%/13.0% runs used the full-width default, which inflates the
denominator and is net-negative on this card (27.7 vs 33.5 tok/s). That is a configuration
problem, not a wiring bug.

## 5. Q4: Is there an architecture-specific wiring bug?

Checked against the reference spec section by section; all semantic boundaries match:

- **Anchor row**: target embedding table row plus `embed_norm`
  (`src/models/inkling2/executor.cpp:989-992`). Reference: normed target embedding.
- **Mask rows**: raw `mask_embd` (no norm), rows 1..7
  (`src/models/inkling2/executor.cpp:993-996`). Reference: raw `mask_embed`.
- **Block attention**: non-causal; all block rows visible; context rows never queries;
  one softmax over context plus block K/V
  (`src/models/inkling2/executor.cpp:1029-1045`; `src/models/inkling2/kernels.cu:735-770`).
- **Local window**: anchored at the block start, not each query's position. The
  `uniform` key range uses `hi = positions[last]` and `lo = hi - window + 1`, with
  `window = sliding_window + block = 1032`
  (`src/models/inkling2/executor.cpp:1039`; `src/models/inkling2/kernels.cu:752-757`).
  For `P = positions[0]` this is `[P-1024, P+7]`, exactly the reference range.
- **Full layer**: `window = 0`, reads all positions `[0, P+7]`
  (`src/models/inkling2/executor.cpp:1039`).
- **Context K/V**: per-layer mix of the taps, RMS-normed with the layer's
  `dflare_norm`, projected by `k_proj_ctx`/`v_proj_ctx`, K normed per head and RoPE'd,
  V stored raw (`src/models/inkling2/executor.cpp:946-977`;
  `src/models/inkling2/kernels.cu:1417-1445`). Reference section 2.3a.
- **Block K/V**: `k_proj`/`v_proj`, per-head K norm and RoPE, V raw
  (`src/models/inkling2/executor.cpp:1019-1045`). Reference section 4.2.
- **RoPE**: theta 1e6, full 128 dimensions, NeoX halves, absolute positions
  (`src/models/inkling2/kernels.cu:1428-1438`). Reference section 3.
- **GQA**: query head `h` uses KV head `h / group`
  (`src/models/inkling2/kernels.cu:784-790`). Reference section 4.3.
- **MLP**: plain SiLU gate times up, dense, no softcap
  (`src/models/inkling2/executor.cpp:1050-1057`). Reference section 4.4.
- **Final norm and base logits**: final RMSNorm, rows 1..k, target unembed, no scaling
  (`src/models/inkling2/executor.cpp:1060-1076`). Reference section 5.1.
- **Markov head**: `joint = W [state | w1[prev] | h_i | context] + bias`, context from
  position `P-1`, `latent = tanh(out)`, `state' = gate*state + (1-gate)*tanh(cand)`,
  softcap 30 after adding the folded unembed correction, vocabulary cropped to the
  unpadded size (`src/models/inkling2/kernels.cu:1487-1550`, `:1614-1638`;
  `src/models/inkling2/kernels.h:419-444`). Reference sections 5.2-5.3.
- **State lifecycle**: RNN state zeroed and `prev = anchor` every round
  (`src/models/inkling2/executor.cpp:1081-1083`); no cross-round state. Reference
  section 6.
- **Context after a round**: written from the verify rows' taps at their positions, then
  the next block overwrites its own positions before attention
  (`src/models/inkling2/executor.cpp:911-977`, `:1019-1045`). Reference section 6.6.

The GGUF/name mapping is consistent: `dspark_fuse.weight` is softmaxed in-kernel,
`blk.N.dflare_norm.weight` feeds each layer's context mix, `dspark_norm.weight` feeds the
Markov head's `f_rnn`, `output_norm.weight` is the final norm, and
`markov_w1`/`joint_proj`/`dspark_hidden_out`/`mask_embd` map as expected
(`tools/convert/inkling2.py:655-700`; GGUF header inspection). The only un-golden-checked
mapping is `dspark_norm.weight` -> `markov_head.dflare_norm.weight`; the name and use are
consistent with the reference, but no independent tensor-value comparison was run.

## 6. Potential real issues, and why they are not the cause

- **Context K/V written for all verify rows, not only committed rows.** The reference
  writes only rows `0..commit_len-1`. NInfer writes every row of the call
  (`src/models/inkling2/executor.cpp:913-946`). This is harmless here: the next block
  overwrites positions `P'..P'+7` before attention, local rings are
  `round_up(window + kR, 16) = 2048` so a stale position `p >= P'` aliases `p-2048 <
  P'-1024` (outside the read window), and the head ring is only read at `P'-1`
  (`src/models/inkling2/executor.cpp:328-329`, `:1039`, `kernels.cu:1495-1498`).
- **No drafter rewind on partial commit.** The drafter's K/V ring is not rewound; the
  next block overwrites every slot it reads. The target's own rewind is separate. No
  stale read was found.
- **Short verify widths.** `spark_pass` always runs the full 8-row block even when the
  engine verifies fewer rows; the next block overwrites all 8 positions. Correct.
- **Multi-sequence batches.** The drafter drafts for one request at a time
  (`src/runtime/engine/inkling2_core.cpp:2035-2040`), and `spark_pass` uses
  `positions[0]`/`sequences[0]` for one block. Other rows only feed `spark_inject` into
  their own sequence rings. Correct.
- **Prefill chunks.** Local context is written for the last `window` rows of the chunk and
  the head ring for the last `kR` rows; the next draft only needs `P-1` and the last
  window. Correct for multi-chunk prompts.
- **Quantization / dtype differences.** NInfer's target is quantized (the release GGUF),
  so the drafter's taps come from quantized hidden states, not the BF16 features it was
  trained on. The reference spec itself flags this as an empirical risk (Q2). NInfer's
  drafter also uses Q8_0 weights with q8_1 activations, while the reference uses BF16
  GEMMs. These differences are real but are shared with llama.cpp's quantized path; they
  explain a lower absolute acceptance, not a 5x wiring failure.
- **`T>0` acceptance rule.** As in section 4, sample-collision is the largest single
  reason the `T=1.0` number is lower than the greedy number. Changing it to proper
  rejection sampling is a real but non-trivial engine change (it needs the drafter's
  per-step `q` logits retained through verification); it is not a "small safe fix".

## 7. What would change the conclusion

The audit is source-level. The following measurements would settle the remaining
uncertainty:

1. A plain-PyTorch reference of the reference spec's section 8, run on the real drafter
   weights and the same prompt, compared with NInfer's `spark_step` logits and argmax.
   Agreement within BF16 noise, with identical draft tokens, would confirm the wiring and
   isolate the gap to target-feature quantization or the acceptance rule.
2. Per-position acceptance on the same run (`speculative.accepted_per_position`,
   `src/runtime/engine/inkling2_core.cpp:1289`, `:2523+`). A healthy drafter accepts
   mostly at position 0 and decays; a wiring error usually shows a flat or inverted
   profile.
3. The same prompt and model in llama.cpp with 7 drafts, greedy, to compare the 13% to
   15.6% directly on the audit's hardware.
4. The documented recipe (section 9) on the same prompt, to separate width/floor effects
   from per-draft quality.

The single-GPU isolation run remains blocked by BUG_0375; the code argument in section 3
does not depend on it.

## 8. Verification gaps

- No GPU execution in this session; the audit is a source and reference comparison.
- No golden vectors for the Mini drafter; the reference spec's PyTorch oracle was not run.
- The `T=1.0`/`T=0` numbers are the prior audit's, not re-measured here.
- The single-GPU TP-vs-non-TP A/B is blocked by BUG_0375 (watchdog with
  `--expert-residency host` + DSpark).
- The `dspark_norm.weight` -> Markov-head norm mapping is inferred from the GGUF name and
  the converter, not from an independent tensor-value comparison.
- The exact quantization of the audited target artifact was not re-checked in this
  session; the converter supports the release's GGUF blocks and the audit's model is a
  quantized UD artifact.

## 9. Conclusion and recommended action

**Root cause: (d) something else.** The hidden-state feed, tensor-parallel interaction,
and architecture wiring are correct. The low acceptance is the drafter's calibration on
this target/workload, compounded at `T=1.0` by NInfer's sample-collision acceptance rule
and by the full-width 7-draft default.

Recommended action:

- For throughput, use the documented recipe, which is the measured-good configuration:
  `--spec dspark --draft-tokens 3 --adaptive-mtp --draft-min-p 0.5`, or omit `--spec` so
  the artifact's drafter defaults to 3 adaptive drafts with floor 0.5
  (`docs/inkling2.md:73-84`).
- Do not change the DSpark wiring: no code fix is warranted by this audit.
- If higher `T=1.0` acceptance is a product goal, the lever is the acceptance rule
  (proper rejection sampling using the drafter's per-step `q`), not the drafter wiring.
  That is a larger, separately verifiable change.
- If the goal is raw decode speed at `T=1.0` on this model, `--spec none` is competitive
  (33.5 vs 27.7 tok/s in the prior audit); DSpark's benefit here is workload-dependent.

## 10. File:line index

| Topic | Location |
|---|---|
| Tap validation / config | `src/models/inkling2/config.cpp:191-210`; `config.h:106-131` |
| Tap-to-visit mapping | `src/models/inkling2/executor.cpp:770-794` |
| Tap capture after each visit | `src/models/inkling2/executor.cpp:2595-2634` |
| Final tap (post-final-norm) | `src/models/inkling2/executor.cpp:925-927`, `:1895-1905` |
| Context mix / K/V injection | `src/models/inkling2/executor.cpp:911-977`; `kernels.cu:1381-1465` |
| Drafter block | `src/models/inkling2/executor.cpp:982-1115` |
| Draft entry point | `src/models/inkling2/executor.cpp:1117-1145` |
| Markov head | `src/models/inkling2/kernels.cu:1487-1550`, `:1592-1638`; `kernels.h:419-444` |
| Acceptance kernel | `src/ops/kernel/speculative_round.cuh:391-550` (greedy `:414`, sampling `:529-531`) |
| Verify/commit | `src/models/inkling2/executor.cpp:2713-2775`; `src/runtime/engine/inkling2_core.cpp:2295-2480` |
| Expert-parallel TP | `src/models/inkling2/executor.cpp:294-296`, `:1493-1510`, `:1620-1660`; `src/runtime/engine/inkling2_core.cpp:187-191` |
| Weight mapping | `tools/convert/inkling2.py:406-470`, `:637-700` |
| Documented measurements | `docs/inkling2.md:73-84`, `:96-101`, `:223-233` |
| Prior audits | `.agent_lessons/dspark-inkling2-low-acceptance.md`; `.agent_lessons/dspark-inkling2-default-config-acceptance.md` |
