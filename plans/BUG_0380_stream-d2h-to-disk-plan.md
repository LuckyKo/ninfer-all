# BUG_0380 — Stream D2H→disk in chunks (Phase 2 of BUG_0379b)

## Goal
Keep the in-RAM dirty set during `Engine::save_slot` bounded to one pinned staging ring chunk (default `128 MiB`, `NINFER_SAVE_CHUNK_MIB`) instead of materializing the entire ~2.7 GiB `SessionSnapshot::bytes` payload in RAM before writing it to disk.

## Key Finding
The device-resident pinned-ring path in `src/models/qwen3_5/program/storage/session_snapshot.cpp` already processes every payload region strictly in ascending byte order:
1. Header `[0, state_offset)`
2. Deduplicated `StateImage` entries (`0 .. unique_states.size() - 1`)
3. Text KV pages (host-only pages or device-resident runs capped to `ring_bytes / page_stride`)
4. Backend KV pages (same)
5. Trailing 8-byte checksum computed incrementally by `SnapshotChecksumFold`, whose seed is known upfront (`checksum_offset`).

`paged_kv_cache.cpp` does **not** need changes — `copy_to_host` already accepts a sub-run and arbitrary destination pointer (`ring`).

## Minimal Design
1. **RAII `SnapshotFileWriter` (`src/runtime/engine/engine.cpp`)**
   - Extract the staging file open / 4 MiB chunked `WriteFile(..., FILE_FLAG_WRITE_THROUGH)` (or `std::ofstream` on POSIX) / atomic rename / cleanup from `write_snapshot_file()` into a small RAII helper with `write(std::span<const std::uint8_t>)`, `commit()`, and `bytes_written()`.
   - Open the `.tmp.<tid>` file **lazily** on the first `write()` so early `save_slot` validation errors never touch the filesystem.
   - Destructor closes the handle and removes `.tmp.<tid>` if `commit()` was not called.
   - Keep `write_snapshot_file()` as a thin wrapper around `SnapshotFileWriter` (unchanged behavior for `spill_catalog_slot` and other callers).
   - Preserve `avail_before` / `avail_after` sampling and `[ninfer save-disk]` logging for the 8-save verification protocol.

2. **Optional `ChunkSink` on `save_continuation` (`program.h`, `program_impl.h`, `program.cpp`, `session_snapshot.cpp`)**
   - Add an optional `const std::function<void(std::span<const std::uint8_t>)>& sink = {}` parameter (defaulted so all existing callers stay unchanged).
   - When `sink` is null: behavior is byte-for-byte unchanged (`spill_catalog_slot` and tests).
   - When `sink` is provided and the device-resident pinned-ring path (`any_device_resident && ring != nullptr`) runs:
     - **Skip** `writer.reserve_payload(...)` (eliminates the ~2.7 GiB allocation, zero-fill pass, and `memcpy` pass).
     - Emit + fold the header `[0, state_offset)`.
     - For each `StateImage`: copy into `ring` (or read `host_view` if `HostOnly`, or allocate a single-image temporary buffer if `image_bytes > ring_bytes`), sync `transfer_streams`, fold into `checksum_fold`, and write straight to `sink`.
     - For Text & Backend KV pages: fold + write host-only pages directly from `host_kv_extents`, and D2H → sync → fold → write device-resident runs straight from `ring`.
     - Finalize and write the trailing 8-byte checksum to `sink`.
     - Clear `snapshot.bytes` (leaving metadata `tokens` and `session_digest`).
   - When `sink` is provided on the fallback path (`!any_device_resident || ring == nullptr`), `snapshot.bytes` is populated as before and `Engine::save_slot` writes it through the same `SnapshotFileWriter`.

3. **Plumb through `EngineCore::save_slot` (`src/runtime/engine/engine_core.h`)**
   - Accept an optional `const std::function<void(std::span<const std::uint8_t>)>& chunk_sink = {}` and forward it to `save_continuation`.
   - `Engine::save_slot` constructs `SnapshotFileWriter(path)`, forwards a lambda calling `file_writer.write(chunk)`, writes `snapshot.bytes` only if non-empty (fallback), reads `file_writer.bytes_written()`, and calls `file_writer.commit()`.

## Correctness & Invariants
- **Bit-identical output & checksum:** Moving `checksum_fold.add` inside the `StateImage` loop keeps exact ascending byte order, so `SnapshotChecksumFold` produces the identical u64 as `snapshot_checksum()`.
- **Atomicity:** If `write()` throws mid-stream, `save_continuation` throws before `bind_slot_session` and `claim()`, and `~SnapshotFileWriter` deletes the staging file without touching `path`.
- **Single-image oversize:** If `state_layout.image_bytes > ring_bytes`, a temporary single-image buffer is used and freed immediately after writing that image.

## Trade-off
`execution_mutex_` is now held across the interleaved chunk `WriteFile` calls (previously `write_snapshot_file` ran after releasing `execution_mutex_`). In return, the save eliminates ~2.7 GiB of transient RAM allocation, the `ms_zero_fill` pass, and the `ms_staging_copy` `memcpy` pass. If mutex hold time ever matters, a follow-up can double-buffer the ring into two halves to overlap D2H and disk writes.

## Verification
- Clean `ninja` build of `ninfer`.
- Run existing snapshot/save tests if present.
- Live 8-save protocol check (re-verify `availPhys` dip and worst-case outlier track chunk size rather than full payload).
