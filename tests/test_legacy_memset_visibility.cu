// Whether a legacy-stream cudaMemset is ordered against a kernel on a non-blocking stream.
//
// BUG_0011 moved six device fills from the legacy stream to the consumer's stream (or added an
// explicit legacy drain) on the theory that a stream-less `cudaMemset` is unordered against a
// `cudaStreamNonBlocking` kernel that writes the same bytes, exactly the BUG_0007 mechanism that
// corrupted tensors via `cudaMemcpy` out of pageable memory. Every engine-core site this touches is
// a device memset, not a pageable copy, and `test_device_buffer_visibility.cu:26-29` records that
// its `fill` half "has never actually caught a stale read on this driver". So before treating those
// conversions as load-bearing, this test measures whether the memset counterpart of the race can be
// observed at all -- on the real `token_counts` pattern, no engine required.
//
// The engine shape is: `cudaMemsetAsync(token_counts, ...)` (once `deepseek_v41_core.cpp:867`;
// `cudaMemset` before BUG_0011) then `ops::increment_token_counts(..., head_stream)` on a later
// request -- an `atomicAdd` into the buffer on a non-blocking stream that never drains the legacy
// stream (`core/device.cu:531-544`). If the legacy fill's DMA can land after that increment, the
// +1 is wiped and the count reads 0 instead of 1. This test reproduces that shape directly:
//
//   legacy cudaMemset(buf, 0, bytes)  ->  atomicAdd on a non-blocking stream  ->  read back.
//
// Expected after an ordered sequence: every entry is exactly 1. Any entry not equal to 1 is a lost
// ordering -- the increment was wiped (0) or the fill never reached the bytes read (poison+1).
//
// Two arms, run at the real `token_counts` size (see kBytes): "legacy" is the pre-BUG_0011 form;
// "same_stream" is the committed fix (memset on the same non-blocking stream as the increment). The
// same-stream arm is FIFO-ordered by construction and must report zero, proving the fix works; the
// legacy arm reports how often, if ever, a device memset actually races here. This test pins the
// stream-ordering *contract* at real sizes; it does not link any engine core, so it will not notice
// if someone reverts `deepseek_v41_core.cpp:867` to the legacy form (see the ticket's coverage note).
//
// The gap between the fill and the increment must stay empty: a synchronous runtime call there, such
// as the pre-fix explicit drain, closes the very window this measures. Keep it empty in the legacy
// arm. The poison phase runs on the non-blocking stream and is fully synchronized first; that settle
// is outside the measured gap and so is allowed.

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>

namespace {

// Mirrors ops::increment_token_counts_kernel's atomicAdd, but applied to every element so each is an
// independent probe of whether the fill landed before the increment read it.
__global__ void increment_all(std::int32_t* counts, std::size_t n) {
    const std::size_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < n) { atomicAdd(&counts[index], 1); }
}

// Poison is written on the non-blocking stream and synchronized, so it starts each iteration from a
// known non-zero value; that keeps a lost fill (0) distinct from an unwiped increment (poison + 1).
__global__ void poison(std::int32_t* counts, std::size_t n, std::int32_t value) {
    const std::size_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < n) { counts[index] = value; }
}

// Counts entries that are not the value an ordered fill-then-increment must produce.
__global__ void count_wrong(const std::int32_t* counts, std::size_t n, std::int32_t expected,
                            int* out) {
    const std::size_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= n) return;
    if (counts[index] != expected) atomicAdd(out, 1);
}

// token_counts is rows * domain int32 (deepseek_v41_core.cpp:743): rows = slots.size(), sized from
// options().sequences (:703), the KV slot pool; domain = model public_token_count (:697); both
// runtime. A representative
// real configuration -- a DeepSeek/Llama-class 128,000-token public domain over 8 slots -- is
// 8 * 128000 * 4 = 4,096,000 bytes, well above the ~256 KiB where the pageable-copy race
// measured in test_device_buffer_visibility.cu first appeared, and larger than that test's own
// 1,146,880-byte fixture. Any modern vocabulary (>= 65,536) clears the threshold even at one slot.
constexpr std::size_t kVocab     = 128000;
constexpr std::size_t kSequences = 8;
constexpr std::size_t kElements  = kVocab * kSequences;
constexpr std::size_t kBytes     = kElements * sizeof(std::int32_t);

constexpr std::int32_t kPoison = 0x7E2A4C01; // distinct from the ordered result (1) and from 0

// Ninety, matching the sibling test's iteration count for a comparable detection window.
constexpr int kIterations = 90;

constexpr int kBlock = 256;

int check(cudaError_t status, const char* what) {
    if (status == cudaSuccess) return 0;
    std::printf("FAIL %s: %s\n", what, cudaGetErrorString(status));
    return 1;
}

// One measured sequence: fill `counts` on the chosen path, then immediately atomicAdd on the
// non-blocking stream (the increment always rides the non-blocking stream, mirroring the engine's
// head-stream consumer, even in the same-stream arm where the fill joins it). `legacy` selects the
// pre-fix fill (stream-less cudaMemset) or the fix (cudaMemsetAsync on the same non-blocking stream).
// Returns the number of entries that are not exactly 1.
int run_once(std::int32_t* counts, int* bad, cudaStream_t stream, bool legacy, int blocks) {
    poison<<<blocks, kBlock, 0, stream>>>(counts, kElements, kPoison);
    if (check(cudaMemsetAsync(bad, 0, sizeof(int), stream), "clear bad")) return -1;
    if (check(cudaStreamSynchronize(stream), "settle poison")) return -1;

    // The measured sequence. Nothing may sit between the fill and the increment.
    if (legacy) {
        if (check(cudaMemset(counts, 0, kBytes), "legacy memset")) return -1;   // stream 0
    } else {
        if (check(cudaMemsetAsync(counts, 0, kBytes, stream), "same-stream memset")) return -1;
    }
    increment_all<<<blocks, kBlock, 0, stream>>>(counts, kElements);
    count_wrong<<<blocks, kBlock, 0, stream>>>(counts, kElements, 1, bad);       // FIFO after add
    if (check(cudaGetLastError(), "launch")) return -1;
    // Sync only the non-blocking stream -- exactly what the engine does. The legacy stream, if the
    // fill is on it, is never awaited here, so the read reflects what the stream saw, not the driver.
    // An iteration-N legacy fill can bleed into iteration N+1's poison (the engine likewise never
    // drains legacy); that only ever adds spurious wrong values, never hides a race, so it is safe.
    if (check(cudaStreamSynchronize(stream), "stream sync")) return -1;

    int wrong = 0;
    // Legacy D2H, issued after the fill on the legacy stream, so it is ordered after any legacy fill
    // still pending -- but `bad` is already a committed verdict from the stream above, so this read
    // reports what count_wrong observed regardless of when the fill's DMA lands.
    if (check(cudaMemcpy(&wrong, bad, sizeof(int), cudaMemcpyDeviceToHost), "read bad")) return -1;
    return wrong;
}

} // namespace

int main() {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
        std::printf("SKIP: no usable CUDA device\n");
        return 77;
    }

    cudaStream_t stream = nullptr;
    if (check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream create")) return 1;

    std::int32_t* counts = nullptr;
    int* bad             = nullptr;
    if (check(cudaMalloc(&counts, kBytes), "alloc counts")) return 1;
    if (check(cudaMalloc(&bad, sizeof(int)), "alloc bad")) return 1;

    const int blocks = static_cast<int>((kElements + kBlock - 1) / kBlock);

    // Detector self-check: against a poisoned buffer (nothing ordered), count_wrong must flag every
    // entry. A bad==0 here would mean the checker cannot see the buffer, and a later bad==0 would be
    // vacuous. This makes "0 races" below a real observation, not an artifact of a broken probe.
    poison<<<blocks, kBlock, 0, stream>>>(counts, kElements, kPoison);
    if (check(cudaMemsetAsync(bad, 0, sizeof(int), stream), "selfcheck clear")) return 1;
    count_wrong<<<blocks, kBlock, 0, stream>>>(counts, kElements, 1, bad);
    if (check(cudaStreamSynchronize(stream), "selfcheck sync")) return 1;
    int selfcheck = 0;
    if (check(cudaMemcpy(&selfcheck, bad, sizeof(int), cudaMemcpyDeviceToHost), "selfcheck read"))
        return 1;
    if (selfcheck != static_cast<int>(kElements)) {
        std::printf("FAIL detector self-check: flagged %d of %d entries against a poisoned buffer\n",
                    selfcheck, int(kElements));
        return 1;
    }

    int legacy_races = 0, legacy_worst = 0, same_stream_races = 0, same_stream_worst = 0;
    for (int iteration = 0; iteration < kIterations; ++iteration) {
        int wrong = run_once(counts, bad, stream, /*legacy=*/true, blocks);
        if (wrong < 0) return 1;
        if (wrong > 0) {
            ++legacy_races;
            if (wrong > legacy_worst) legacy_worst = wrong;
        }

        wrong = run_once(counts, bad, stream, /*legacy=*/false, blocks);
        if (wrong < 0) return 1;
        if (wrong > 0) {
            ++same_stream_races;
            if (wrong > same_stream_worst) same_stream_worst = wrong;
        }
    }

    (void)cudaStreamDestroy(stream);
    (void)cudaFree(counts);
    (void)cudaFree(bad);

    // Report the counts. The same-stream arm is FIFO-ordered by construction and must be zero; if it
    // is not, the harness is broken rather than the driver, so it is the only thing that fails the
    // build. The legacy arm is a measurement of driver behaviour: non-zero means the BUG_0007-class
    // mechanism is live here (conversions/drains load-bearing); zero means it does not reproduce --
    // empirical to this GPU/driver, not a portability property, so it is reported, never failed on.
    std::printf("legacy_memset_visibility: %d iterations at %zu bytes\n", kIterations, kBytes);
    std::printf("  legacy cudaMemset     : %d stale-read iterations (worst %d of %zu entries)\n",
                legacy_races, legacy_worst, kElements);
    std::printf("  cudaMemsetAsync stream : %d stale-read iterations (worst %d of %zu entries)\n",
                same_stream_races, same_stream_worst, kElements);

    if (same_stream_races != 0) {
        std::printf("FAIL same-stream arm raced %d times; the same-stream ordering is not guaranteed\n",
                    same_stream_races);
        return 1;
    }
    if (legacy_races != 0) {
        std::printf("NOTE legacy cudaMemset raced %d of %d times: the BUG_0011 mechanism is live on this\n"
                    "     driver and the stream conversions / legacy drains are load-bearing here\n",
                    legacy_races, kIterations);
    }
    std::printf("OK legacy_memset_visibility (mechanism measured at %zu bytes; same-stream ordering held)\n", kBytes);
    return 0;
}
