#include "core/snapshot_file.h"

#include "core/host_memory.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <exception>
#include <fstream>
#include <iostream>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <utility>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace ninfer {
namespace {

// The last bytes of a slot file.
struct Trailer {
    char magic[8]          = {'N', 'I', 'N', 'F', 'S', 'U', 'M', '2'};
    std::uint64_t bytes    = 0; // before the trailer
    std::uint64_t checksum = 0;
};

static_assert(sizeof(Trailer) == 24);

[[nodiscard]] std::size_t blocks_of(std::uint64_t bytes) noexcept {
    return static_cast<std::size_t>((bytes + kSnapshotBlockBytes - 1) / kSnapshotBlockBytes);
}

// The checksum of the blocks' hashes.
[[nodiscard]] std::uint64_t fold(const std::vector<std::uint64_t>& hashes) noexcept {
    SnapshotChecksum sum;
    sum.add({reinterpret_cast<const std::uint8_t*>(hashes.data()),
             hashes.size() * sizeof(std::uint64_t)});
    return sum.finish();
}

[[nodiscard]] std::uint64_t hash_block(std::span<const std::uint8_t> bytes) noexcept {
    SnapshotChecksum sum;
    sum.add(bytes);
    return sum.finish();
}

// Written first at its own name.
[[nodiscard]] std::filesystem::path staging_path(const std::filesystem::path& path) {
    // With the thread's number, so concurrent writers of one path never share a file.
    return std::filesystem::path(path).concat(
        ".tmp." + std::to_string(std::hash<std::thread::id>{}(std::this_thread::get_id())));
}

// Incrementally hashes arbitrary-sized chunks into kSnapshotBlockBytes blocks so the folded result
// matches snapshot_blocks_checksum() regardless of chunk boundaries.
class SnapshotBlockHasher {
public:
    void add(std::span<const std::uint8_t> bytes) {
        while (!bytes.empty()) {
            const std::size_t take = std::min(bytes.size(), kSnapshotBlockBytes - in_block_);
            current_.add(bytes.subspan(0, take));
            in_block_ += take;
            bytes = bytes.subspan(take);
            if (in_block_ == kSnapshotBlockBytes) {
                hashes_.push_back(current_.finish());
                current_  = SnapshotChecksum{};
                in_block_ = 0;
            }
        }
    }

    [[nodiscard]] std::uint64_t finish() {
        if (in_block_ != 0) {
            hashes_.push_back(current_.finish());
            current_  = SnapshotChecksum{};
            in_block_ = 0;
        }
        return fold(hashes_);
    }

private:
    SnapshotChecksum current_;
    std::size_t in_block_ = 0;
    std::vector<std::uint64_t> hashes_;
};

// Raw file sink: synchronous write-through on Windows (every WriteFile reaches the device before
// returning, avoiding dirty-cache accumulation across back-to-back saves without FlushFileBuffers),
// buffered ofstream elsewhere.
class RawSnapshotSink {
public:
    explicit RawSnapshotSink(const std::filesystem::path& staging) : staging_(staging) {}

    ~RawSnapshotSink() { close(); }

    RawSnapshotSink(const RawSnapshotSink&)            = delete;
    RawSnapshotSink& operator=(const RawSnapshotSink&) = delete;

    void open() {
        if (opened_) { return; }
#ifdef _WIN32
        const std::wstring staging_w = staging_.wstring();
        file_ = CreateFileW(staging_w.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS,
                            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_WRITE_THROUGH, nullptr);
        if (file_ == INVALID_HANDLE_VALUE) {
            std::error_code ignored;
            std::filesystem::remove(staging_, ignored);
            throw std::invalid_argument("CreateFileW failed for session snapshot file, error=" +
                                        std::to_string(::GetLastError()));
        }
#else
        file_.open(staging_, std::ios::binary | std::ios::trunc);
        if (!file_.is_open()) {
            std::error_code ignored;
            std::filesystem::remove(staging_, ignored);
            throw std::invalid_argument("failed to open session snapshot file");
        }
#endif
        opened_ = true;
    }

    void write(const void* data, std::size_t count) {
        if (count == 0) { return; }
        open();
#ifdef _WIN32
        constexpr std::size_t kChunkBytes = 4ULL << 20U; // 4 MiB; keeps syscall count low.
        const auto* cursor                = static_cast<const std::uint8_t*>(data);
        std::size_t remaining             = count;
        while (remaining > 0) {
            const auto length = static_cast<DWORD>(std::min<std::size_t>(remaining, kChunkBytes));
            DWORD written     = 0;
            if (!WriteFile(file_, cursor, length, &written, nullptr)) {
                throw std::invalid_argument("WriteFile failed for session snapshot file, error=" +
                                            std::to_string(::GetLastError()));
            }
            if (written != length) {
                throw std::invalid_argument("WriteFile short write for session snapshot file");
            }
            cursor += written;
            remaining -= written;
        }
#else
        file_.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(count));
        if (!file_) { throw std::invalid_argument("failed to write session snapshot file"); }
#endif
    }

    void close() noexcept {
#ifdef _WIN32
        if (file_ != INVALID_HANDLE_VALUE) {
            CloseHandle(file_);
            file_ = INVALID_HANDLE_VALUE;
        }
#else
        if (file_.is_open()) { file_.close(); }
#endif
    }

    [[nodiscard]] bool is_open() const noexcept { return opened_; }

private:
    std::filesystem::path staging_;
    bool opened_ = false;
#ifdef _WIN32
    HANDLE file_ = INVALID_HANDLE_VALUE;
#else
    std::ofstream file_;
#endif
};

void log_save_disk(const std::filesystem::path& path, std::uint64_t bytes,
                   std::chrono::steady_clock::time_point started,
                   const std::optional<std::uint64_t>& avail_before) {
    const auto disk_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                             std::chrono::steady_clock::now() - started)
                             .count();
    const std::optional<std::uint64_t> avail_after = available_host_memory_bytes();
#ifdef _WIN32
    constexpr const char* disk_write_mode = "write-through";
#else
    constexpr const char* disk_write_mode = "buffered";
#endif
    std::cerr << "[ninfer save-disk] " << path.string() << " wrote " << bytes << " bytes in "
              << disk_ms << " ms (" << disk_write_mode
              << ", availPhys=" << (avail_before ? *avail_before >> 20 : 0ULL) << "/"
              << (avail_after ? *avail_after >> 20 : 0ULL) << " MiB)\n";
}

} // namespace

HostBytes::HostBytes(std::size_t bytes)
    : data_(std::make_shared_for_overwrite<std::uint8_t[]>(bytes)), bytes_(bytes) {}

void SnapshotBytes::append(std::vector<std::uint8_t> bytes) {
    if (bytes.empty()) { return; }
    const auto held         = std::make_shared<const std::vector<std::uint8_t>>(std::move(bytes));
    const std::size_t count = held->size();
    append(std::shared_ptr<const std::uint8_t>(held, held->data()), count);
}

void SnapshotBytes::append(std::shared_ptr<const std::uint8_t> data, std::size_t bytes) {
    if (bytes == 0) { return; }
    pieces_.push_back(Piece{std::move(data), bytes});
    size_ += bytes;
}

void SnapshotBytes::append(SnapshotBytes rest) {
    pieces_.insert(pieces_.end(), std::make_move_iterator(rest.pieces_.begin()),
                   std::make_move_iterator(rest.pieces_.end()));
    size_ += rest.size_;
}

void for_each_block(std::size_t count, std::size_t threads,
                    const std::function<void(std::size_t)>& work) {
    std::atomic<std::size_t> next{0};
    std::mutex mutex;
    std::exception_ptr failure;
    const auto run = [&] {
        try {
            for (std::size_t k = next.fetch_add(1); k < count; k = next.fetch_add(1)) { work(k); }
        } catch (...) {
            next.store(count);
            std::scoped_lock lock(mutex);
            if (!failure) { failure = std::current_exception(); }
        }
    };
    std::vector<std::thread> helpers;
    try {
        for (std::size_t i = 1; i < std::min(threads, count); ++i) { helpers.emplace_back(run); }
    } catch (const std::system_error&) {
        // With fewer threads the rest take more blocks.
    }
    run();
    for (std::thread& helper : helpers) { helper.join(); }
    if (failure) { std::rethrow_exception(failure); }
}

std::size_t host_copy_threads(std::uint64_t bytes) noexcept {
    const std::size_t host = std::max(1U, std::thread::hardware_concurrency() / 2U);
    return std::clamp<std::size_t>(static_cast<std::size_t>(bytes >> 26U), 1,
                                   std::min<std::size_t>(host, 8));
}

std::uint64_t snapshot_blocks_checksum(const SnapshotBytes& bytes) {
    const std::vector<SnapshotBytes::Piece>& pieces = bytes.pieces();
    std::vector<std::uint64_t> ends(pieces.size());
    std::uint64_t end = 0;
    for (std::size_t i = 0; i < pieces.size(); ++i) { ends[i] = end += pieces[i].bytes; }
    std::vector<std::uint64_t> hashes(blocks_of(bytes.size()));
    for_each_block(hashes.size(), host_copy_threads(bytes.size()), [&](std::size_t k) {
        SnapshotChecksum sum;
        std::uint64_t at         = std::uint64_t{k} * kSnapshotBlockBytes;
        const std::uint64_t stop = std::min<std::uint64_t>(at + kSnapshotBlockBytes, bytes.size());
        auto i = static_cast<std::size_t>(std::ranges::upper_bound(ends, at) - ends.begin());
        for (; at < stop; ++i) {
            const std::uint64_t begin = ends[i] - pieces[i].bytes;
            const std::uint64_t last  = std::min(stop, ends[i]);
            sum.add({pieces[i].data.get() + (at - begin), static_cast<std::size_t>(last - at)});
            at = last;
        }
        hashes[k] = sum.finish();
    });
    return fold(hashes);
}

std::uint64_t snapshot_file_bytes(std::uint64_t bytes) noexcept { return bytes + sizeof(Trailer); }

std::uint64_t write_snapshot_file(const std::filesystem::path& path, const SnapshotBytes& bytes) {
    const std::optional<std::uint64_t> avail_before = available_host_memory_bytes();
    const auto disk_started                         = std::chrono::steady_clock::now();
    const std::filesystem::path staging             = staging_path(path);
    const auto give_up                              = [&](const std::string& why) {
        std::error_code ignored;
        std::filesystem::remove(staging, ignored);
        throw std::invalid_argument(why);
    };
    {
        // One thread writes, since a file system takes one writer of a file at a time, while
        // others hash.
        Trailer trailer{.bytes = bytes.size()};
        std::exception_ptr hash_failure;
        std::exception_ptr write_failure;
        RawSnapshotSink sink(staging);
        std::thread hasher([&] {
            try {
                trailer.checksum = snapshot_blocks_checksum(bytes);
            } catch (...) { hash_failure = std::current_exception(); }
        });
        try {
            sink.open();
            for (const SnapshotBytes::Piece& piece : bytes.pieces()) {
                sink.write(piece.data.get(), piece.bytes);
            }
        } catch (...) { write_failure = std::current_exception(); }
        hasher.join();
        if (hash_failure) {
            sink.close();
            std::error_code ignored;
            std::filesystem::remove(staging, ignored);
            std::rethrow_exception(hash_failure);
        }
        if (write_failure) {
            sink.close();
            std::error_code ignored;
            std::filesystem::remove(staging, ignored);
            std::rethrow_exception(write_failure);
        }
        try {
            sink.write(&trailer, sizeof(trailer));
        } catch (...) {
            sink.close();
            std::error_code ignored;
            std::filesystem::remove(staging, ignored);
            throw;
        }
        sink.close();
    }
    std::error_code error;
    std::filesystem::rename(staging, path, error);
    if (error) { give_up("failed to publish session snapshot file: " + error.message()); }
    const std::uint64_t total = snapshot_file_bytes(bytes.size());
    log_save_disk(path, total, disk_started, avail_before);
    return total;
}

struct SnapshotFileWriter::Impl {
    explicit Impl(std::filesystem::path target)
        : path(std::move(target)), staging(staging_path(path)), sink(staging) {}

    ~Impl() {
        if (!committed) {
            sink.close();
            if (sink.is_open()) {
                std::error_code ignored;
                std::filesystem::remove(staging, ignored);
            }
        }
    }

    std::filesystem::path path;
    std::filesystem::path staging;
    RawSnapshotSink sink;
    SnapshotBlockHasher hasher;
    std::uint64_t bytes_written = 0;
    bool committed              = false;
    bool timer_started          = false;
    std::optional<std::uint64_t> avail_before;
    std::chrono::steady_clock::time_point disk_started;
};

SnapshotFileWriter::SnapshotFileWriter(std::filesystem::path path)
    : impl_(std::make_unique<Impl>(std::move(path))) {}

SnapshotFileWriter::~SnapshotFileWriter() = default;

SnapshotFileWriter::SnapshotFileWriter(SnapshotFileWriter&&) noexcept            = default;
SnapshotFileWriter& SnapshotFileWriter::operator=(SnapshotFileWriter&&) noexcept = default;

void SnapshotFileWriter::write(std::span<const std::uint8_t> bytes) {
    if (bytes.empty()) { return; }
    if (!impl_->timer_started) {
        impl_->avail_before  = available_host_memory_bytes();
        impl_->disk_started  = std::chrono::steady_clock::now();
        impl_->timer_started = true;
    }
    impl_->hasher.add(bytes);
    impl_->sink.write(bytes.data(), bytes.size());
    impl_->bytes_written += bytes.size();
}

std::uint64_t SnapshotFileWriter::commit() {
    if (impl_->committed) {
        throw std::logic_error("SnapshotFileWriter committed more than once");
    }
    if (!impl_->timer_started) {
        impl_->avail_before  = available_host_memory_bytes();
        impl_->disk_started  = std::chrono::steady_clock::now();
        impl_->timer_started = true;
    }
    const Trailer trailer{
        .bytes    = impl_->bytes_written,
        .checksum = impl_->hasher.finish(),
    };
    impl_->sink.open();
    impl_->sink.write(&trailer, sizeof(trailer));
    impl_->sink.close();
    std::error_code error;
    std::filesystem::rename(impl_->staging, impl_->path, error);
    if (error) {
        std::error_code ignored;
        std::filesystem::remove(impl_->staging, ignored);
        throw std::invalid_argument("failed to publish session snapshot file: " + error.message());
    }
    impl_->committed          = true;
    const std::uint64_t total = snapshot_file_bytes(impl_->bytes_written);
    log_save_disk(impl_->path, total, impl_->disk_started, impl_->avail_before);
    return total;
}

std::uint64_t SnapshotFileWriter::bytes_written() const noexcept { return impl_->bytes_written; }

HostBytes read_snapshot_file(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file.is_open()) { throw std::invalid_argument("session snapshot file is unavailable"); }
    const std::streamoff size = file.tellg();
    Trailer trailer;
    const Trailer expected;
    if (size < static_cast<std::streamoff>(sizeof(trailer)) ||
        !file.seekg(size - static_cast<std::streamoff>(sizeof(trailer))) ||
        !file.read(reinterpret_cast<char*>(&trailer), sizeof(trailer)) ||
        std::memcmp(trailer.magic, expected.magic, sizeof(trailer.magic)) != 0 ||
        trailer.bytes != static_cast<std::uint64_t>(size) - sizeof(trailer)) {
        throw std::invalid_argument(
            "file is not a session snapshot of this NInfer version, or is truncated");
    }
    file.close();

    HostBytes out(static_cast<std::size_t>(trailer.bytes));
    std::vector<std::uint64_t> hashes(blocks_of(trailer.bytes));
    for_each_block(hashes.size(), host_copy_threads(trailer.bytes), [&](std::size_t k) {
        // Each block through a stream of its own, so the threads' positions are apart.
        std::ifstream part(path, std::ios::binary);
        const std::size_t at    = k * kSnapshotBlockBytes;
        const std::size_t count = std::min(kSnapshotBlockBytes, out.size() - at);
        if (!part.seekg(static_cast<std::streamoff>(at)) ||
            !part.read(reinterpret_cast<char*>(out.data() + at),
                       static_cast<std::streamsize>(count))) {
            throw std::invalid_argument("failed to read session snapshot file");
        }
        hashes[k] = hash_block({out.data() + at, count});
    });
    if (fold(hashes) != trailer.checksum) {
        throw std::invalid_argument("session snapshot is corrupt: checksum mismatch");
    }
    return out;
}

} // namespace ninfer
