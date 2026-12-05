#ifndef KYTY_KERNEL_IO_TRACE_H_
#define KYTY_KERNEL_IO_TRACE_H_

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>

// Startup read trace for the predictive asset cache (KYTY_IO_TRACE=<file>).
//
// Records every guest source read (sequential, positioned and vectored filesystem reads, and APR
// read commands of each kind) with its file, offset, requested and returned bytes, monotonic
// timing and result. Records go to a bounded in-memory buffer that a background thread publishes
// to the trace file twice a second, so a trace is usable while the game runs and after a kill.
// KYTY_IO_TRACE_HASH=1 also stores an XXH3 hash of the bytes delivered to the guest, which
// tools/iotrace/verify.cpp compares against the source file to check offsets and byte counts.
// Tracing must never change what the guest sees.
namespace Libs::LibKernel::IoTrace {

enum class ReadPath : uint8_t {
	Read,             // KernelRead (file cursor)
	Pread,            // KernelPread
	Preadv,           // KernelPreadv (one record per call; hash covers all buffers in order)
	AprRead,          // APR opcode 0x17 (ReadFile)
	AprGather,        // APR opcode 0x18
	AprScatter,       // APR opcode 0x19
	AprGatherScatter, // APR opcode 0x1a
	Open,             // KernelOpen of a regular file (requested/returned unused)
	Count
};

[[nodiscard]] bool Enabled();
[[nodiscard]] bool HashEnabled();

// Monotonic nanoseconds since the trace started (process start if tracing is off).
[[nodiscard]] uint64_t NowNs();

// Interns a host path, recording its size, modification time and file ID once. Returns 0 when
// tracing is disabled.
[[nodiscard]] uint32_t FileId(const std::filesystem::path& host_path);

struct Record {
	uint64_t start_ns  = 0;
	uint64_t dur_ns    = 0;
	uint64_t queue_ns  = 0; // APR: time from submission to execution start.
	uint64_t open_ns   = 0; // APR: time spent opening the source file for this command.
	uint64_t offset    = 0;
	uint64_t requested = 0;
	uint64_t returned  = 0;
	uint64_t hash      = 0;
	uint32_t file      = 0;
	int32_t  result    = 0;
	uint32_t iovcnt    = 0;
	ReadPath path      = ReadPath::Read;
};

void Add(const Record& record);

// Streaming hash of the bytes delivered to the guest, in order.
class Hasher {
public:
	Hasher();
	~Hasher();
	Hasher(const Hasher&)            = delete;
	Hasher& operator=(const Hasher&) = delete;

	void                   Update(const void* data, size_t size);
	[[nodiscard]] uint64_t Digest() const;

private:
	void* m_state = nullptr;
};

// Publishes buffered records now (used on orderly shutdown).
void Flush();

} // namespace Libs::LibKernel::IoTrace

#endif /* KYTY_KERNEL_IO_TRACE_H_ */
