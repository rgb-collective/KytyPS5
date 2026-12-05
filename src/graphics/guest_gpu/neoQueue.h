#ifndef GRAPHICS_GUEST_GPU_NEO_QUEUE_H_
#define GRAPHICS_GUEST_GPU_NEO_QUEUE_H_

#include "graphics/guest_gpu/neoGraphics.h"
#include "graphics/guest_gpu/neoPm4.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <variant>
#include <vector>

namespace Libs::Graphics::NeoQueue {

enum class BarrierKind { Event, PfpSync, AcquireMemory, ReleaseMemory, CopyReferenceClock, WriteData };

inline constexpr uint32_t GlobalDepthAcquireControl     = 0x84004000u;
inline constexpr uint32_t GlobalShaderInvalidateActions = 0x000203a0u;
inline constexpr uint32_t RenderCacheReleaseControl     = 0x00000514u;
inline constexpr uint32_t HdrColorAcquireControl         = 0x02000000u;

struct Barrier {
	BarrierKind kind;
	uint32_t    control = 0;
	uint32_t    actions = 0;
	uint64_t    address = 0;
	uint64_t    size    = 0;
};

enum class ReleaseData { None, Immediate32, Immediate64, ReferenceClock };

struct SnapshotRange {
	uint64_t address;
	uint64_t bytes;
};

struct Release {
	Barrier                 barrier;
	ReleaseData             data;
	uint64_t                value;
	std::optional<uint32_t> interrupt_context;
	// The root command snapshot that contains this checked R=0 NOP payload label.
	std::optional<SnapshotRange> local_pm4_root = std::nullopt;
};

enum class WaitComparison { Equal, AtLeast };

struct Wait {
	uint64_t address;
	uint64_t reference;
	uint64_t mask;
	uint32_t poll_interval;
	WaitComparison comparison = WaitComparison::Equal;
	// The observed graphics-engine handoff must acquire before resource preflight.
	bool preflight_gate = false;
	uint64_t bytes = sizeof(uint32_t);
};

[[nodiscard]] inline bool WaitSatisfied(const Wait& wait, uint64_t value) {
	const auto masked = value & wait.mask;
	return wait.comparison == WaitComparison::AtLeast ? masked >= wait.reference : masked == wait.reference;
}

struct DmaCopy {
	uint64_t source;
	uint64_t destination;
	uint32_t bytes;
};

struct WriteData {
	uint32_t control;
	uint64_t destination;
	std::vector<uint32_t> words;

	uint64_t Bytes() const { return words.size() * sizeof(uint32_t); }
};

struct Flip {
	Barrier  barrier;
	int      handle;
	int      bus;
	int      index;
	int      mode;
	int64_t  argument;
	uint64_t label;
};

struct WaitForFlip {
	uint64_t label;
	int      index;
};

struct ComputeRegisters {
	std::optional<uint64_t>                 program_guest_va;
	std::optional<uint32_t>                 rsrc1;
	std::optional<uint32_t>                 rsrc2;
	std::optional<uint32_t>                 rsrc3;
	std::array<std::optional<uint32_t>, 3>  thread_registers;
	std::array<std::optional<uint32_t>, 3>  start;
	std::array<std::optional<uint32_t>, 16> user_sgprs;
};

struct DirectCompute : ComputeRegisters {
	Pm4::DirectDispatch launch;
};

struct IndirectCompute : ComputeRegisters {
	uint64_t args_guest_va;
	uint32_t initiator;
};

struct IndirectDraw {
	NeoGraphics::FirstDraw draw;
	uint64_t args_guest_va;
};

struct IndexedIndirectDraw {
	NeoGraphics::FirstDraw draw;
	uint64_t args_guest_va;
	uint64_t index_guest_va;
	uint32_t index_capacity;
};

using Operation =
    std::variant<Barrier, Release, Wait, NeoGraphics::FirstDraw, DirectCompute, IndirectCompute,
                 Flip, WaitForFlip, DmaCopy, IndirectDraw, IndexedIndirectDraw, WriteData>;

struct OrderedOperation {
	NeoPm4::PacketLocation location;
	Operation              value;
};

struct Plan {
	std::vector<OrderedOperation> operations;
	// Present only in the diagnostic prefix returned after DRAW_INDEX_INDIRECT rejects.
	std::optional<IndexedIndirectDraw> rejected_indexed_draw = std::nullopt;
};

[[nodiscard]] bool EndsWithOffscreenFence(const Plan& plan);

inline constexpr uint32_t RewindReady       = 0x80000000u;
inline constexpr uint32_t RewindControlMask = RewindReady | 0x01000000u;

struct RewindWait {
	NeoPm4::PacketLocation location;
	uint64_t               control_guest_va;
	uint32_t               observed_control;
};

struct PlanResult {
	std::optional<Plan>          plan;
	std::optional<NeoPm4::Error> error;
	std::optional<RewindWait>    rewind;
	// Fully decoded prefix for diagnostics only when a later packet rejects the queue.
	std::optional<Plan> diagnostic_prefix;
	// The checked prefix stops at rewind after the exact offscreen release.
	bool offscreen_fence_before_rewind = false;
	// PM4 and register inputs to protect when the other engine may run.
	std::vector<SnapshotRange> snapshots;
};

using CheckGuestWord = bool (*)(uint64_t address, uint64_t bytes, bool writable);

// Snapshot and validate a complete graphics submission without any guest-visible effects.
// The first supported submission family programs its required state within the submission.
// Live callers pass addresses acquired with a checked load before copying these snapshots.
// With no acquired list, a ready packet in an already stable capture is accepted directly.
[[nodiscard]] PlanResult
PlanGraphics(std::span<const uint32_t> commands, NeoPm4::ReadGuest read,
             uint64_t commands_guest_va = 0, CheckGuestWord check_word = nullptr,
             std::optional<std::span<const uint64_t>> acquired_rewinds = std::nullopt,
             bool capture_rejected_buffer = false);

[[nodiscard]] PlanResult
PlanCompute(std::span<const uint32_t> commands, NeoPm4::ReadGuest read,
            uint64_t commands_guest_va = 0, CheckGuestWord check_word = nullptr,
            bool capture_rejected_buffer = false);

struct ValidatedSegment {
	Plan plan;
};

struct QueueContinuation {
	ValidatedSegment segment;
	RewindWait       rewind;
};

struct SegmentResult {
	std::optional<ValidatedSegment> complete;
	std::optional<QueueContinuation> continuation;
	std::optional<NeoPm4::Error> error;
	// Only structurally decoded operations from the rejected segment.
	std::optional<Plan> diagnostic_prefix;
};

// One side-effect-free planner per submission. A successful segment carries only
// its newly decoded operations. The caller must still prove renderer support and
// safe execution across a pending REWIND before running the segment.
class ResumablePlanner {
public:
	ResumablePlanner();
	~ResumablePlanner();
	ResumablePlanner(const ResumablePlanner&) = delete;
	ResumablePlanner& operator=(const ResumablePlanner&) = delete;

	[[nodiscard]] SegmentResult Begin(std::span<const uint32_t> commands, NeoPm4::ReadGuest read,
	                                  uint64_t commands_guest_va, CheckGuestWord check_word = nullptr,
	                                  std::span<const uint64_t> acquired_rewinds = {},
	                                  bool capture_rejected_buffer = false);

	// acquired_control is from a checked acquire load of the pending control word.
	// Any additional acquired addresses must correspond to this fresh copy.
	[[nodiscard]] SegmentResult Resume(uint32_t acquired_control,
	                                   std::span<const uint64_t> acquired_rewinds = {});

	// Cumulative scanned PM4 and indirect register table input ranges from successful
	// segments. Freshly copied tails are subsets of these original buffer ranges.
	// Both views may be invalidated by another call to Begin or Resume.
	[[nodiscard]] std::span<const SnapshotRange> SnapshotRanges() const;
	[[nodiscard]] std::span<const NeoPm4::BufferCursor> PendingBuffers() const;

private:
	struct Impl;
	std::unique_ptr<Impl> m_impl;
};

enum class Step { Complete, Blocked, Error };

struct RunResult {
	Step                                  state = Step::Complete;
	std::optional<NeoPm4::PacketLocation> location;
	const char*                           reason = nullptr;
};

struct Callbacks {
	void* user = nullptr;

	// Optional read-only backend validation of each pending operation before execution advances.
	// Use it to reject unsupported programs, resources, or VideoOut registrations without effects.
	bool (*check_operation)(void*, const OrderedOperation&) = nullptr;

	// A release orders preceding GPU work with the guest write/interrupt. The flags also describe
	// the cache actions, including guest-visible writeback where requested.
	bool (*barrier)(void*, const Barrier&)             = nullptr;
	bool (*draw)(void*, const NeoGraphics::FirstDraw&) = nullptr;
	bool (*dispatch)(void*, const DirectCompute&)      = nullptr;
	// Resolve the three argument DWORDs at this ordered callback, after prior effects.
	bool (*dispatch_indirect)(void*, const IndirectCompute&) = nullptr;
	// Flip owns validation of the VideoOut label and publication of the actual completed surface.
	bool (*flip)(void*, const Flip&)                              = nullptr;
	Step (*wait_for_flip)(void*, const WaitForFlip&)              = nullptr;
	bool (*interrupt)(void*, uint32_t event_id, uint32_t context) = nullptr;

	NeoPm4::ReadGuest read_word                         = nullptr;
	bool (*store_word)(uint64_t, const void*, uint64_t) = nullptr;
	uint64_t (*read_reference_clock)()                  = nullptr;
	bool (*dma_copy)(void*, const DmaCopy&)              = nullptr;
	// Resolve the four argument DWORDs after earlier guest writes have completed.
	bool (*draw_indirect)(void*, const IndirectDraw&) = nullptr;
	// Consecutive indirect draws can publish their effects together. A failed batch
	// returns the position of its failing operation and leaves the cursor at its start.
	std::optional<size_t> (*draw_indirect_batch)(void*, std::span<const OrderedOperation>) = nullptr;
	// A direct draw run can use both batched and ordinary execution in packet order.
	std::optional<size_t> (*draw_direct_batch)(void*, std::span<const OrderedOperation>) = nullptr;
	// The backend reads the five argument DWORDs at this ordered callback.
	bool (*draw_indexed_indirect)(void*, const IndexedIndirectDraw&) = nullptr;
	bool (*write_data)(void*, const WriteData&) = nullptr;
};

// Resume at next_operation after a blocked wait. The cursor never replays a finished operation.
// Callers commit queue progress only on successful completion of the required effects.
[[nodiscard]] RunResult RunGraphics(const Plan& plan, size_t& next_operation,
                                    const Callbacks& callbacks);

} // namespace Libs::Graphics::NeoQueue

#endif // GRAPHICS_GUEST_GPU_NEO_QUEUE_H_
