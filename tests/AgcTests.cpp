#include "common/emulatorConfig.h"
#include "graphics/guest_gpu/neoDepthTile.h"
#include "graphics/guest_gpu/neoQueue.h"
#include "graphics/guest_gpu/pm4.h"
#include "libs/agc.h"
#include "libs/errno.h"
#include "loader/symbolDatabase.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <utility>
#include <vector>

namespace Libs {
void InitAgcDriver_1(Loader::SymbolDatabase*);
}

namespace {

using namespace Libs::Graphics;

TEST(Agc, NeoDepthAtlasExpandsOnlyTheChangedTile) {
	namespace Atlas = NeoDepthAtlasTile;
	std::vector<uint8_t> z(Atlas::TiledBytes, 0x5bu);
	std::vector<uint8_t> htile(Atlas::HtileBytes, 0xffu);
	for (size_t offset = 0; offset < htile.size(); offset += 4) {
		htile[offset] = 0xf0u;
	}
	const auto initial_htile = htile;
	std::array<uint8_t, Atlas::LogicalBytes> logical {};
	ASSERT_TRUE(Atlas::Detile(z, htile, logical));
	ASSERT_TRUE(std::ranges::all_of(logical, [](uint8_t byte) { return byte == 0xffu; }));

	constexpr size_t pixel = (Atlas::Width + 9u) * Atlas::ElementBytes;
	logical[pixel] = 0;
	logical[pixel + 1u] = 0x40u;
	ASSERT_TRUE(Atlas::Retile(logical, z, htile));
	const auto changed = NeoDepthTile::HtileOffset(8, 0);
	EXPECT_EQ(NeoDepthTile::ReadWord(htile.data() + changed), NeoDepthTile::ExpandedHtile);
	EXPECT_TRUE(std::equal(htile.begin(), htile.begin() + changed, initial_htile.begin()));
	EXPECT_TRUE(std::equal(htile.begin() + changed + 4u, htile.end(), initial_htile.begin() + changed + 4u));
	EXPECT_EQ(std::ranges::count(z, 0x5bu), Atlas::TiledBytes - 8u * 8u * Atlas::ElementBytes);

	std::array<uint8_t, Atlas::LogicalBytes> round_trip {};
	ASSERT_TRUE(Atlas::Detile(z, htile, round_trip));
	EXPECT_EQ(round_trip, logical);
	htile[NeoDepthTile::HtileOffset(24, 0)] = 0;
	const auto before = z;
	EXPECT_FALSE(Atlas::Retile(logical, z, htile));
	EXPECT_EQ(z, before);
}

constexpr auto GuestComputePackets() {
	return std::array {
	    0x80000000u,
	    KYTY_PM4(4, Pm4::IT_SET_SH_REG, 0), Pm4::COMPUTE_PGM_LO, 0x10u, 2u,
	    KYTY_PM4(5, Pm4::IT_SET_SH_REG, 0), Pm4::COMPUTE_NUM_THREAD_X, 64u, 1u, 1u,
	    KYTY_PM4(4, Pm4::IT_SET_SH_REG, 0), Pm4::COMPUTE_PGM_RSRC1, 0x40ac0000u, 0x84u,
	    KYTY_PM4(3, Pm4::IT_SET_SH_REG, 0), Pm4::COMPUTE_PGM_RSRC3, 0u,
	    KYTY_PM4(4, Pm4::IT_SET_SH_REG, 0), Pm4::COMPUTE_USER_DATA_0, 0u, 2u,
	    KYTY_PM4(5, Pm4::IT_DISPATCH_DIRECT, 0) | 2u, 3u, 1u, 1u, 0x45u,
	    0xffff1000u,
	};
}

TEST(Agc, IndirectDrawBatchesStopAtBarriersAndKeepFailedCursor) {
	using namespace NeoQueue;
	const Plan plan {{
	    {{0x1000, 0}, IndirectDraw {}},
	    {{0x1000, 4}, IndirectDraw {}},
	    {{0x1000, 8}, Barrier {}},
	    {{0x1000, 12}, IndirectDraw {}},
	    {{0x1000, 16}, IndirectDraw {}},
	}};
	struct Trace {
		std::vector<size_t> batch_starts;
		size_t barriers = 0;
		bool fail_after_barrier = true;
	} trace;
	const Callbacks callbacks {
	    .user = &trace,
	    .barrier = [](void* user, const Barrier&) {
		    ++static_cast<Trace*>(user)->barriers;
		    return true;
	    },
	    .draw_indirect_batch = [](void* user, std::span<const OrderedOperation> batch) -> std::optional<size_t> {
		    auto& trace = *static_cast<Trace*>(user);
		    EXPECT_EQ(batch.size(), 2u);
		    trace.batch_starts.push_back(batch.front().location.dword_offset);
		    return trace.fail_after_barrier && trace.barriers ? std::optional<size_t> {1} : std::nullopt;
	    },
	};
	size_t cursor = 0;
	const auto failed = RunGraphics(plan, cursor, callbacks);
	ASSERT_EQ(failed.state, Step::Error);
	ASSERT_TRUE(failed.location);
	EXPECT_EQ(failed.location->dword_offset, 16u);
	EXPECT_EQ(cursor, 3u);
	trace.fail_after_barrier = false;
	EXPECT_EQ(RunGraphics(plan, cursor, callbacks).state, Step::Complete);
	EXPECT_EQ(cursor, 5u);
	EXPECT_EQ(trace.barriers, 1u);
	EXPECT_EQ(trace.batch_starts, (std::vector<size_t> {0, 12, 12}));
}

TEST(Agc, DecodesSingleGuestComputeDispatch) {
	const auto commands = GuestComputePackets();
	const auto decoded  = Pm4::DecodeGuestComputeDispatch(commands);
	ASSERT_TRUE(decoded.has_value());
	EXPECT_EQ(decoded->program_guest_va, 0x0000020000001000ull);
	EXPECT_EQ(decoded->output_guest_va, 0x0000000200000000ull);
	EXPECT_EQ(decoded->groups, (std::array {3u, 1u, 1u}));
	EXPECT_EQ(decoded->threads, (std::array {64u, 1u, 1u}));
	EXPECT_EQ(decoded->initiator, 0x45u);
	EXPECT_EQ(decoded->rsrc1, 0x40ac0000u);
	EXPECT_EQ(decoded->rsrc2, 0x84u);
	EXPECT_EQ(decoded->rsrc3, 0u);
}

TEST(Agc, RejectsTruncatedOrUnsupportedGuestCompute) {
	const auto commands = GuestComputePackets();
	// The complete dispatch is followed by one optional padding word.
	for (size_t size = 0; size < commands.size() - 1u; ++size) {
		EXPECT_FALSE(Pm4::DecodeGuestComputeDispatch(std::span {commands}.first(size)).has_value());
	}

	auto wrong_register = commands;
	wrong_register[2]   = Pm4::COMPUTE_START_X;
	Pm4::GuestComputeDecodeError error;
	EXPECT_FALSE(Pm4::DecodeGuestComputeDispatch(wrong_register, &error).has_value());
	EXPECT_EQ(error.packet_offset, 1u);
	EXPECT_EQ(error.packet_header, wrong_register[1]);
	EXPECT_EQ(error.register_offset, Pm4::COMPUTE_START_X);

	const std::array event {KYTY_PM4(2, Pm4::IT_EVENT_WRITE, 0), 0x40fu};
	EXPECT_FALSE(Pm4::DecodeGuestComputeDispatch(event, &error).has_value());
	EXPECT_EQ(error.packet_offset, 0u);
	EXPECT_EQ(error.packet_header, event[0]);
	EXPECT_STREQ(error.packet_name, "IT_EVENT_WRITE");
	EXPECT_FALSE(error.register_offset.has_value());

	auto thread_dimensions = commands;
	thread_dimensions[commands.size() - 2u] |= Pm4::COMPUTE_DISPATCH_INITIATOR_USE_THREAD_DIMENSIONS;
	EXPECT_FALSE(Pm4::DecodeGuestComputeDispatch(thread_dimensions).has_value());

	auto custom_nop    = commands;
	custom_nop.back() = KYTY_PM4(1, Pm4::IT_NOP, Pm4::R_CONTEXT_STATE);
	EXPECT_FALSE(Pm4::DecodeGuestComputeDispatch(custom_nop).has_value());
}

TEST(Agc, NeoRewindRequiresAnAcquiredFreshSnapshot) {
	constexpr uint64_t root = 0x200000000ull;
	std::array commands {
	    KYTY_PM4(2, Pm4::IT_EVENT_WRITE, 0), 0x40fu,
	    KYTY_PM4(2, Pm4::IT_REWIND, 0), 0u,
	    0u, 0u, // The guest has yet to publish this tail.
	};
	const std::span<const uint64_t> none {};
	const auto pending = NeoQueue::PlanGraphics(commands, nullptr, root, nullptr, none);
	ASSERT_TRUE(pending.rewind.has_value());
	EXPECT_FALSE(pending.plan.has_value());
	EXPECT_FALSE(pending.error.has_value());
	EXPECT_FALSE(pending.offscreen_fence_before_rewind);
	EXPECT_EQ(pending.rewind->location.dword_offset, 2u);
	EXPECT_EQ(pending.rewind->control_guest_va, root + 3u * sizeof(uint32_t));
	EXPECT_EQ(pending.rewind->observed_control, 0u);

	commands[4] = KYTY_PM4(2, Pm4::IT_PFP_SYNC_ME, 0);
	commands[3] = NeoQueue::RewindReady;
	const auto published = NeoQueue::PlanGraphics(commands, nullptr, root, nullptr, none);
	ASSERT_TRUE(published.rewind.has_value());
	EXPECT_FALSE(published.plan.has_value());
	EXPECT_EQ(published.rewind->observed_control, NeoQueue::RewindReady);

	const std::array acquired {pending.rewind->control_guest_va};
	const auto ready = NeoQueue::PlanGraphics(commands, nullptr, root, nullptr,
	                                          std::span<const uint64_t> {acquired});
	ASSERT_TRUE(ready.plan.has_value());
	EXPECT_FALSE(ready.rewind.has_value());
	EXPECT_EQ(ready.plan->operations.size(), 2u);
	EXPECT_EQ(ready.plan->operations.back().location.dword_offset, 4u);

	commands[3] |= 1u;
	const auto invalid = NeoQueue::PlanGraphics(commands, nullptr, root);
	EXPECT_TRUE(invalid.error.has_value());
	EXPECT_FALSE(invalid.plan.has_value());
	EXPECT_FALSE(invalid.rewind.has_value());
}

TEST(Agc, NeoRecognizesOffscreenFenceBeforePendingOrUnacquiredRewind) {
	constexpr uint64_t root = 0x1000;
	constexpr std::span<const uint64_t> no_acquired_rewinds;
	std::array commands {
	    KYTY_PM4(8, Pm4::IT_RELEASE_MEM, 0), 0x0630e528u, 0x40010000u,
	    0x5000u, 0u, 0x1122u, 0u, 0u,
	    KYTY_PM4(2, Pm4::IT_REWIND, 0), 0u,
	    KYTY_PM4(2, Pm4::IT_PFP_SYNC_ME, 0), 0u,
	};
	for (const auto control: {0u, NeoQueue::RewindReady}) {
		commands[9] = control;
		const auto result = NeoQueue::PlanGraphics(commands, nullptr, root, nullptr, no_acquired_rewinds);
		ASSERT_TRUE(result.rewind);
		EXPECT_EQ(result.rewind->observed_control, control);
		EXPECT_TRUE(result.offscreen_fence_before_rewind);
		EXPECT_FALSE(result.plan);
		EXPECT_FALSE(result.error);
		EXPECT_FALSE(result.diagnostic_prefix);
	}

	const std::array<uint64_t, 1> acquired {root + 9u * sizeof(uint32_t)};
	const auto full = NeoQueue::PlanGraphics(commands, nullptr, root, nullptr,
	                                        std::span<const uint64_t> {acquired});
	ASSERT_TRUE(full.plan);
	EXPECT_FALSE(full.rewind);
	EXPECT_FALSE(full.offscreen_fence_before_rewind);
	EXPECT_FALSE(NeoQueue::EndsWithOffscreenFence(*full.plan));

	commands[1] = 0x06000528u;
	const auto ordinary = NeoQueue::PlanGraphics(commands, nullptr, root, nullptr, no_acquired_rewinds);
	ASSERT_TRUE(ordinary.rewind);
	EXPECT_FALSE(ordinary.offscreen_fence_before_rewind);
}

TEST(Agc, NeoRejectsDmaAliasBeforeWaitingForAnOffscreenFenceRewind) {
	constexpr uint64_t root = 0x1000;
	constexpr std::array commands {
	    KYTY_PM4(7, Pm4::IT_DMA_DATA, 0), 0xe0302000u,
	    0x2000u, 0u, static_cast<uint32_t>(root + 0x20u), 0u, 0x40000004u,
	    KYTY_PM4(8, Pm4::IT_RELEASE_MEM, 0), 0x0630e528u, 0x40010000u,
	    0x5000u, 0u, 0x1122u, 0u, 0u,
	    KYTY_PM4(2, Pm4::IT_REWIND, 0), 0u,
	};
	const auto result = NeoQueue::PlanGraphics(commands, nullptr, root);
	ASSERT_TRUE(result.error);
	EXPECT_STREQ(result.error->reason, "DMA destination overlaps a PM4 snapshot");
	EXPECT_EQ(result.error->location.dword_offset, 0u);
	EXPECT_EQ(result.error->referenced_guest_va, root + 0x20u);
	EXPECT_FALSE(result.rewind);
	EXPECT_FALSE(result.offscreen_fence_before_rewind);
	EXPECT_FALSE(result.plan);
	ASSERT_TRUE(result.diagnostic_prefix);
	EXPECT_TRUE(NeoQueue::EndsWithOffscreenFence(*result.diagnostic_prefix));
}

TEST(Agc, NeoResumablePlanKeepsStateAcrossNestedFenceAndRewind) {
	static constexpr uint64_t root_va = 0x1000;
	static constexpr uint64_t nested_va = 0x2000;
	static constexpr uint64_t registers_va = 0x3000;
	static constexpr uint64_t argument_base = 0x4000;
	static constexpr uint64_t fence_va = 0x5000;
	static constexpr std::array registers {
	    Pm4::COMPUTE_PGM_LO, 0x55c012u, Pm4::COMPUTE_PGM_HI, 1u,
	    Pm4::COMPUTE_PGM_RSRC1, 0x402c0001u,
	};
	static std::array<uint32_t, 13> nested;
	nested = {KYTY_PM4(8, Pm4::IT_RELEASE_MEM, 0), 0x0630e528u, 0x40010000u,
	          static_cast<uint32_t>(fence_va), 0u, 0x1122u, 0u, 0u,
	          KYTY_PM4(2, Pm4::IT_REWIND, 0), 0u, 0u, 0u, 0u};
	static constexpr std::array root {
	    KYTY_PM4(2, Pm4::IT_REWIND, 0), NeoQueue::RewindReady,
	    KYTY_PM4(5, Pm4::IT_SET_SH_REG_INDIRECT, 0), static_cast<uint32_t>(registers_va), 0u,
	    0x80000000u, static_cast<uint32_t>(registers.size() / 2),
	    KYTY_PM4(4, Pm4::IT_SET_BASE, 0) | 2u, 1u, static_cast<uint32_t>(argument_base), 0u,
	    KYTY_PM4(2, Pm4::IT_NUM_INSTANCES, 0), 3u,
	    KYTY_PM4(4, Pm4::IT_INDIRECT_BUFFER, 0), static_cast<uint32_t>(nested_va), 0u,
	    static_cast<uint32_t>(nested.size()),
	    KYTY_PM4(3, Pm4::IT_DRAW_INDEX_AUTO, 0), 6u, 2u,
	};
	const auto read = [](uint64_t address, void* output, uint64_t size) {
		for (auto [base, words]: std::array<std::pair<uint64_t, std::span<const uint32_t>>, 3> {
		         {{root_va, root}, {nested_va, nested}, {registers_va, registers}}}) {
			if (address >= base && address - base < words.size_bytes() &&
			    size <= words.size_bytes() - (address - base)) {
				std::memcpy(output, std::as_bytes(words).data() + (address - base), size);
				return true;
			}
		}
		ADD_FAILURE() << "planner unexpectedly copied guest data at " << address;
		return false;
	};
	const std::array acquired {root_va + sizeof(uint32_t)};
	NeoQueue::ResumablePlanner planner;
	const auto paused = planner.Begin(root, read, root_va, nullptr, acquired);
	ASSERT_TRUE(paused.continuation);
	EXPECT_FALSE(paused.error);
	EXPECT_FALSE(paused.complete);
	EXPECT_EQ(paused.continuation->rewind.control_guest_va, nested_va + 9 * sizeof(uint32_t));
	ASSERT_EQ(paused.continuation->segment.plan.operations.size(), 1u);
	const auto& release = std::get<NeoQueue::Release>(paused.continuation->segment.plan.operations[0].value);
	EXPECT_EQ(release.data, NeoQueue::ReleaseData::Immediate64);
	EXPECT_EQ(release.value, 0x1122u);
	EXPECT_FALSE(release.interrupt_context);
	ASSERT_EQ(planner.SnapshotRanges().size(), 3u);
	EXPECT_EQ(planner.SnapshotRanges()[0].address, root_va);
	EXPECT_EQ(planner.SnapshotRanges()[0].bytes, sizeof(root));
	EXPECT_EQ(planner.SnapshotRanges()[1].address, registers_va);
	EXPECT_EQ(planner.SnapshotRanges()[1].bytes, sizeof(registers));
	EXPECT_EQ(planner.SnapshotRanges()[2].address, nested_va);
	EXPECT_EQ(planner.SnapshotRanges()[2].bytes, sizeof(nested));
	ASSERT_EQ(planner.PendingBuffers().size(), 2u);
	EXPECT_EQ(planner.PendingBuffers()[0].next_dword, 8u);
	EXPECT_EQ(planner.PendingBuffers()[1].next_dword, 17u);

	static uint64_t fence;
	fence = 0;
	EXPECT_EQ(fence, 0u);
	const NeoQueue::Callbacks callbacks {
	    .barrier = [](void*, const NeoQueue::Barrier& barrier) {
		    return barrier.address == fence_va && fence == 0;
	    },
	    .store_word = [](uint64_t address, const void* data, uint64_t bytes) {
		    if (address != fence_va || bytes != sizeof(fence)) {
			    return false;
		    }
		    std::memcpy(&fence, data, bytes);
		    return true;
	    },
	};
	size_t cursor = 0;
	EXPECT_EQ(NeoQueue::RunGraphics(paused.continuation->segment.plan, cursor, callbacks).state,
	          NeoQueue::Step::Complete);
	ASSERT_EQ(fence, 0x1122u);
	nested[0] = 0u; // The submitted prefix must not be parsed again.
	nested[9] = NeoQueue::RewindReady;
	nested[10] = KYTY_PM4(3, Pm4::IT_DISPATCH_INDIRECT, 0);
	nested[11] = 0x20u;
	nested[12] = 0x41u;
	const auto completed = planner.Resume(nested[9]);
	ASSERT_TRUE(completed.complete);
	EXPECT_FALSE(completed.continuation);
	EXPECT_FALSE(completed.error);
	EXPECT_TRUE(planner.PendingBuffers().empty());
	ASSERT_EQ(completed.complete->plan.operations.size(), 2u);
	const auto& dispatch = std::get<NeoQueue::IndirectCompute>(completed.complete->plan.operations[0].value);
	EXPECT_EQ(dispatch.program_guest_va, 0x10055c01200u);
	EXPECT_EQ(dispatch.rsrc1, 0x402c0001u);
	EXPECT_EQ(dispatch.args_guest_va, argument_base + 0x20u);
	const auto& draw = std::get<NeoGraphics::FirstDraw>(completed.complete->plan.operations[1].value);
	EXPECT_EQ(draw.instance_count, 3u);
	EXPECT_EQ(draw.location.dword_offset, 17u);
	EXPECT_TRUE(planner.Resume(nested[9]).error);
}

bool CopyTestPm4(uint64_t address, void* output, uint64_t size) {
	std::memcpy(output, reinterpret_cast<const void*>(address), size);
	return true;
}

TEST(Agc, NeoResumablePlanRejectsUnvalidatedSuffixAndDiscardsItsOperations) {
	std::array<uint32_t, 6> commands {
	    KYTY_PM4(2, Pm4::IT_REWIND, 0), 0u,
	    KYTY_PM4(2, Pm4::IT_PFP_SYNC_ME, 0), 0u,
	    0u, 0u,
	};
	NeoQueue::ResumablePlanner planner;
	const auto paused = planner.Begin(commands, CopyTestPm4, reinterpret_cast<uint64_t>(commands.data()));
	ASSERT_TRUE(paused.continuation);
	EXPECT_TRUE(paused.continuation->segment.plan.operations.empty());
	commands[1] = NeoQueue::RewindReady;
	const auto rejected = planner.Resume(commands[1]);
	ASSERT_TRUE(rejected.error);
	EXPECT_EQ(rejected.error->location.dword_offset, 4u);
	EXPECT_FALSE(rejected.complete);
	EXPECT_FALSE(rejected.continuation);
	EXPECT_TRUE(planner.PendingBuffers().empty());
	EXPECT_TRUE(planner.Resume(commands[1]).error);
}

TEST(Agc, NeoCapturesOnlyTheRejectedImmutableChainedIbSpan) {
	constexpr uint64_t root_va = 0x1000;
	constexpr uint64_t first_child_va = 0x2000;
	constexpr uint64_t chain_va = 0x3000;
	constexpr size_t chain_dwords = 7u;
	constexpr std::array leaf {
	    KYTY_PM4(2, Pm4::IT_NOP, 0), 0xaaaaaaaau,
	    KYTY_PM4(3, Pm4::IT_INDEX_BASE, 0), 0x4849u, 0x10u,
	    KYTY_PM4(2, Pm4::IT_EVENT_WRITE, 0), 0x410u,
	    0xccccccccu,
	};
	static auto guest_leaf = leaf;
	guest_leaf = leaf;
	static constexpr std::array first_child {
	    KYTY_PM4(4, Pm4::IT_INDIRECT_BUFFER, 0), static_cast<uint32_t>(chain_va), 0u,
	    (1u << 20u) | static_cast<uint32_t>(chain_dwords),
	};
	constexpr std::array root {
	    KYTY_PM4(4, Pm4::IT_INDIRECT_BUFFER, 0), static_cast<uint32_t>(first_child_va), 0u,
	    static_cast<uint32_t>(first_child.size()),
	};
	static unsigned reads;
	reads = 0u;
	const auto read = [](uint64_t address, void* output, uint64_t bytes) {
		++reads;
		if (address == first_child_va && bytes == sizeof(first_child)) {
			std::memcpy(output, first_child.data(), bytes);
			return true;
		}
		if (address == chain_va && bytes == chain_dwords * sizeof(uint32_t)) {
			std::memcpy(output, guest_leaf.data(), bytes);
			return true;
		}
		return false;
	};
	const auto unrequested = NeoQueue::PlanGraphics(root, read, root_va);
	ASSERT_TRUE(unrequested.error);
	EXPECT_FALSE(unrequested.error->command_snapshot);
	reads = 0u;
	const auto rejected = NeoQueue::PlanGraphics(root, read, root_va, nullptr, std::nullopt, true);
	ASSERT_TRUE(rejected.error);
	EXPECT_EQ(rejected.error->location.buffer_guest_va, chain_va);
	EXPECT_EQ(rejected.error->location.dword_offset, 2u);
	ASSERT_TRUE(rejected.error->command_snapshot);
	const auto& [cursor, words] = *rejected.error->command_snapshot;
	EXPECT_EQ(cursor.guest_va, chain_va);
	EXPECT_EQ(cursor.next_dword, 0u);
	EXPECT_EQ(cursor.full_dwords, chain_dwords);
	EXPECT_EQ(cursor.depth, 1u);
	EXPECT_EQ(reads, 2u);
	guest_leaf.fill(0u);
	EXPECT_TRUE(std::ranges::equal(words, std::span {leaf}.first(chain_dwords)));

	guest_leaf = leaf;
	guest_leaf[2] = KYTY_PM4(3, Pm4::IT_NOP, 0);
	const auto supported = NeoQueue::PlanGraphics(root, read, root_va, nullptr, std::nullopt, true);
	EXPECT_TRUE(supported.plan);
	EXPECT_FALSE(supported.error);
}

TEST(Agc, NeoCapturesTheResumedNestedIbTailAtItsActualStart) {
	constexpr uint64_t root_va = 0x1000;
	constexpr uint64_t child_va = 0x2000;
	static std::array child {
	    KYTY_PM4(2, Pm4::IT_EVENT_WRITE, 0), 0x410u,
	    KYTY_PM4(2, Pm4::IT_REWIND, 0), 0u,
	    KYTY_PM4(2, Pm4::IT_PFP_SYNC_ME, 0), 0u,
	    KYTY_PM4(3, Pm4::IT_INDEX_BASE, 0), 0x4849u, 0x10u,
	};
	child[3] = 0u;
	constexpr std::array root {
	    KYTY_PM4(4, Pm4::IT_INDIRECT_BUFFER, 0), static_cast<uint32_t>(child_va), 0u,
	    static_cast<uint32_t>(child.size()),
	};
	const auto read = [](uint64_t address, void* output, uint64_t bytes) {
		const auto source = std::as_bytes(std::span {child});
		if (address < child_va || address - child_va >= source.size() || bytes > source.size() - (address - child_va)) {
			return false;
		}
		std::memcpy(output, source.data() + (address - child_va), bytes);
		return true;
	};
	NeoQueue::ResumablePlanner planner;
	const auto paused = planner.Begin(root, read, root_va, nullptr, {}, true);
	ASSERT_TRUE(paused.continuation);
	EXPECT_FALSE(paused.error);
	child[3] = NeoQueue::RewindReady;
	const auto rejected = planner.Resume(child[3]);
	ASSERT_TRUE(rejected.error);
	EXPECT_EQ(rejected.error->location.dword_offset, 6u);
	ASSERT_TRUE(rejected.error->command_snapshot);
	const auto& [cursor, words] = *rejected.error->command_snapshot;
	EXPECT_EQ(cursor.guest_va, child_va);
	EXPECT_EQ(cursor.next_dword, 4u);
	EXPECT_EQ(cursor.full_dwords, child.size());
	EXPECT_EQ(cursor.depth, 1u);
	EXPECT_TRUE(std::ranges::equal(words, std::span {child}.subspan(4u)));
}

TEST(Agc, NeoResumablePlanKeepsCumulativeOperationBudget) {
	constexpr std::array event {KYTY_PM4(2, Pm4::IT_EVENT_WRITE, 0), 0x40fu};
	std::vector<uint32_t> commands;
	for (size_t i = 0; i < 4090; ++i) {
		commands.insert(commands.end(), event.begin(), event.end());
	}
	const auto rewind_control = commands.size() + 1;
	commands.insert(commands.end(), {KYTY_PM4(2, Pm4::IT_REWIND, 0), 0u});
	for (size_t i = 0; i < 7; ++i) {
		commands.insert(commands.end(), event.begin(), event.end());
	}
	NeoQueue::ResumablePlanner planner;
	const auto paused = planner.Begin(commands, CopyTestPm4, reinterpret_cast<uint64_t>(commands.data()));
	ASSERT_TRUE(paused.continuation);
	EXPECT_EQ(paused.continuation->segment.plan.operations.size(), 4090u);
	commands[rewind_control] = NeoQueue::RewindReady;
	const auto rejected = planner.Resume(commands[rewind_control]);
	ASSERT_TRUE(rejected.error);
	EXPECT_STREQ(rejected.error->reason, "Neo queue operation limit exceeded");
	EXPECT_FALSE(rejected.complete);
	EXPECT_FALSE(rejected.continuation);
}

void SetWideDrawRegisterState(std::vector<uint32_t>& commands, std::span<uint32_t> table) {
	for (uint32_t page = 0; page < table.size() / 2u; ++page) {
		table[page * 2u] = page * 32u;
	}
	const auto address = reinterpret_cast<uint64_t>(table.data());
	commands = {KYTY_PM4(5, Pm4::IT_SET_UCONFIG_REG_INDIRECT, 0),
	            static_cast<uint32_t>(address), static_cast<uint32_t>(address >> 32u),
	            0x80000000u, static_cast<uint32_t>(table.size() / 2u)};
}

TEST(Agc, NeoResumablePlanKeepsCumulativeDrawSnapshotBudget) {
	constexpr std::array draw {KYTY_PM4(3, Pm4::IT_DRAW_INDEX_AUTO, 0), 3u, 2u};
	std::array<uint32_t, 2u * 512u> table {};
	std::vector<uint32_t> commands;
	SetWideDrawRegisterState(commands, table);
	for (size_t i = 0; i < 1500; ++i) {
		commands.insert(commands.end(), draw.begin(), draw.end());
	}
	const auto rewind_control = commands.size() + 1;
	commands.insert(commands.end(), {KYTY_PM4(2, Pm4::IT_REWIND, 0), 0u});
	for (size_t i = 0; i < 1500; ++i) {
		commands.insert(commands.end(), draw.begin(), draw.end());
	}
	NeoQueue::ResumablePlanner planner;
	const auto paused = planner.Begin(commands, CopyTestPm4, reinterpret_cast<uint64_t>(commands.data()));
	ASSERT_TRUE(paused.continuation);
	EXPECT_EQ(paused.continuation->segment.plan.operations.size(), 1500u);
	commands[rewind_control] = NeoQueue::RewindReady;
	const auto rejected = planner.Resume(commands[rewind_control]);
	ASSERT_TRUE(rejected.error);
	EXPECT_STREQ(rejected.error->reason, "Neo queue draw snapshot byte budget exceeded");
	EXPECT_FALSE(rejected.complete);
	EXPECT_FALSE(rejected.continuation);
}

TEST(Agc, NeoBoundsDrawSnapshotsByRetainedState) {
	constexpr std::array draw {KYTY_PM4(3, Pm4::IT_DRAW_INDEX_AUTO, 0), 3u, 2u};
	std::vector<uint32_t> commands;
	for (size_t i = 0; i < 24; ++i) {
		commands.insert(commands.end(), draw.begin(), draw.end());
	}
	const auto ordinary = NeoQueue::PlanGraphics(commands, nullptr);
	ASSERT_TRUE(ordinary.plan);
	EXPECT_EQ(ordinary.plan->operations.size(), 24u);

	constexpr size_t register_count = 512;
	commands = {KYTY_PM4(register_count + 2, Pm4::IT_SET_CONTEXT_REG, 0), 0u};
	commands.resize(register_count + 2);
	for (size_t i = 0; i < 3000; ++i) {
		commands.insert(commands.end(), draw.begin(), draw.end());
	}
	const auto shared = NeoQueue::PlanGraphics(commands, nullptr);
	ASSERT_TRUE(shared.plan);
	EXPECT_EQ(shared.plan->operations.size(), 3000u);

	std::array<uint32_t, 2u * 512u> table {};
	SetWideDrawRegisterState(commands, table);
	for (size_t i = 0; i < 3000; ++i) {
		commands.insert(commands.end(), draw.begin(), draw.end());
	}
	const auto excessive = NeoQueue::PlanGraphics(commands, CopyTestPm4);
	ASSERT_TRUE(excessive.error);
	ASSERT_TRUE(excessive.diagnostic_prefix);
	EXPECT_GT(excessive.diagnostic_prefix->operations.size(), 24u);
	EXPECT_STREQ(excessive.error->reason, "Neo queue draw snapshot byte budget exceeded");
}

constexpr auto AceWaitAndIndirectPackets() {
	// Archived frame 1125 ACE root at 0x104b8e0080, using the opening wait
	// and dispatch configuration immediately preceding the absolute indirect.
	return std::array {
	    0xc0027900u, Pm4::SQ_THREAD_TRACE_USERDATA_2, 0xc8010010u, 0x04278d20u,
	    0xc0053c00u, 0x15u, 0x04278d20u, 0x10u, 0x469u, 0xffffffffu, 0x19u,
	    0xc0017900u, Pm4::SQ_THREAD_TRACE_USERDATA_2, 0xc8000000u,
	    KYTY_PM4(4, Pm4::IT_SET_SH_REG, 0), Pm4::COMPUTE_PGM_LO, 0x106fec3eu, 0u,
	    KYTY_PM4(4, Pm4::IT_SET_SH_REG, 0), Pm4::COMPUTE_PGM_RSRC1, 0x402c0185u, 0x8cu,
	    KYTY_PM4(5, Pm4::IT_SET_SH_REG, 0), Pm4::COMPUTE_NUM_THREAD_X, 64u, 1u, 1u,
	    0xc0021600u, 0x4d829400u, 0x10u, 0x41u,
	};
}

TEST(Agc, NeoAceTaggedWaitBlocksUntilUnsignedThresholdThenRunsAbsoluteIndirect) {
	static constexpr uint64_t root = 0x104b8e0080ull;
	static constexpr uint64_t label = 0x1004278d20ull;
	static constexpr uint64_t args = 0x104d829400ull;
	constexpr auto commands = AceWaitAndIndirectPackets();
	const auto read_during_plan = [](uint64_t, void*, uint64_t) {
		ADD_FAILURE() << "planning read an ACE label or indirect arguments";
		return false;
	};
	const auto check_word = [](uint64_t address, uint64_t size, bool writable) {
		return size == 4u && !writable && (address == label || address == args ||
		                                   address == args + 4u || address == args + 8u);
	};
	const auto planned = NeoQueue::PlanCompute(commands, read_during_plan, root, check_word);
	ASSERT_TRUE(planned.plan);
	ASSERT_EQ(planned.plan->operations.size(), 2u);
	const auto& wait_packet = planned.plan->operations.front();
	EXPECT_EQ(wait_packet.location.dword_offset, 4u);
	const auto* wait = std::get_if<NeoQueue::Wait>(&wait_packet.value);
	ASSERT_NE(wait, nullptr);
	EXPECT_EQ(wait->address, label);
	EXPECT_EQ(wait->comparison, NeoQueue::WaitComparison::AtLeast);
	EXPECT_FALSE(wait->preflight_gate);
	EXPECT_EQ(wait->reference, 0x469u);
	EXPECT_EQ(wait->mask, 0xffffffffu);
	EXPECT_EQ(wait->poll_interval, 0x19u);
	const auto* indirect = std::get_if<NeoQueue::IndirectCompute>(&planned.plan->operations.back().value);
	ASSERT_NE(indirect, nullptr);
	EXPECT_EQ(indirect->args_guest_va, args);
	EXPECT_EQ(indirect->program_guest_va, 0x106fec3e00ull);
	EXPECT_EQ(indirect->initiator, 0x41u);
	EXPECT_EQ(indirect->rsrc2, 0x8cu);
	EXPECT_EQ(indirect->thread_registers[0], 64u);

	static uint32_t label_value;
	label_value = 0x468u;
	size_t dispatches = 0;
	const NeoQueue::Callbacks callbacks {
	    .user = &dispatches,
	    .dispatch_indirect = [](void* user, const NeoQueue::IndirectCompute& dispatch) {
		    EXPECT_EQ(dispatch.args_guest_va, args);
		    ++*static_cast<size_t*>(user);
		    return true;
	    },
	    .read_word = [](uint64_t address, void* output, uint64_t size) {
		    if (address != label || size != sizeof(label_value)) {
			    return false;
		    }
		    std::memcpy(output, &label_value, sizeof(label_value));
		    return true;
	    },
	};
	size_t cursor = 0;
	const auto pending = NeoQueue::RunGraphics(*planned.plan, cursor, callbacks);
	EXPECT_EQ(pending.state, NeoQueue::Step::Blocked);
	ASSERT_TRUE(pending.location);
	EXPECT_EQ(pending.location->dword_offset, 4u);
	EXPECT_EQ(cursor, 0u);
	EXPECT_EQ(dispatches, 0u);

	label_value = 0x8000046au;
	EXPECT_EQ(NeoQueue::RunGraphics(*planned.plan, cursor, callbacks).state, NeoQueue::Step::Complete);
	EXPECT_EQ(cursor, 2u);
	EXPECT_EQ(dispatches, 1u);
	EXPECT_EQ(NeoQueue::RunGraphics(*planned.plan, cursor, callbacks).state, NeoQueue::Step::Complete);
	EXPECT_EQ(dispatches, 1u);
}

TEST(Agc, NeoRejectsAceCrossQueueAndMalformedPacketForms) {
	constexpr auto commands = AceWaitAndIndirectPackets();
	const auto graphics = NeoQueue::PlanGraphics(commands, nullptr);
	ASSERT_TRUE(graphics.error);
	EXPECT_FALSE(graphics.plan);
	EXPECT_EQ(graphics.error->location.dword_offset, 4u);
	EXPECT_STREQ(graphics.error->reason, "unsupported WAIT_REG_MEM payload");

	constexpr std::array graphics_base {0xc0021102u, 1u, 0x4d829400u, 0x10u};
	const auto compute = NeoQueue::PlanCompute(graphics_base, nullptr);
	ASSERT_TRUE(compute.error);
	EXPECT_FALSE(compute.plan);
	EXPECT_EQ(compute.error->location.dword_offset, 0u);

	auto malformed = commands;
	malformed[11] = 0xc0017904u;
	const auto wrong_end = NeoQueue::PlanCompute(malformed, nullptr);
	ASSERT_TRUE(wrong_end.error);
	EXPECT_FALSE(wrong_end.plan);
	EXPECT_STREQ(wrong_end.error->reason, "unsupported AGC queue userdata block");

	malformed = commands;
	malformed[malformed.size() - 2u] |= 1u << 16u;
	const auto high_address = NeoQueue::PlanCompute(malformed, nullptr);
	ASSERT_TRUE(high_address.error);
	EXPECT_FALSE(high_address.plan);
	EXPECT_STREQ(high_address.error->reason, "unsupported compute DISPATCH_INDIRECT payload");
	EXPECT_EQ(high_address.error->location.dword_offset, malformed.size() - 4u);
}

TEST(Agc, NeoGraphicsTaggedCrossQueueWaitRetainsProtectedSnapshots) {
	static constexpr uint64_t root = 0x104bc80080ull;
	static constexpr uint64_t table = 0x120000ull;
	static constexpr std::array registers {Pm4::COMPUTE_PGM_LO, 0x109u};
	// Archived frame 1126 graphics wait at DWORD 4, followed by a test table
	// whose captured storage must remain protected while ACE can run.
	std::array commands {
	    0xc0027904u, Pm4::SQ_THREAD_TRACE_USERDATA_2, 0xc8010010u, 0x04278d40u,
	    0xc0053c00u, 0x115u, 0x04278d40u, 0x10u, 0x469u, 0xffffffffu, 0x19u,
	    0xc0017904u, Pm4::SQ_THREAD_TRACE_USERDATA_2, 0xc8000000u,
	    KYTY_PM4(5, Pm4::IT_SET_SH_REG_INDIRECT, 0), static_cast<uint32_t>(table),
	    0u, 0x80000000u, 1u,
	    KYTY_PM4(2, Pm4::IT_PFP_SYNC_ME, 0), 0u,
	};
	const auto read = [](uint64_t address, void* output, uint64_t bytes) {
		if (address != table || bytes != sizeof(registers)) {
			return false;
		}
		std::memcpy(output, registers.data(), sizeof(registers));
		return true;
	};
	const auto result = NeoQueue::PlanGraphics(commands, read, root);
	ASSERT_TRUE(result.plan);
	ASSERT_EQ(result.plan->operations.size(), 2u);
	const auto& operation = result.plan->operations.front();
	EXPECT_EQ(operation.location.dword_offset, 4u);
	const auto* wait = std::get_if<NeoQueue::Wait>(&operation.value);
	ASSERT_NE(wait, nullptr);
	EXPECT_EQ(wait->address, 0x1004278d40ull);
	EXPECT_EQ(wait->comparison, NeoQueue::WaitComparison::AtLeast);
	EXPECT_TRUE(wait->preflight_gate);
	EXPECT_FALSE(NeoQueue::WaitSatisfied(*wait, 0x468u));
	EXPECT_TRUE(NeoQueue::WaitSatisfied(*wait, 0x8000046au));
	ASSERT_EQ(result.snapshots.size(), 2u);
	EXPECT_EQ(result.snapshots[0].address, root);
	EXPECT_EQ(result.snapshots[0].bytes, sizeof(commands));
	EXPECT_EQ(result.snapshots[1].address, table);
	EXPECT_EQ(result.snapshots[1].bytes, sizeof(registers));

	const auto bare = NeoQueue::PlanGraphics(std::span {commands}.subspan(4, 7), nullptr, root);
	ASSERT_TRUE(bare.error);
	EXPECT_FALSE(bare.plan);
	EXPECT_STREQ(bare.error->reason, "unsupported WAIT_REG_MEM payload");

	commands[0] = 0xc0027900u;
	commands[11] = 0xc0017900u;
	const auto compute = NeoQueue::PlanCompute(commands, read, root);
	ASSERT_TRUE(compute.error);
	EXPECT_FALSE(compute.plan);
	EXPECT_STREQ(compute.error->reason, "unsupported WAIT_REG_MEM payload");

	commands[0] = 0xc0027904u;
	const auto bad_end = NeoQueue::PlanGraphics(commands, read, root);
	ASSERT_TRUE(bad_end.error);
	EXPECT_FALSE(bad_end.plan);
	EXPECT_STREQ(bad_end.error->reason, "unsupported AGC queue userdata block");

	commands[11] = 0xc0017904u;
	commands[5] = 0x13u;
	const auto ordinary = NeoQueue::PlanGraphics(commands, read, root);
	ASSERT_TRUE(ordinary.plan);
	EXPECT_TRUE(ordinary.snapshots.empty());
	const auto& equal = std::get<NeoQueue::Wait>(ordinary.plan->operations.front().value);
	EXPECT_EQ(equal.comparison, NeoQueue::WaitComparison::Equal);
	EXPECT_FALSE(equal.preflight_gate);
}

constexpr std::array FfrClockHandshake {
	0xc0064900u, 0x06000528u, 0x40010000u, 0x6e390020u, 0x30u, 1u, 0u, 0u,
	0xc0027904u, Pm4::SQ_THREAD_TRACE_USERDATA_2, 0xc8020030u, 0x6e390020u,
	0xc0079300u, 0x04000013u, 0x6e390020u, 0x30u, 2u, 0u, UINT32_MAX, UINT32_MAX, 0x19u,
	0xc0017904u, Pm4::SQ_THREAD_TRACE_USERDATA_2, 0xc8000000u,
	0xc0044000u, 0x06016209u, 0u, 0u, 0x6e390000u, 0x30u,
	0xc0064900u, 0x06000528u, 0x43010000u, 0x6e390020u, 0x30u, 3u, 0u, 0u,
};

TEST(Agc, NeoGraphicsClockHandshakePreservesWaitWidthAndOrder) {
	constexpr uint64_t root = 0x306e390040ull;
	constexpr uint64_t label = root - 0x20u;
	constexpr uint64_t clock_address = root - 0x40u;
	constexpr uint64_t clock_value = 0x123456789abcull;
	const auto check_word = [](uint64_t address, uint64_t size, bool writable) {
		return size == sizeof(uint64_t) && (address == label || (address == clock_address && writable));
	};
	const auto planned = NeoQueue::PlanGraphics(FfrClockHandshake, nullptr, root, check_word);
	ASSERT_TRUE(planned.plan);
	ASSERT_EQ(planned.plan->operations.size(), 4u);
	const auto& operation = planned.plan->operations[1];
	EXPECT_EQ(operation.location.dword_offset, 0xcu);
	const auto* wait = std::get_if<NeoQueue::Wait>(&operation.value);
	ASSERT_NE(wait, nullptr);
	EXPECT_EQ(wait->bytes, sizeof(uint64_t));
	EXPECT_EQ(wait->mask, UINT64_MAX);
	EXPECT_FALSE(wait->preflight_gate);

	static uint64_t label_value;
	static std::vector<std::pair<uint64_t, uint64_t>> writes;
	label_value = 0;
	writes.clear();
	const NeoQueue::Callbacks callbacks {
	    .barrier = [](void*, const NeoQueue::Barrier&) { return true; },
	    .read_word = [](uint64_t address, void* output, uint64_t size) {
		    if (address != label || size != sizeof(label_value)) {
			    return false;
		    }
		    std::memcpy(output, &label_value, sizeof(label_value));
		    return true;
	    },
	    .store_word = [](uint64_t address, const void* input, uint64_t size) {
		    uint64_t value = 0;
		    if (size != sizeof(value)) {
			    return false;
		    }
		    std::memcpy(&value, input, sizeof(value));
		    writes.emplace_back(address, value);
		    if (address == label) {
			    label_value = value;
		    }
		    return true;
	    },
	    .read_reference_clock = []() -> uint64_t { return clock_value; },
	};
	size_t cursor = 0;
	EXPECT_EQ(NeoQueue::RunGraphics(*planned.plan, cursor, callbacks).state, NeoQueue::Step::Blocked);
	EXPECT_EQ(cursor, 1u);
	label_value = 0x100000002ull;
	EXPECT_EQ(NeoQueue::RunGraphics(*planned.plan, cursor, callbacks).state, NeoQueue::Step::Blocked);
	EXPECT_EQ(cursor, 1u);
	ASSERT_EQ(writes.size(), 1u);
	EXPECT_EQ(label_value, 0x100000002ull);
	label_value = 2u;
	EXPECT_EQ(NeoQueue::RunGraphics(*planned.plan, cursor, callbacks).state, NeoQueue::Step::Complete);
	EXPECT_EQ(cursor, 4u);
	const std::vector<std::pair<uint64_t, uint64_t>> expected {{label, 1}, {clock_address, clock_value}, {label, 3}};
	EXPECT_EQ(writes, expected);

	auto compute_commands = FfrClockHandshake;
	compute_commands[0x08] = 0xc0027900u;
	compute_commands[0x15] = 0xc0017900u;
	const auto compute = NeoQueue::PlanCompute(compute_commands, nullptr, root, check_word);
	ASSERT_TRUE(compute.plan);
	EXPECT_EQ(compute.plan->operations.size(), 4u);
	const auto* compute_wait = std::get_if<NeoQueue::Wait>(&compute.plan->operations[1].value);
	ASSERT_NE(compute_wait, nullptr);
	EXPECT_EQ(compute_wait->bytes, sizeof(uint64_t));
	EXPECT_FALSE(compute_wait->preflight_gate);
}

TEST(Agc, NeoGraphicsRejectsMalformedClockHandshake) {
	constexpr uint64_t root = 0x306e390040ull;
	auto commands = FfrClockHandshake;
	commands[0x1c] = 0x6e390040u;
	const auto overlap = NeoQueue::PlanGraphics(commands, nullptr, root);
	ASSERT_TRUE(overlap.error);
	EXPECT_STREQ(overlap.error->reason, "COPY_DATA destination overlaps a PM4 snapshot");
	EXPECT_EQ(overlap.error->location.dword_offset, 0x18u);

	commands = FfrClockHandshake;
	commands[0x0b] |= 4u;
	commands[0x0e] |= 4u;
	const auto unaligned = NeoQueue::PlanGraphics(commands, nullptr, root);
	ASSERT_TRUE(unaligned.error);
	EXPECT_STREQ(unaligned.error->reason, "unreadable WAIT_REG_MEM_64 word");
	EXPECT_EQ(unaligned.error->location.dword_offset, 0xcu);

	commands = FfrClockHandshake;
	commands[0x0e] ^= 8u;
	const auto mismatched_tag = NeoQueue::PlanGraphics(commands, nullptr, root);
	ASSERT_TRUE(mismatched_tag.error);
	EXPECT_STREQ(mismatched_tag.error->reason, "unsupported AGC queue userdata block");
	EXPECT_EQ(mismatched_tag.error->location.dword_offset, 0x8u);
}

TEST(Agc, NeoReportsRejectedNestedWait64Payload) {
	constexpr uint64_t child_address = 0x3073cd02a8ull;
	constexpr std::array payload {0x04000013u, 0x6e390020u, 0x30u, 2u, 3u, UINT32_MAX, 0x65432100u, 0x10019u};
	static std::array<uint32_t, 16> child;
	std::ranges::copy(std::span {FfrClockHandshake}.subspan(8u, child.size()), child.begin());
	std::ranges::copy(payload, child.begin() + 5u);
	const std::array root {
	    KYTY_PM4(4, Pm4::IT_INDIRECT_BUFFER, 0), static_cast<uint32_t>(child_address),
	    static_cast<uint32_t>(child_address >> 32u), static_cast<uint32_t>(child.size()),
	};
	const auto result = NeoQueue::PlanGraphics(root, [](uint64_t address, void* destination, uint64_t bytes) {
		if (address != child_address || bytes != sizeof(child)) {
			return false;
		}
		std::memcpy(destination, child.data(), bytes);
		return true;
	}, 0x1000u);
	EXPECT_FALSE(result.plan);
	ASSERT_TRUE(result.error);
	EXPECT_EQ(result.error->location.buffer_guest_va, child_address);
	EXPECT_EQ(result.error->location.dword_offset, 4u);
	EXPECT_EQ(result.error->location.header, 0xc0079300u);
	EXPECT_STREQ(result.error->reason, "unsupported WAIT_REG_MEM_64 payload");
	EXPECT_FALSE(result.error->packet_payload);
	ASSERT_TRUE(result.error->wait64_payload);
	child.fill(0u);
	EXPECT_EQ(*result.error->wait64_payload, payload);
}

TEST(Agc, NeoGraphicsWaitsForMeasured64BitCompletionThresholdInOrder) {
	constexpr uint64_t address = 0x1040233a40ull;
	constexpr std::array commands {
	    0xc0064900u, 0x06000528u, 0x43010000u, 0x40233a40u, 0x10u, 5u, 0u, 0u,
	    0xc0027904u, Pm4::SQ_THREAD_TRACE_USERDATA_2, 0xc8020010u, 0x40233a40u,
	    0xc0079300u, 0x04000015u, 0x40233a40u, 0x10u, 4u, 0u, UINT32_MAX, UINT32_MAX, 0x19u,
	    0xc0017904u, Pm4::SQ_THREAD_TRACE_USERDATA_2, 0xc8000000u,
	};
	const auto plan = NeoQueue::PlanGraphics(commands, nullptr);
	ASSERT_TRUE(plan.plan);
	ASSERT_EQ(plan.plan->operations.size(), 2u);
	const auto& wait = std::get<NeoQueue::Wait>(plan.plan->operations.back().value);
	EXPECT_EQ(wait.address, address);
	EXPECT_EQ(wait.bytes, sizeof(uint64_t));
	EXPECT_EQ(wait.reference, 4u);
	EXPECT_EQ(wait.mask, UINT64_MAX);
	EXPECT_EQ(wait.comparison, NeoQueue::WaitComparison::AtLeast);
	EXPECT_FALSE(wait.preflight_gate);
	EXPECT_TRUE(plan.snapshots.empty());

	static uint64_t label;
	const NeoQueue::Callbacks callbacks {
	    .barrier = [](void*, const NeoQueue::Barrier&) { return true; },
	    .read_word = [](uint64_t addr, void* destination, uint64_t bytes) {
		    if (addr != address || bytes != sizeof(label)) {
			    return false;
		    }
		    std::memcpy(destination, &label, sizeof(label));
		    return true;
	    },
	    .store_word = [](uint64_t addr, const void* source, uint64_t bytes) {
		    if (addr != address || bytes != sizeof(label)) {
			    return false;
		    }
		    std::memcpy(&label, source, sizeof(label));
		    return true;
	    },
	};
	label = 3u;
	size_t cursor = 1u;
	EXPECT_EQ(NeoQueue::RunGraphics(*plan.plan, cursor, callbacks).state, NeoQueue::Step::Blocked);
	EXPECT_EQ(cursor, 1u);
	label = 4u;
	EXPECT_EQ(NeoQueue::RunGraphics(*plan.plan, cursor, callbacks).state, NeoQueue::Step::Complete);
	label = 3u;
	cursor = 0u;
	EXPECT_EQ(NeoQueue::RunGraphics(*plan.plan, cursor, callbacks).state, NeoQueue::Step::Complete);
	EXPECT_EQ(label, 5u);
	EXPECT_EQ(cursor, 2u);

	for (const auto& [index, value] : std::array {
	         std::pair {13u, 0x04000115u}, std::pair {18u, 0xfffffffeu},
	         std::pair {19u, 0xfffffffeu}, std::pair {20u, 0x18u},
	     }) {
		auto invalid = commands;
		invalid[index] = value;
		EXPECT_FALSE(NeoQueue::PlanGraphics(invalid, nullptr).plan) << index;
	}
	EXPECT_FALSE(NeoQueue::PlanGraphics(std::span {commands}.subspan(12u, 9u), nullptr).plan);
	auto ace = commands;
	ace[8] = 0xc0027900u;
	ace[21] = 0xc0017900u;
	EXPECT_FALSE(NeoQueue::PlanCompute(ace, nullptr).plan);
}

// Both recorded FINAL FANTASY RESONANCE graphics submissions contain this DCB reset.
constexpr std::array ResonanceGraphicsReset {
    0xc0017904u, 0x342u, 0xce00043fu, 0xc0002f00u, 1u, 0xc0017a00u, 0x20000243u, 0x480u,
    0xc0012600u, 0u, 0u, 0xc0001300u, UINT32_MAX, 0xc0021102u, 1u, 0u, 0u, 0xc0021100u, 1u, 0u, 0u,
};

constexpr std::array ResonanceIndexOffsetDraw {
    0xc0002f00u, 1u,
    0xc0012600u, 0xc0300000u, 0x1eu,
    0xc0001300u, 0x4000u,
    0xc0017a00u, 0x20000243u, 0x481u,
    0xc0033500u, 6u, 0u, 6u, 0u,
};

TEST(Agc, NeoSnapshotsResonanceU32OffsetDraw) {
	constexpr uint64_t base = 0x1ec0300000ull;
	constexpr size_t IndexBytes = 6u * sizeof(uint32_t);
	static unsigned mapping_checks;
	mapping_checks = 0u;
	const auto check_word = [](uint64_t address, uint64_t bytes, bool write) {
		EXPECT_EQ(address, base + mapping_checks * sizeof(uint32_t));
		++mapping_checks;
		return !write && bytes == sizeof(uint32_t) && address >= base && address < base + IndexBytes;
	};
	const auto planned = NeoQueue::PlanGraphics(ResonanceIndexOffsetDraw, nullptr, 0x1000u, check_word);
	ASSERT_TRUE(planned.plan);
	ASSERT_EQ(planned.plan->operations.size(), 1u);
	const auto& draw = std::get<NeoGraphics::FirstDraw>(planned.plan->operations.front().value);
	EXPECT_EQ(draw.location.dword_offset, 10u);
	EXPECT_EQ(draw.location.header, 0xc0033500u);
	EXPECT_EQ(draw.instance_count, 1u);
	EXPECT_EQ(draw.vertex_count, 6u);
	EXPECT_EQ(draw.uconfig.Value(Pm4::VGT_INDEX_TYPE), 0x481u);
	ASSERT_TRUE(draw.indices);
	EXPECT_EQ(draw.indices->guest_va, base);
	EXPECT_EQ(draw.indices->capacity, 6u);
	EXPECT_EQ(draw.indices->element_bytes, sizeof(uint32_t));
	EXPECT_EQ(mapping_checks, 6u);

	for (const auto& [index, replacement] : std::array {
	         std::pair {1u, 2u}, std::pair {3u, 0xc0300001u}, std::pair {3u, 0xc0300002u},
	         std::pair {4u, 0x10000u}, std::pair {6u, 5u}, std::pair {9u, 0x480u},
	         std::pair {11u, 7u}, std::pair {12u, 0x3ffbu}, std::pair {13u, 5u}, std::pair {14u, 0x20u},
	     }) {
		auto invalid = ResonanceIndexOffsetDraw;
		invalid[index] = replacement;
		EXPECT_FALSE(NeoQueue::PlanGraphics(invalid, nullptr).plan) << index;
	}
	auto overflow = ResonanceIndexOffsetDraw;
	overflow[3] = 0xfffffff0u;
	overflow[4] = 0xffffu;
	EXPECT_FALSE(NeoQueue::PlanGraphics(overflow, nullptr).plan);
	EXPECT_FALSE(NeoQueue::PlanCompute(ResonanceIndexOffsetDraw, nullptr).plan);
	const auto unreadable = NeoQueue::PlanGraphics(ResonanceIndexOffsetDraw, nullptr, 0x1000u,
	    [](uint64_t address, uint64_t, bool) { return address != base + IndexBytes - sizeof(uint32_t); });
	ASSERT_TRUE(unreadable.error);
	EXPECT_STREQ(unreadable.error->reason, "unreadable DRAW_INDEX_OFFSET_2 index word");
	EXPECT_EQ(unreadable.error->referenced_guest_va, base + IndexBytes - sizeof(uint32_t));

	std::vector<uint32_t> reset(ResonanceIndexOffsetDraw.begin(), ResonanceIndexOffsetDraw.begin() + 10u);
	reset.insert(reset.end(), ResonanceGraphicsReset.begin(), ResonanceGraphicsReset.end());
	reset.insert(reset.end(), ResonanceIndexOffsetDraw.begin() + 7u, ResonanceIndexOffsetDraw.end());
	EXPECT_FALSE(NeoQueue::PlanGraphics(reset, nullptr).plan);
}

TEST(Agc, NeoKeepsIndexOffsetStateAcrossRewind) {
	std::vector<uint32_t> commands(ResonanceIndexOffsetDraw.begin(), ResonanceIndexOffsetDraw.begin() + 10u);
	commands.insert(commands.end(), {KYTY_PM4(2, Pm4::IT_REWIND, 0), 0u});
	commands.insert(commands.end(), ResonanceIndexOffsetDraw.begin() + 10u, ResonanceIndexOffsetDraw.end());
	NeoQueue::ResumablePlanner planner;
	const auto paused = planner.Begin(commands, CopyTestPm4, reinterpret_cast<uint64_t>(commands.data()));
	ASSERT_TRUE(paused.continuation);
	commands[11] = NeoQueue::RewindReady;
	commands[14] = 0x3ffau;
	const auto completed = planner.Resume(commands[11]);
	ASSERT_TRUE(completed.complete);
	ASSERT_EQ(completed.complete->plan.operations.size(), 1u);
	const auto& draw = std::get<NeoGraphics::FirstDraw>(completed.complete->plan.operations.front().value);
	ASSERT_TRUE(draw.indices);
	EXPECT_EQ(draw.indices->guest_va, 0x1ec030ffe8ull);
	EXPECT_EQ(draw.indices->element_bytes, sizeof(uint32_t));
}

TEST(Agc, NeoGraphicsResonanceDcbResetClearsPriorStateAtomically) {
	constexpr std::array prior {
	    KYTY_PM4(3, Pm4::IT_SET_CONTEXT_REG, 0), Pm4::CB_COLOR0_INFO, 0x1234u,
	    KYTY_PM4(3, Pm4::IT_SET_SH_REG, 0), Pm4::COMPUTE_USER_DATA_0, 0x5678u,
	    KYTY_PM4(3, Pm4::IT_SET_UCONFIG_REG, 0), Pm4::VGT_PRIMITIVE_TYPE, 4u,
	    KYTY_PM4(3, Pm4::IT_SET_UCONFIG_REG_INDEX, 0), 0x20000000u | Pm4::VGT_INDEX_TYPE, 0x400u,
	    KYTY_PM4(2, Pm4::IT_NUM_INSTANCES, 0), 7u,
	    0xc0021102u, 1u, 0x8000u, 0u,
	    0xc0021100u, 1u, 0x9000u, 0u,
	    KYTY_PM4(3, Pm4::IT_DRAW_INDEX_AUTO, 0), 3u, 2u,
	};
	constexpr std::array after {KYTY_PM4(3, Pm4::IT_DRAW_INDEX_AUTO, 0), 1u, 2u};
	std::vector<uint32_t> commands(prior.begin(), prior.end());
	commands.insert(commands.end(), ResonanceGraphicsReset.begin(), ResonanceGraphicsReset.end());
	commands.insert(commands.end(), after.begin(), after.end());
	const auto old_draw_retained = [](const NeoQueue::OrderedOperation& operation) {
		const auto& draw = std::get<NeoGraphics::FirstDraw>(operation.value);
		EXPECT_EQ(draw.instance_count, 7u);
		EXPECT_EQ(draw.context.Value(Pm4::CB_COLOR0_INFO), 0x1234u);
		EXPECT_EQ(draw.shader.Value(Pm4::COMPUTE_USER_DATA_0), 0x5678u);
		EXPECT_EQ(draw.uconfig.Value(Pm4::VGT_PRIMITIVE_TYPE), 4u);
		EXPECT_EQ(draw.uconfig.Value(Pm4::VGT_INDEX_TYPE), 0x400u);
	};
	const auto result = NeoQueue::PlanGraphics(commands, nullptr);
	ASSERT_TRUE(result.plan);
	ASSERT_EQ(result.plan->operations.size(), 2u);
	old_draw_retained(result.plan->operations[0]);
	const auto& draw = std::get<NeoGraphics::FirstDraw>(result.plan->operations[1].value);
	EXPECT_EQ(draw.location.dword_offset, prior.size() + ResonanceGraphicsReset.size());
	EXPECT_EQ(draw.instance_count, 1u);
	EXPECT_FALSE(draw.context.Value(Pm4::CB_COLOR0_INFO));
	EXPECT_FALSE(draw.shader.Value(Pm4::COMPUTE_USER_DATA_0));
	EXPECT_FALSE(draw.uconfig.Value(Pm4::VGT_PRIMITIVE_TYPE));
	EXPECT_EQ(draw.uconfig.Value(Pm4::VGT_INDEX_TYPE), 0x480u);

	for (size_t i = 3; i < ResonanceGraphicsReset.size(); ++i) {
		auto bad = commands;
		bad[prior.size() + i] ^= 1u;
		const auto rejected = NeoQueue::PlanGraphics(bad, nullptr);
		ASSERT_TRUE(rejected.error) << i;
		EXPECT_FALSE(rejected.plan);
		EXPECT_STREQ(rejected.error->reason, "unsupported AGC graphics queue reset block");
		EXPECT_EQ(rejected.error->location.dword_offset, prior.size());
		ASSERT_TRUE(rejected.diagnostic_prefix);
		ASSERT_EQ(rejected.diagnostic_prefix->operations.size(), 1u);
		old_draw_retained(rejected.diagnostic_prefix->operations.front());
	}
	const auto truncated = NeoQueue::PlanGraphics(std::span {commands}.first(prior.size() + 20u), nullptr);
	ASSERT_TRUE(truncated.error);
	EXPECT_STREQ(truncated.error->reason, "unsupported AGC graphics queue reset block");
	EXPECT_FALSE(NeoQueue::PlanCompute(ResonanceGraphicsReset, nullptr).plan);

	constexpr std::array indirect_draw {0xc0032400u, 0u, Pm4::SH_NOP, Pm4::SH_NOP, 2u};
	constexpr std::array indirect_compute {0xc0011600u, 0u, 0x41u};
	for (const auto [packet, message]: {
	         std::pair {std::span<const uint32_t>(indirect_draw), "unsupported graphics DRAW_INDIRECT payload"},
	         std::pair {std::span<const uint32_t>(indirect_compute), "unsupported graphics DISPATCH_INDIRECT payload"},
	     }) {
		auto stale = commands;
		stale.insert(stale.end(), packet.begin(), packet.end());
		const auto rejected = NeoQueue::PlanGraphics(stale, nullptr);
		ASSERT_TRUE(rejected.error);
		EXPECT_STREQ(rejected.error->reason, message);
		EXPECT_EQ(rejected.error->location.dword_offset, commands.size());
	}
}

TEST(Agc, NeoGraphicsResonanceDcbResetReachesOriginalIndirectShaderRegisters) {
	std::vector<uint32_t> commands {0xc0044000u, 0x06016209u, 0u, 0u, 0x70180000u, 0x30u};
	commands.insert(commands.end(), ResonanceGraphicsReset.begin(), ResonanceGraphicsReset.end());
	commands.insert(commands.end(), {0xc0036300u, 0x7019f800u, 0x30u, 0x80000000u, 0xau});
	const auto result = NeoQueue::PlanGraphics(commands, nullptr, 0x3070180294ull);
	ASSERT_TRUE(result.error);
	EXPECT_EQ(result.error->location.dword_offset, 0x1bu);
	EXPECT_EQ(result.error->referenced_guest_va, 0x307019f800ull);
	ASSERT_TRUE(result.diagnostic_prefix);
	ASSERT_EQ(result.diagnostic_prefix->operations.size(), 1u);
	EXPECT_EQ(std::get<NeoQueue::Release>(result.diagnostic_prefix->operations.front().value).data,
	          NeoQueue::ReleaseData::ReferenceClock);
}

TEST(Agc, NeoGraphicsIndirectDrawFreezesRegistersAndDefersArgumentValues) {
	static constexpr uint64_t root = 0x104bbc0080ull;
	static constexpr uint64_t base = 0x1074ae8880ull;
	static constexpr uint64_t args = base + 0x10u;
	constexpr std::array commands {
	    KYTY_PM4(3, Pm4::IT_SET_SH_REG, 0), Pm4::SPI_SHADER_PGM_LO_ES, 0x200u,
	    KYTY_PM4(3, Pm4::IT_SET_UCONFIG_REG, 0), Pm4::VGT_PRIMITIVE_TYPE, 4u,
	    KYTY_PM4(7, Pm4::IT_DMA_DATA, 0), 0xe0302000u, 0x4000u, 0u,
	    static_cast<uint32_t>(args), 0x10u, 0x40000010u,
	    0xc0021100u, 1u, static_cast<uint32_t>(base), 0x10u,
	    0xc0021102u, 1u, 0x8000u, 0u,
	    0xc0032400u, 0x10u, Pm4::SH_NOP, Pm4::SH_NOP, 2u,
	    KYTY_PM4(3, Pm4::IT_SET_SH_REG, 0), Pm4::SPI_SHADER_PGM_LO_ES, 0x300u,
	    0xc0032400u, 0x10u, Pm4::SH_NOP, Pm4::SH_NOP, 2u,
	};
	const auto no_reads = [](uint64_t, void*, uint64_t) {
		ADD_FAILURE() << "planning read indirect draw arguments";
		return false;
	};
	const auto check_word = [](uint64_t address, uint64_t bytes, bool writable) {
		return !writable && bytes == 4u && address >= args && address <= args + 12u;
	};
	const auto plan = NeoQueue::PlanGraphics(commands, no_reads, root, check_word);
	ASSERT_TRUE(plan.plan);
	ASSERT_EQ(plan.plan->operations.size(), 3u);
	const auto* first = std::get_if<NeoQueue::IndirectDraw>(&plan.plan->operations[1].value);
	const auto* second = std::get_if<NeoQueue::IndirectDraw>(&plan.plan->operations[2].value);
	ASSERT_NE(first, nullptr);
	ASSERT_NE(second, nullptr);
	EXPECT_EQ(first->args_guest_va, args);
	EXPECT_EQ(second->args_guest_va, args);
	EXPECT_EQ(first->draw.location.buffer_guest_va, root);
	EXPECT_EQ(first->draw.location.dword_offset, 21u);
	EXPECT_EQ(first->draw.gs.program_guest_va, 0x20000u);
	EXPECT_EQ(second->draw.gs.program_guest_va, 0x30000u);
	EXPECT_EQ(first->draw.primitive_type, 4u);
	EXPECT_EQ(first->draw.initiator, 2u);
	EXPECT_EQ(first->draw.vertex_count, 0u);
	EXPECT_EQ(first->draw.instance_count, 0u);
	EXPECT_FALSE(first->draw.indices);

	struct Execution {
		Pm4::DrawIndirectCommand arguments {};
		size_t draws = 0;
	};
	Execution execution;
	NeoQueue::Callbacks callbacks {
	    .user = &execution,
	    .dma_copy = [](void* user, const NeoQueue::DmaCopy& copy) {
		    EXPECT_EQ(copy.destination, args);
		    EXPECT_EQ(copy.bytes, sizeof(Pm4::DrawIndirectCommand));
		    static_cast<Execution*>(user)->arguments = {12u, 2u, 0u, 0u};
		    return true;
	    },
	};
	size_t cursor = 0;
	EXPECT_EQ(NeoQueue::RunGraphics(*plan.plan, cursor, callbacks).state, NeoQueue::Step::Error);
	EXPECT_EQ(cursor, 0u);
	EXPECT_EQ(execution.arguments.vertex_count, 0u);
	callbacks.draw_indirect = [](void* user, const NeoQueue::IndirectDraw& draw) {
		auto& state = *static_cast<Execution*>(user);
		EXPECT_EQ(draw.args_guest_va, args);
		EXPECT_EQ(state.arguments.vertex_count, 12u);
		EXPECT_EQ(state.arguments.instance_count, 2u);
		++state.draws;
		return true;
	};
	EXPECT_EQ(NeoQueue::RunGraphics(*plan.plan, cursor, callbacks).state, NeoQueue::Step::Complete);
	EXPECT_EQ(execution.draws, 2u);

	auto bad = commands;
	bad[23] = Pm4::SPI_SHADER_USER_DATA_GS_0;
	const auto patches_register = NeoQueue::PlanGraphics(bad, no_reads, root, check_word);
	ASSERT_TRUE(patches_register.error);
	EXPECT_STREQ(patches_register.error->reason, "unsupported graphics DRAW_INDIRECT payload");
	bad = commands;
	bad[22] = 2u;
	const auto misaligned = NeoQueue::PlanGraphics(bad, no_reads, root, check_word);
	ASSERT_TRUE(misaligned.error);
	EXPECT_EQ(misaligned.error->referenced_guest_va, base + 2u);
	const auto wrong_engine = NeoQueue::PlanCompute(std::span {commands}.subspan(13, 4), nullptr, root);
	EXPECT_TRUE(wrong_engine.error);
	EXPECT_FALSE(wrong_engine.plan);
}

TEST(Agc, NeoResumableRejectionKeepsDecodedIndirectDrawForDiagnostics) {
	std::array commands {
	    KYTY_PM4(2, Pm4::IT_REWIND, 0), 0u,
	    0xc0021100u, 1u, 0x74ae8880u, 0x10u,
	    0xc0032400u, 0u, Pm4::SH_NOP, Pm4::SH_NOP, 2u,
	    0u, // Next packet is malformed.
	};
	const auto address = reinterpret_cast<uint64_t>(commands.data());
	NeoQueue::ResumablePlanner planner;
	const auto initial = planner.Begin(commands, CopyTestPm4, address);
	ASSERT_TRUE(initial.continuation);
	EXPECT_FALSE(initial.diagnostic_prefix);
	commands[1] = NeoQueue::RewindReady;
	const auto result = planner.Resume(commands[1]);
	ASSERT_TRUE(result.error);
	EXPECT_EQ(result.error->location.dword_offset, 11u);
	EXPECT_FALSE(result.complete);
	EXPECT_FALSE(result.continuation);
	ASSERT_TRUE(result.diagnostic_prefix);
	ASSERT_EQ(result.diagnostic_prefix->operations.size(), 1u);
	const auto* draw = std::get_if<NeoQueue::IndirectDraw>(&result.diagnostic_prefix->operations[0].value);
	ASSERT_NE(draw, nullptr);
	EXPECT_EQ(draw->args_guest_va, 0x1074ae8880ull);
	EXPECT_EQ(draw->draw.location.dword_offset, 6u);
}

TEST(Agc, NeoDirectComputeSnapshotsGraphicsQueueState) {
	constexpr std::array commands {
	    KYTY_PM4(2, Pm4::IT_EVENT_WRITE, 0), 0x40fu,
	    KYTY_PM4(4, Pm4::IT_SET_SH_REG, 0), Pm4::COMPUTE_PGM_LO, 0x55c012u, 1u,
	    KYTY_PM4(5, Pm4::IT_SET_SH_REG, 0), Pm4::COMPUTE_NUM_THREAD_X, 8u, 8u, 1u,
	    KYTY_PM4(4, Pm4::IT_SET_SH_REG, 0), Pm4::COMPUTE_PGM_RSRC1, 0x402c0001u, 0x388u,
	    KYTY_PM4(6, Pm4::IT_SET_SH_REG, 0), Pm4::COMPUTE_USER_DATA_0, 0u, 0x50bu,
	    0x12340000u, 0x10u,
	    KYTY_PM4(5, Pm4::IT_DISPATCH_DIRECT, 0), 4u, 4u, 32u, 0x8045u,
	    0u, // Invalid tail must prevent execution but retain typed diagnostic state.
	};
	const auto rejected = NeoQueue::PlanGraphics(commands, nullptr, 0x104ae00000ull);
	ASSERT_TRUE(rejected.error.has_value());
	EXPECT_FALSE(rejected.plan.has_value());
	ASSERT_TRUE(rejected.diagnostic_prefix.has_value());
	ASSERT_EQ(rejected.diagnostic_prefix->operations.size(), 2u);
	const auto* dispatch = std::get_if<NeoQueue::DirectCompute>(
	    &rejected.diagnostic_prefix->operations.back().value);
	ASSERT_NE(dispatch, nullptr);
	EXPECT_EQ(dispatch->program_guest_va, 0x10055c01200ull);
	EXPECT_EQ(dispatch->launch.counts, (std::array {4u, 4u, 32u}));
	EXPECT_EQ(dispatch->launch.initiator, 0x8045u);
	EXPECT_EQ(dispatch->thread_registers[2], 1u);
	EXPECT_EQ(dispatch->rsrc2, 0x388u);
	EXPECT_FALSE(dispatch->rsrc3.has_value());
	EXPECT_EQ(dispatch->user_sgprs[2], 0x12340000u);
	EXPECT_EQ(dispatch->user_sgprs[3], 0x10u);

	const auto valid = NeoQueue::PlanGraphics(std::span {commands}.first(commands.size() - 1u),
	                                          nullptr, 0x104ae00000ull);
	ASSERT_TRUE(valid.plan.has_value());
	bool barrier_ran = false;
	const NeoQueue::Callbacks callbacks {
	    .user = &barrier_ran,
	    .barrier = [](void* data, const NeoQueue::Barrier&) {
		    *static_cast<bool*>(data) = true;
		    return true;
	    },
	};
	size_t cursor = 0;
	const auto result = NeoQueue::RunGraphics(*valid.plan, cursor, callbacks);
	EXPECT_EQ(result.state, NeoQueue::Step::Error);
	EXPECT_FALSE(barrier_ran);
	EXPECT_EQ(cursor, 0u);
}

TEST(Agc, NeoIndirectComputeDefersArgumentsUntilItsOrderedCallback) {
	static constexpr uint64_t args = 0x10e13f3ae0ull;
	constexpr std::array commands {
	    KYTY_PM4(4, Pm4::IT_SET_SH_REG, 0), Pm4::COMPUTE_PGM_LO, 0x1074343cu, 0u,
	    KYTY_PM4(5, Pm4::IT_SET_SH_REG, 0), Pm4::COMPUTE_NUM_THREAD_X, 64u, 1u, 1u,
	    KYTY_PM4(4, Pm4::IT_SET_SH_REG, 0), Pm4::COMPUTE_PGM_RSRC1, 0x402c00c2u, 0x8088u,
	    KYTY_PM4(3, Pm4::IT_SET_SH_REG, 0), Pm4::COMPUTE_PGM_RSRC3, 0u,
	    KYTY_PM4(4, Pm4::IT_SET_SH_REG, 0), Pm4::COMPUTE_USER_DATA_0 + 2u, 0x4b739418u, 0x10u,
	    KYTY_PM4(7, Pm4::IT_DMA_DATA, 0), 0xe0302000u, 0x4000u, 0u, 0xe13f3ae0u, 0x10u,
	    0x4000000cu,
	    KYTY_PM4(4, Pm4::IT_SET_BASE, 0) | 2u, 1u, 0xe13f3ac0u, 0x10u,
	    KYTY_PM4(3, Pm4::IT_DISPATCH_INDIRECT, 0), 0x20u, 0x41u,
	};
	const auto read = [](uint64_t, void*, uint64_t) {
		ADD_FAILURE() << "planning read indirect argument data";
		return false;
	};
	const auto check_word = [](uint64_t address, uint64_t size, bool writable) {
		return address >= args && address <= args + 8u && size == 4u && !writable;
	};
	const auto planned = NeoQueue::PlanGraphics(commands, read, 0x1000u, check_word);
	ASSERT_TRUE(planned.plan);
	ASSERT_EQ(planned.plan->operations.size(), 2u);
	const auto& operation = planned.plan->operations.back();
	const auto* indirect = std::get_if<NeoQueue::IndirectCompute>(&operation.value);
	ASSERT_NE(indirect, nullptr);
	EXPECT_EQ(indirect->args_guest_va, args);
	EXPECT_EQ(indirect->initiator, 0x41u);
	EXPECT_EQ(indirect->program_guest_va, 0x1074343c00ull);
	EXPECT_EQ(indirect->thread_registers, (std::array<std::optional<uint32_t>, 3> {64u, 1u, 1u}));
	EXPECT_EQ(indirect->rsrc1, 0x402c00c2u);
	EXPECT_EQ(indirect->rsrc2, 0x8088u);
	EXPECT_EQ(indirect->rsrc3, 0u);
	EXPECT_EQ(indirect->user_sgprs[2], 0x4b739418u);
	EXPECT_EQ(indirect->user_sgprs[3], 0x10u);

	std::array<uint32_t, 3> argument_data {};
	NeoQueue::Callbacks callbacks {
	    .user = &argument_data,
	    .dispatch = [](void*, const NeoQueue::DirectCompute&) {
		    ADD_FAILURE() << "an indirect dispatch used the direct callback";
		    return false;
	    },
	    .dma_copy = [](void* user, const NeoQueue::DmaCopy& copy) {
		    EXPECT_EQ(copy.destination, args);
		    EXPECT_EQ(copy.bytes, 12u);
		    *static_cast<std::array<uint32_t, 3>*>(user) = {7u, 2u, 1u};
		    return true;
	    },
	};
	size_t cursor = 0;
	const auto missing = NeoQueue::RunGraphics(*planned.plan, cursor, callbacks);
	EXPECT_EQ(missing.state, NeoQueue::Step::Error);
	EXPECT_EQ(cursor, 0u);
	EXPECT_EQ(argument_data, (std::array<uint32_t, 3> {}));

	callbacks.dispatch_indirect = [](void* user, const NeoQueue::IndirectCompute& dispatch) {
		EXPECT_EQ(dispatch.args_guest_va, args);
		EXPECT_EQ((*static_cast<const std::array<uint32_t, 3>*>(user)), (std::array {7u, 2u, 1u}));
		return true;
	};
	EXPECT_EQ(NeoQueue::RunGraphics(*planned.plan, cursor, callbacks).state, NeoQueue::Step::Complete);
	EXPECT_EQ(cursor, 2u);

	auto wave32_commands = commands;
	wave32_commands.back() = 0x8041u;
	const auto wave32 = NeoQueue::PlanGraphics(wave32_commands, read, 0x1000u, check_word);
	ASSERT_TRUE(wave32.plan);
	ASSERT_EQ(wave32.plan->operations.size(), 2u);
	const auto* wave32_dispatch = std::get_if<NeoQueue::IndirectCompute>(&wave32.plan->operations.back().value);
	ASSERT_NE(wave32_dispatch, nullptr);
	EXPECT_EQ(wave32_dispatch->initiator, 0x8041u);
	EXPECT_EQ(wave32_dispatch->args_guest_va, args);
	argument_data = {};
	cursor = 0;
	EXPECT_EQ(NeoQueue::RunGraphics(*wave32.plan, cursor, callbacks).state, NeoQueue::Step::Complete);
	EXPECT_EQ(cursor, 2u);
}

TEST(Agc, NeoRejectsUnsupportedIndirectComputeState) {
	constexpr std::array measured {
	    KYTY_PM4(4, Pm4::IT_SET_BASE, 0) | 2u, 1u, 0xe13f3ac0u, 0x10u,
	    KYTY_PM4(3, Pm4::IT_DISPATCH_INDIRECT, 0), 0u, 0x41u,
	};
	EXPECT_TRUE(NeoQueue::PlanGraphics(measured, nullptr).plan);
	EXPECT_FALSE(NeoQueue::PlanGraphics(std::span {measured}.subspan(4), nullptr).plan);
	for (const auto& [index, replacement] : std::array {
	         std::pair {1u, 2u}, std::pair {2u, 0xe13f3ac4u}, std::pair {3u, 0x10000u},
	         std::pair {5u, 2u}, std::pair {6u, 0x61u}, std::pair {6u, 0x8041u},
	     }) {
		auto invalid = measured;
		invalid[index] = replacement;
		EXPECT_FALSE(NeoQueue::PlanGraphics(invalid, nullptr).plan) << index;
	}
	auto overflow = measured;
	overflow[2] = 0xfffffff8u;
	overflow[3] = 0xffffu;
	EXPECT_FALSE(NeoQueue::PlanGraphics(overflow, nullptr).plan);

	const auto inaccessible = NeoQueue::PlanGraphics(
	    measured, nullptr, 0u,
	    [](uint64_t address, uint64_t, bool) { return address != 0x10e13f3ac8ull; });
	EXPECT_FALSE(inaccessible.plan);
	ASSERT_TRUE(inaccessible.error);
	EXPECT_STREQ(inaccessible.error->reason, "unreadable graphics indirect arguments");
}

TEST(Agc, NeoBoundsDirectComputeWithTheSharedOperationLimit) {
	constexpr size_t max_operations = 4096;
	constexpr std::array dispatch {KYTY_PM4(5, Pm4::IT_DISPATCH_DIRECT, 0), 4u, 1u, 1u, 0x41u};
	std::vector<uint32_t> commands;
	for (size_t i = 0; i < max_operations; ++i) {
		commands.insert(commands.end(), dispatch.begin(), dispatch.end());
	}
	const auto accepted = NeoQueue::PlanGraphics(commands, nullptr);
	ASSERT_TRUE(accepted.plan);
	EXPECT_EQ(accepted.plan->operations.size(), max_operations);
	EXPECT_EQ(std::get<NeoQueue::DirectCompute>(accepted.plan->operations.back().value).launch.counts[0],
	          4u);

	commands.insert(commands.end(), dispatch.begin(), dispatch.end());
	const auto excessive = NeoQueue::PlanGraphics(commands, nullptr);
	EXPECT_FALSE(excessive.plan);
	ASSERT_TRUE(excessive.error);
	ASSERT_TRUE(excessive.diagnostic_prefix);
	EXPECT_EQ(excessive.diagnostic_prefix->operations.size(), max_operations);
	EXPECT_STREQ(excessive.error->reason, "Neo queue operation limit exceeded");
}

TEST(Agc, NeoAcquiresMeasuredGlobalDepthCacheControl) {
	std::array commands {
	    KYTY_PM4(8, Pm4::IT_ACQUIRE_MEM, 0), NeoQueue::GlobalDepthAcquireControl,
	    0xfffffffeu, 0xffu, 1u, 0u, 0x19u, 0u,
	};
	const auto accepted = NeoQueue::PlanGraphics(commands, nullptr);
	ASSERT_TRUE(accepted.plan.has_value());
	ASSERT_EQ(accepted.plan->operations.size(), 1u);
	const auto& barrier = std::get<NeoQueue::Barrier>(accepted.plan->operations.front().value);
	EXPECT_EQ(barrier.kind, NeoQueue::BarrierKind::AcquireMemory);
	EXPECT_EQ(barrier.address, 0x100u);
	EXPECT_EQ(barrier.size, 0xfffffffffe00ull);
	EXPECT_EQ(barrier.actions, 0u);

	commands[7] = 0x4000u;
	const auto unsupported_gcr = NeoQueue::PlanGraphics(commands, nullptr);
	EXPECT_FALSE(unsupported_gcr.plan.has_value());
	ASSERT_TRUE(unsupported_gcr.error);
	ASSERT_TRUE(unsupported_gcr.error->packet_payload);
	commands[7] = 0u;
	EXPECT_EQ(*unsupported_gcr.error->packet_payload,
	          (std::array {NeoQueue::GlobalDepthAcquireControl, 0xfffffffeu, 0xffu, 1u, 0u, 0x19u, 0x4000u}));
	commands[4] = 2u;
	EXPECT_FALSE(NeoQueue::PlanGraphics(commands, nullptr).plan.has_value());

	commands = {KYTY_PM4(8, Pm4::IT_ACQUIRE_MEM, 0), 0x80004000u, 0xffffffffu,
	            0xffu, 0u, 0u, 0x19u, 0u};
	const auto depth_destination = NeoQueue::PlanGraphics(commands, nullptr);
	ASSERT_TRUE(depth_destination.plan.has_value());
	const auto& depth_barrier =
	    std::get<NeoQueue::Barrier>(depth_destination.plan->operations.front().value);
	EXPECT_EQ(depth_barrier.address, 0u);
	EXPECT_EQ(depth_barrier.size, 0xffffffffff00ull);
	commands[5] = 1u;
	EXPECT_FALSE(NeoQueue::PlanGraphics(commands, nullptr).plan.has_value());

	commands = {KYTY_PM4(8, Pm4::IT_ACQUIRE_MEM, 0), 0x80000000u, 0u, 0u, 0u, 0u, 0x19u,
	            NeoQueue::GlobalShaderInvalidateActions};
	const auto shader = NeoQueue::PlanGraphics(commands, nullptr);
	ASSERT_TRUE(shader.plan.has_value());
	const auto& invalidate = std::get<NeoQueue::Barrier>(shader.plan->operations.front().value);
	EXPECT_EQ(invalidate.actions, NeoQueue::GlobalShaderInvalidateActions);
	EXPECT_EQ(invalidate.size, 0u);
	commands[2] = 1u;
	EXPECT_FALSE(NeoQueue::PlanGraphics(commands, nullptr).plan.has_value());
	commands[1] = 0u;
	EXPECT_FALSE(NeoQueue::PlanGraphics(commands, nullptr).plan.has_value());
	commands[2] = 0u;
	const auto me_shader = NeoQueue::PlanGraphics(commands, nullptr);
	ASSERT_TRUE(me_shader.plan);
	const auto& me_invalidate = std::get<NeoQueue::Barrier>(me_shader.plan->operations.front().value);
	EXPECT_EQ(me_invalidate.control, 0u);
	EXPECT_EQ(me_invalidate.actions, NeoQueue::GlobalShaderInvalidateActions);
	EXPECT_EQ(me_invalidate.address, 0u);
	EXPECT_EQ(me_invalidate.size, 0u);
	commands[7] |= 0x8000u;
	EXPECT_FALSE(NeoQueue::PlanGraphics(commands, nullptr).plan.has_value());

	for (const auto actions: {0x20380u, 0x81u}) {
		commands = {KYTY_PM4(8, Pm4::IT_ACQUIRE_MEM, 0), 0u, 0u, 0u, 0u, 0u, 0x19u, actions};
		const auto compute = NeoQueue::PlanGraphics(commands, nullptr);
		ASSERT_TRUE(compute.plan.has_value());
		const auto& compute_barrier = std::get<NeoQueue::Barrier>(compute.plan->operations.front().value);
		EXPECT_EQ(compute_barrier.actions, actions);
		EXPECT_EQ(compute_barrier.size, 0u);
		commands[4] = 1u;
		EXPECT_FALSE(NeoQueue::PlanGraphics(commands, nullptr).plan.has_value());
		commands[4] = 0u;
		commands[7] |= 0x8000u;
		EXPECT_FALSE(NeoQueue::PlanGraphics(commands, nullptr).plan.has_value());
	}
}

TEST(Agc, NeoAcquiresMeasuredGlobalCbDbDestinationStall) {
	constexpr std::array measured {
	    KYTY_PM4(8, Pm4::IT_ACQUIRE_MEM, 0), 0x00007fc0u, 0xfffffffeu, 0xffu, 1u, 0u, 0x19u, 0u,
	};
	const auto accepted = NeoQueue::PlanGraphics(measured, nullptr);
	ASSERT_TRUE(accepted.plan.has_value());
	ASSERT_EQ(accepted.plan->operations.size(), 1u);
	const auto& barrier = std::get<NeoQueue::Barrier>(accepted.plan->operations.front().value);
	EXPECT_EQ(barrier.kind, NeoQueue::BarrierKind::AcquireMemory);
	EXPECT_EQ(barrier.control, 0x00007fc0u);
	EXPECT_EQ(barrier.actions, 0u);
	EXPECT_EQ(barrier.address, 0x100u);
	EXPECT_EQ(barrier.size, 0xfffffffffe00ull);
	auto invalidation = measured;
	invalidation.back() = 0x320u;
	const auto graphics = NeoQueue::PlanGraphics(invalidation, nullptr);
	ASSERT_TRUE(graphics.plan);
	EXPECT_EQ(std::get<NeoQueue::Barrier>(graphics.plan->operations.front().value).actions, 0x320u);
	EXPECT_FALSE(NeoQueue::PlanCompute(invalidation, nullptr).plan);
	invalidation[4] = 2u;
	EXPECT_FALSE(NeoQueue::PlanGraphics(invalidation, nullptr).plan);

	for (const auto& [index, replacement] : std::array {
	         std::pair {1u, 0x80007fc0u}, std::pair {1u, 0x04007fc0u}, std::pair {1u, 0x00007f80u},
	         std::pair {2u, 0xffffffffu}, std::pair {3u, 0xfeu}, std::pair {4u, 2u},
	         std::pair {5u, 1u}, std::pair {6u, 0x18u}, std::pair {7u, 0x8000u},
	     }) {
		auto invalid = measured;
		invalid[index] = replacement;
		EXPECT_FALSE(NeoQueue::PlanGraphics(invalid, nullptr).plan) << index;
	}
}

TEST(Agc, NeoAcquiresMeasuredHdrColorOnTheMicroEngine) {
	// Archived frame 1126, child 0x104c6a0840, label fence +0xc and HDR acquire +0x2a.
	constexpr std::array commands {
	    0xc0064900u, 0x00000528u, 0x20010000u, 0x55c002e0u, 0x10u, 0x100u, 0u, 0u,
	    0xc0027904u, 0x342u, 0xc8010010u, 0x55c002e0u,
	    0xc0053c00u, 0x13u, 0x55c002e0u, 0x10u, 0x100u, 0xffffffffu, 0x19u,
	    0xc0017904u, 0x342u, 0xc8000000u,
	    0xc0065800u, 0x80000000u, 0u, 0u, 0u, 0u, 0x19u, 0x20380u,
	    0xc0065800u, 0x02000000u, 0x1cc00u, 0u, 0x105c6600u, 0u, 0x19u, 0u,
	};
	const auto result = NeoQueue::PlanGraphics(commands, nullptr, 0x104c6a0870ull);
	ASSERT_TRUE(result.plan);
	ASSERT_EQ(result.plan->operations.size(), 4u);
	const auto& release = std::get<NeoQueue::Release>(result.plan->operations[0].value);
	const auto& wait = std::get<NeoQueue::Wait>(result.plan->operations[1].value);
	EXPECT_EQ(release.barrier.address, wait.address);
	EXPECT_EQ(release.value, wait.reference);
	EXPECT_EQ(wait.comparison, NeoQueue::WaitComparison::Equal);
	EXPECT_FALSE(NeoQueue::WaitSatisfied(wait, 0xffu));
	EXPECT_TRUE(NeoQueue::WaitSatisfied(wait, 0x100u));
	EXPECT_FALSE(NeoQueue::EndsWithOffscreenFence(*result.plan));

	const auto& operation = result.plan->operations.back();
	const auto& acquire = std::get<NeoQueue::Barrier>(operation.value);
	EXPECT_EQ(operation.location.dword_offset, 0x1eu);
	EXPECT_EQ(acquire.kind, NeoQueue::BarrierKind::AcquireMemory);
	EXPECT_EQ(acquire.control, 0x02000000u);
	EXPECT_EQ(acquire.actions, 0u);
	EXPECT_EQ(acquire.address, 0x105c660000ull);
	EXPECT_EQ(acquire.size, 0x1cc0000u);

	const auto packet = std::span(commands).last<8>();
	EXPECT_FALSE(NeoQueue::PlanCompute(packet, nullptr).plan);
	for (const auto& [index, replacement]: std::array {
	         std::pair {1u, 0x02000040u}, std::pair {2u, 0x1cbffu}, std::pair {3u, 1u},
	         std::pair {4u, 0x105c6601u}, std::pair {6u, 0x18u}, std::pair {7u, 0x8000u},
	     }) {
		std::array<uint32_t, 8> invalid {};
		std::ranges::copy(packet, invalid.begin());
		invalid[index] = replacement;
		EXPECT_FALSE(NeoQueue::PlanGraphics(invalid, nullptr).plan) << index;
	}
	std::array<uint32_t, 8> invalid {};
	std::ranges::copy(packet, invalid.begin());
	invalid[4] = 0u;
	EXPECT_FALSE(NeoQueue::PlanGraphics(invalid, nullptr).plan);
	invalid[4] = 0xffff0000u;
	invalid[5] = 0xffu;
	EXPECT_FALSE(NeoQueue::PlanGraphics(invalid, nullptr).plan);
}

TEST(Agc, NeoConsumesMeasuredGraphicsDebugMarkers) {
	const std::array commands {
	    KYTY_PM4(5, Pm4::IT_NOP, Pm4::R_PUSH_MARKER), 0x61656c43u, 0x75532072u, 0x63616672u, 0x00007365u,
	    KYTY_PM4(2, Pm4::IT_EVENT_WRITE, 0), 0x410u,
	    KYTY_PM4(2, Pm4::IT_NOP, Pm4::R_POP_MARKER), 0u,
	};
	const auto accepted = NeoQueue::PlanGraphics(commands, nullptr);
	ASSERT_TRUE(accepted.plan);
	ASSERT_EQ(accepted.plan->operations.size(), 1u);
	EXPECT_EQ(accepted.plan->operations.front().location.dword_offset, 5u);
	EXPECT_EQ(std::get<NeoQueue::Barrier>(accepted.plan->operations.front().value).control, 0x410u);
	EXPECT_TRUE(NeoQueue::PlanGraphics(std::array {KYTY_PM4(2, Pm4::IT_NOP, Pm4::R_PUSH_MARKER), 0u}, nullptr).plan);
	EXPECT_FALSE(NeoQueue::PlanCompute(commands, nullptr).plan);
	for (const auto& [index, replacement] : std::array {
	         std::pair {0u, KYTY_PM4(5, Pm4::IT_NOP, Pm4::R_CONTEXT_STATE)},
	         std::pair {1u, 0u}, std::pair {4u, 0x09730065u}, std::pair {4u, 0x64636261u},
	         std::pair {7u, KYTY_PM4(3, Pm4::IT_NOP, Pm4::R_POP_MARKER)}, std::pair {8u, 1u},
	     }) {
		auto invalid = commands;
		invalid[index] = replacement;
		EXPECT_FALSE(NeoQueue::PlanGraphics(invalid, nullptr).plan) << index;
	}
}

TEST(Agc, NeoRetiresMeasuredLocalPm4CompletionLabel) {
	constexpr uint64_t root = 0x306f690368ull;
	constexpr uint32_t low = 0x6f690370u;
	constexpr uint32_t high = 0x30u;
	constexpr uint64_t address = 0x306f690370ull;
	constexpr std::array commands {
	    0xc0081000u, 0u, 0x80000000u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
	    0xc0033700u, 0x00100200u, low, high, 0u,
	    0xc0064900u, 0x0000052du, 0x20010000u, low, high, 1u, 0u, 0u,
	    0xc0027904u, 0x342u, 0xc8010030u, low,
	    0xc0053c00u, 0x13u, low, high, 1u, UINT32_MAX, 0x19u,
	    0xc0017904u, 0x342u, 0xc8000000u,
	};
	const auto check_word = [](uint64_t addr, uint64_t bytes, bool) { return addr == address && bytes == 4u; };
	const auto accepted = NeoQueue::PlanGraphics(commands, nullptr, root, check_word);
	ASSERT_TRUE(accepted.plan);
	ASSERT_EQ(accepted.snapshots.size(), 1u);
	ASSERT_EQ(accepted.plan->operations.size(), 3u);
	for (size_t i = 0; i < 2; ++i) {
		const auto& operation = accepted.plan->operations[i];
		const auto& write = std::get<NeoQueue::Release>(operation.value);
		EXPECT_EQ(operation.location.dword_offset, i == 0 ? 10u : 15u);
		EXPECT_EQ(write.barrier.kind, i == 0 ? NeoQueue::BarrierKind::WriteData : NeoQueue::BarrierKind::ReleaseMemory);
		EXPECT_EQ(write.barrier.address, address);
		EXPECT_EQ(write.data, NeoQueue::ReleaseData::Immediate32);
		EXPECT_EQ(write.value, i);
		ASSERT_TRUE(write.local_pm4_root);
		EXPECT_EQ(write.local_pm4_root->address, root);
		EXPECT_EQ(write.local_pm4_root->bytes, commands.size() * sizeof(uint32_t));
	}
	EXPECT_EQ(std::get<NeoQueue::Wait>(accepted.plan->operations.back().value).address, address);
	static uint32_t label;
	label = 7u;
	const NeoQueue::Callbacks callbacks {
	    .barrier = [](void*, const NeoQueue::Barrier& barrier) {
		    EXPECT_EQ(label, barrier.kind == NeoQueue::BarrierKind::WriteData ? 7u : 0u);
		    return true;
	    },
	    .read_word = [](uint64_t addr, void* value, uint64_t bytes) {
		    EXPECT_EQ(label, 1u);
		    if (addr != address || bytes != 4u) {
			    return false;
		    }
		    std::memcpy(value, &label, bytes);
		    return true;
	    },
	    .store_word = [](uint64_t addr, const void* value, uint64_t bytes) {
		    if (addr != address || bytes != 4u) {
			    return false;
		    }
		    std::memcpy(&label, value, bytes);
		    return true;
	    },
	};
	size_t cursor = 0;
	EXPECT_EQ(NeoQueue::RunGraphics(*accepted.plan, cursor, callbacks).state, NeoQueue::Step::Complete);
	EXPECT_EQ(cursor, 3u);
	EXPECT_EQ(label, 1u);

	// The second live label uses the first NOP payload DWORD. Other positions stay rejected.
	for (const auto offset : {4u, 12u}) {
		auto relocated = commands;
		for (const auto index : {12u, 18u, 26u, 29u}) {
			relocated[index] = static_cast<uint32_t>(root) + offset;
		}
		EXPECT_EQ(NeoQueue::PlanGraphics(relocated, nullptr, root).plan.has_value(), offset == 4u);
	}
	for (const auto& [index, replacement] : std::array {
	         std::pair {11u, 0x00000200u}, std::pair {14u, 1u}, std::pair {17u, 0x20020000u},
	         std::pair {18u, low + 4u}, std::pair {31u, 2u}, std::pair {32u, 0xffffu},
	     }) {
		auto invalid = commands;
		invalid[index] = replacement;
		const auto rejected = NeoQueue::PlanGraphics(invalid, nullptr, root);
		ASSERT_TRUE(rejected.error);
		EXPECT_EQ(rejected.error->location.dword_offset, 10u) << index;
	}
	EXPECT_FALSE(NeoQueue::PlanGraphics(commands, nullptr, root, [](uint64_t, uint64_t, bool write) { return !write; }).plan);
	NeoQueue::ResumablePlanner resumable;
	EXPECT_FALSE(resumable.Begin(commands, nullptr, root).complete);

	// Reinterpreting even the inert payload through a separate IB keeps it protected.
	std::vector aliased(commands.begin(), commands.end());
	aliased.insert(aliased.end(), {KYTY_PM4(4, Pm4::IT_INDIRECT_BUFFER, 0), low, high, 1u});
	const auto rejected = NeoQueue::PlanGraphics(aliased, [](uint64_t addr, void* destination, uint64_t bytes) {
		if (addr != address || bytes != 4u) {
			return false;
		}
		constexpr uint32_t nop = 0x80000000u;
		std::memcpy(destination, &nop, sizeof(nop));
		return true;
	}, root);
	ASSERT_TRUE(rejected.error);
	EXPECT_STREQ(rejected.error->reason, "local PM4 label overlaps a nested command or register snapshot");
	EXPECT_EQ(rejected.error->referenced_guest_va, address);
}

TEST(Agc, NeoReportsUnrecognizedReleasePayloadFromNestedSnapshot) {
	constexpr uint64_t child_address = 0x2000;
	constexpr std::array payload {0x00000529u, 0x20010000u, 0x3000u, 0u, 7u, 0u, 0u};
	static std::array child {
	    KYTY_PM4(2, Pm4::IT_EVENT_WRITE, 0), 0x2eu,
	    KYTY_PM4(2, Pm4::IT_EVENT_WRITE, 0), 0x2cu,
	    KYTY_PM4(8, Pm4::IT_RELEASE_MEM, 0), 0u, 0u, 0u, 0u, 0u, 0u, 0u,
	};
	std::ranges::copy(payload, child.begin() + 5);
	constexpr std::array root {
	    KYTY_PM4(4, Pm4::IT_INDIRECT_BUFFER, 0), static_cast<uint32_t>(child_address), 0u,
	    static_cast<uint32_t>(child.size()),
	};
	const auto read = [](uint64_t address, void* output, uint64_t bytes) {
		if (address != child_address || bytes != sizeof(child)) {
			return false;
		}
		std::memcpy(output, child.data(), bytes);
		return true;
	};
	const auto rejected = NeoQueue::PlanGraphics(root, read, 0x1000u);
	EXPECT_FALSE(rejected.plan);
	ASSERT_TRUE(rejected.diagnostic_prefix);
	EXPECT_EQ(rejected.diagnostic_prefix->operations.size(), 2u);
	ASSERT_TRUE(rejected.error);
	EXPECT_EQ(rejected.error->location.buffer_guest_va, child_address);
	EXPECT_EQ(rejected.error->location.dword_offset, 4u);
	EXPECT_STREQ(rejected.error->reason, "unsupported RELEASE_MEM event actions");
	ASSERT_TRUE(rejected.error->packet_payload);
	child[5] = 0u;
	EXPECT_EQ(*rejected.error->packet_payload, payload);
}

TEST(Agc, NeoFlushesRenderCachesBeforeInterruptingForMeasuredRelease) {
	static constexpr uint64_t label_address = 0x1040232e00ull;
	static constexpr uint64_t old_value = 0x7abc0123456789efull;
	constexpr std::array measured {
	    KYTY_PM4(8, Pm4::IT_RELEASE_MEM, 0), 0x0630e514u, 0x42010000u,
	    static_cast<uint32_t>(label_address), static_cast<uint32_t>(label_address >> 32), 2u, 0u, 0u,
	};
	const auto plan = NeoQueue::PlanGraphics(measured, nullptr);
	ASSERT_TRUE(plan.plan);
	ASSERT_EQ(plan.plan->operations.size(), 1u);
	const auto& release = std::get<NeoQueue::Release>(plan.plan->operations.front().value);
	EXPECT_EQ(release.data, NeoQueue::ReleaseData::Immediate64);
	EXPECT_EQ(release.barrier.control, 0x0630e514u);
	EXPECT_NE(release.barrier.control & (1u << 21u), 0u);
	EXPECT_EQ(release.barrier.actions, 0x42010000u);
	EXPECT_EQ(release.value, 2u);
	EXPECT_EQ(release.interrupt_context, std::optional {0u});
	EXPECT_FALSE(NeoQueue::EndsWithOffscreenFence(*plan.plan));

	static uint64_t label;
	label = old_value;
	bool published = false;
	NeoQueue::Callbacks callbacks {
	    .user = &published,
	    .barrier = [](void* user, const NeoQueue::Barrier& barrier) {
	        EXPECT_EQ(label, old_value);
	        EXPECT_EQ(barrier.kind, NeoQueue::BarrierKind::ReleaseMemory);
	        EXPECT_EQ(barrier.address, label_address);
	        EXPECT_EQ(barrier.size, sizeof(label));
	        *static_cast<bool*>(user) = true;
	        return true;
	    },
	    .store_word = [](uint64_t address, const void* data, uint64_t bytes) {
	        if (address != label_address || bytes != sizeof(label)) {
	            return false;
	        }
	        std::memcpy(&label, data, bytes);
	        return true;
	    },
	};
	size_t cursor = 0u;
	EXPECT_EQ(NeoQueue::RunGraphics(*plan.plan, cursor, callbacks).state, NeoQueue::Step::Error);
	EXPECT_EQ(cursor, 0u);
	EXPECT_FALSE(published);
	EXPECT_EQ(label, old_value);
	callbacks.interrupt = [](void* user, uint32_t event, uint32_t context) {
		EXPECT_TRUE(*static_cast<bool*>(user));
		EXPECT_EQ(label, 2u);
		EXPECT_EQ(event, 0u);
		EXPECT_EQ(context, 0u);
		return true;
	};
	EXPECT_EQ(NeoQueue::RunGraphics(*plan.plan, cursor, callbacks).state, NeoQueue::Step::Complete);
	EXPECT_EQ(cursor, 1u);

	for (const auto& [index, replacement] : std::array {
	         std::pair {2u, 0x22010000u}, std::pair {2u, 0x40010000u},
	         std::pair {3u, static_cast<uint32_t>(label_address + 4u)}, std::pair {7u, 1u},
	     }) {
		auto invalid = measured;
		invalid[index] = replacement;
		EXPECT_FALSE(NeoQueue::PlanGraphics(invalid, nullptr).plan) << index;
	}
}

TEST(Agc, NeoDeliversGraphicsEopOnlyToTheRegisteredFilter) {
	using namespace Libs::LibKernel;
	using namespace Libs::LibKernel::EventQueue;
	constexpr int ace_event = 0x20;
	Config::Initialize();
	struct TestResources {
		KernelEqueue eq = KERNEL_EQUEUE_INVALID;
		~TestResources() {
			if (eq != KERNEL_EQUEUE_INVALID) {
				KernelDeleteEqueue(eq);
			}
			Config::Shutdown();
		}
	} resources;
	Config::ConfigOptions options;
	options.renderer_backend = Config::RendererBackend::Neo;
	Config::Load(options);
	const auto& eq = resources.eq;
	ASSERT_EQ(KernelCreateEqueue(&resources.eq, "neo-graphics-eop"), 0);
	int userdata = 1;
	int ace_userdata = 2;
	ASSERT_EQ(AgcDriver::AgcDriverAddEqEvent(eq, 0, &userdata), 0);
	ASSERT_EQ(AgcDriver::AgcDriverAddEqEvent(eq, ace_event, &ace_userdata), 0);
	ASSERT_EQ(KernelAddUserEventEdge(eq, 0), 0);
	EXPECT_FALSE(AgcDriver::TriggerNeoGraphicsEop(ace_event, 0));
	EXPECT_FALSE(AgcDriver::TriggerNeoGraphicsEop(0, 1));
	EXPECT_TRUE(AgcDriver::TriggerNeoGraphicsEop(0, 0));

	std::array<KernelEvent, 2> events;
	KernelUseconds poll = 0;
	int received = 0;
	ASSERT_EQ(KernelWaitEqueue(eq, events.data(), 2, &received, &poll), 0);
	ASSERT_EQ(received, 1);
	EXPECT_EQ(events[0].filter, KERNEL_EVFILT_GRAPHICS);
	EXPECT_EQ(events[0].ident, 0u);
	EXPECT_EQ(events[0].udata, &userdata);
	EXPECT_EQ(AgcDriver::AgcDriverGetEqContextId(&events[0]), 0u);
	EXPECT_EQ(AgcDriver::AgcDriverGetEqEventType(&events[0]), 0);

	// Exercise the ACE subscription with an explicit kernel event. The Neo emitter above
	// remains graphics-only and leaves the ACE and user registrations pending.
	auto* const ace_data = reinterpret_cast<void*>(static_cast<uintptr_t>(ace_event));
	ASSERT_EQ(KernelTriggerEvent(eq, ace_event, KERNEL_EVFILT_GRAPHICS, ace_data), 0);
	ASSERT_EQ(KernelWaitEqueue(eq, events.data(), 2, &received, &poll), 0);
	ASSERT_EQ(received, 1);
	EXPECT_EQ(events[0].filter, KERNEL_EVFILT_GRAPHICS);
	EXPECT_EQ(events[0].ident, static_cast<uintptr_t>(ace_event));
	EXPECT_EQ(events[0].udata, &ace_userdata);
	EXPECT_EQ(AgcDriver::AgcDriverGetEqContextId(&events[0]), 0u);
	EXPECT_EQ(AgcDriver::AgcDriverGetEqEventType(&events[0]), ace_event);
	ASSERT_EQ(AgcDriver::AgcDriverDeleteEqEvent(eq, ace_event), 0);
	EXPECT_EQ(KernelTriggerEvent(eq, ace_event, KERNEL_EVFILT_GRAPHICS, ace_data), KERNEL_ERROR_ENOENT);

	ASSERT_EQ(AgcDriver::AgcDriverDeleteEqEvent(eq, 0), 0);
	EXPECT_TRUE(AgcDriver::TriggerNeoGraphicsEop(0, 0));
	EXPECT_EQ(KernelWaitEqueue(eq, events.data(), 2, &received, &poll), KERNEL_ERROR_ETIMEDOUT);
	ASSERT_EQ(KernelTriggerUserEventForAll(0, &userdata), 0);
	ASSERT_EQ(KernelWaitEqueue(eq, events.data(), 2, &received, &poll), 0);
	ASSERT_EQ(received, 1);
	EXPECT_EQ(events[0].filter, KERNEL_EVFILT_USER);
}

TEST(Agc, NeoOrdersMeasuredDmaCopyBetweenGuestReleases) {
	struct State {
		std::array<uint32_t, 17> input {};
		std::array<uint32_t, 17> output {};
		uint32_t                completion = 0;
	} state;
	state.input.back() = 0xaabbccdd;
	const auto source      = reinterpret_cast<uint64_t>(state.input.data());
	const auto destination = reinterpret_cast<uint64_t>(state.output.data());
	const auto completion  = reinterpret_cast<uint64_t>(&state.completion);
	const auto low         = [](uint64_t address) { return static_cast<uint32_t>(address); };
	const auto high        = [](uint64_t address) { return static_cast<uint32_t>(address >> 32u); };
	std::array commands {
	    KYTY_PM4(8, Pm4::IT_RELEASE_MEM, 0), 0x06000528u, 0x20010000u, low(source),
	    high(source), 0x42u, 0u, 0u,
	    KYTY_PM4(7, Pm4::IT_DMA_DATA, 0), 0xe0302000u, low(source), high(source),
	    low(destination), high(destination), 0x40000044u,
	    KYTY_PM4(8, Pm4::IT_RELEASE_MEM, 0), NeoQueue::RenderCacheReleaseControl, 0x20010000u,
	    low(completion), high(completion), 1u, 0u, 0u,
	};
	const auto plan = NeoQueue::PlanGraphics(commands, nullptr, 0x2000);
	ASSERT_TRUE(plan.plan.has_value());
	ASSERT_EQ(plan.plan->operations.size(), 3u);
	EXPECT_EQ(state.input.front(), 0u);
	EXPECT_EQ(state.output.front(), 0u);
	EXPECT_EQ(state.completion, 0u);

	const NeoQueue::Callbacks callbacks {
	    .user = &state,
	    .barrier = [](void* user, const NeoQueue::Barrier& release) {
		    const auto& observed = *static_cast<State*>(user);
		    if (release.address == reinterpret_cast<uint64_t>(&observed.completion)) {
			    return release.control == NeoQueue::RenderCacheReleaseControl &&
			           observed.output == observed.input && observed.output.front() == 0x42u &&
			           observed.completion == 0u;
		    }
		    return true;
	    },
	    .store_word = [](uint64_t address, const void* data, uint64_t bytes) {
		    std::memcpy(reinterpret_cast<void*>(address), data, bytes);
		    return true;
	    },
	    .dma_copy = [](void* user, const NeoQueue::DmaCopy& copy) {
		    auto& data = *static_cast<State*>(user);
		    if (copy.source != reinterpret_cast<uint64_t>(data.input.data()) ||
		        copy.destination != reinterpret_cast<uint64_t>(data.output.data()) ||
		        copy.bytes != sizeof(data.input) || data.input.front() != 0x42u) {
			    return false;
		    }
		    data.output = data.input;
		    return true;
	    },
	};
	size_t cursor = 0;
	EXPECT_EQ(NeoQueue::RunGraphics(*plan.plan, cursor, callbacks).state, NeoQueue::Step::Complete);
	EXPECT_EQ(cursor, 3u);
	EXPECT_EQ(state.output, state.input);
	EXPECT_EQ(state.completion, 1u);

	commands[12] = 0x2000u;
	commands[13] = 0;
	const auto alias = NeoQueue::PlanGraphics(commands, nullptr, 0x2000);
	EXPECT_FALSE(alias.plan.has_value());
	ASSERT_TRUE(alias.error.has_value());
	EXPECT_STREQ(alias.error->reason, "DMA destination overlaps a PM4 snapshot");
}

TEST(Agc, NeoDmaUsesThePacketByteCount) {
	std::array commands {
	    KYTY_PM4(7, Pm4::IT_DMA_DATA, 0), 0xe0302000u, 0x100000u, 0u,
	    0x200000u, 0u, 0x40040000u,
	};
	const auto planned = NeoQueue::PlanGraphics(commands, nullptr, 0x2000);
	ASSERT_TRUE(planned.plan);
	ASSERT_EQ(planned.plan->operations.size(), 1u);
	const auto& dma = std::get<NeoQueue::DmaCopy>(planned.plan->operations.front().value);
	EXPECT_EQ(dma.bytes, 0x40000u);
	commands[4] = 0x110000u;
	const auto overlap = NeoQueue::PlanGraphics(commands, nullptr, 0x2000);
	ASSERT_TRUE(overlap.error);
	EXPECT_STREQ(overlap.error->reason, "invalid or overlapping DMA_DATA ranges");
}

// A command buffer over a fixed packet array, laid out as titles pass it.
template <size_t N>
struct Packet {
	struct Layout {
		uint32_t* bottom;
		uint32_t* top;
		uint32_t* cursor_up;
		uint32_t* cursor_down;
		void*     callback;
		void*     user_data;
		uint32_t  reserved_dw;
	};

	Agc::CommandBuffer* Buf() { return reinterpret_cast<Agc::CommandBuffer*>(&layout); }

	std::array<uint32_t, N> dw {};
	Layout layout {dw.data(), dw.data() + N, dw.data(), dw.data() + N};
};

TEST(Agc, AcquireMemWritesBackInvalidatedGl2) {
	for (const auto [gcr, expected]: {std::pair {0x4123u, 0xc123u}, std::pair {0x0123u, 0x0123u}}) {
		Packet<8> dcb;
		Agc::AgcDcbAcquireMem(dcb.Buf(), 0, 0, gcr, nullptr, 0, 0);
		EXPECT_EQ(dcb.dw[7], expected);
	}
}

TEST(Agc, AcquireMemSetEnginePatchesOnlyEngineBit) {
	Loader::SymbolDatabase symbols;
	Libs::InitAgcDriver_1(&symbols);
	const auto* symbol = symbols.Find({"W0WEyog0f74", "Agc", "Agc", Loader::SymbolType::Func});
	ASSERT_NE(symbol, nullptr);
	using SetEngine = int(KYTY_SYSV_ABI*)(uint32_t*, uint8_t);
	const auto set_engine = reinterpret_cast<SetEngine>(symbol->vaddr);

	Packet<8> dcb;
	auto* cmd = Agc::AgcDcbAcquireMem(dcb.Buf(), 1, 0x40u, 0x100u, nullptr, 0, 400);
	auto expected = dcb.dw;
	for (uint8_t engine: {0, 1}) {
		expected[1] = 0x40u | (uint32_t{engine} << 31u);
		EXPECT_EQ(set_engine(cmd, engine), 0);
		EXPECT_EQ(dcb.dw, expected);
	}
	expected[0] = cmd[0] = 0xc0005900u; // REWIND
	EXPECT_EQ(set_engine(cmd, 0), static_cast<int>(0x8a6c000cu));
	EXPECT_EQ(dcb.dw, expected);
}

TEST(Agc, FixedPacketSizeExportsReturnBytes) {
	Loader::SymbolDatabase symbols;
	Libs::InitAgcDriver_1(&symbols);
	using GetSize = uint64_t(KYTY_SYSV_ABI*)();
	for (const auto [nid, bytes]: {std::pair {"da1Sm8-QDoU", 36u}, std::pair {"oz6zQq1JwCE", 36u},
	                               std::pair {"Y-5vneiBtzk", 8u}, std::pair {"0ZOG0jc9nRg", 8u},
	                               std::pair {"QIXCsbipds0", 8u}, std::pair {"+u6dKSLWM2o", 8u}}) {
		const auto* symbol = symbols.Find({nid, "Agc", "Agc", Loader::SymbolType::Func});
		ASSERT_NE(symbol, nullptr) << nid;
		EXPECT_EQ(reinterpret_cast<GetSize>(symbol->vaddr)(), bytes) << nid;
	}
}

TEST(Agc, AcquireMemDbFlushIsGlobal) {
	const auto* base = reinterpret_cast<const volatile void*>(0x12345600);
	for (const auto [gcr, expected]: {std::pair {0x910au, 0x8101u}, std::pair {0x500bu, 0xc001u},
	                                  std::pair {0x1108u, 0x0100u}}) {
		Packet<8> dcb;
		Agc::AgcDcbAcquireMem(dcb.Buf(), 1, 0x04000040u, gcr, base, 0x100, 400);
		EXPECT_EQ(dcb.dw, (std::array<uint32_t, 8> {0xc0065800u, 0x84004040u, 0xfffffffeu, 0xffu, 1u,
		                                            0u, 0x19u, expected}));
	}
}

TEST(Agc, SetIndexCountWritesZeroAsOne) {
	for (const auto [count, expected]: {std::pair {0u, 1u}, std::pair {5u, 5u}}) {
		Packet<2> dcb;
		Agc::AgcDcbSetIndexCount(dcb.Buf(), count);
		EXPECT_EQ(dcb.dw, (std::array<uint32_t, 2> {0xc0001300u, expected}));
	}
}

TEST(Agc, CondExecWritesAnyArguments) {
	Packet<5> null_large;
	EXPECT_EQ(Agc::AgcDcbCondExec(null_large.Buf(), nullptr, 0x4005u), null_large.dw.data());
	EXPECT_EQ(null_large.dw, (std::array<uint32_t, 5> {0xc0032200u, 0u, 0u, 0u, 5u}));
	Packet<5> unaligned;
	Agc::AgcDcbCondExec(unaligned.Buf(), reinterpret_cast<const volatile uint32_t*>(0x1234561002ull), 7u);
	EXPECT_EQ(unaligned.dw, (std::array<uint32_t, 5> {0xc0032200u, 0x34561000u, 0x12u, 0u, 7u}));
}

TEST(Agc, CondExecPatchesWrapWithoutArgumentChecks) {
	std::array<uint32_t, 5> cmd {0xc0032200u, ~0u, ~0u, 0u, 0xffffc000u};
	const auto at = [&cmd](uintptr_t dwords) {
		return reinterpret_cast<const volatile uint32_t*>(reinterpret_cast<uintptr_t>(cmd.data()) + dwords * 4u);
	};
	const auto*    unaligned = reinterpret_cast<const volatile uint32_t*>(0x1234561002ull);
	constexpr auto invalid   = static_cast<int>(0x8a6c000cu);
	EXPECT_EQ(Agc::AgcCondExecPatchSetEnd(cmd.data(), at(3)), 0);
	EXPECT_EQ(cmd[4], 0xffffc000u | 0x3ffeu);
	EXPECT_EQ(Agc::AgcCondExecPatchSetEnd(cmd.data(), at(5 + 0x4001)), 0);
	EXPECT_EQ(cmd[4], 0xffffc000u | 1u);
	EXPECT_EQ(Agc::AgcCondExecPatchSetCommandAddress(cmd.data(), nullptr), 0);
	EXPECT_EQ((std::array {cmd[1], cmd[2]}), (std::array {3u, 0u}));
	EXPECT_EQ(Agc::AgcCondExecPatchSetCommandAddress(cmd.data(), unaligned), 0);
	EXPECT_EQ((std::array {cmd[1], cmd[2]}), (std::array {0x34561003u, 0x12u}));

	cmd[0] = 0xc0031000u;
	EXPECT_EQ(Agc::AgcCondExecPatchSetEnd(cmd.data(), at(9)), invalid);
	EXPECT_EQ(Agc::AgcCondExecPatchSetCommandAddress(cmd.data(), at(9)), invalid);
	EXPECT_EQ(cmd, (std::array<uint32_t, 5> {0xc0031000u, 0x34561003u, 0x12u, 0u, 0xffffc001u}));
}

TEST(Agc, EqAccessorsDecodeEventData) {
	const Libs::LibKernel::EventQueue::KernelEvent ev {
	    .filter = Libs::LibKernel::EventQueue::KERNEL_EVFILT_GRAPHICS, .data = 0x7654321ll << 16 | 0x21};
	EXPECT_EQ(AgcDriver::AgcDriverGetEqEventType(&ev), 0x43210021);
	EXPECT_EQ(AgcDriver::AgcDriverGetEqContextId(&ev), 0x7654321u);
}

TEST(Agc, BranchLeavesNullTargetSlotsZero) {
	const auto* then_target = reinterpret_cast<const volatile uint32_t*>(0x1234567898ull);
	Packet<14> dcb;
	Agc::AgcCbBranch(dcb.Buf(), 1, 3, nullptr, 0, 0, 1, then_target, 0x10u, 2, nullptr, 0x20u);
	EXPECT_EQ(dcb.dw, (std::array<uint32_t, 14> {0xc00c3f00u, 0x301u, 0u, 0u, 0u, 0u, 0u, 0u,
	                                             0x34567898u, 0x12u, 0x10000010u, 0u, 0u, 0u}));
}

TEST(Agc, DebugRaiseExceptionFails) {
	EXPECT_EQ(Agc::AgcDebugRaiseException(0), static_cast<int>(0x8a6d0003u));
}

TEST(Agc, AgrSubmitFailsWithoutSubmitting) {
	EXPECT_EQ(AgcDriver::AgcDriverAgrSubmit(), static_cast<int>(0x8a6d0003u));
	Loader::SymbolDatabase symbols;
	Libs::InitAgcDriver_1(&symbols);
	for (const char* nid: {"AhGvpITrf4M", "+T8Xo6LtFJI"}) {
		const auto* func = symbols.FindByNid(nid, Loader::SymbolType::Func);
		ASSERT_NE(func, nullptr);
		EXPECT_EQ(func->vaddr, reinterpret_cast<uint64_t>(&AgcDriver::AgcDriverAgrSubmit));
	}
}

TEST(Agc, EmptyMultiSubmitsFail) {
	constexpr auto empty = static_cast<int>(0x8a6d0109u);
	EXPECT_EQ(AgcDriver::AgcDriverSubmitMultiDcbs(nullptr, nullptr, 0), empty);
	EXPECT_EQ(AgcDriver::AgcDriverSubmitMultiCommandBuffers(nullptr, nullptr, nullptr, 0), empty);
	EXPECT_EQ(AgcDriver::AgcDriverSubmitMultiAcbs(0, nullptr, nullptr, 0), empty);
}

TEST(Agc, RegisterWorkloadStreamChecksRegistrationFirst) {
	EXPECT_EQ(Agc::AgcDriverRegisterWorkloadStream(5, "x"), 0);
	EXPECT_EQ(Agc::AgcDriverRegisterWorkloadStream(5, nullptr), static_cast<int>(0x8a6c0033u));
	EXPECT_EQ(Agc::AgcDriverRegisterWorkloadStream(6, nullptr), static_cast<int>(0x8a6c0035u));
}

TEST(Agc, IndexedMultiDrawsAreTagged) {
	Packet<15> instanced;
	EXPECT_EQ(Agc::AgcDcbDrawIndexMultiInstanced(instanced.Buf(), 2, reinterpret_cast<const volatile void*>(0x1000),
	                                              reinterpret_cast<const volatile void*>(0x2000), 0, 0),
	          instanced.dw.data());
	EXPECT_EQ(instanced.dw, (std::array<uint32_t, 15> {0xc0017904u, 0x342u, 0xc6000006u, 0xc0073a00u, 2u, 0x1000u, 0u,
	                                                   1u, 0x2000u, 0u, 0u, 0x80u, 0xc0017904u, 0x342u, 0xc6000000u}));
	EXPECT_EQ(Agc::AgcDcbDrawIndexMultiInstancedGetSize(), 60u);
	EXPECT_TRUE(Agc::AgcIsInternalDataPacket(instanced.dw[0], &instanced.dw[1]));

	Packet<16> indirect;
	EXPECT_EQ(Agc::AgcDcbDrawIndexIndirectMulti(indirect.Buf(), 0x10u, 1, 2, nullptr, 0x20u, 0), indirect.dw.data());
	const auto& dw = indirect.dw;
	EXPECT_EQ((std::array {dw[0], dw[1], dw[2], dw[3], dw[13], dw[14], dw[15]}),
	          (std::array<uint32_t, 7> {0xc0017904u, 0x342u, 0xc6000005u, 0xc0083800u, 0xc0017904u, 0x342u, 0xc6000000u}));
	EXPECT_TRUE(Agc::AgcIsInternalDataPacket(dw[0], &dw[1]));
}

TEST(Agc, JumpPatchSetTargetKeepsLowBitsAndWritesHighDword) {
	std::array<uint32_t, 4> jump {0xc0023f00u, 3u, 0xffff0000u, 0x12300000u};
	EXPECT_EQ(Agc::AgcJumpPatchSetTarget(jump.data(), reinterpret_cast<const volatile uint32_t*>(0x123456789abcull),
	                                      0x10u),
	          0);
	EXPECT_EQ(jump, (std::array<uint32_t, 4> {0xc0023f00u, 0x56789abfu, 0x1234u, 0x12300010u}));
}

TEST(Agc, AcbUserDataHasNoR) {
	uint64_t   label = 0;
	Packet<16> dcb;
	Packet<16> acb;
	Agc::AgcDcbWaitRegMem(dcb.Buf(), 1, 3, 0, 0, &label, 1, ~0ull, 400);
	Agc::AgcAcbWaitRegMem(acb.Buf(), 1, 3, 0, &label, 1, ~0ull, 400);
	EXPECT_EQ((std::array {dcb.dw[0], dcb.dw[13], acb.dw[0], acb.dw[13]}),
	          (std::array {0xc0027904u, 0xc0017904u, 0xc0027900u, 0xc0017900u}));
	dcb.dw[0] = acb.dw[0];
	dcb.dw[13] = acb.dw[13];
	EXPECT_EQ(acb.dw, dcb.dw);
	EXPECT_EQ(Agc::AgcWaitRegMemPatchReference(acb.dw.data(), 2), 0);

	Packet<11> semaphore;
	Agc::AgcAcbMemSemaphore(semaphore.Buf(), &label, 0, 0, 7);
	EXPECT_EQ((std::array {semaphore.dw[0], semaphore.dw[8]}), (std::array {0xc0027900u, 0xc0017900u}));
}

TEST(AgcDeathTest, DrawIndirectMultiNeedsABuffer) {
	EXPECT_DEATH(Agc::AgcDcbDrawIndirectMulti(nullptr, 0, 0, 0, nullptr, 0, 0), "");
}

} // namespace

int main(int argc, char** argv) {
	testing::InitGoogleTest(&argc, argv);
	return RUN_ALL_TESTS();
}
