#include "graphics/guest_gpu/neoGraphics.h"

#include <array>
#include <cstring>
#include <gtest/gtest.h>
#include <iterator>
#include <span>
#include <utility>
#include <vector>

namespace {
namespace Neo    = Libs::Graphics::NeoGraphics;
namespace NeoPm4 = Libs::Graphics::NeoPm4;
namespace Pm4    = Libs::Graphics::Pm4;

struct GuestBuffer {
	uint64_t                  address;
	std::span<const uint32_t> words;
};

std::span<const GuestBuffer> buffers;
std::vector<std::pair<uint64_t, uint64_t>> reads;

bool ReadGuest(uint64_t address, void* output, uint64_t size) {
	for (const auto& buffer: buffers) {
		if (buffer.address == address && buffer.words.size_bytes() == size) {
			std::memcpy(output, buffer.words.data(), buffer.words.size_bytes());
			return true;
		}
	}
	return false;
}

bool ReadGuestTail(uint64_t address, void* output, uint64_t size) {
	reads.emplace_back(address, size);
	for (const auto& buffer: buffers) {
		if (address < buffer.address) {
			continue;
		}
		const uint64_t offset = address - buffer.address;
		if (offset <= buffer.words.size_bytes() && size <= buffer.words.size_bytes() - offset) {
			const auto bytes = std::as_bytes(buffer.words).subspan(offset, size);
			std::memcpy(output, bytes.data(), bytes.size());
			return true;
		}
	}
	return false;
}

class NeoGraphicsPreflight: public testing::Test {
	void TearDown() override {
		buffers = {};
		reads.clear();
	}
};

TEST_F(NeoGraphicsPreflight, ResolvesNestedShaderAndColorRegisters) {
	constexpr uint32_t ib       = 0x2000;
	constexpr uint32_t sh       = 0x3000;
	constexpr uint32_t cx       = 0x4000;
	constexpr uint32_t uc       = 0x5000;
	constexpr uint32_t shader[] = {
	    Pm4::SPI_SHADER_PGM_LO_ES,    0x10,  Pm4::SPI_SHADER_PGM_RSRC1_GS, 0x100,
	    Pm4::SPI_SHADER_PGM_RSRC1_GS, 0x200, Pm4::SPI_SHADER_PGM_RSRC2_GS, 0x300};
	constexpr uint32_t context[] = {
	    Pm4::CB_COLOR0_BASE, 0x80, Pm4::CB_COLOR0_ATTRIB2,    (63u << 14u) | 31u,
	    Pm4::CB_TARGET_MASK, 0xf,  Pm4::VGT_SHADER_STAGES_EN, 0x2000};
	constexpr uint32_t uconfig[] = {Pm4::VGT_PRIMITIVE_TYPE, 4};
	constexpr uint32_t inner[]   = {
        KYTY_PM4(5, Pm4::IT_SET_SH_REG_INDIRECT, 0),
        sh,
        0,
        0x80000000u,
        4,
        KYTY_PM4(5, Pm4::IT_SET_CONTEXT_REG_INDIRECT, 0),
        cx,
        0,
        0x80000000u,
        4,
        KYTY_PM4(5, Pm4::IT_SET_UCONFIG_REG_INDIRECT, 0),
        uc,
        0,
        0x80000000u,
        1,
        KYTY_PM4(4, Pm4::IT_SET_SH_REG, 0),
        Pm4::SPI_SHADER_PGM_LO_PS,
        0x20,
        1,
        KYTY_PM4(2, Pm4::IT_NUM_INSTANCES, 0),
        2,
        KYTY_PM4(3, Pm4::IT_DRAW_INDEX_AUTO, 0),
        6,
        2,
    };
	const GuestBuffer memory[] = {{ib, inner}, {sh, shader}, {cx, context}, {uc, uconfig}};
	buffers                    = memory;
	constexpr uint32_t outer[] = {KYTY_PM4(4, Pm4::IT_INDIRECT_BUFFER, 0), ib, 0,
	                              (1u << 20u) | std::size(inner)};

	const auto preflight = Neo::Preflight(outer, ReadGuest, 0x1000);
	ASSERT_TRUE(preflight.draw);
	const auto& draw = *preflight.draw;
	EXPECT_EQ(draw.location.buffer_guest_va, ib);
	EXPECT_EQ(draw.location.dword_offset, 21u);
	EXPECT_EQ(draw.vertex_count, 6u);
	EXPECT_EQ(draw.instance_count, 2u);
	EXPECT_EQ(draw.primitive_type, 4u);
	EXPECT_EQ(draw.shader_stages, 0x2000u);
	EXPECT_EQ(draw.gs.program_guest_va, 0x1000u);
	EXPECT_EQ(draw.gs.rsrc1, 0x200u);
	EXPECT_EQ(draw.gs.rsrc2, 0x300u);
	ASSERT_GE(draw.shader.writes.size(), 2u);
	EXPECT_EQ(draw.shader.writes[1].value, 0x100u);
	EXPECT_EQ(draw.ps.program_guest_va, 0x10000002000ull);
	EXPECT_EQ(draw.color0.base_guest_va, 0x8000u);
	EXPECT_EQ(draw.color0.write_mask, 0xfu);
	EXPECT_EQ(draw.color0.width, 64u);
	EXPECT_EQ(draw.color0.height, 32u);
}

TEST_F(NeoGraphicsPreflight, CompactSnapshotsShareUnchangedPagesAndPreserveOverwrittenValues) {
	Neo::RegisterDecoder registers {Neo::RegisterDecoder::Storage::Compact};
	std::optional<NeoPm4::Error> error;
	NeoPm4::GuestReader reader(ReadGuest, error, 0);
	const auto set = [&](uint32_t opcode, uint32_t offset, uint32_t value) {
		const std::array body {offset, value};
		return registers.ReadRegisters({{0x1000, 0, KYTY_PM4(3, opcode, 0)}, body, {}}, reader);
	};
	const auto snapshot = [&] {
		const std::array body {3u, 2u};
		return registers.SnapshotDraw({{0x1000, 0, KYTY_PM4(3, Pm4::IT_DRAW_INDEX_AUTO, 0)},
		                               body, {}}, 1, reader);
	};
	constexpr auto shader = Pm4::SPI_SHADER_PGM_LO_ES;
	constexpr auto context = Pm4::CB_COLOR0_BASE;
	ASSERT_TRUE(set(Pm4::IT_SET_SH_REG, shader, 0x10));
	ASSERT_TRUE(set(Pm4::IT_SET_CONTEXT_REG, context, 0));
	const auto initial_bytes = registers.DrawSnapshotBytes();
	const auto first = snapshot();
	ASSERT_TRUE(first);
	EXPECT_EQ(first->context.Value(context), 0u);
	EXPECT_EQ(first->context.Value(context + 1), std::nullopt);
	EXPECT_TRUE(first->context.writes.empty());
	EXPECT_TRUE(first->shader.writes.empty());

	const auto shared_bytes = registers.DrawSnapshotBytes();
	EXPECT_LT(shared_bytes, initial_bytes);
	ASSERT_TRUE(set(Pm4::IT_SET_SH_REG, shader, 0x10));
	ASSERT_TRUE(set(Pm4::IT_SET_CONTEXT_REG, context | 0x40000000u, 0));
	EXPECT_EQ(registers.DrawSnapshotBytes(), shared_bytes);

	const uint32_t table[] = {shader | 0x20000000u, 0x20u, shader | 0x40000000u, 0x30u};
	const GuestBuffer memory[] = {{0x2000, table}};
	buffers = memory;
	const std::array indirect {0x2000u, 0u, 0x80000000u, 2u};
	ASSERT_TRUE(registers.ReadRegisters(
	    {{0x1000, 0, KYTY_PM4(5, Pm4::IT_SET_SH_REG_INDIRECT, 0)}, indirect, {}}, reader));
	const auto overwritten_bytes = registers.DrawSnapshotBytes();
	EXPECT_GT(overwritten_bytes, shared_bytes);
	EXPECT_LT(overwritten_bytes, initial_bytes);

	const auto second = snapshot();
	ASSERT_TRUE(second);
	EXPECT_EQ(first->gs.program_guest_va, 0x1000u);
	EXPECT_EQ(first->shader.Value(shader), 0x10u);
	EXPECT_EQ(second->gs.program_guest_va, 0x3000u);
	EXPECT_EQ(second->shader.Value(shader), 0x30u);
	EXPECT_EQ(second->context.Value(context), 0u);
	const auto original_values = first->shader.CompactValues();
	const auto overwritten_values = second->shader.CompactValues();
	const auto context_values = second->context.CompactValues();
	ASSERT_EQ(original_values.size(), 1u);
	ASSERT_EQ(overwritten_values.size(), 1u);
	ASSERT_EQ(context_values.size(), 1u);
	EXPECT_EQ(original_values[0].offset, shader);
	EXPECT_EQ(original_values[0].value, 0x10u);
	EXPECT_EQ(overwritten_values[0].offset, shader);
	EXPECT_EQ(overwritten_values[0].value, 0x30u);
	EXPECT_EQ(context_values[0].offset, context);
	EXPECT_EQ(context_values[0].value, 0u);
	EXPECT_EQ(registers.DrawSnapshotBytes(), shared_bytes);
	EXPECT_FALSE(error);
}

TEST_F(NeoGraphicsPreflight, IndirectCallReturnsButChainDoesNot) {
	constexpr uint32_t inner[]  = {KYTY_PM4(2, Pm4::IT_NUM_INSTANCES, 0), 5};
	const GuestBuffer  memory[] = {{0x2000, inner}};
	buffers                     = memory;
	uint32_t outer[] = {KYTY_PM4(4, Pm4::IT_INDIRECT_BUFFER, 0), 0x2000, 0, std::size(inner),
	                    KYTY_PM4(3, Pm4::IT_DRAW_INDEX_AUTO, 0), 3,      2};

	const auto call = Neo::Preflight(outer, ReadGuest, 0x1000);
	ASSERT_TRUE(call.draw);
	EXPECT_EQ(call.draw->instance_count, 5u);
	outer[3] |= 1u << 20u;
	EXPECT_FALSE(Neo::Preflight(outer, ReadGuest, 0x1000).draw);
}

TEST_F(NeoGraphicsPreflight, FollowsCapturedLengthOfTailChainsInBothWalkers) {
	using NeoPm4::WalkAction;
	constexpr uint32_t root = 0x1000;
	constexpr uint32_t chain_bit = 1u << 20u;
	constexpr uint32_t chain_count = 416;
	constexpr uint32_t address_stride = 0x100;
	constexpr uint32_t ib = KYTY_PM4(4, Pm4::IT_INDIRECT_BUFFER, 0);
	constexpr uint32_t last[] = {KYTY_PM4(3, Pm4::IT_DRAW_INDEX_AUTO, 0), 3u, 2u};
	std::array<std::array<uint32_t, 5>, chain_count> chain;
	std::vector<GuestBuffer> memory;
	memory.reserve(chain.size() + 1u);
	for (uint32_t i = 0; i < chain.size(); ++i) {
		const auto address = root + i * address_stride;
		const uint32_t next_size = i + 1u == chain.size() ? std::size(last) : chain[i].size();
		chain[i] = {ib, address + address_stride, 0u, chain_bit | next_size, 0u};
		memory.push_back({address, chain[i]}); // Each chain discards an invalid caller tail.
	}
	const auto last_address = root + chain_count * address_stride;
	memory.push_back({last_address, last});
	buffers = memory;

	const auto legacy = Neo::Preflight(chain.front(), ReadGuest, root);
	ASSERT_TRUE(legacy.draw);
	EXPECT_EQ(legacy.draw->location.buffer_guest_va, last_address);
	EXPECT_EQ(legacy.draw->location.dword_offset, 0u);

	std::optional<NeoPm4::Error> error;
	uint32_t visited = 0;
	const auto visitor = [&](const NeoPm4::Packet& packet, NeoPm4::GuestReader&) {
		++visited;
		if (packet.location.Opcode() == Pm4::IT_INDIRECT_BUFFER) {
			return WalkAction::Continue;
		}
		EXPECT_EQ(packet.location.Opcode(), Pm4::IT_DRAW_INDEX_AUTO);
		EXPECT_EQ(packet.location.buffer_guest_va, last_address);
		EXPECT_EQ(packet.location.dword_offset, 0u);
		return WalkAction::Stop;
	};
	NeoPm4::ResumableWalk walker;
	EXPECT_EQ(walker.Begin(chain.front(), ReadGuest, root, visitor, error), WalkAction::Stop);
	EXPECT_FALSE(error);
	EXPECT_EQ(visited, chain_count + 1u);
}

TEST_F(NeoGraphicsPreflight, BoundsTailChainCyclesByTheSharedStructuralBudget) {
	using NeoPm4::WalkAction;
	constexpr uint32_t address = 0x2000;
	constexpr uint32_t chain[] = {
	    KYTY_PM4(4, Pm4::IT_INDIRECT_BUFFER, 0), address, 0u, (1u << 20u) | 4u};
	const GuestBuffer memory[] = {{address, chain}};
	buffers = memory;
	std::optional<NeoPm4::Error> error;
	for (const bool resumable: {false, true}) {
		size_t visits = 0;
		const auto visitor = [&](const NeoPm4::Packet&, NeoPm4::GuestReader&) {
			++visits;
			return WalkAction::Continue;
		};
		NeoPm4::ResumableWalk walker;
		const auto result = resumable ? walker.Begin(chain, ReadGuest, address, visitor, error)
		                              : NeoPm4::Walk(chain, ReadGuest, address, visitor, error);
		ASSERT_EQ(result, WalkAction::Error);
		ASSERT_TRUE(error);
		EXPECT_STREQ(error->reason, "guest PM4 read budget exceeded");
		EXPECT_EQ(error->location.buffer_guest_va, address);
		EXPECT_EQ(error->referenced_guest_va, address);
		EXPECT_EQ(visits, NeoPm4::MaxDwords / std::size(chain));
	}
}

TEST_F(NeoGraphicsPreflight, ResolvesU16DrawCountAndCapacity) {
	uint32_t commands[] = {
	    KYTY_PM4(3, Pm4::IT_SET_UCONFIG_REG_INDEX, 0),
	    0x20000000u | Pm4::VGT_INDEX_TYPE,
	    0x400u,
	    KYTY_PM4(6, Pm4::IT_DRAW_INDEX_2, 0),
	    30,
	    0x05a03a80,
	    0x10,
	    27,
	    0,
	};
	const auto indexed = Neo::Preflight(commands, ReadGuest, 0x1000);
	ASSERT_TRUE(indexed.draw);
	ASSERT_TRUE(indexed.draw->indices);
	EXPECT_EQ(indexed.draw->vertex_count, 27u);
	EXPECT_EQ(indexed.draw->indices->capacity, 30u);
	EXPECT_EQ(indexed.draw->indices->guest_va, 0x1005a03a80ull);

	commands[2] |= 1u; // U32
	const auto wide = Neo::Preflight(commands, ReadGuest, 0x1000);
	ASSERT_TRUE(wide.error);
	EXPECT_EQ(wide.error->location.Opcode(), Pm4::IT_DRAW_INDEX_2);

	commands[2] = 0x400u;
	commands[7] = 33; // Out of bounds
	const auto excess = Neo::Preflight(commands, ReadGuest, 0x1000);
	EXPECT_TRUE(excess.error);
}

TEST_F(NeoGraphicsPreflight, ReportsMalformedNestedRegisterTable) {
	constexpr uint32_t inner[]    = {0x3fffffffu, 0};
	const GuestBuffer  memory[]   = {{0x2000, inner}};
	buffers                       = memory;
	constexpr uint32_t commands[] = {
	    0x80000000u, KYTY_PM4(5, Pm4::IT_SET_SH_REG_INDIRECT, 0), 0x2000, 0, 0x80000000u, 1};
	const auto invalid = Neo::Preflight(commands, ReadGuest, 0x1000);
	ASSERT_TRUE(invalid.error);
	EXPECT_EQ(invalid.error->location.buffer_guest_va, 0x1000u);
	EXPECT_EQ(invalid.error->location.dword_offset, 1u);
	EXPECT_EQ(invalid.error->location.Opcode(), Pm4::IT_SET_SH_REG_INDIRECT);
	EXPECT_EQ(invalid.error->referenced_guest_va, 0x2000u);
	EXPECT_EQ(invalid.error->register_offset, 0x3fffffffu);

	const auto unreadable = Neo::Preflight(commands, nullptr, 0x1000);
	ASSERT_TRUE(unreadable.error);
	EXPECT_STREQ(unreadable.error->reason, "unreadable guest PM4 memory range");
}

TEST_F(NeoGraphicsPreflight, CompositeAdvanceStaysInsideTheCurrentBuffer) {
	constexpr uint32_t commands[] = {
	    KYTY_PM4(2, Pm4::IT_NOP, 0), 0, 0, KYTY_PM4(3, Pm4::IT_DRAW_INDEX_AUTO, 0), 3, 2};
	std::optional<NeoPm4::Error> error;
	const auto                   visitor = [](const NeoPm4::Packet& packet,
                            NeoPm4::GuestReader&) -> NeoPm4::VisitResult {
        if (packet.location.Opcode() == Pm4::IT_NOP) {
            EXPECT_EQ(packet.remaining.front(), packet.location.header);
            return {NeoPm4::WalkAction::Continue, 1};
        }
        EXPECT_EQ(packet.location.Opcode(), Pm4::IT_DRAW_INDEX_AUTO);
        EXPECT_EQ(packet.location.dword_offset, 3u);
        return NeoPm4::WalkAction::Stop;
	};
	EXPECT_EQ(NeoPm4::Walk(commands, nullptr, 0x1000, visitor, error), NeoPm4::WalkAction::Stop);
	EXPECT_FALSE(error);

	const auto truncated = std::span(commands).first(2);
	EXPECT_EQ(NeoPm4::Walk(truncated, nullptr, 0x1000, visitor, error), NeoPm4::WalkAction::Error);
	ASSERT_TRUE(error);
	EXPECT_STREQ(error->reason, "composite packet exceeds PM4 buffer");
}

TEST_F(NeoGraphicsPreflight, ResumesFreshLeafThenNonChainCallerWithoutReplayingPrefix) {
	using NeoPm4::WalkAction;
	constexpr uint64_t root = 0x10'55c0'0c00;
	constexpr uint32_t middle = 0x2000;
	constexpr uint32_t leaf = 0x3000;
	constexpr uint32_t event = KYTY_PM4(2, Pm4::IT_EVENT_WRITE, 0);
	constexpr uint32_t rewind = KYTY_PM4(2, Pm4::IT_REWIND, 0);
	uint32_t leaf_words[] = {
	    KYTY_PM4(8, Pm4::IT_RELEASE_MEM, 0), 0x0630e528u, 0x40010000u, 0x55c00000u,
	    0x10u, 0x1122u, 0u, 0u, rewind, 0u, 0u, 0u};
	const uint32_t middle_words[] = {
	    KYTY_PM4(4, Pm4::IT_INDIRECT_BUFFER, 0), leaf, 0u, (1u << 20u) | std::size(leaf_words),
	    0u, 0u}; // A chain discards the caller tail.
	uint32_t root_words[] = {
	    KYTY_PM4(4, Pm4::IT_INDIRECT_BUFFER, 0), middle, 0u, std::size(middle_words),
	    0u, 0u}; // The outer non-chain call returns here after the leaf.
	const GuestBuffer memory[] = {{root, root_words}, {middle, middle_words}, {leaf, leaf_words}};
	buffers = memory;

	std::vector<NeoPm4::PacketLocation> packets;
	std::vector<uint32_t> events;
	const auto visitor = [&](const NeoPm4::Packet& packet, NeoPm4::GuestReader&) {
		packets.push_back(packet.location);
		if (packet.location.Opcode() == Pm4::IT_EVENT_WRITE) {
			events.push_back(packet.body[0]);
		}
		return packet.location.Opcode() == Pm4::IT_REWIND ? WalkAction::Pause : WalkAction::Continue;
	};
	NeoPm4::ResumableWalk walker;
	std::optional<NeoPm4::Error> error;
	ASSERT_EQ(walker.Begin(root_words, ReadGuestTail, root, visitor, error), WalkAction::Pause);
	ASSERT_FALSE(error);
	ASSERT_EQ(packets.size(), 4u);
	EXPECT_EQ(packets[2].Opcode(), Pm4::IT_RELEASE_MEM);
	EXPECT_TRUE(events.empty());
	ASSERT_TRUE(walker.PausedRewind());
	EXPECT_EQ(walker.PausedRewind()->control_guest_va, leaf + 9u * 4u);
	EXPECT_EQ(walker.PausedRewind()->observed_control, 0u);
	const auto pending = walker.PendingBuffers();
	ASSERT_EQ(pending.size(), 2u);
	EXPECT_EQ(pending[0].guest_va, leaf);
	EXPECT_EQ(pending[0].next_dword, 8u);
	EXPECT_EQ(pending[0].full_dwords, std::size(leaf_words));
	EXPECT_EQ(pending[0].depth, 1u);
	EXPECT_EQ(pending[1].guest_va, root);
	EXPECT_EQ(pending[1].next_dword, 4u);
	EXPECT_EQ(pending[1].depth, 0u);

	root_words[0] = leaf_words[0] = 0u; // Neither frame's prefix may be read again.
	leaf_words[9] = 0x80000000u;
	leaf_words[10] = root_words[4] = event;
	leaf_words[11] = 17u;
	root_words[5] = 23u;
	reads.clear();
	ASSERT_EQ(walker.Resume(0x80000000u, visitor, error), WalkAction::Continue);
	ASSERT_FALSE(error);
	EXPECT_FALSE(walker.PausedRewind());
	EXPECT_TRUE(walker.PendingBuffers().empty());
	const std::vector<std::pair<uint64_t, uint64_t>> expected_reads {
	    {leaf + 8u * 4u, 16u}, {root + 4u * 4u, 8u}};
	EXPECT_EQ(reads, expected_reads);
	EXPECT_EQ(events, (std::vector<uint32_t> {17u, 23u}));
	ASSERT_EQ(packets.size(), 6u);
	EXPECT_EQ(packets[4].buffer_guest_va, leaf);
	EXPECT_EQ(packets[4].dword_offset, 10u);
	EXPECT_EQ(packets[5].buffer_guest_va, root);
	EXPECT_EQ(packets[5].dword_offset, 4u);
	EXPECT_EQ(walker.Resume(0x80000000u, visitor, error), WalkAction::Error);
	EXPECT_EQ(packets.size(), 6u);
}

TEST_F(NeoGraphicsPreflight, RejectsChangedRewindAndInvalidFreshSuffix) {
	using NeoPm4::WalkAction;
	constexpr uint32_t rewind = KYTY_PM4(2, Pm4::IT_REWIND, 0);
	uint32_t commands[] = {rewind, 0u, 0u};
	const GuestBuffer memory[] = {{0x1000, commands}};
	buffers = memory;
	for (const bool change_header: {false, true}) {
		commands[0] = rewind;
		commands[1] = 0;
		NeoPm4::ResumableWalk walker;
		std::optional<NeoPm4::Error> error;
		size_t visited = 0;
		const auto visitor = [&](const NeoPm4::Packet&, NeoPm4::GuestReader&) {
			++visited;
			return WalkAction::Pause;
		};
		ASSERT_EQ(walker.Begin(commands, ReadGuestTail, 0x1000, visitor, error), WalkAction::Pause);
		if (change_header) {
			commands[0] = KYTY_PM4(2, Pm4::IT_NOP, 0);
		}
		commands[1] = 0x81000000u;
		ASSERT_EQ(walker.Resume(0x81000000u, visitor, error), WalkAction::Error);
		ASSERT_TRUE(error);
		EXPECT_EQ(error->location.dword_offset, change_header ? 0u : 2u);
		EXPECT_STREQ(error->reason,
		             change_header ? "PM4 REWIND changed after acquire" : "unsupported PM4 packet type");
		EXPECT_EQ(visited, 1u);
		EXPECT_TRUE(walker.PendingBuffers().empty());
	}
}

TEST_F(NeoGraphicsPreflight, AcquiredRewindAllowsFiniteIndirectBuffersOverTheInitialAggregate) {
	using NeoPm4::WalkAction;
	constexpr uint32_t root = 0x1000;
	constexpr uint32_t first = 0x100000;
	constexpr uint32_t last = 0x200000;
	constexpr uint32_t count = NeoPm4::MaxDwords / 2u;
	constexpr uint32_t ib = KYTY_PM4(4, Pm4::IT_INDIRECT_BUFFER, 0);
	constexpr uint32_t rewind = KYTY_PM4(2, Pm4::IT_REWIND, 0);
	constexpr uint32_t noop = KYTY_PM4(2, Pm4::IT_NOP, 0);
	std::vector<uint32_t> prefix(count, 0x80000000u), suffix(count, 0x80000000u);
	suffix[count - 2u] = noop;
	suffix[count - 1u] = 0u;
	uint32_t commands[] = {ib, first, 0u, count, rewind, 0u, ib, last, 0u, count};
	const GuestBuffer memory[] = {{root, commands}, {first, prefix}, {last, suffix}};
	buffers = memory;
	size_t visits = 0u;
	const auto visitor = [&](const NeoPm4::Packet& packet, NeoPm4::GuestReader&) {
		if (packet.location.Opcode() == Pm4::IT_REWIND) {
			return WalkAction::Pause;
		}
		if (packet.location.Opcode() == Pm4::IT_NOP) {
			++visits;
			EXPECT_EQ(packet.location.buffer_guest_va, last);
			EXPECT_EQ(packet.location.dword_offset, count - 2u);
		}
		return WalkAction::Continue;
	};
	NeoPm4::ResumableWalk walker;
	std::optional<NeoPm4::Error> error;
	ASSERT_EQ(walker.Begin(commands, ReadGuestTail, root, visitor, error), WalkAction::Pause);
	commands[5] = 0x80000000u;
	ASSERT_EQ(walker.Resume(commands[5], visitor, error), WalkAction::Continue);
	EXPECT_FALSE(error);
	EXPECT_EQ(visits, 1u);
	ASSERT_EQ(reads.size(), 3u);
	EXPECT_EQ(reads[0].first, first);
	EXPECT_EQ(reads[1].first, root + 4u * sizeof(uint32_t));
	EXPECT_EQ(reads[2].first, last);
}

TEST_F(NeoGraphicsPreflight, KeepsCumulativeStructuralReadBudgetAcrossRewind) {
	using NeoPm4::WalkAction;
	constexpr uint32_t noop = KYTY_PM4(2, Pm4::IT_NOP, 0);
	constexpr uint32_t rewind = KYTY_PM4(2, Pm4::IT_REWIND, 0);
	constexpr unsigned first_part = NeoPm4::MaxDwords / 2u;
	constexpr unsigned full = NeoPm4::MaxDwords;
	constexpr size_t full_reads = NeoPm4::MaxResumedDwords / full - 1u;
	std::vector<uint32_t> commands {noop, first_part, rewind, 0u};
	for (size_t i = 0; i < full_reads; ++i) {
		commands.insert(commands.end(), {noop, full});
	}
	const auto tail = commands.size();
	commands.insert(commands.end(), {noop, 0u, rewind, 0u, noop, 1u});
	commands[tail + 1u] = NeoPm4::MaxResumedDwords - first_part - full_reads * full - commands.size();
	const std::vector<uint32_t> table(full);
	const GuestBuffer memory[] = {{0x1000, commands}, {0x2000, table}};
	buffers = memory;
	const auto visitor = [](const NeoPm4::Packet& packet, NeoPm4::GuestReader& reader) {
		if (packet.location.Opcode() == Pm4::IT_REWIND) {
			return WalkAction::Pause;
		}
		std::vector<uint32_t> copy;
		return reader.ReadWords(packet.location, 0x2000, packet.body[0], copy)
		           ? WalkAction::Continue : WalkAction::Error;
	};
	NeoPm4::ResumableWalk walker;
	std::optional<NeoPm4::Error> error;
	ASSERT_EQ(walker.Begin(commands, ReadGuestTail, 0x1000, visitor, error), WalkAction::Pause);
	commands[3] = 0x80000000u;
	ASSERT_EQ(walker.Resume(commands[3], visitor, error), WalkAction::Pause);
	commands[tail + 3u] = 0x80000000u;
	reads.clear();
	ASSERT_EQ(walker.Resume(commands[tail + 3u], visitor, error), WalkAction::Error);
	ASSERT_TRUE(error);
	EXPECT_EQ(error->location.dword_offset, tail + 4u);
	EXPECT_EQ(error->referenced_guest_va, 0x2000u);
	EXPECT_STREQ(error->reason, "guest PM4 read budget exceeded");
	ASSERT_TRUE(error->read_budget);
	EXPECT_EQ(error->read_budget->used_dwords, NeoPm4::MaxResumedDwords);
	EXPECT_EQ(error->read_budget->requested_dwords, 1u);
	EXPECT_EQ(error->read_budget->limit_dwords, NeoPm4::MaxResumedDwords);
	ASSERT_EQ(reads.size(), 1u);
	EXPECT_EQ(reads.front().first, 0x1000u + (tail + 2u) * sizeof(uint32_t));
}

TEST_F(NeoGraphicsPreflight, ResumedReadBudgetDoesNotAllowAnOversizedIndirectBuffer) {
	using NeoPm4::WalkAction;
	constexpr uint32_t root = 0x1000;
	constexpr uint32_t target = 0x100000;
	constexpr uint32_t count = NeoPm4::MaxDwords + 1u;
	uint32_t commands[] = {KYTY_PM4(2, Pm4::IT_REWIND, 0), 0u,
	                       KYTY_PM4(4, Pm4::IT_INDIRECT_BUFFER, 0), target, 0u, count};
	const GuestBuffer memory[] = {{root, commands}};
	buffers = memory;
	const auto visitor = [](const NeoPm4::Packet& packet, NeoPm4::GuestReader&) {
		return packet.location.Opcode() == Pm4::IT_REWIND ? WalkAction::Pause : WalkAction::Continue;
	};
	NeoPm4::ResumableWalk walker;
	std::optional<NeoPm4::Error> error;
	ASSERT_EQ(walker.Begin(commands, ReadGuestTail, root, visitor, error), WalkAction::Pause);
	commands[1] = 0x80000000u;
	ASSERT_EQ(walker.Resume(commands[1], visitor, error), WalkAction::Error);
	ASSERT_TRUE(error);
	EXPECT_EQ(error->referenced_guest_va, target);
	EXPECT_STREQ(error->reason, "guest PM4 command buffer read budget exceeded");
	ASSERT_TRUE(error->read_budget);
	EXPECT_EQ(error->read_budget->requested_dwords, count);
	EXPECT_EQ(error->read_budget->limit_dwords, NeoPm4::MaxDwords);
	ASSERT_EQ(reads.size(), 1u);
	EXPECT_EQ(reads.front().first, root);
}

TEST_F(NeoGraphicsPreflight, AcquiredRewindKeepsTailChainCyclesBounded) {
	using NeoPm4::WalkAction;
	constexpr uint32_t root = 0x1000;
	constexpr uint32_t target = 0x100000;
	constexpr uint32_t ib = KYTY_PM4(4, Pm4::IT_INDIRECT_BUFFER, 0);
	std::vector<uint32_t> chain(NeoPm4::MaxDwords / 2u, 0x80000000u);
	chain[0] = ib;
	chain[1] = target;
	chain[2] = 0u;
	chain[3] = (1u << 20u) | chain.size();
	uint32_t commands[] = {KYTY_PM4(2, Pm4::IT_REWIND, 0), 0u,
	                       ib, target, 0u, chain[3]};
	const GuestBuffer memory[] = {{root, commands}, {target, chain}};
	buffers = memory;
	const auto visitor = [](const NeoPm4::Packet& packet, NeoPm4::GuestReader&) {
		return packet.location.Opcode() == Pm4::IT_REWIND ? WalkAction::Pause : WalkAction::Continue;
	};
	NeoPm4::ResumableWalk walker;
	std::optional<NeoPm4::Error> error;
	ASSERT_EQ(walker.Begin(commands, ReadGuestTail, root, visitor, error), WalkAction::Pause);
	commands[1] = 0x80000000u;
	ASSERT_EQ(walker.Resume(commands[1], visitor, error), WalkAction::Error);
	ASSERT_TRUE(error);
	EXPECT_EQ(error->location.buffer_guest_va, target);
	EXPECT_EQ(error->referenced_guest_va, target);
	EXPECT_STREQ(error->reason, "guest PM4 read budget exceeded");
	ASSERT_TRUE(error->read_budget);
	const auto permitted = (NeoPm4::MaxResumedDwords - std::size(commands)) / chain.size();
	EXPECT_EQ(error->read_budget->used_dwords, std::size(commands) + permitted * chain.size());
	EXPECT_EQ(error->read_budget->requested_dwords, chain.size());
	EXPECT_EQ(error->read_budget->limit_dwords, NeoPm4::MaxResumedDwords);
	EXPECT_EQ(reads.size(), 1u + permitted);
}

TEST_F(NeoGraphicsPreflight, BoundsIndirectRegisterTablesSeparatelyAcrossRewind) {
	using NeoPm4::WalkAction;
	constexpr uint32_t noop = KYTY_PM4(2, Pm4::IT_NOP, 0);
	constexpr size_t table_words = 16 * 1024;
	constexpr size_t parts = NeoPm4::MaxRegisterDwords / table_words;
	std::array<uint32_t, 2 * (parts + 2)> commands {};
	for (size_t i = 0; i < parts; ++i) {
		commands[2 * i] = noop;
		commands[2 * i + 1] = table_words;
	}
	commands[2 * parts] = KYTY_PM4(2, Pm4::IT_REWIND, 0);
	commands[2 * parts + 2] = noop;
	commands[2 * parts + 3] = 2u;
	const std::vector<uint32_t> table(table_words);
	const GuestBuffer memory[] = {{0x1000, commands}, {0x2000, table}};
	buffers = memory;
	const auto visitor = [&](const NeoPm4::Packet& packet, NeoPm4::GuestReader& reader) {
		if (packet.location.Opcode() == Pm4::IT_REWIND) {
			return WalkAction::Pause;
		}
		std::vector<uint32_t> copy;
		return reader.ReadRegisterWords(packet.location, 0x2000, packet.body[0], copy)
		           ? WalkAction::Continue : WalkAction::Error;
	};
	NeoPm4::ResumableWalk walker;
	std::optional<NeoPm4::Error> error;
	ASSERT_EQ(walker.Begin(commands, ReadGuestTail, 0x1000, visitor, error), WalkAction::Pause);
	commands[2 * parts + 1] = 0x80000000u;
	reads.clear();
	ASSERT_EQ(walker.Resume(0x80000000u, visitor, error), WalkAction::Error);
	ASSERT_TRUE(error);
	EXPECT_EQ(error->location.dword_offset, 2 * parts + 2);
	EXPECT_EQ(error->referenced_guest_va, 0x2000u);
	EXPECT_STREQ(error->reason, "guest PM4 register read budget exceeded");
	ASSERT_EQ(reads.size(), 1u);
	EXPECT_EQ(reads.front().first, 0x1000u + 8 * parts);
}

TEST_F(NeoGraphicsPreflight, BoundsRefreshReadsSeparatelyFromStructuralReads) {
	using NeoPm4::WalkAction;
	constexpr size_t rewinds = NeoPm4::MaxRefreshDwords / NeoPm4::MaxDwords;
	std::vector<uint32_t> commands(NeoPm4::MaxDwords, 0x80000000u);
	for (size_t i = 0; i <= rewinds; ++i) {
		commands[2 * i] = KYTY_PM4(2, Pm4::IT_REWIND, 0);
		commands[2 * i + 1] = 0u;
	}
	const GuestBuffer memory[] = {{0x1000, commands}};
	buffers = memory;
	const auto visitor = [](const NeoPm4::Packet&, NeoPm4::GuestReader&) {
		return WalkAction::Pause;
	};
	NeoPm4::ResumableWalk walker;
	std::optional<NeoPm4::Error> error;
	ASSERT_EQ(walker.Begin(commands, ReadGuestTail, 0x1000, visitor, error), WalkAction::Pause);
	for (size_t i = 0; i < rewinds; ++i) {
		commands[2 * i + 1] = 0x80000000u;
		ASSERT_EQ(walker.Resume(0x80000000u, visitor, error), WalkAction::Pause);
	}
	commands[2 * rewinds + 1] = 0x80000000u;
	ASSERT_EQ(walker.Resume(0x80000000u, visitor, error), WalkAction::Error);
	ASSERT_TRUE(error);
	EXPECT_STREQ(error->reason, "guest PM4 refresh budget exceeded");
	EXPECT_EQ(reads.size(), rewinds);
}

TEST_F(NeoGraphicsPreflight, ResumesLongSequenceWithinRefreshBudget) {
	using NeoPm4::WalkAction;
	constexpr size_t rewinds = 128u;
	std::vector<uint32_t> commands(rewinds * 2u);
	for (size_t i = 0; i < commands.size(); i += 2u) {
		commands[i] = KYTY_PM4(2, Pm4::IT_REWIND, 0);
		commands[i + 1u] = 0x80000000u;
	}
	const GuestBuffer memory[] = {{0x1000, commands}};
	buffers = memory;
	const auto visitor = [](const NeoPm4::Packet&, NeoPm4::GuestReader&) {
		return WalkAction::Pause;
	};
	NeoPm4::ResumableWalk walker;
	std::optional<NeoPm4::Error> error;
	ASSERT_EQ(walker.Begin(commands, ReadGuestTail, 0x1000, visitor, error), WalkAction::Pause);
	for (size_t i = 1; i < rewinds; ++i) {
		ASSERT_EQ(walker.Resume(0x80000000u, visitor, error), WalkAction::Pause);
		ASSERT_TRUE(walker.PausedRewind());
		EXPECT_EQ(walker.PausedRewind()->location.dword_offset, i * 2u);
	}
	EXPECT_EQ(walker.Resume(0x80000000u, visitor, error), WalkAction::Continue);
	EXPECT_FALSE(error);
	EXPECT_FALSE(walker.PausedRewind());
	EXPECT_EQ(reads.size(), rewinds);
}

TEST_F(NeoGraphicsPreflight, RetainsIndirectDepthAcrossRewind) {
	using NeoPm4::WalkAction;
	constexpr uint32_t root = 0x1000;
	constexpr uint32_t leaf = 0x1800;
	constexpr uint32_t chained_leaf = 0x1900;
	constexpr uint32_t too_deep = 0x1a00;
	constexpr uint32_t ib = KYTY_PM4(4, Pm4::IT_INDIRECT_BUFFER, 0);
	constexpr uint32_t next[] = {ib, too_deep, 0u, 2u};
	uint32_t tail[] = {KYTY_PM4(2, Pm4::IT_REWIND, 0), 0u, ib, chained_leaf, 0u,
	                   (1u << 20u) | std::size(next)};
	std::array<std::array<uint32_t, 4>, 8> calls;
	std::vector<GuestBuffer> memory;
	for (uint32_t i = 0; i < calls.size(); ++i) {
		const auto address = root + i * 0x100u;
		const uint32_t count = i + 1u == calls.size() ? std::size(tail) : 4u;
		calls[i] = {ib, address + 0x100u, 0u, count};
		memory.push_back({address, calls[i]});
	}
	memory.push_back({leaf, tail});
	memory.push_back({chained_leaf, next});
	buffers = memory;
	const auto visitor = [](const NeoPm4::Packet& packet, NeoPm4::GuestReader&) {
		return packet.location.Opcode() == Pm4::IT_REWIND ? WalkAction::Pause : WalkAction::Continue;
	};
	NeoPm4::ResumableWalk walker;
	std::optional<NeoPm4::Error> error;
	ASSERT_EQ(walker.Begin(calls.front(), ReadGuestTail, root, visitor, error), WalkAction::Pause);
	ASSERT_EQ(walker.PendingBuffers().size(), 1u);
	EXPECT_EQ(walker.PendingBuffers()[0].depth, 8u);
	tail[1] = 0x80000000u;
	reads.clear();
	ASSERT_EQ(walker.Resume(0x80000000u, visitor, error), WalkAction::Error);
	ASSERT_TRUE(error);
	EXPECT_STREQ(error->reason, "indirect buffer depth limit exceeded");
	EXPECT_EQ(error->location.buffer_guest_va, chained_leaf);
	EXPECT_EQ(error->location.dword_offset, 0u);
	EXPECT_EQ(error->referenced_guest_va, too_deep);
	const std::vector<std::pair<uint64_t, uint64_t>> expected_reads {
	    {leaf, sizeof(tail)}, {chained_leaf, sizeof(next)}};
	EXPECT_EQ(reads, expected_reads);
}
} // namespace

int main(int argc, char** argv) {
	testing::InitGoogleTest(&argc, argv);
	return RUN_ALL_TESTS();
}
