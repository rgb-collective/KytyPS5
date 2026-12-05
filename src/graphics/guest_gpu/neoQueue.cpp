#include "graphics/guest_gpu/neoQueue.h"

#include "libs/agc.h"

#include <algorithm>
#include <bit>
#include <limits>
#include <type_traits>
#include <utility>

namespace Libs::Graphics::NeoQueue {
namespace {

using NeoPm4::DecodeAddress;
using NeoPm4::GuestReader;
using NeoPm4::Packet;
using NeoPm4::VisitResult;
using NeoPm4::WalkAction;

constexpr size_t MaxOperations        = 4096;
constexpr size_t MaxAceOperations     = 32768;
constexpr size_t MaxDrawSnapshotBytes = 16u * 1024u * 1024u;
constexpr uint64_t GuestAddressLimit = uint64_t {1} << 48u;

// Compute state is stored inline in the operation. The shared operation
// limit bounds every fixed-size snapshot. Draw register storage has its own budget.
static_assert(MaxOperations * sizeof(OrderedOperation) <= 2u * 1024u * 1024u);
static_assert(MaxAceOperations * sizeof(OrderedOperation) <= 16u * 1024u * 1024u);

bool Overlaps(SnapshotRange first, SnapshotRange second) {
	return first.address < second.address ? second.address - first.address < first.bytes
	                                     : first.address - second.address < second.bytes;
}

uint64_t ReleaseWidth(ReleaseData data) {
	switch (data) {
		case ReleaseData::None: return 0;
		case ReleaseData::Immediate32: return sizeof(uint32_t);
		case ReleaseData::Immediate64:
		case ReleaseData::ReferenceClock: return sizeof(uint64_t);
	}
	return 0;
}

bool IsWordAddress(uint64_t address, uint64_t size) {
	return address != 0 && (address & (size - 1u)) == 0 &&
	       address <= std::numeric_limits<uint64_t>::max() - (size - 1u);
}

int DisplayIndex(uint32_t field) {
	const auto value = static_cast<int>(field & 0x1fu);
	return value >= 16 ? value - 32 : value;
}

enum class QueueEngine { Graphics, Compute };

class Planner {
public:
	Planner(CheckGuestWord check_word, SnapshotRange root, QueueEngine engine,
	        bool capture_rejected_buffer, bool resumable = false)
	    : m_check_word(check_word), m_engine(engine), m_resumable(resumable),
	      m_capture_rejected_buffer(capture_rejected_buffer), m_root(root) {
		RememberSnapshot(root.address, root.bytes);
	}

	Plan TakePlan() { return std::exchange(m_plan, {}); }
	const std::optional<RewindWait>& RewindState() const { return m_rewind; }
	std::span<const SnapshotRange> SnapshotRanges() const { return m_snapshots; }

	bool CheckWriteDestinations(std::optional<NeoPm4::Error>& error) const {
		for (const auto& operation: m_plan.operations) {
			SnapshotRange destination {};
			const char* reason = nullptr;
			const auto* copy = std::get_if<DmaCopy>(&operation.value);
			const auto* release = std::get_if<Release>(&operation.value);
			if (copy) {
				destination = {copy->destination, copy->bytes};
				reason = "DMA destination overlaps a PM4 snapshot";
			} else if (const auto* write = std::get_if<WriteData>(&operation.value)) {
				destination = {write->destination, write->Bytes()};
				reason = "WRITE_DATA destination overlaps a PM4 snapshot";
			} else if (release && release->barrier.kind == BarrierKind::CopyReferenceClock) {
				destination = {release->barrier.address, release->barrier.size};
				reason = "COPY_DATA destination overlaps a PM4 snapshot";
			} else if (release && release->local_pm4_root) {
				destination = {release->barrier.address, release->barrier.size};
				// Only the owning root's plain NOP payload was proved inert. A nested command
				// or indirect register-table read of the same label would still depend on it.
				if (std::ranges::none_of(std::span(m_snapshots).subspan(1), [&](const SnapshotRange& range) {
				        return Overlaps(destination, range);
				    })) {
					continue;
				}
				error = NeoPm4::Error {operation.location,
				                        "local PM4 label overlaps a nested command or register snapshot",
				                        destination.address, std::nullopt};
				return false;
			}
			if (reason && std::ranges::any_of(m_snapshots, [&](const SnapshotRange& range) {
			        return Overlaps(destination, range);
			    })) {
				error = NeoPm4::Error {operation.location, reason, destination.address, std::nullopt};
				return false;
			}
		}
		return true;
	}

	VisitResult Visit(const Packet& packet, GuestReader& reader,
	                  std::optional<std::span<const uint64_t>> acquired_rewinds) {
		const auto opcode = packet.location.Opcode();
		const auto flags  = packet.location.header & 0xffu;
		const auto body   = packet.body;
		const bool compute = m_engine == QueueEngine::Compute;
		if (compute && flags == 0 && opcode == Pm4::IT_SET_UCONFIG_REG && body.size() >= 2 &&
		    body[0] == Pm4::SQ_THREAD_TRACE_USERDATA_2) {
			return Tagged(packet, reader);
		}
		if (opcode == Pm4::IT_DISPATCH_DIRECT && (flags & ~2u) == 0u) {
			return DispatchDirect(packet, reader);
		}
		if (!compute && opcode == Pm4::IT_SET_BASE && (flags == 0u || flags == 2u)) {
			return SetIndirectBase(packet, reader, flags == 2u);
		}
		if (flags != 0) {
			if (!compute && flags == 4u && opcode == Pm4::IT_SET_UCONFIG_REG && body.size() >= 2 &&
			    body[0] == Pm4::SQ_THREAD_TRACE_USERDATA_2) {
				return Tagged(packet, reader);
			}
			if (!compute && opcode == Pm4::IT_NOP) {
				if (flags == Pm4::R_PUSH_MARKER << 2u) {
					const auto bytes = std::as_bytes(body);
					const auto terminator = std::ranges::find(bytes, std::byte {0});
					if (terminator != bytes.end() && bytes.end() - terminator <= std::ptrdiff_t {sizeof(uint32_t)} &&
					    std::all_of(terminator, bytes.end(), [](std::byte byte) { return byte == std::byte {0}; })) {
						return WalkAction::Continue;
					}
					return reader.Reject(packet.location, "invalid graphics push marker payload");
				}
				if (flags == Pm4::R_POP_MARKER << 2u) {
					return body.size() == 1 && body.front() == 0u
					           ? VisitResult {WalkAction::Continue}
					           : reader.Reject(packet.location, "invalid graphics pop marker payload");
				}
			}
			return reader.Reject(packet.location, compute ? "unsupported compute queue PM4 header flags"
			                                             : "unsupported graphics queue PM4 header flags");
		}
		if (compute) {
			switch (opcode) {
				case Pm4::IT_NOP:
				case Pm4::IT_INDIRECT_BUFFER:
				case Pm4::IT_SET_SH_REG:
				case Pm4::IT_EVENT_WRITE:
				case Pm4::IT_ACQUIRE_MEM:
				case Pm4::IT_RELEASE_MEM:
				case Pm4::IT_COPY_DATA:
				case Pm4::IT_WRITE_DATA:
				case Pm4::IT_DISPATCH_INDIRECT:
				case Pm4::IT_WAIT_REG_MEM: break;
				default: return reader.Reject(packet.location, "unsupported compute queue PM4 packet");
			}
			if (opcode == Pm4::IT_SET_SH_REG &&
			    (body.size() < 2 || body[0] < 0x200u || body[0] > 0x24fu ||
			     body.size() - 1u > 0x250u - body[0])) {
				return reader.Reject(packet.location, "unsupported compute queue SH register range");
			}
		}
		if (NeoGraphics::RegisterDecoder::IsRegisterPacket(opcode)) {
			if (!m_registers.ReadRegisters(packet, reader)) {
				return WalkAction::Error;
			}
			if (opcode == Pm4::IT_SET_CONTEXT_REG_INDIRECT || opcode == Pm4::IT_SET_SH_REG_INDIRECT ||
			    opcode == Pm4::IT_SET_UCONFIG_REG_INDIRECT) {
				RememberSnapshot(DecodeAddress(body[0] & ~3u, body[1]),
				                 uint64_t {body[3]} * 2u * sizeof(uint32_t));
			}
			return WalkAction::Continue;
		}
		switch (opcode) {
			case Pm4::IT_NOP:
				return compute || m_resumable ? VisitResult {WalkAction::Continue} : LocalCompletionLabel(packet, reader);
			case Pm4::IT_INDIRECT_BUFFER:
				if (body.size() == 3) {
					const auto count = body[2] & 0xfffffu;
					RememberSnapshot(DecodeAddress(body[0] & ~3u, body[1]),
					                 uint64_t {count} * sizeof(uint32_t));
				}
				return WalkAction::Continue;
			case Pm4::IT_EVENT_WRITE:
				if (body.size() == 1 &&
				    (body[0] == 0x407u || body[0] == 0x40fu || body[0] == 0x410u ||
				     body[0] == 0x2cu || body[0] == 0x2eu)) {
					return Append(packet, reader, Barrier {BarrierKind::Event, body[0]});
				}
				break;
			case Pm4::IT_PFP_SYNC_ME:
				if (body.size() == 1 && body[0] == 0) {
					return Append(packet, reader, Barrier {BarrierKind::PfpSync});
				}
				break;
			case Pm4::IT_ACQUIRE_MEM: return AcquireMemory(packet, reader);
			case Pm4::IT_RELEASE_MEM: return ReleaseMemory(packet, reader);
			case Pm4::IT_DISPATCH_INDIRECT: return DispatchIndirect(packet, reader);
			case Pm4::IT_WAIT_REG_MEM: return WaitMemory(packet, reader, body, 0);
			case Pm4::IT_COPY_DATA: return CopyReferenceClock(packet, reader);
			case Pm4::IT_WRITE_DATA:
				return compute ? DecodeWriteData(packet, reader)
				               : reader.RejectWithPayload(packet, "unsupported graphics WRITE_DATA payload");
			case Pm4::IT_DMA_DATA: return DecodeDmaCopy(packet, reader);
			case Pm4::IT_REWIND: return Rewind(packet, reader, acquired_rewinds);
			case Pm4::IT_NUM_INSTANCES:
				if (body.size() == 1 && body[0] > 0) {
					m_instances = body[0];
					m_indexed_indirect_instances_pending = false;
					return WalkAction::Continue;
				}
				break;
			case Pm4::IT_INDEX_BASE:
				if (body.size() == 2u && (body[0] & 1u) == 0 && body[1] <= 0xffffu) {
					m_index_base = DecodeAddress(body[0], body[1]);
					return WalkAction::Continue;
				}
				return reader.Reject(packet.location, "unsupported INDEX_BASE payload");
			case Pm4::IT_INDEX_BUFFER_SIZE:
				if (body.size() == 1u && body[0] != 0) {
					m_index_buffer_size = body[0];
					return WalkAction::Continue;
				}
				return reader.Reject(packet.location, "unsupported INDEX_BUFFER_SIZE payload");
			case Pm4::IT_DRAW_INDEX_INDIRECT:
				return DrawIndexedIndirect(packet, reader);
			case Pm4::IT_DRAW_INDEX_AUTO:
			case Pm4::IT_DRAW_INDEX_2:
			case Pm4::IT_DRAW_INDEX_OFFSET_2:
			case Pm4::IT_DRAW_INDIRECT: {
				const bool indirect = opcode == Pm4::IT_DRAW_INDIRECT;
				const auto bytes = m_registers.DrawSnapshotBytes() +
				                   (indirect ? sizeof(IndirectDraw) - sizeof(NeoGraphics::FirstDraw) : 0);
				if (bytes > MaxDrawSnapshotBytes - m_draw_snapshot_bytes) {
					return reader.Reject(packet.location, "Neo queue draw snapshot byte budget exceeded");
				}
				if (indirect) {
					return DrawIndirect(packet, reader, bytes);
				}
				if (m_indexed_indirect_instances_pending) {
					return reader.Reject(packet.location, "direct draw needs NUM_INSTANCES after indexed indirect draw");
				}
				auto draw = opcode == Pm4::IT_DRAW_INDEX_OFFSET_2
				                ? DrawIndexOffset(packet, reader)
				                : m_registers.SnapshotDraw(packet, m_instances, reader);
				if (!draw) {
					return WalkAction::Error;
				}
				m_draw_snapshot_bytes += bytes;
				return Append(packet, reader, std::move(*draw));
			}
			default: break;
		}
		return reader.Reject(packet.location, "unsupported graphics queue PM4 packet");
	}

private:
	void RememberSnapshot(uint64_t address, uint64_t bytes) {
		if (address != 0 && bytes != 0) {
			m_snapshots.push_back({address, bytes});
		}
	}

	VisitResult LocalCompletionLabel(const Packet& packet, GuestReader& reader) {
		constexpr size_t NopDwords = 10;
		constexpr size_t WriteDwords = 5;
		constexpr size_t ReleaseDwords = 8;
		constexpr uint32_t WriteControl = 0x00100200u;
		constexpr uint32_t ReleaseControl = 0x0000052du;
		constexpr uint32_t ReleaseActions = 0x20010000u;
		constexpr uint32_t WaitPoll = 0x19u;
		const auto words = packet.remaining;
		const auto& location = packet.location;
		if (m_root.address == 0 || m_root.address >= GuestAddressLimit || m_root.bytes > GuestAddressLimit - m_root.address ||
		    location.buffer_guest_va != m_root.address ||
		    location.header != KYTY_PM4(NopDwords, Pm4::IT_NOP, 0) ||
		    words.size() < NopDwords + WriteDwords || words[NopDwords] != KYTY_PM4(WriteDwords, Pm4::IT_WRITE_DATA, 0)) {
			return WalkAction::Continue;
		}
		const auto low = words[NopDwords + 2u];
		const auto high = words[NopDwords + 3u];
		const auto address = DecodeAddress(low, high);
		// Both authentic slots occupy one DWORD at offset +1 or +2 inside this exact plain NOP.
		const auto first_payload = m_root.address + (location.dword_offset + 1u) * sizeof(uint32_t);
		if (high > 0xffffu || (address != first_payload && address != first_payload + sizeof(uint32_t))) {
			return WalkAction::Continue;
		}
		const std::array suffix {
		    KYTY_PM4(WriteDwords, Pm4::IT_WRITE_DATA, 0), WriteControl, low, high, 0u,
		    KYTY_PM4(ReleaseDwords, Pm4::IT_RELEASE_MEM, 0), ReleaseControl, ReleaseActions, low, high, 1u, 0u, 0u,
		    KYTY_PM4(4, Pm4::IT_SET_UCONFIG_REG, 1u), Pm4::SQ_THREAD_TRACE_USERDATA_2, 0xc8010000u | high, low,
		    KYTY_PM4(7, Pm4::IT_WAIT_REG_MEM, 0), 0x13u, low, high, 1u, UINT32_MAX, WaitPoll,
		    KYTY_PM4(3, Pm4::IT_SET_UCONFIG_REG, 1u), Pm4::SQ_THREAD_TRACE_USERDATA_2, 0xc8000000u,
		};
		if (words.size() < NopDwords + suffix.size() ||
		    !std::ranges::equal(words.subspan(NopDwords, suffix.size()), suffix)) {
			return WalkAction::Continue;
		}
		const NeoPm4::PacketLocation write {location.buffer_guest_va, location.dword_offset + NopDwords, suffix[0]};
		constexpr uint64_t WordBytes = sizeof(uint32_t);
		if (!GuestWordAllowed(address, WordBytes, true) || !GuestWordAllowed(address, WordBytes, false)) {
			return reader.Reject(write, "unmapped local PM4 label", address);
		}
		if (m_operations > MaxOperations - 3u) {
			return reader.Reject(write, "Neo queue operation limit exceeded");
		}
		m_plan.operations.push_back({write, Release {{BarrierKind::WriteData, WriteControl, 0, address, WordBytes},
		                                           ReleaseData::Immediate32, 0, std::nullopt, m_root}});
		constexpr auto ReleaseOffset = NopDwords + WriteDwords;
		m_plan.operations.push_back({{location.buffer_guest_va, location.dword_offset + ReleaseOffset, suffix[WriteDwords]},
		                            Release {{BarrierKind::ReleaseMemory, ReleaseControl, ReleaseActions, address, WordBytes},
		                                     ReleaseData::Immediate32, 1, std::nullopt, m_root}});
		constexpr auto WaitOffset = ReleaseOffset + ReleaseDwords + 4u;
		m_plan.operations.push_back({{location.buffer_guest_va, location.dword_offset + WaitOffset, suffix[WaitOffset - NopDwords]},
		                            Wait {address, 1u, UINT32_MAX, WaitPoll}});
		m_operations += 3u;
		return {WalkAction::Continue, suffix.size()};
	}

	VisitResult DecodeWriteData(const Packet& packet, GuestReader& reader) {
		const auto body = packet.body;
		// ACE uploads consecutive DWORDs into GL2 memory, optionally requesting write confirmation.
		if (body.size() < 4u || (body[0] != 0x200u && body[0] != 0x00100200u)) {
			return reader.RejectWithPayload(packet, "unsupported compute WRITE_DATA controls");
		}
		const auto address = DecodeAddress(body[1], body[2]);
		const auto words = body.subspan(3u);
		if (!IsWordAddress(address, sizeof(uint32_t)) || address > GuestAddressLimit - words.size_bytes()) {
			return reader.Reject(packet.location, "invalid compute WRITE_DATA destination", address);
		}
		return Append(packet, reader, WriteData {body[0], address, {words.begin(), words.end()}});
	}

	VisitResult DecodeDmaCopy(const Packet& packet, GuestReader& reader) {
		const auto body = packet.body;
		// The observed CP-synchronous GL2 memory-to-memory transfer, with incrementing addresses.
		constexpr uint32_t ByteCountMask = 0x03ffffffu;
		if (body.size() != 6 || body[0] != 0xe0302000u ||
		    (body[5] & ~ByteCountMask) != 0x40000000u) {
			return reader.Reject(packet.location, "unsupported DMA_DATA controls");
		}
		const auto bytes = body[5] & ByteCountMask;
		if (bytes == 0 || (bytes & 3u) != 0) {
			return reader.Reject(packet.location, "unsupported DMA_DATA byte count");
		}
		const auto source = DecodeAddress(body[1], body[2]);
		const auto destination = DecodeAddress(body[3], body[4]);
		if (!IsWordAddress(source, 4) || !IsWordAddress(destination, 4) ||
		    source > GuestAddressLimit - bytes || destination > GuestAddressLimit - bytes ||
		    Overlaps({source, bytes}, {destination, bytes})) {
			return reader.Reject(packet.location, "invalid or overlapping DMA_DATA ranges", destination);
		}
		return Append(packet, reader, DmaCopy {source, destination, bytes});
	}

	VisitResult Append(const Packet& packet, GuestReader& reader, Operation operation,
	                   size_t extra_dwords = 0) {
		const auto limit = m_engine == QueueEngine::Compute ? MaxAceOperations : MaxOperations;
		if (m_operations == limit) {
			return reader.Reject(packet.location, "Neo queue operation limit exceeded");
		}
		m_plan.operations.push_back({packet.location, std::move(operation)});
		++m_operations;
		return {WalkAction::Continue, extra_dwords};
	}

	bool GuestWordAllowed(uint64_t addr, uint64_t bytes, bool writable) const {
		return IsWordAddress(addr, bytes) &&
		       (m_check_word == nullptr || m_check_word(addr, bytes, writable));
	}

	VisitResult DispatchDirect(const Packet& packet, GuestReader& reader) {
		const auto decoded = Pm4::DecodeDispatchDirect(packet.location.header, packet.body);
		if (!decoded) {
			return reader.Reject(packet.location, "invalid DISPATCH_DIRECT payload");
		}
		return Append(packet, reader, DirectCompute {SnapshotComputeRegisters(), *decoded});
	}

	VisitResult SetIndirectBase(const Packet& packet, GuestReader& reader, bool compute) {
		const auto body = packet.body;
		if (body.size() != 3 || body[0] != 1u || (body[1] & 7u) != 0 || body[2] > 0xffffu) {
			return reader.Reject(packet.location, compute ? "unsupported compute SET_BASE payload"
			                                             : "unsupported graphics SET_BASE payload");
		}
		const auto base = DecodeAddress(body[1], body[2]);
		if (base == 0) {
			return reader.Reject(packet.location, compute ? "invalid compute indirect argument base"
			                                             : "invalid graphics indirect draw base", base);
		}
		(compute ? m_compute_indirect_base : m_draw_indirect_base) = base;
		return WalkAction::Continue;
	}

	VisitResult DrawIndirect(const Packet& packet, GuestReader& reader, size_t snapshot_bytes) {
		const auto body = packet.body;
		if (body.size() != 4 || m_draw_indirect_base == 0 || body[1] != Pm4::SH_NOP ||
		    body[2] != Pm4::SH_NOP || body[3] != 2u) {
			return reader.Reject(packet.location, "unsupported graphics DRAW_INDIRECT payload");
		}
		const auto address = m_draw_indirect_base + body[0];
		constexpr auto bytes = sizeof(Pm4::DrawIndirectCommand);
		if ((address & 3u) != 0 || address > GuestAddressLimit - bytes) {
			return reader.Reject(packet.location, "invalid graphics indirect draw arguments", address);
		}
		for (uint64_t offset = 0; offset < bytes; offset += sizeof(uint32_t)) {
			if (!GuestWordAllowed(address + offset, sizeof(uint32_t), false)) {
				return reader.Reject(packet.location, "unreadable graphics indirect draw arguments",
				                     address + offset);
			}
		}
		m_draw_snapshot_bytes += snapshot_bytes;
		return Append(packet, reader, IndirectDraw {m_registers.SnapshotIndirectDraw(packet.location), address});
	}

	VisitResult DrawIndexedIndirect(const Packet& packet, GuestReader& reader) {
		constexpr auto ArgsBytes = sizeof(Pm4::DrawIndexedIndirectCommand);
		static_assert(ArgsBytes == 5u * sizeof(uint32_t));
		constexpr std::array Payload {0u, Pm4::SH_NOP, Pm4::SH_NOP, 0u};
		const auto index_bytes = uint64_t {m_index_buffer_size} * sizeof(uint16_t);
		const auto snapshot_bytes = m_registers.DrawSnapshotBytes() +
		                            sizeof(IndexedIndirectDraw) - sizeof(NeoGraphics::FirstDraw);
		if (packet.location.header != 0xc0032500u || !std::ranges::equal(packet.body, Payload) ||
		    (m_index_buffer_size != 0x30u && m_index_buffer_size != 6u) ||
		    m_draw_indirect_base == 0 || (m_draw_indirect_base & 7u) != 0 ||
		    m_draw_indirect_base > GuestAddressLimit - ArgsBytes ||
		    m_index_base == 0 || (m_index_base & 1u) != 0 ||
		    m_index_base > GuestAddressLimit - index_bytes ||
		    snapshot_bytes > MaxDrawSnapshotBytes - m_draw_snapshot_bytes) {
			return reader.Reject(packet.location, "unsupported graphics DRAW_INDEX_INDIRECT payload");
		}
		auto state = m_registers.SnapshotIndirectDraw(packet.location);
		if (state.uconfig.Value(Pm4::VGT_INDEX_TYPE) != 0x400u ||
		    state.uconfig.Value(Pm4::GE_INDX_OFFSET) != 0u) {
			return reader.Reject(packet.location, "unsupported graphics DRAW_INDEX_INDIRECT index state");
		}
		state.initiator = 0u;
		IndexedIndirectDraw draw {std::move(state), m_draw_indirect_base, m_index_base, m_index_buffer_size};
		const auto reject = [&](const char* reason, uint64_t address = 0) {
			if (m_capture_rejected_buffer) {
				m_plan.rejected_indexed_draw = std::move(draw);
			}
			return reader.Reject(packet.location, reason, address);
		};
		// The renderer owns shader identity and the ordered argument contents.
		// Only the captured offscreen triangle profile reaches deferred execution.
		if (!m_resumable || draw.draw.primitive_type != 4u || draw.draw.shader_stages != 0x02002000u ||
		    draw.draw.gs_back_program_guest_va != 0u) {
			return reject("unsupported graphics DRAW_INDEX_INDIRECT raster profile");
		}
		for (uint64_t offset = 0; offset < ArgsBytes; offset += sizeof(uint32_t)) {
			if (!GuestWordAllowed(m_draw_indirect_base + offset, sizeof(uint32_t), false)) {
				return reject("unreadable graphics DRAW_INDEX_INDIRECT argument word", m_draw_indirect_base + offset);
			}
		}
		for (uint64_t offset = 0; offset < index_bytes; offset += sizeof(uint32_t)) {
			if (!GuestWordAllowed(m_index_base + offset, sizeof(uint32_t), false)) {
				return reject("unreadable graphics DRAW_INDEX_INDIRECT U16 index backing", m_index_base + offset);
			}
		}
		const auto result = Append(packet, reader, std::move(draw));
		if (result.action == WalkAction::Continue) {
			m_draw_snapshot_bytes += snapshot_bytes;
			// The hardware leaves the instance count from the indirect record as subsequent state.
			m_indexed_indirect_instances_pending = true;
		}
		return result;
	}

	std::optional<NeoGraphics::FirstDraw> DrawIndexOffset(const Packet& packet, GuestReader& reader) const {
		const auto body = packet.body;
		constexpr uint32_t IndexCount = 6;
		constexpr uint64_t IndexBytes = IndexCount * sizeof(uint32_t);
		if (body.size() != 4 || body[0] != IndexCount || body[2] != IndexCount || body[3] != 0u ||
		    m_instances != 1u || m_index_buffer_size < IndexCount || body[1] > m_index_buffer_size - IndexCount) {
			reader.Reject(packet.location, "unsupported DRAW_INDEX_OFFSET_2 payload or index capacity");
			return std::nullopt;
		}
		const auto address = m_index_base + uint64_t {body[1]} * sizeof(uint32_t);
		if (m_index_base == 0 || (address & 3u) != 0 || address > GuestAddressLimit - IndexBytes) {
			reader.Reject(packet.location, "invalid DRAW_INDEX_OFFSET_2 U32 index range", address);
			return std::nullopt;
		}
		for (uint64_t offset = 0; offset < IndexBytes; offset += sizeof(uint32_t)) {
			if (!GuestWordAllowed(address + offset, sizeof(uint32_t), false)) {
				reader.Reject(packet.location, "unreadable DRAW_INDEX_OFFSET_2 index word", address + offset);
				return std::nullopt;
			}
		}
		return m_registers.SnapshotU32OffsetDraw(packet, m_instances,
		                                       {address, IndexCount, sizeof(uint32_t)}, reader);
	}

	VisitResult DispatchIndirect(const Packet& packet, GuestReader& reader) {
		const auto body = packet.body;
		constexpr uint32_t GroupWave64Initiator = Pm4::COMPUTE_DISPATCH_INITIATOR_COMPUTE_SHADER_EN |
		                                         Pm4::COMPUTE_DISPATCH_INITIATOR_ORDER_MODE;
		constexpr uint32_t GroupWave32Initiator = GroupWave64Initiator |
		    (Pm4::COMPUTE_DISPATCH_INITIATOR_CS_W32_EN_MASK << Pm4::COMPUTE_DISPATCH_INITIATOR_CS_W32_EN_SHIFT);
		constexpr uint32_t ThreadWave64Initiator = GroupWave64Initiator |
		    Pm4::COMPUTE_DISPATCH_INITIATOR_USE_THREAD_DIMENSIONS;
		constexpr uint32_t ThreadWave32Initiator = GroupWave32Initiator |
		    Pm4::COMPUTE_DISPATCH_INITIATOR_USE_THREAD_DIMENSIONS;
		const bool compute = m_engine == QueueEngine::Compute;
		const char* invalid = compute ? "unsupported compute DISPATCH_INDIRECT payload"
		                              : "unsupported graphics DISPATCH_INDIRECT payload";
		if ((compute ? body.size() != 3 || body[1] > 0xffffu
		             : body.size() != 2 || m_compute_indirect_base == 0)) {
			return reader.Reject(packet.location, invalid);
		}
		const auto initiator = body.back();
		const bool alternate = compute ? initiator == ThreadWave64Initiator || initiator == ThreadWave32Initiator
		                               : initiator == GroupWave32Initiator;
		if (initiator != GroupWave64Initiator && !alternate) {
			return reader.Reject(packet.location, invalid);
		}
		auto dispatch = SnapshotComputeRegisters();
		// Both variants still use the deferred triplet. Preserve the initiator and
		// register state so execution can distinguish thread counts from group counts.
		if (alternate &&
		    (!dispatch.program_guest_va || !dispatch.rsrc1 || !dispatch.rsrc2 || !dispatch.rsrc3 ||
		     std::ranges::any_of(dispatch.thread_registers, [](auto value) { return value.value_or(0u) == 0u; }))) {
			return reader.Reject(packet.location, invalid);
		}
		const auto address = compute ? DecodeAddress(body[0], body[1]) : m_compute_indirect_base + body[0];
		constexpr auto bytes = sizeof(Pm4::DispatchIndirectCommand);
		if (address == 0 || (address & 3u) != 0 || address > GuestAddressLimit - bytes) {
			return reader.Reject(packet.location, compute ? "invalid compute indirect argument range"
			                                             : "invalid graphics indirect argument range", address);
		}
		// Validate through the word-range callback without reading or snapshotting argument data.
		for (uint64_t offset = 0; offset < bytes; offset += sizeof(uint32_t)) {
			if (!GuestWordAllowed(address + offset, sizeof(uint32_t), false)) {
				return reader.Reject(packet.location, compute ? "unreadable compute indirect arguments"
				                                             : "unreadable graphics indirect arguments",
				                     address + offset);
			}
		}
		return Append(packet, reader, IndirectCompute {std::move(dispatch), address, initiator});
	}

	ComputeRegisters SnapshotComputeRegisters() const {
		const auto lo = m_registers.ShaderRegister(Pm4::COMPUTE_PGM_LO);
		const auto hi = m_registers.ShaderRegister(Pm4::COMPUTE_PGM_HI);
		ComputeRegisters dispatch {};
		if (lo && hi && *hi <= 0xffu) {
			dispatch.program_guest_va = (uint64_t {*lo} << 8u) | (uint64_t {*hi} << 40u);
		}
		dispatch.rsrc1 = m_registers.ShaderRegister(Pm4::COMPUTE_PGM_RSRC1);
		dispatch.rsrc2 = m_registers.ShaderRegister(Pm4::COMPUTE_PGM_RSRC2);
		dispatch.rsrc3 = m_registers.ShaderRegister(Pm4::COMPUTE_PGM_RSRC3);
		for (uint32_t axis = 0; axis < dispatch.thread_registers.size(); ++axis) {
			dispatch.thread_registers[axis] =
			    m_registers.ShaderRegister(Pm4::COMPUTE_NUM_THREAD_X + axis);
			dispatch.start[axis] = m_registers.ShaderRegister(Pm4::COMPUTE_START_X + axis);
		}
		for (uint32_t slot = 0; slot < dispatch.user_sgprs.size(); ++slot) {
			dispatch.user_sgprs[slot] = m_registers.ShaderRegister(Pm4::COMPUTE_USER_DATA_0 + slot);
		}
		return dispatch;
	}

	VisitResult Rewind(const Packet& packet, GuestReader& reader,
	                   std::optional<std::span<const uint64_t>> acquired_rewinds) {
		if (packet.body.size() != 1 || (packet.body[0] & ~RewindControlMask) != 0u) {
			return reader.Reject(packet.location, "unsupported IT_REWIND control word");
		}
		const auto control = packet.body[0];
		const bool ready   = (control & RewindReady) != 0;
		if (ready && !acquired_rewinds) {
			return WalkAction::Continue;
		}
		const auto buffer = packet.location.buffer_guest_va;
		const auto offset = (packet.location.dword_offset + 1u) * sizeof(uint32_t);
		if (buffer == 0 || buffer > std::numeric_limits<uint64_t>::max() - offset) {
			return reader.Reject(packet.location, "invalid IT_REWIND control address", buffer);
		}
		const auto addr = buffer + offset;
		if (!GuestWordAllowed(addr, sizeof(uint32_t), false)) {
			return reader.Reject(packet.location, "unreadable IT_REWIND control word", addr);
		}
		if (ready && acquired_rewinds &&
		    std::ranges::find(*acquired_rewinds, addr) != acquired_rewinds->end()) {
			return WalkAction::Continue;
		}
		m_rewind = RewindWait {packet.location, addr, control};
		return m_resumable ? WalkAction::Pause : WalkAction::Stop;
	}

	VisitResult AcquireMemory(const Packet& packet, GuestReader& reader) {
		const auto body = packet.body;
		if (body.size() != 7 || body[2] > 0xffu || body[4] > 0xffu || body[5] != 0x19u) {
			return reader.Reject(packet.location, "unsupported ACQUIRE_MEM payload");
		}
		const auto control = body[0];
		const auto actions = body[6];
		const bool measured_full_range =
		    body[1] == 0xfffffffeu && body[2] == 0xffu && body[3] == 1u && body[4] == 0u;
		const bool whole_cache = body[1] == 0u && body[2] == 0u && body[3] == 0u && body[4] == 0u;
		// PFP DB_ACTION_ENA + DB_DEST_BASE_ENA over the full 48-bit address space.
		// GCR_CNTL is zero, so this orders depth-cache work without requesting a GL2 writeback.
		const bool global_depth = control == GlobalDepthAcquireControl && actions == 0 && measured_full_range;
		// ME stalls on the eight CB destination bases and the DB destination base.
		// The observed graphics invalidation variant also requests no GL2 writeback.
		const bool global_cb_db_destination = control == 0x00007fc0u && measured_full_range &&
		    (actions == 0 || (m_engine == QueueEngine::Graphics && actions == 0x320u));
		// The stencil/reduction pass also orders the depth destination base alone.
		const bool global_depth_destination =
		    control == 0x80004000u && actions == 0 && body[1] == 0xffffffffu &&
		    body[2] == 0xffu && body[3] == 0u && body[4] == 0u;
		// Measured PFP and ME forms of this whole-cache invalidation have no GL2 writeback.
		// Native command resources are bound afresh from checked inputs for each fenced operation.
		const bool global_shader_invalidate =
		    (control == 0x80000000u || control == 0u) && actions == GlobalShaderInvalidateActions && whole_cache;
		// These graphics-queue ME invalidations also request no writeback.
		const bool compute_invalidate = control == 0u && whole_cache && (actions == 0x20380u || actions == 0x81u);
		const bool ace_upload_invalidate = m_engine == QueueEngine::Compute && control == 0u && whole_cache &&
		                                   (actions == 0x300u || actions == 0x380u);
		// ME color render-backend flush/invalidate for the measured full-resolution HDR allocation.
		// The acquire covers this byte range without requesting a GCR GL2 writeback.
		constexpr uint64_t HdrColorBytes = 0x1cc0000u;
		const auto acquire_base = DecodeAddress(body[3], body[4]) << 8u;
		const bool hdr_color_me_acquire = m_engine == QueueEngine::Graphics &&
		    control == HdrColorAcquireControl && actions == 0 && body[1] == HdrColorBytes / 256u && body[2] == 0u &&
		    acquire_base != 0 && (acquire_base & 0xffffu) == 0u && acquire_base <= GuestAddressLimit - HdrColorBytes;
		const bool supported = hdr_color_me_acquire ||
		    (control == 0 && (actions == 0x2d388u || actions == 0x2c380u)) ||
		    (control == 0x80000000u &&
		     (actions == 0x2c280u || actions == 0x9000u || actions == 0x20380u)) ||
		    (control == 0x82000000u && actions == 0) || global_depth ||
		    global_cb_db_destination || global_depth_destination || global_shader_invalidate || compute_invalidate ||
		    ace_upload_invalidate;
		if (!supported) {
			return reader.RejectWithPayload(packet, "unsupported ACQUIRE_MEM cache actions");
		}
		return Append(packet, reader,
		              Barrier {BarrierKind::AcquireMemory, control, actions,
		                       acquire_base,
		                       DecodeAddress(body[1], body[2]) << 8u});
	}

	VisitResult ReleaseMemory(const Packet& packet, GuestReader& reader) {
		const auto body = packet.body;
		if (body.size() != 7 || (body[1] & ~0xe7010000u) != 0 || (body[6] & ~0x07ffffffu) != 0) {
			return reader.Reject(packet.location, "unsupported RELEASE_MEM payload");
		}
		switch (body[0]) {
			case 0x0630e514u:
				// Cache flush/invalidate with GL2 writeback and an interrupt after the 64-bit label store.
				if (m_engine != QueueEngine::Graphics || packet.location.header != 0xc0064900u ||
				    body[1] != 0x42010000u || (body[2] | body[3]) == 0u || body[6] != 0u) {
					return reader.RejectWithPayload(packet, "unsupported render-cache RELEASE_MEM signal");
				}
				break;
			case RenderCacheReleaseControl:
			case 0x00000528u:
			case 0x0000052bu:
			case 0x0000052du:
			case 0x04000528u:
			case 0x06000528u:
			case 0x0630e528u: break;
			default: return reader.RejectWithPayload(packet, "unsupported RELEASE_MEM event actions");
		}
		const auto selector  = (body[1] >> 24u) & 7u;
		const auto data_code = body[1] >> 29u;
		if (selector > 4u || data_code > 3u) {
			return reader.Reject(packet.location,
			                     "unsupported RELEASE_MEM data or interrupt selector");
		}
		const auto addr = DecodeAddress(body[2], body[3]);
		// Single graphics queue semantics. kOnly and kSendIntCtx do not store a label.
		const auto data  = addr == 0 || selector == 1u || selector == 4u
		                       ? ReleaseData::None
		                       : static_cast<ReleaseData>(data_code);
		const auto bytes = ReleaseWidth(data);
		if (bytes != 0 && !GuestWordAllowed(addr, bytes, true)) {
			return reader.Reject(packet.location, "unwritable RELEASE_MEM word", addr);
		}
		const auto interrupt =
		    selector == 0 || selector == 3 ? std::nullopt : std::optional<uint32_t> {body[6]};
		return Append(packet, reader,
		              Release {{BarrierKind::ReleaseMemory, body[0], body[1], addr, bytes},
		                       data,
		                       DecodeAddress(body[4], body[5]),
		                       interrupt});
	}

	VisitResult WaitMemory(const Packet& packet, GuestReader& reader,
	                       std::span<const uint32_t> body, size_t extra_dwords) {
		const bool compute = m_engine == QueueEngine::Compute;
		if (body.size() != 6 || body[2] > (compute ? 0xffffu : 0x3ffffu) || body[5] > 0xffffu) {
			return reader.Reject(packet.location, "unsupported WAIT_REG_MEM payload");
		}
		const bool preflight_gate = !compute && extra_dwords != 0 && body[0] == 0x115u;
		const bool at_least = preflight_gate || (compute && body[0] == 0x15u);
		if (!at_least && body[0] != 0x13u) {
			return reader.Reject(packet.location, "unsupported WAIT_REG_MEM payload");
		}
		const auto addr = DecodeAddress(body[1], body[2]);
		if (!GuestWordAllowed(addr, sizeof(uint32_t), false)) {
			return reader.Reject(packet.location, "unreadable WAIT_REG_MEM word", addr);
		}
		const auto comparison = at_least ? WaitComparison::AtLeast : WaitComparison::Equal;
		return Append(packet, reader, Wait {addr, body[3], body[4], body[5], comparison, preflight_gate},
		              extra_dwords);
	}

	VisitResult WaitMemory64(const Packet& packet, GuestReader& reader, size_t extra_dwords) {
		const auto body = packet.body;
		// The tagged graphics threshold observes the preceding release through the same coherent label.
		const bool at_least = m_engine == QueueEngine::Graphics && body[0] == 0x04000015u &&
		                      body[5] == UINT32_MAX && body[6] == UINT32_MAX && body[7] == 0x19u;
		const bool equal = body[0] == 0x04000013u && body[7] <= 0xffffu;
		if (!equal && !at_least) {
			return reader.RejectWithPayload(packet, "unsupported WAIT_REG_MEM_64 payload");
		}
		const auto addr = DecodeAddress(body[1], body[2]);
		if (!GuestWordAllowed(addr, sizeof(uint64_t), false)) {
			return reader.Reject(packet.location, "unreadable WAIT_REG_MEM_64 word", addr);
		}
		const auto comparison = at_least ? WaitComparison::AtLeast : WaitComparison::Equal;
		return Append(packet, reader,
		              Wait {addr, DecodeAddress(body[3], body[4]), DecodeAddress(body[5], body[6]),
		                    body[7], comparison, false, sizeof(uint64_t)},
		              extra_dwords);
	}

	VisitResult CopyReferenceClock(const Packet& packet, GuestReader& reader) {
		const auto body = packet.body;
		// COPY_DATA GPU clock into coherent memory, in the observed 64-bit form.
		if (body.size() != 5 || body[0] != 0x06016209u || body[1] != 0 || body[2] != 0 ||
		    body[4] > 0xffffu) {
			return reader.Reject(packet.location, "unsupported COPY_DATA payload");
		}
		const auto addr = DecodeAddress(body[3], body[4]);
		if (!GuestWordAllowed(addr, sizeof(uint64_t), true)) {
			return reader.Reject(packet.location, "unwritable COPY_DATA reference clock word", addr);
		}
		return Append(packet, reader,
		              Release {{BarrierKind::CopyReferenceClock, body[0], 0, addr, sizeof(uint64_t)},
		                       ReleaseData::ReferenceClock, 0, std::nullopt});
	}

	VisitResult Tagged(const Packet& packet, GuestReader& reader) {
		const auto tag = packet.body[1];
		const bool compute = m_engine == QueueEngine::Compute;
		if (!compute) {
			switch (tag & 0xff000000u) {
				case Pm4::USERDATA_TAG_FLIP: return DecodeFlip(packet, reader);
				case Pm4::USERDATA_TAG_WAIT_FLIP_DONE: return DecodeWaitForFlip(packet, reader);
				case Pm4::USERDATA_TAG_RESET_QUEUE: return DecodeGraphicsReset(packet, reader);
				default: break;
			}
		}
		const auto words = packet.remaining;
		const auto tag_kind = tag & 0xffff0000u;
		const bool wait64 = tag_kind == 0xc8020000u;
		const size_t wait_dwords = wait64 ? 9u : 7u;
		const size_t end = 4u + wait_dwords;
		const auto wait_opcode = wait64 ? Pm4::IT_WAIT_REG_MEM_64 : Pm4::IT_WAIT_REG_MEM;
		if (packet.body.size() != 3 || (!wait64 && tag_kind != 0xc8010000u) ||
		    !Agc::AgcIsInternalDataPacket(packet.location.header, packet.body.data()) ||
		    words.size() < end + 3u || words[4] != KYTY_PM4(wait_dwords, wait_opcode, 0) ||
		    words[end] != KYTY_PM4(3, Pm4::IT_SET_UCONFIG_REG, compute ? 0 : 1) ||
		    words[end + 2u] != 0xc8000000u ||
		    !Agc::AgcIsInternalDataPacket(words[end], words.data() + end + 1u) ||
		    words[6] != packet.body[2] || words[7] != (tag & 0xffffu)) {
			return reader.Reject(packet.location, "unsupported AGC queue userdata block");
		}
		const Packet wait {
		    {packet.location.buffer_guest_va, packet.location.dword_offset + 4u, words[4]},
		    words.subspan(5, wait_dwords - 1u),
		    words.subspan(4),
		};
		const size_t consumed_after_begin = wait_dwords + 3u;
		return wait64 ? WaitMemory64(wait, reader, consumed_after_begin)
		              : WaitMemory(wait, reader, wait.body, consumed_after_begin);
	}

	VisitResult DecodeGraphicsReset(const Packet& packet, GuestReader& reader) {
		// AGC emits this full DCB reset as a tag and six companion packets. Any
		// saved context is popped before the context bank is reset, leaving it empty.
		constexpr auto ResetOperations = Pm4::ResetQueueOp::CxState | Pm4::ResetQueueOp::ShState |
		                                 Pm4::ResetQueueOp::UcState | Pm4::ResetQueueOp::InstanceCount |
		                                 Pm4::ResetQueueOp::IndexAttributes | Pm4::ResetQueueOp::BaseIndirectPointers |
		                                 Pm4::ResetQueueOp::PopContext;
		constexpr std::array reset {
		    KYTY_PM4(3, Pm4::IT_SET_UCONFIG_REG, 1u), Pm4::SQ_THREAD_TRACE_USERDATA_2,
		    Pm4::USERDATA_TAG_RESET_QUEUE | ResetOperations,
		    KYTY_PM4(2, Pm4::IT_NUM_INSTANCES, 0u), 1u,
		    KYTY_PM4(3, Pm4::IT_SET_UCONFIG_REG_INDEX, 0u), 0x20000000u | Pm4::VGT_INDEX_TYPE, 0x480u,
		    KYTY_PM4(3, Pm4::IT_INDEX_BASE, 0u), 0u, 0u,
		    KYTY_PM4(2, Pm4::IT_INDEX_BUFFER_SIZE, 0u), UINT32_MAX,
		    KYTY_PM4(4, Pm4::IT_SET_BASE, 0u) | 2u, 1u, 0u, 0u,
		    KYTY_PM4(4, Pm4::IT_SET_BASE, 0u), 1u, 0u, 0u,
		};
		const auto words = packet.remaining;
		if (packet.body.size() != 2u || words.size() < reset.size() ||
		    !std::ranges::equal(words.first(reset.size()), reset)) {
			return reader.Reject(packet.location, "unsupported AGC graphics queue reset block");
		}
		constexpr size_t IndexOffset = 5;
		const Packet index {
		    {packet.location.buffer_guest_va, packet.location.dword_offset + IndexOffset, words[IndexOffset]},
		    words.subspan(IndexOffset + 1u, 2u), words.subspan(IndexOffset),
		};
		// Neo indexed packets carry their own index address and capacity, so only the
		// indexed uconfig write is retained in the newly cleared register decoder.
		NeoGraphics::RegisterDecoder registers {NeoGraphics::RegisterDecoder::Storage::Compact};
		if (!registers.ReadRegisters(index, reader)) {
			return WalkAction::Error;
		}
		m_registers = std::move(registers);
		m_instances = 1u;
		m_indexed_indirect_instances_pending = false;
		m_compute_indirect_base = 0;
		m_draw_indirect_base = 0;
		m_index_base = 0;
		m_index_buffer_size = UINT32_MAX;
		return {WalkAction::Continue, reset.size() - 3u};
	}

	VisitResult DecodeFlip(const Packet& packet, GuestReader& reader) {
		const auto words = packet.remaining;
		if (packet.body.size() != 3 || words.size() < Pm4::FLIP_PACKET_DW ||
		    (words[2] & ~0xff8u) != (Pm4::USERDATA_TAG_FLIP | 0x10007u) ||
		    words[4] != KYTY_PM4(6, Pm4::IT_WRITE_DATA, 1) || words[5] != 0x06010000u ||
		    words[6] != 0xc343u || words[7] != 0 ||
		    words[10] != KYTY_PM4(8, Pm4::IT_RELEASE_MEM, 0) || words[11] != 0x06200504u ||
		    words[16] != 0 || words[17] == 0 || words[17] > 0x0fffffffu ||
		    words[18] != KYTY_PM4(Pm4::FLIP_PACKET_DW - 18u, Pm4::IT_NOP, 0)) {
			return reader.Reject(packet.location, "invalid AGC graphics flip block");
		}
		const auto index = DisplayIndex(words[2] >> 3u);
		const auto mode  = static_cast<int>((words[2] >> 8u) & 0xfu);
		const auto label = DecodeAddress(words[13], words[14]);
		const bool shown = index >= 0;
		if (index < -2 || mode < 1 || mode > 4 || words[3] > 0xffu ||
		    words[12] != (shown ? 0x42010000u : 0x02010000u) || words[15] != (shown ? 1u : 0u) ||
		    (shown ? !IsWordAddress(label, sizeof(uint64_t)) : label != 0)) {
			return reader.Reject(packet.location, "unsupported AGC graphics flip request", label);
		}
		const auto argument = std::bit_cast<int64_t>(DecodeAddress(words[8], words[9]));
		return Append(packet, reader,
		              Flip {{BarrierKind::ReleaseMemory, words[11], words[12]},
		                    static_cast<int>(words[17]),
		                    static_cast<int>(words[3]),
		                    index,
		                    mode,
		                    argument,
		                    label},
		              Pm4::FLIP_PACKET_DW - 4u);
	}

	VisitResult DecodeWaitForFlip(const Packet& packet, GuestReader& reader) {
		const auto words = packet.remaining;
		if (packet.body.size() != 2 || words.size() < Pm4::WAIT_FLIP_DONE_PACKET_DW ||
		    (words[2] & ~0x1fu) != Pm4::USERDATA_TAG_WAIT_FLIP_DONE || words[12] != words[0] ||
		    words[13] != Pm4::SQ_THREAD_TRACE_USERDATA_2 || words[14] != (words[2] | 0x20u) ||
		    words[15] != KYTY_PM4(Pm4::WAIT_FLIP_DONE_PACKET_DW - 15u, Pm4::IT_NOP, 0)) {
			return reader.Reject(packet.location, "invalid AGC safe-rendering wait block");
		}
		const auto       index   = DisplayIndex(words[2]);
		constexpr size_t Advance = Pm4::WAIT_FLIP_DONE_PACKET_DW - 3u;
		if (index == -1 || index == -2) {
			return words[3] == KYTY_PM4(9, Pm4::IT_NOP, 0)
			           ? VisitResult {WalkAction::Continue, Advance}
			           : VisitResult {reader.Reject(packet.location, "invalid blank-buffer wait")};
		}
		const auto label = DecodeAddress(words[5], words[6]);
		if (index < 0 || words[3] != KYTY_PM4(9, Pm4::IT_WAIT_REG_MEM_64, 0) ||
		    words[4] != 0x06000113u || words[6] > 0x3ffffu || words[7] != 0 || words[8] != 0 ||
		    words[9] != 0xffffffffu || words[10] != 0xffffffffu || words[11] != 0x40u ||
		    !IsWordAddress(label, sizeof(uint64_t))) {
			return reader.Reject(packet.location, "unsupported AGC safe-rendering wait", label);
		}
		return Append(packet, reader, WaitForFlip {label, index}, Advance);
	}

	Plan                         m_plan;
	CheckGuestWord               m_check_word;
	QueueEngine                  m_engine;
	bool                         m_resumable;
	bool                         m_capture_rejected_buffer;
	SnapshotRange                m_root;
	std::optional<RewindWait>     m_rewind;
	NeoGraphics::RegisterDecoder m_registers {NeoGraphics::RegisterDecoder::Storage::Compact};
	std::vector<SnapshotRange>   m_snapshots;
	uint64_t                     m_compute_indirect_base = 0;
	uint64_t                     m_draw_indirect_base = 0;
	uint64_t                     m_index_base = 0;
	uint32_t                     m_index_buffer_size = 0;
	uint32_t                     m_instances = 1;
	bool                         m_indexed_indirect_instances_pending = false;
	size_t                       m_operations = 0;
	size_t                       m_draw_snapshot_bytes = 0;
};

bool HasCallback(const Operation& operation, const Callbacks& callbacks) {
	return std::visit(
	    [&](const auto& value) -> bool {
		    using T = std::decay_t<decltype(value)>;
		    if constexpr (std::is_same_v<T, Barrier>) {
			    return callbacks.barrier;
		    } else if constexpr (std::is_same_v<T, Release>) {
			    return callbacks.barrier &&
			           (value.data == ReleaseData::None || callbacks.store_word) &&
			           (value.data != ReleaseData::ReferenceClock ||
			            callbacks.read_reference_clock) &&
			           (!value.interrupt_context || callbacks.interrupt);
		    } else if constexpr (std::is_same_v<T, Wait>) {
			    return callbacks.read_word;
		    } else if constexpr (std::is_same_v<T, NeoGraphics::FirstDraw>) {
			    return callbacks.draw || callbacks.draw_direct_batch;
		    } else if constexpr (std::is_same_v<T, IndirectDraw>) {
			    return callbacks.draw_indirect || callbacks.draw_indirect_batch;
		    } else if constexpr (std::is_same_v<T, IndexedIndirectDraw>) {
			    return callbacks.draw_indexed_indirect;
		    } else if constexpr (std::is_same_v<T, DirectCompute>) {
			    return callbacks.dispatch;
		    } else if constexpr (std::is_same_v<T, IndirectCompute>) {
			    return callbacks.dispatch_indirect;
		    } else if constexpr (std::is_same_v<T, Flip>) {
			    return callbacks.barrier && callbacks.flip;
		    } else if constexpr (std::is_same_v<T, DmaCopy>) {
			    return callbacks.dma_copy;
		    } else if constexpr (std::is_same_v<T, WriteData>) {
			    return callbacks.write_data;
		    } else {
			    return callbacks.wait_for_flip;
		    }
	    },
	    operation);
}

struct Executor {
	const Callbacks& callbacks;

	Step operator()(const Barrier& barrier) const {
		return callbacks.barrier(callbacks.user, barrier) ? Step::Complete : Step::Error;
	}

	Step operator()(const Release& release) const {
		if ((*this)(release.barrier) == Step::Error) {
			return Step::Error;
		}
		if (release.data == ReleaseData::Immediate32) {
			const auto value = static_cast<uint32_t>(release.value);
			if (!callbacks.store_word(release.barrier.address, &value, sizeof(value))) {
				return Step::Error;
			}
		} else if (release.data != ReleaseData::None) {
			const auto value = release.data == ReleaseData::ReferenceClock
			                       ? callbacks.read_reference_clock()
			                       : release.value;
			if (!callbacks.store_word(release.barrier.address, &value, sizeof(value))) {
				return Step::Error;
			}
		}
		constexpr uint32_t GraphicsInterruptEvent = 0;
		if (release.interrupt_context &&
		    !callbacks.interrupt(callbacks.user, GraphicsInterruptEvent,
		                         *release.interrupt_context)) {
			return Step::Error;
		}
		return Step::Complete;
	}

	Step operator()(const Wait& wait) const {
		const auto poll = [&](auto value) {
			if (!callbacks.read_word(wait.address, &value, sizeof(value))) {
				return Step::Error;
			}
			return WaitSatisfied(wait, value) ? Step::Complete : Step::Blocked;
		};
		return wait.bytes == sizeof(uint64_t) ? poll(uint64_t {0}) : poll(uint32_t {0});
	}

	Step operator()(const NeoGraphics::FirstDraw& draw) const {
		return callbacks.draw(callbacks.user, draw) ? Step::Complete : Step::Error;
	}

	Step operator()(const IndirectDraw& draw) const {
		return callbacks.draw_indirect(callbacks.user, draw) ? Step::Complete : Step::Error;
	}

	Step operator()(const IndexedIndirectDraw& draw) const {
		return callbacks.draw_indexed_indirect(callbacks.user, draw) ? Step::Complete : Step::Error;
	}

	Step operator()(const DirectCompute& dispatch) const {
		return callbacks.dispatch(callbacks.user, dispatch) ? Step::Complete : Step::Error;
	}

	Step operator()(const IndirectCompute& dispatch) const {
		return callbacks.dispatch_indirect(callbacks.user, dispatch) ? Step::Complete : Step::Error;
	}

	Step operator()(const Flip& flip) const {
		if ((*this)(flip.barrier) == Step::Error) {
			return Step::Error;
		}
		return callbacks.flip(callbacks.user, flip) ? Step::Complete : Step::Error;
	}

	Step operator()(const WaitForFlip& wait) const {
		return callbacks.wait_for_flip(callbacks.user, wait);
	}

	Step operator()(const DmaCopy& copy) const {
		return callbacks.dma_copy(callbacks.user, copy) ? Step::Complete : Step::Error;
	}

	Step operator()(const WriteData& write) const {
		return callbacks.write_data(callbacks.user, write) ? Step::Complete : Step::Error;
	}
};

} // namespace

bool EndsWithOffscreenFence(const Plan& plan) {
	if (plan.operations.empty()) {
		return false;
	}
	const auto* release = std::get_if<Release>(&plan.operations.back().value);
	return release && release->barrier.control == 0x0630e528u &&
	       release->barrier.actions == 0x40010000u &&
	       release->data == ReleaseData::Immediate64 && !release->interrupt_context;
}

static PlanResult PlanQueue(std::span<const uint32_t> commands, NeoPm4::ReadGuest read,
                            uint64_t commands_guest_va, CheckGuestWord check_word, QueueEngine engine,
                            std::optional<std::span<const uint64_t>> acquired_rewinds,
                            bool capture_rejected_buffer) {
	PlanResult result;
	Planner planner(check_word, {commands_guest_va, commands.size_bytes()}, engine, capture_rejected_buffer);
	const auto outcome = NeoPm4::Walk(
	    commands, read, commands_guest_va,
	    [&planner, acquired_rewinds](const Packet& packet, GuestReader& reader) {
	        return planner.Visit(packet, reader, acquired_rewinds);
	    },
	    result.error, capture_rejected_buffer,
	    engine == QueueEngine::Compute ? NeoPm4::MaxAceDwords : NeoPm4::MaxDwords);
	if ((outcome == WalkAction::Continue || outcome == WalkAction::Stop) &&
	    planner.CheckWriteDestinations(result.error)) {
		if (outcome == WalkAction::Continue) {
			result.plan = planner.TakePlan();
		} else {
			result.rewind = planner.RewindState();
			result.offscreen_fence_before_rewind =
			    result.rewind && EndsWithOffscreenFence(planner.TakePlan());
		}
		const auto needs_snapshots = [](const OrderedOperation& operation) {
			if (const auto* release = std::get_if<Release>(&operation.value); release && release->local_pm4_root) {
				return true;
			}
			const auto* wait = std::get_if<Wait>(&operation.value);
			return wait && wait->preflight_gate;
		};
		if (engine == QueueEngine::Compute || outcome == WalkAction::Stop ||
		    (result.plan && std::ranges::any_of(result.plan->operations, needs_snapshots))) {
			const auto ranges = planner.SnapshotRanges();
			result.snapshots.assign(ranges.begin(), ranges.end());
		}
	} else if (result.error) {
		result.diagnostic_prefix = planner.TakePlan();
	}
	return result;
}

PlanResult PlanGraphics(std::span<const uint32_t> commands, NeoPm4::ReadGuest read,
                        uint64_t commands_guest_va, CheckGuestWord check_word,
                        std::optional<std::span<const uint64_t>> acquired_rewinds,
                        bool capture_rejected_buffer) {
	return PlanQueue(commands, read, commands_guest_va, check_word, QueueEngine::Graphics,
	                 acquired_rewinds, capture_rejected_buffer);
}

PlanResult PlanCompute(std::span<const uint32_t> commands, NeoPm4::ReadGuest read,
                       uint64_t commands_guest_va, CheckGuestWord check_word,
                       bool capture_rejected_buffer) {
	return PlanQueue(commands, read, commands_guest_va, check_word, QueueEngine::Compute,
	                 std::nullopt, capture_rejected_buffer);
}

struct ResumablePlanner::Impl {
	Impl(CheckGuestWord check_word, SnapshotRange root, bool capture_rejected_buffer)
	    : planner(check_word, root, QueueEngine::Graphics, capture_rejected_buffer, true) {}

	auto Visitor(std::span<const uint64_t> acquired_rewinds) {
		return [this, acquired_rewinds](const Packet& packet, GuestReader& reader) {
			return planner.Visit(packet, reader, acquired_rewinds);
		};
	}

	SegmentResult Finish(WalkAction outcome, std::optional<NeoPm4::Error> error) {
		if ((outcome != WalkAction::Continue && outcome != WalkAction::Pause) ||
		    !planner.CheckWriteDestinations(error)) {
			auto prefix = planner.TakePlan();
			return {.error = std::move(error),
			        .diagnostic_prefix = prefix.operations.empty() && !prefix.rejected_indexed_draw
			                                 ? std::nullopt : std::optional {std::move(prefix)}};
		}
		published_snapshot_count = planner.SnapshotRanges().size();
		ValidatedSegment segment {planner.TakePlan()};
		if (outcome == WalkAction::Pause) {
			can_resume = true;
			return {.continuation = QueueContinuation {std::move(segment), *planner.RewindState()}};
		}
		return {.complete = std::move(segment)};
	}

	Planner              planner;
	NeoPm4::ResumableWalk walk;
	size_t               published_snapshot_count = 0;
	bool                 can_resume = false;
};

ResumablePlanner::ResumablePlanner() = default;
ResumablePlanner::~ResumablePlanner() = default;

SegmentResult ResumablePlanner::Begin(std::span<const uint32_t> commands, NeoPm4::ReadGuest read,
                                      uint64_t commands_guest_va, CheckGuestWord check_word,
                                      std::span<const uint64_t> acquired_rewinds,
                                      bool capture_rejected_buffer) {
	if (m_impl) {
		return {.error = NeoPm4::Error {{commands_guest_va}, "resumable Neo queue already started",
		                               0, std::nullopt}};
	}
	m_impl = std::make_unique<Impl>(check_word, SnapshotRange {commands_guest_va, commands.size_bytes()},
	                                capture_rejected_buffer);
	std::optional<NeoPm4::Error> error;
	const auto outcome = m_impl->walk.Begin(commands, read, commands_guest_va,
	                                        m_impl->Visitor(acquired_rewinds), error, capture_rejected_buffer);
	return m_impl->Finish(outcome, std::move(error));
}

SegmentResult ResumablePlanner::Resume(uint32_t acquired_control,
                                       std::span<const uint64_t> acquired_rewinds) {
	if (!m_impl || !std::exchange(m_impl->can_resume, false)) {
		return {.error = NeoPm4::Error {{}, "resumable Neo queue is not paused", 0, std::nullopt}};
	}
	std::optional<NeoPm4::Error> error;
	const auto outcome = m_impl->walk.Resume(acquired_control, m_impl->Visitor(acquired_rewinds), error);
	return m_impl->Finish(outcome, std::move(error));
}

std::span<const SnapshotRange> ResumablePlanner::SnapshotRanges() const {
	return m_impl ? m_impl->planner.SnapshotRanges().first(m_impl->published_snapshot_count)
	              : std::span<const SnapshotRange> {};
}

std::span<const NeoPm4::BufferCursor> ResumablePlanner::PendingBuffers() const {
	return m_impl && m_impl->can_resume ? m_impl->walk.PendingBuffers()
	                                    : std::span<const NeoPm4::BufferCursor> {};
}

RunResult RunGraphics(const Plan& plan, size_t& next_operation, const Callbacks& callbacks) {
	if (next_operation > plan.operations.size()) {
		return {Step::Error, std::nullopt, "invalid Neo queue cursor"};
	}

	const auto remaining = std::span {plan.operations}.subspan(next_operation);
	for (const auto& operation: remaining) {
		if (!HasCallback(operation.value, callbacks)) {
			return {Step::Error, operation.location, "required Neo queue effect is unavailable"};
		}
		if (callbacks.check_operation && !callbacks.check_operation(callbacks.user, operation)) {
			return {Step::Error, operation.location, "Neo renderer rejected a queue operation"};
		}
	}
	const Executor execute {callbacks};
	while (next_operation < plan.operations.size()) {
		const auto& operation = plan.operations[next_operation];
		const bool indirect = std::holds_alternative<IndirectDraw>(operation.value);
		const auto draw_batch = indirect ? callbacks.draw_indirect_batch :
		    std::holds_alternative<NeoGraphics::FirstDraw>(operation.value) ? callbacks.draw_direct_batch : nullptr;
		if (draw_batch) {
			const auto tail = std::span {plan.operations}.subspan(next_operation);
			const auto end = std::ranges::find_if_not(tail, [&](const auto& entry) {
				return entry.value.index() == operation.value.index();
			});
			const auto batch = tail.first(static_cast<size_t>(end - tail.begin()));
			if (const auto failed = draw_batch(callbacks.user, batch)) {
				return {Step::Error, batch[std::min(*failed, batch.size() - 1u)].location,
				        indirect ? "Neo indirect draw batch failed" : "Neo direct draw batch failed"};
			}
			next_operation += batch.size();
			continue;
		}
		const auto step = std::visit(execute, operation.value);
		if (step != Step::Complete) {
			return {step, operation.location,
			        step == Step::Error ? "Neo queue effect failed" : "Neo queue wait is pending"};
		}
		++next_operation;
	}
	return {};
}

} // namespace Libs::Graphics::NeoQueue
