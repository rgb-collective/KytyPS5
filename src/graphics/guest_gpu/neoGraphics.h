#ifndef GRAPHICS_GUEST_GPU_NEO_GRAPHICS_H_
#define GRAPHICS_GUEST_GPU_NEO_GRAPHICS_H_

#include "graphics/guest_gpu/neoPm4.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace Libs::Graphics::NeoGraphics {

using NeoPm4::PacketLocation;
using NeoPm4::ReadGuest;
using PreflightError = NeoPm4::Error;

struct RegisterWrite {
	uint32_t offset;
	uint32_t encoded_offset;
	uint32_t value;
};

struct RegisterValue {
	uint32_t offset;
	uint32_t value;
};

struct RegisterBank {
	// Diagnostic history includes duplicate offsets and register selectors.
	std::vector<RegisterWrite> writes;

	[[nodiscard]] std::optional<uint32_t> Value(uint32_t offset) const {
		if (!m_pages.empty()) {
			const auto [number, slot] = PageLocation(offset);
			const auto it = FindPage(number);
			if (it != m_pages.end() && (*it)->number == number &&
			    ((*it)->present & (1u << slot)) != 0) {
				return (*it)->values[slot];
			}
			return std::nullopt;
		}
		for (auto it = writes.rbegin(); it != writes.rend(); ++it) {
			if (it->offset == offset) {
				return it->value;
			}
		}
		return std::nullopt;
	}

	// Compact snapshots retain the current value per normalized register offset.
	[[nodiscard]] std::vector<RegisterValue> CompactValues() const {
		std::vector<RegisterValue> values;
		for (const auto& page: m_pages) {
			for (uint32_t slot = 0; slot < RegistersPerPage; ++slot) {
				if ((page->present & (1u << slot)) != 0) {
					values.push_back({page->number * RegistersPerPage + slot, page->values[slot]});
				}
			}
		}
		return values;
	}

private:
	friend class RegisterDecoder;

	static constexpr uint32_t RegistersPerPage = 32;
	// Include allocator and shared ownership metadata in the queue estimate.
	static constexpr size_t AllocationOverhead = 64;

	struct Page {
		uint32_t number;
		uint32_t present = 0;
		std::array<uint32_t, RegistersPerPage> values {};
	};

	using PageRef = std::shared_ptr<Page>;
	std::vector<PageRef> m_pages;

	static std::pair<uint32_t, uint32_t> PageLocation(uint32_t offset) {
		return {offset / RegistersPerPage, offset % RegistersPerPage};
	}

	std::vector<PageRef>::const_iterator FindPage(uint32_t number) const {
		return std::ranges::lower_bound(m_pages, number, {}, &Page::number);
	}

	void Record(RegisterWrite write, bool retain_history) {
		if (retain_history) {
			writes.push_back(write);
			return;
		}
		const auto [number, slot] = PageLocation(write.offset);
		const auto found = FindPage(number);
		auto it = m_pages.begin() + (found - m_pages.cbegin());
		if (it == m_pages.end() || (*it)->number != number) {
			it = m_pages.insert(it, std::make_shared<Page>(Page {.number = number}));
		}
		const uint32_t bit = 1u << slot;
		auto& page = *it;
		if ((page->present & bit) != 0 && page->values[slot] == write.value) {
			return;
		}
		if (page.use_count() > 1) {
			page = std::make_shared<Page>(*page);
		}
		page->present |= bit;
		page->values[slot] = write.value;
	}

	[[nodiscard]] size_t SnapshotStorageBytes() const {
		if (m_pages.empty()) {
			return writes.empty() ? 0 : AllocationOverhead + sizeof(RegisterWrite) * writes.size();
		}
		const auto new_pages = std::ranges::count_if(m_pages, [](const PageRef& page) {
			return page.use_count() == 1;
		});
		return AllocationOverhead + sizeof(PageRef) * m_pages.size() +
		       (AllocationOverhead + sizeof(Page)) * static_cast<size_t>(new_pages);
	}
};

struct ShaderState {
	uint64_t program_guest_va = 0;
	uint32_t rsrc1            = 0;
	uint32_t rsrc2            = 0;
};

struct ColorTarget {
	uint64_t base_guest_va = 0;
	uint32_t info          = 0;
	uint32_t attrib        = 0;
	uint32_t attrib2       = 0;
	uint32_t attrib3       = 0;
	uint32_t dcc_control   = 0;
	uint32_t write_mask    = 0;
	uint32_t width         = 0;
	uint32_t height        = 0;
};

struct IndexInput {
	uint64_t guest_va;
	uint32_t capacity;
	uint8_t  element_bytes = sizeof(uint16_t);
};

struct FirstDraw {
	PacketLocation location;
	uint32_t       vertex_count   = 0;
	uint32_t       instance_count = 1;
	uint32_t       initiator      = 0;
	std::optional<IndexInput> indices;
	uint32_t       primitive_type = 0;
	uint32_t       shader_stages  = 0;
	ShaderState    gs {};
	ShaderState    ps {};
	// The Prospero merged ES/GS entry point is gs.program_guest_va. A split
	// program can additionally specify a separate GS entry point in PGM_LO/HI_GS.
	uint64_t     gs_back_program_guest_va = 0;
	ColorTarget  color0 {};
	RegisterBank context;
	RegisterBank shader;
	RegisterBank uconfig;
};

struct PreflightResult {
	std::optional<FirstDraw>      draw;
	std::optional<PreflightError> error;
};

class RegisterDecoder {
public:
	enum class Storage { DiagnosticHistory, Compact };

	explicit RegisterDecoder(Storage storage = Storage::DiagnosticHistory)
	    : m_retain_history(storage == Storage::DiagnosticHistory) {}

	[[nodiscard]] static bool IsRegisterPacket(uint32_t opcode) {
		switch (opcode) {
			case Pm4::IT_SET_CONTEXT_REG:
			case Pm4::IT_SET_SH_REG:
			case Pm4::IT_SET_UCONFIG_REG:
			case Pm4::IT_SET_UCONFIG_REG_INDEX:
			case Pm4::IT_SET_CONTEXT_REG_INDIRECT:
			case Pm4::IT_SET_SH_REG_INDIRECT:
			case Pm4::IT_SET_UCONFIG_REG_INDIRECT: return true;
			default: return false;
		}
	}

	bool ReadRegisters(const NeoPm4::Packet& packet, NeoPm4::GuestReader& reader) {
		const auto& location = packet.location;
		const auto  body     = packet.body;
		const auto  opcode   = location.Opcode();
		const auto  flags    = location.header & 0xffu;
		if (!IsRegisterPacket(opcode) ||
		    (flags != 0 && !(flags == 4u && opcode == Pm4::IT_SET_UCONFIG_REG))) {
			reader.Reject(location, "unsupported register packet form");
			return false;
		}
		if (opcode == Pm4::IT_SET_UCONFIG_REG_INDEX) {
			constexpr uint32_t indexed_vgt_index_type = 0x20000000u | Pm4::VGT_INDEX_TYPE;
			if (body.size() != 2 || body[0] != indexed_vgt_index_type) {
				reader.Reject(location, "unsupported indexed uconfig register selector");
				return false;
			}
			m_uconfig.Record({Pm4::VGT_INDEX_TYPE, body[0], body[1]}, m_retain_history);
			return true;
		}
		const bool context =
		    opcode == Pm4::IT_SET_CONTEXT_REG || opcode == Pm4::IT_SET_CONTEXT_REG_INDIRECT;
		const bool shader = opcode == Pm4::IT_SET_SH_REG || opcode == Pm4::IT_SET_SH_REG_INDIRECT;
		const uint32_t count    = context ? Pm4::CX_NUM : shader ? Pm4::SH_NUM : Pm4::UC_NUM;
		const uint32_t nop      = context ? Pm4::CX_NOP : shader ? Pm4::SH_NOP : Pm4::UC_NOP;
		auto&          regs     = context ? m_context : shader ? m_shader : m_uconfig;
		const bool     indirect = opcode == Pm4::IT_SET_CONTEXT_REG_INDIRECT ||
		                      opcode == Pm4::IT_SET_SH_REG_INDIRECT ||
		                      opcode == Pm4::IT_SET_UCONFIG_REG_INDIRECT;
		if (indirect) {
			if (body.size() != 4 || body[2] != 0x80000000u || (body[3] & ~0x3fffu) != 0) {
				reader.Reject(location, "unsupported indirect register table form");
				return false;
			}
			if (body[3] == 0) {
				return true;
			}
			const auto            address = NeoPm4::DecodeAddress(body[0] & ~3u, body[1]);
			std::vector<uint32_t> words;
			if (!reader.ReadRegisterWords(location, address, body[3] * 2u, words)) {
				return false;
			}
			const auto ignored = [&](uint32_t encoded, uint32_t index) {
				return index == nop || ((context || shader) && encoded == 0xffffffffu);
			};
			for (size_t i = 0; i < words.size(); i += 2) {
				const auto encoded = words[i];
				const auto index   = encoded & ~register_selector_mask;
				if (index >= count && !ignored(encoded, index)) {
					reader.Reject(location, "indirect register offset outside register bank",
					              address, encoded);
					return false;
				}
			}
			for (size_t i = 0; i < words.size(); i += 2) {
				const auto encoded = words[i];
				const auto index   = encoded & ~register_selector_mask;
				if (!ignored(encoded, index)) {
					regs.Record({index, encoded, words[i + 1]}, m_retain_history);
				}
			}
			return true;
		}

		if (body.size() < 2) {
			reader.Reject(location, "missing direct register values");
			return false;
		}
		const auto encoded = body[0];
		const auto index   = shader ? encoded : encoded & ~register_selector_mask;
		if ((location.header & 4u) != 0) {
			// AGC wraps a 32-bit wait with command-stream tracing data in this register.
			if (encoded == Pm4::SQ_THREAD_TRACE_USERDATA_2 &&
			    ((body.size() == 3 && (body[1] & 0xffff0000u) == 0xc8010000u) ||
			     (body.size() == 2 && body[1] == 0xc8000000u))) {
				return true;
			}
			reader.Reject(location, "unsupported AGC user-data register packet", 0, encoded);
			return false;
		}
		if (index == nop && ((!shader && !context) || body.size() == 2)) {
			return true;
		}
		if (index >= count || body.size() - 1 > count - index || index == nop) {
			reader.Reject(location, "direct register range outside supported register bank", 0,
			              encoded);
			return false;
		}
		for (uint32_t i = 0; i < body.size() - 1; ++i) {
			regs.Record({index + i, encoded + i, body[i + 1]}, m_retain_history);
		}
		return true;
	}

	[[nodiscard]] std::optional<FirstDraw> SnapshotDraw(const NeoPm4::Packet& packet,
	                                                    uint32_t              instance_count,
	                                                    NeoPm4::GuestReader&  reader) const {
		const auto body = packet.body;
		const auto opcode = packet.location.Opcode();
		const bool indexed = opcode == Pm4::IT_DRAW_INDEX_2;
		if ((packet.location.header & 0xffu) != 0) {
			reader.Reject(packet.location, "unsupported draw packet flags");
			return std::nullopt;
		}
		std::optional<IndexInput> indices;
		if (indexed) {
			const auto layout = m_uconfig.Value(Pm4::VGT_INDEX_TYPE);
			if (body.size() != 5 || body[4] != 0 || body[3] == 0 || body[0] < body[3] ||
			    body[0] > 8192 || (body[1] & 1u) != 0 || body[2] > 0xffffu ||
			    (layout != 0u && layout != 0x400u)) {
				reader.Reject(packet.location, "unsupported DRAW_INDEX_2 U16 payload");
				return std::nullopt;
			}
			indices = IndexInput {NeoPm4::DecodeAddress(body[1], body[2]), body[0]};
			if (indices->guest_va == 0 || indices->guest_va + uint64_t {body[0]} * 2u >
			                                  (uint64_t {1} << 48u)) {
				reader.Reject(packet.location, "invalid DRAW_INDEX_2 address");
				return std::nullopt;
			}
		} else if (opcode != Pm4::IT_DRAW_INDEX_AUTO || body.size() != 2 ||
		           (body[1] & ~0x22u) != 0 || (body[1] & 2u) == 0) {
			reader.Reject(packet.location, "unsupported DRAW_INDEX_AUTO payload");
			return std::nullopt;
		}
		return SnapshotDrawState(packet.location, indexed ? body[3] : body[0], instance_count,
		                         indexed ? body[4] : body[1], indices);
	}

	[[nodiscard]] FirstDraw SnapshotIndirectDraw(PacketLocation location) const {
		// Counts and start offsets come from the ordered argument record.
		return SnapshotDrawState(location, 0, 0, 2, std::nullopt);
	}

	[[nodiscard]] std::optional<FirstDraw> SnapshotU32OffsetDraw(const NeoPm4::Packet& packet,
	                                                           uint32_t instance_count,
	                                                           IndexInput indices,
	                                                           NeoPm4::GuestReader& reader) const {
		if (m_uconfig.Value(Pm4::VGT_INDEX_TYPE) != 0x481u) {
			reader.Reject(packet.location, "unsupported DRAW_INDEX_OFFSET_2 index type");
			return std::nullopt;
		}
		return SnapshotDrawState(packet.location, packet.body[2], instance_count, packet.body[3], indices);
	}

	[[nodiscard]] std::optional<uint32_t> ShaderRegister(uint32_t offset) const {
		return m_shader.Value(offset);
	}

	[[nodiscard]] size_t DrawSnapshotBytes() const {
		return sizeof(FirstDraw) + m_context.SnapshotStorageBytes() +
		       m_shader.SnapshotStorageBytes() + m_uconfig.SnapshotStorageBytes();
	}

private:
	[[nodiscard]] FirstDraw SnapshotDrawState(PacketLocation location, uint32_t vertex_count,
	                                          uint32_t instance_count, uint32_t initiator,
	                                          std::optional<IndexInput> indices) const {
		FirstDraw draw {
		    .location       = location,
		    .vertex_count   = vertex_count,
		    .instance_count = instance_count,
		    .initiator      = initiator,
		    .indices        = indices,
		    .context        = m_context,
		    .shader         = m_shader,
		    .uconfig        = m_uconfig,
		};
		draw.primitive_type = draw.uconfig.Value(Pm4::VGT_PRIMITIVE_TYPE).value_or(0);
		const auto& cx      = draw.context;
		const auto& sh      = draw.shader;
		draw.shader_stages  = cx.Value(Pm4::VGT_SHADER_STAGES_EN).value_or(0);
		draw.gs = {DecodeProgramAddress(sh, Pm4::SPI_SHADER_PGM_LO_ES, Pm4::SPI_SHADER_PGM_HI_ES),
		           sh.Value(Pm4::SPI_SHADER_PGM_RSRC1_GS).value_or(0),
		           sh.Value(Pm4::SPI_SHADER_PGM_RSRC2_GS).value_or(0)};
		draw.gs_back_program_guest_va =
		    DecodeProgramAddress(sh, Pm4::SPI_SHADER_PGM_LO_GS, Pm4::SPI_SHADER_PGM_HI_GS);
		draw.ps = {DecodeProgramAddress(sh, Pm4::SPI_SHADER_PGM_LO_PS, Pm4::SPI_SHADER_PGM_HI_PS),
		           sh.Value(Pm4::SPI_SHADER_PGM_RSRC1_PS).value_or(0),
		           sh.Value(Pm4::SPI_SHADER_PGM_RSRC2_PS).value_or(0)};

		auto& color = draw.color0;
		color.base_guest_va =
		    DecodeProgramAddress(cx, Pm4::CB_COLOR0_BASE, Pm4::CB_COLOR0_BASE_EXT);
		color.info        = cx.Value(Pm4::CB_COLOR0_INFO).value_or(0);
		color.attrib      = cx.Value(Pm4::CB_COLOR0_ATTRIB).value_or(0);
		color.attrib3     = cx.Value(Pm4::CB_COLOR0_ATTRIB3).value_or(0);
		color.dcc_control = cx.Value(Pm4::CB_COLOR0_DCC_CONTROL).value_or(0);
		color.write_mask  = cx.Value(Pm4::CB_TARGET_MASK).value_or(0) & 0xfu;
		if (const auto attrib2 = cx.Value(Pm4::CB_COLOR0_ATTRIB2)) {
			color.attrib2 = *attrib2;
			color.width   = KYTY_PM4_GET(color.attrib2, CB_COLOR0_ATTRIB2, MIP0_WIDTH) + 1u;
			color.height  = KYTY_PM4_GET(color.attrib2, CB_COLOR0_ATTRIB2, MIP0_HEIGHT) + 1u;
		}
		return draw;
	}

	static uint64_t DecodeProgramAddress(const RegisterBank& regs, uint32_t low, uint32_t high) {
		return (static_cast<uint64_t>(regs.Value(low).value_or(0)) << 8u) |
		       (static_cast<uint64_t>(regs.Value(high).value_or(0) & 0xffu) << 40u);
	}

	static constexpr uint32_t register_selector_mask = 0x70000000u;

	bool m_retain_history;
	RegisterBank m_context;
	RegisterBank m_shader;
	RegisterBank m_uconfig;
};

// Inspect register programming from a fresh submission up to its first draw. Known
// synchronization packets are traversed without performing waits, memory writes,
// cache operations, or events. Nested command and register buffers use the reader.
[[nodiscard]] inline PreflightResult Preflight(std::span<const uint32_t> commands, ReadGuest read,
                                               uint64_t root_guest_va = 0) {
	using NeoPm4::WalkAction;
	PreflightResult result;
	RegisterDecoder registers;
	uint32_t        instance_count = 1;
	const auto      visitor = [&](const NeoPm4::Packet& packet, NeoPm4::GuestReader& reader) {
        const auto& location = packet.location;
        const auto  flags    = location.header & 0xffu;
        const auto  opcode   = location.Opcode();
        const auto  body     = packet.body;
        if (RegisterDecoder::IsRegisterPacket(opcode)) {
            return registers.ReadRegisters(packet, reader) ? WalkAction::Continue
			                                                    : WalkAction::Error;
        }
        if (flags != 0) {
            return reader.Reject(location, "unsupported PM4 header flags before first draw");
        }
        switch (opcode) {
            case Pm4::IT_NOP:
            case Pm4::IT_INDIRECT_BUFFER: break;
            case Pm4::IT_EVENT_WRITE:
            case Pm4::IT_PFP_SYNC_ME:
                if (body.size() != 1) {
                    return reader.Reject(location, "unsupported event or sync packet length");
                }
                break;
            case Pm4::IT_ACQUIRE_MEM:
            case Pm4::IT_RELEASE_MEM:
                if (body.size() != 7) {
                    return reader.Reject(location, "unsupported memory barrier packet length");
                }
                break;
            case Pm4::IT_WAIT_REG_MEM:
                if (body.size() != 6 || (body[0] & 0x10u) == 0) {
                    return reader.Reject(location, "unsupported memory wait packet form");
                }
                break;
            case Pm4::IT_NUM_INSTANCES:
                if (body.size() != 1) {
                    return reader.Reject(location, "unsupported instance count packet length");
                }
                instance_count = body[0];
                break;
            case Pm4::IT_DRAW_INDEX_AUTO:
            case Pm4::IT_DRAW_INDEX_2:
                result.draw = registers.SnapshotDraw(packet, instance_count, reader);
                return result.draw ? WalkAction::Stop : WalkAction::Error;
            default: return reader.Reject(location, "unsupported PM4 opcode before first draw");
        }
        return WalkAction::Continue;
	};
	if (NeoPm4::Walk(commands, read, root_guest_va, visitor, result.error) ==
	    WalkAction::Continue) {
		result.error = PreflightError {{root_guest_va, commands.size(), 0},
		                               "no draw in guest submission",
		                               0,
		                               std::nullopt};
	}
	return result;
}

} // namespace Libs::Graphics::NeoGraphics

#endif // GRAPHICS_GUEST_GPU_NEO_GRAPHICS_H_
