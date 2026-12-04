#include "graphics/guest_gpu/pm4.h"

#include "common/assert.h"
#include "common/file.h"

#include <algorithm>
#include <array>

namespace Libs::Graphics::Pm4 {

namespace {

enum class PacketType : uint32_t { Type0, Type1, Type2, Type3 };

constexpr auto MakeRegisterNames() {
	std::array<const char*, R_NUM> names {};
	for (auto& name: names) {
		name = "<unknown>";
	}

	names[R_ZERO]          = "R_ZERO";
	names[R_PUSH_MARKER]   = "R_PUSH_MARKER";
	names[R_POP_MARKER]    = "R_POP_MARKER";
	names[R_CONTEXT_STATE] = "R_CONTEXT_STATE";
	return names;
}

constexpr auto MakeOpcodeNames() {
	std::array<const char*, 256> names {};
	for (auto& name: names) {
		name = "<unknown>";
	}

	names[IT_NOP]                       = "IT_NOP";
	names[IT_SET_BASE]                  = "IT_SET_BASE";
	names[IT_CLEAR_STATE]               = "IT_CLEAR_STATE";
	names[IT_INDEX_BUFFER_SIZE]         = "IT_INDEX_BUFFER_SIZE";
	names[IT_DISPATCH_DIRECT]           = "IT_DISPATCH_DIRECT";
	names[IT_DISPATCH_INDIRECT]         = "IT_DISPATCH_INDIRECT";
	names[IT_SET_PREDICATION]           = "IT_SET_PREDICATION";
	names[IT_COND_EXEC]                 = "IT_COND_EXEC";
	names[IT_DRAW_INDIRECT]             = "IT_DRAW_INDIRECT";
	names[IT_DRAW_INDEX_INDIRECT]       = "IT_DRAW_INDEX_INDIRECT";
	names[IT_INDEX_BASE]                = "IT_INDEX_BASE";
	names[IT_DRAW_INDEX_2]              = "IT_DRAW_INDEX_2";
	names[IT_CONTEXT_CONTROL]           = "IT_CONTEXT_CONTROL";
	names[IT_INDEX_TYPE]                = "IT_INDEX_TYPE";
	names[IT_DRAW_INDIRECT_MULTI]       = "IT_DRAW_INDIRECT_MULTI";
	names[IT_DRAW_INDEX_AUTO]           = "IT_DRAW_INDEX_AUTO";
	names[IT_NUM_INSTANCES]             = "IT_NUM_INSTANCES";
	names[IT_DRAW_INDEX_OFFSET_2]       = "IT_DRAW_INDEX_OFFSET_2";
	names[IT_WRITE_DATA]                = "IT_WRITE_DATA";
	names[IT_MEM_SEMAPHORE]             = "IT_MEM_SEMAPHORE";
	names[IT_DRAW_INDEX_INDIRECT_MULTI] = "IT_DRAW_INDEX_INDIRECT_MULTI";
	names[IT_WAIT_REG_MEM]               = "IT_WAIT_REG_MEM";
	names[IT_INDIRECT_BUFFER]           = "IT_INDIRECT_BUFFER";
	names[IT_COPY_DATA]                 = "IT_COPY_DATA";
	names[IT_CP_DMA]                    = "IT_CP_DMA";
	names[IT_PFP_SYNC_ME]               = "IT_PFP_SYNC_ME";
	names[IT_SURFACE_SYNC]              = "IT_SURFACE_SYNC";
	names[IT_EVENT_WRITE]               = "IT_EVENT_WRITE";
	names[IT_RELEASE_MEM]               = "IT_RELEASE_MEM";
	names[IT_DMA_DATA]                  = "IT_DMA_DATA";
	names[IT_ACQUIRE_MEM]               = "IT_ACQUIRE_MEM";
	names[IT_REWIND]                    = "IT_REWIND";
	names[IT_SET_SH_REG_INDIRECT]       = "IT_SET_SH_REG_INDIRECT";
	names[IT_SET_UCONFIG_REG_INDIRECT]  = "IT_SET_UCONFIG_REG_INDIRECT";
	names[IT_SET_CONFIG_REG]            = "IT_SET_CONFIG_REG";
	names[IT_SET_CONTEXT_REG]           = "IT_SET_CONTEXT_REG";
	names[IT_SET_SH_REG]                = "IT_SET_SH_REG";
	names[IT_SET_QUEUE_REG]             = "IT_SET_QUEUE_REG";
	names[IT_SET_UCONFIG_REG]           = "IT_SET_UCONFIG_REG";
	names[IT_SET_UCONFIG_REG_INDEX]     = "IT_SET_UCONFIG_REG_INDEX";
	names[IT_DRAW_INDEX_MULTI_INST]     = "IT_DRAW_INDEX_MULTI_INST";
	names[IT_DISPATCH_DRAW]             = "IT_DISPATCH_DRAW";
	names[IT_GET_LOD_STATS]             = "IT_GET_LOD_STATS";
	names[IT_WAIT_REG_MEM_64]           = "IT_WAIT_REG_MEM_64";
	names[IT_SET_CONTEXT_REG_INDIRECT]  = "IT_SET_CONTEXT_REG_INDIRECT";
	return names;
}

constexpr auto g_register_names = MakeRegisterNames();
constexpr auto g_opcode_names   = MakeOpcodeNames();

} // namespace

std::optional<DirectDispatch> DecodeDispatchDirect(uint32_t                  header,
                                                   std::span<const uint32_t> payload) {
	if (static_cast<PacketType>(header >> 30u) != PacketType::Type3 ||
	    ((header >> 8u) & 0xffu) != IT_DISPATCH_DIRECT || KYTY_PM4_LEN(header) != 5u ||
	    payload.size() < 4u) {
		return std::nullopt;
	}
	return DirectDispatch {{payload[0], payload[1], payload[2]}, payload[3]};
}

std::optional<GuestComputeDispatch> DecodeGuestComputeDispatch(std::span<const uint32_t> commands,
                                                             GuestComputeDecodeError* error) {
	constexpr std::array registers {
	    COMPUTE_PGM_LO,       COMPUTE_PGM_HI,           COMPUTE_NUM_THREAD_X, COMPUTE_NUM_THREAD_Y,
	    COMPUTE_NUM_THREAD_Z, COMPUTE_PGM_RSRC1,        COMPUTE_PGM_RSRC2,    COMPUTE_PGM_RSRC3,
	    COMPUTE_USER_DATA_0,  COMPUTE_USER_DATA_0 + 1u,
	};
	std::array<uint32_t, registers.size()> values {};
	std::array<bool, registers.size()>     written {};
	std::optional<DirectDispatch>          dispatch;
	size_t                                 offset          = 0;
	size_t                                 packet_offset   = 0;
	size_t                                 dispatch_offset = 0;
	uint32_t                               header          = 0;
	uint32_t                               dispatch_header = 0;
	const auto reject = [&](const char* reason,
	                        std::optional<uint32_t> reg = std::nullopt)
	    -> std::optional<GuestComputeDispatch> {
		if (error != nullptr) {
			*error = {packet_offset, header, g_opcode_names[(header >> 8u) & 0xffu], reason, reg};
		}
		return std::nullopt;
	};

	while (offset < commands.size()) {
		packet_offset = offset;
		header        = commands[offset];
		if (header == 0x80000000u) {
			++offset;
			continue;
		}
		// Allow the shader-type bit. This subset has no predication or custom packet controls.
		if (static_cast<PacketType>(header >> 30u) != PacketType::Type3 || (header & 0xfdu) != 0u) {
			return reject("unsupported PM4 packet type or header flags");
		}
		const auto size = PacketSizeDw(header);
		if (size > commands.size() - offset) {
			return reject("truncated PM4 packet");
		}
		const auto payload = commands.subspan(offset + 1u, size - 1u);
		offset += size;
		const auto opcode = (header >> 8u) & 0xffu;
		if (opcode == IT_NOP) {
			continue;
		}
		if (dispatch.has_value()) {
			return reject("non-padding packet follows the direct dispatch");
		}
		if (opcode == IT_DISPATCH_DIRECT) {
			dispatch        = DecodeDispatchDirect(header, payload);
			dispatch_offset = packet_offset;
			dispatch_header = header;
			if (!dispatch.has_value()) {
				return reject("invalid direct dispatch packet");
			}
			const auto missing = std::ranges::find(written, false);
			if (missing != written.end()) {
				return reject("required compute register was not written",
				              registers[static_cast<size_t>(missing - written.begin())]);
			}
			continue;
		}
		if (opcode != IT_SET_SH_REG) {
			return reject("opcode is outside the native direct-compute subset");
		}
		if (payload.size() < 2u) {
			return reject("SET_SH_REG has no register value");
		}
		auto reg = payload.front();
		for (const auto value: payload.subspan(1u)) {
			const auto slot = std::ranges::find(registers, reg);
			if (slot == registers.end()) {
				return reject("unsupported compute register", reg);
			}
			const auto index = static_cast<size_t>(slot - registers.begin());
			values[index]    = value;
			written[index]   = true;
			++reg;
		}
	}

	if (!dispatch.has_value()) {
		packet_offset = commands.size();
		header = 0;
		return reject("no direct dispatch in the command buffer");
	}
	packet_offset = dispatch_offset;
	header        = dispatch_header;
	constexpr auto supported_initiator =
	    COMPUTE_DISPATCH_INITIATOR_COMPUTE_SHADER_EN |
	    COMPUTE_DISPATCH_INITIATOR_FORCE_START_AT_000 | COMPUTE_DISPATCH_INITIATOR_ORDER_MODE |
	    (COMPUTE_DISPATCH_INITIATOR_CS_W32_EN_MASK << COMPUTE_DISPATCH_INITIATOR_CS_W32_EN_SHIFT);
	const auto [program_lo, program_hi, thread_x, thread_y, thread_z, rsrc1, rsrc2, rsrc3,
	            output_lo, output_hi] = values;
	const auto       program = (uint64_t {program_lo} << 8u) | (uint64_t {program_hi} << 40u);
	const auto       output  = uint64_t {output_lo} | (uint64_t {output_hi} << 32u);
	const auto       groups  = dispatch->counts;
	const std::array threads {thread_x, thread_y, thread_z};
	const auto       initiator = dispatch->initiator;
	// This subset launches whole workgroups and supplies exactly two user SGPRs.
	if ((initiator & ~supported_initiator) != 0u ||
	    (initiator & COMPUTE_DISPATCH_INITIATOR_COMPUTE_SHADER_EN) == 0u || program_hi > 0xffu ||
	    program == 0u || output == 0u || (output & 3u) != 0u ||
	    KYTY_PM4_GET(rsrc2, COMPUTE_PGM_RSRC2, USER_SGPR) != 2u ||
	    KYTY_PM4_GET(rsrc2, COMPUTE_PGM_RSRC2, SCRATCH_EN) != 0u ||
	    std::ranges::find(groups, 0u) != groups.end() ||
	    std::ranges::any_of(threads, [](uint32_t n) { return n == 0u || n > 1024u; }) ||
	    thread_x * thread_y * thread_z > 1024u) {
		return reject("dispatch dimensions, address or resource fields are outside the native subset");
	}
	return GuestComputeDispatch {program, output, groups, threads, initiator, rsrc1, rsrc2, rsrc3};
}

void DumpPm4PacketStream(Common::File* file, const uint32_t* cmd_buffer, uint32_t start_dw,
                         uint32_t num_dw) {
	file->Printf("----- Buffer --- dwords: 0x%05" PRIx32 ", offset : %u, addr: %016" PRIx64
	             " ----- \n",
	             num_dw, start_dw, reinterpret_cast<uint64_t>(cmd_buffer));

	auto* cmd = cmd_buffer + start_dw;
	auto  dw  = num_dw;
	while (dw != 0) {
		EXIT_NOT_IMPLEMENTED(dw > num_dw);

		auto cmd_id = *cmd++;

		file->Printf("%05" PRIx32 " | 0x%08" PRIx32 " | ", start_dw, cmd_id);

		uint32_t len = 0;

		const auto packet_type = static_cast<PacketType>(cmd_id >> 30u);
		EXIT_NOT_IMPLEMENTED(dw < 2 && packet_type != PacketType::Type2 &&
		                     PacketSizeDw(cmd_id) != 1u);

		switch (packet_type) {
			case PacketType::Type3: {
				const bool    sh_gx = (cmd_id & 0x2u) == 0;
				const uint8_t op    = ((cmd_id >> 8u) & 0xffu);
				const auto    r     = KYTY_PM4_R(cmd_id);
				len                 = PacketSizeDw(cmd_id) - 1u;

				EXIT_NOT_IMPLEMENTED(len >= dw);

				file->Printf("%s %s(OP:0x%02" PRIx8 ") SH:%s CNT:%u\n", g_opcode_names[op],
				             (op == IT_NOP ? g_register_names[r] : ""), op, sh_gx ? "GX" : "CX",
				             len);

				for (uint32_t i = 0; i < len; i++) {
					file->Printf("      | 0x%08" PRIx32 " | \n", cmd[i]);
				}

				if ((op == IT_SET_CONTEXT_REG_INDIRECT || op == IT_SET_SH_REG_INDIRECT ||
				     op == IT_SET_UCONFIG_REG_INDIRECT) &&
				    len == 4) {
					auto* indirect_buffer = reinterpret_cast<const uint32_t*>(
					    (static_cast<uint64_t>(cmd[0]) & 0xfffffffcu) |
					    (static_cast<uint64_t>(cmd[1]) << 32u));
					const uint32_t indirect_num_regs = cmd[3] & 0x3fffu;

					for (uint32_t i = 0; indirect_buffer != nullptr && i < indirect_num_regs;
					     i++, indirect_buffer += 2) {
						file->Printf("      |            | offset = 0x%08" PRIx32
						             ", value = 0x%08" PRIx32 "\n",
						             indirect_buffer[0], indirect_buffer[1]);
					}
				}
				break;
			}
			case PacketType::Type0:
			case PacketType::Type1:
			case PacketType::Type2:
				file->Printf("<unsupported TYPE%u packet>\n", static_cast<uint32_t>(packet_type));
				break;
		}

		cmd += len;
		dw -= len + 1;
		start_dw += len + 1;
	}
}

} // namespace Libs::Graphics::Pm4
