#ifndef GRAPHICS_GUEST_GPU_NEO_WORLD_MRT_H_
#define GRAPHICS_GUEST_GPU_NEO_WORLD_MRT_H_

#include "graphics/guest_gpu/neoDepthTile.h"
#include "graphics/guest_gpu/neoQueue.h"
#include "graphics/guest_gpu/tile.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <utility>

namespace Libs::Graphics::NeoWorldMrt {

inline constexpr uint32_t Width = NeoDepthTile::Width;
inline constexpr uint32_t Height = NeoDepthTile::Height;
inline constexpr uint32_t ColorElementBytes = 4u;
inline constexpr uint32_t ColorPitch = Width;
inline constexpr size_t LogicalColorBytes = size_t {Width} * Height * ColorElementBytes;
inline constexpr size_t ColorBytes = 0xf00000u;
inline constexpr size_t DccBytes = 0xf000u;
inline constexpr size_t StencilBytes = 0x3c0000u;
inline constexpr uint32_t ColorBytesPerDccByte = 256u;
inline constexpr uint32_t Rg16ClearWord = 0xf0e2f0e2u;
inline constexpr auto ColorTileMode = Prospero::TileMode::kRenderTarget;
inline constexpr size_t MaxColors = 6u;
inline constexpr size_t MaxRanges = 2u * MaxColors + 3u;

using Range = NeoQueue::SnapshotRange;

struct ColorView {
	Range color {};
	Range dcc {};
	Prospero::BufferFormat format = Prospero::BufferFormat::kInvalid;
	uint32_t write_mask = 0;
	uint32_t clear_word = 0;
};

struct AttachmentRanges {
	std::array<Range, MaxRanges> values {};
	size_t count = 0;

	[[nodiscard]] const Range* begin() const { return values.data(); }
	[[nodiscard]] const Range* end() const { return begin() + count; }
	[[nodiscard]] size_t size() const { return count; }
	[[nodiscard]] const Range& operator[](size_t index) const { return values[index]; }
};

struct Attachments {
	std::array<ColorView, MaxColors> colors {};
	size_t color_count = 5u;
	Range depth {}, stencil {}, htile {};
	uint32_t stencil_reference = 0;
	std::array<uint32_t, 2> sample_masks {};

	[[nodiscard]] std::span<const ColorView> Colors() const {
		return std::span(colors).first(color_count);
	}

	[[nodiscard]] AttachmentRanges Ranges() const {
		AttachmentRanges result;
		for (const auto& view: Colors()) {
			result.values[result.count++] = view.color;
			result.values[result.count++] = view.dcc;
		}
		result.values[result.count++] = depth;
		result.values[result.count++] = stencil;
		result.values[result.count++] = htile;
		return result;
	}
};

[[nodiscard]] inline bool HasGs3e75Raster(const NeoGraphics::FirstDraw& draw) {
	using namespace Pm4;
	const auto selector = draw.shader.Value(SPI_SHADER_USER_DATA_GS_0 + 10u);
	return draw.location.header == 0xc0032400u && !draw.indices &&
	       draw.gs.rsrc1 == 0x022c02c9u && draw.gs.rsrc2 == 0x00090018u &&
	       draw.ps.rsrc1 == 0x022c0309u && draw.ps.rsrc2 == 0x18u &&
	       selector && (*selector & 0xf8000000u) == 0x10000000u &&
	       draw.context.Value(DB_STENCILREFMASK) == 0x01ffff40u &&
	       draw.context.Value(DB_STENCILREFMASK_BF) == 0x01000040u &&
	       draw.context.Value(PA_SC_AA_MASK_X0Y0_X1Y0) == UINT32_MAX &&
	       draw.context.Value(PA_SC_AA_MASK_X0Y1_X1Y1) == UINT32_MAX;
}

[[nodiscard]] inline bool HasSixPixelInterpolants(const NeoGraphics::FirstDraw& draw) {
	return draw.ps.rsrc1 == 0x022c0208u &&
	       ((draw.location.header == 0xc0032400u && draw.gs.rsrc1 == 0x022c02c9u) ||
	        (draw.location.header == 0xc0012d00u && draw.gs.rsrc1 == 0x022c020fu));
}

[[nodiscard]] inline bool IsDirectPalette(const NeoGraphics::FirstDraw& draw) {
	return draw.location.header == 0xc0012d00u &&
	       ((draw.gs.rsrc1 == 0x022c020fu && draw.ps.rsrc1 == 0x022c0208u) ||
	        (draw.gs.rsrc1 == 0x022c020du && draw.ps.rsrc1 == 0x022c0209u));
}

inline constexpr uint64_t PaletteColorDiagnosticGsHash = 0x16d74cd01161e980ull;
inline constexpr uint64_t PaletteColorDiagnosticPsHash = 0x5c683d906c7e3cc2ull;
inline constexpr size_t PaletteColorDiagnosticGsWords = 1020u;
inline constexpr size_t PaletteColorDiagnosticPsWords = 1160u;

[[nodiscard]] inline bool PaletteColorDiagnosticRaster(const NeoGraphics::FirstDraw& draw) {
	using namespace Pm4;
	const auto& cx = draw.context;
	if (draw.location.header != 0xc0012d00u || draw.indices || draw.vertex_count == 0u ||
	    draw.vertex_count > 2u || draw.instance_count != 1u || draw.primitive_type != 1u ||
	    draw.initiator != 2u || draw.shader_stages != 0x82030u || draw.gs_back_program_guest_va != 0u ||
	    draw.gs.rsrc1 != 0x022c020eu || draw.gs.rsrc2 != 0x00090018u ||
	    draw.ps.rsrc1 != 0x022c0309u || draw.ps.rsrc2 != 0x18u ||
	    draw.color0.width != Width || draw.color0.height != Height ||
	    draw.shader.Value(SPI_SHADER_USER_DATA_GS_0 + 10u) != 0u ||
	    cx.Value(CB_TARGET_MASK) != 0x3ffffu || cx.Value(CB_SHADER_MASK) != 0x3ffffu ||
	    cx.Value(SPI_SHADER_COL_FORMAT) != 0x44444u || cx.Value(DB_SHADER_CONTROL) != 0x10u ||
	    cx.Value(SPI_PS_INPUT_ENA) != 0x0b02u || cx.Value(SPI_PS_INPUT_ADDR) != 0x0b02u ||
	    cx.Value(SPI_PS_IN_CONTROL) != 6u || cx.Value(SPI_VS_OUT_CONFIG) != 0xau) {
		return false;
	}
	constexpr std::array inputs {0u, 1u, 2u, 3u, 4u, 0x03080005u};
	for (uint32_t index = 0; index < inputs.size(); ++index) {
		if (cx.Value(SPI_PS_INPUT_CNTL_0 + index) != inputs[index]) {
			return false;
		}
	}
	for (uint32_t index = 0; index < 12u; ++index) {
		const auto value = draw.shader.Value(SPI_SHADER_USER_DATA_GS_0 + index);
		if (!value || value != draw.shader.Value(SPI_SHADER_USER_DATA_PS_0 + index)) {
			return false;
		}
	}
	return true;
}

[[nodiscard]] inline bool IsIndirectFrontFace(const NeoGraphics::FirstDraw& draw) {
	return draw.location.header == 0xc0032400u && draw.gs.rsrc1 == 0x022c02c8u &&
	       draw.ps.rsrc1 == 0x022c0208u;
}

[[nodiscard]] inline bool IsIndirectDither(const NeoGraphics::FirstDraw& draw) {
	return draw.location.header == 0xc0032400u && draw.gs.rsrc1 == 0x022c0307u &&
	       draw.ps.rsrc1 == 0x022c0208u;
}

[[nodiscard]] inline bool IsF7caGroupedSelector(uint32_t selector) {
	return (selector & 0x18000000u) == 0x18000000u && (selector >> 29u) != 0u;
}

[[nodiscard]] inline bool HasStandaloneDitherRegisters(const NeoGraphics::FirstDraw& draw) {
	return draw.location.header == 0xc0032400u && draw.gs.rsrc1 == 0x022c020du && draw.ps.rsrc1 == 0x022c0208u;
}

[[nodiscard]] inline bool IsStandaloneDither(const NeoGraphics::FirstDraw& draw) {
	const auto selector = draw.shader.Value(Pm4::SPI_SHADER_USER_DATA_GS_0 + 10u);
	return HasStandaloneDitherRegisters(draw) && selector && (*selector == 0u || IsF7caGroupedSelector(*selector));
}

[[nodiscard]] inline bool IsStandaloneDitherZeroOnly(const NeoGraphics::FirstDraw& draw) {
	const auto selector = draw.shader.Value(Pm4::SPI_SHADER_USER_DATA_GS_0 + 10u);
	return HasStandaloneDitherRegisters(draw) && selector && (*selector & 0xf8000000u) == 0x18000000u;
}

[[nodiscard]] inline bool IsStandaloneGs9302(const NeoGraphics::FirstDraw& draw) {
	const auto selector = draw.shader.Value(Pm4::SPI_SHADER_USER_DATA_GS_0 + 10u);
	const auto shift = selector.value_or(0u) >> 29u;
	return draw.location.header == 0xc0032400u && draw.gs.rsrc1 == 0x022c0192u &&
	       draw.ps.rsrc1 == 0x022c0208u && selector &&
	       (*selector == 0u || ((*selector & 0x08000000u) != 0u && shift >= 1u && shift <= 4u));
}

inline constexpr std::array Gs7f03PixelInputs {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 10u, 11u, 0x40cu};

[[nodiscard]] inline bool HasThirteenInputStandaloneRaster(const NeoGraphics::FirstDraw& draw,
                                                           uint32_t gs_rsrc1, uint32_t selector_bits) {
	using namespace Pm4;
	const auto selector = draw.shader.Value(SPI_SHADER_USER_DATA_GS_0 + 10u);
	if (draw.location.header != 0xc0032400u || draw.indices || draw.gs_back_program_guest_va != 0u ||
	    draw.primitive_type != 1u || draw.initiator != 2u || draw.shader_stages != 0x82030u ||
	    draw.gs.rsrc1 != gs_rsrc1 || draw.gs.rsrc2 != 0x00090018u ||
	    draw.ps.rsrc1 != 0x022c0311u || draw.ps.rsrc2 != 0x18u ||
	    !selector || (*selector & 0xf8000000u) != selector_bits ||
	    draw.color0.width != Width || draw.color0.height != Height ||
	    draw.uconfig.Value(GE_CNTL) != 0x201u) {
		return false;
	}
	constexpr std::array context {
	    std::pair {CB_TARGET_MASK, 0x0003ffffu}, std::pair {CB_SHADER_MASK, 0x0003ffffu},
	    std::pair {SPI_SHADER_COL_FORMAT, 0x00044444u}, std::pair {DB_SHADER_CONTROL, 0x70u},
	    std::pair {DB_DEPTH_CONTROL, 0x00700767u},
	    std::pair {DB_STENCILREFMASK, 0x01ffff40u}, std::pair {DB_STENCILREFMASK_BF, 0x01000040u},
	    std::pair {PA_SU_SC_MODE_CNTL, 0x0100024au},
	    std::pair {PA_SC_CONSERVATIVE_RASTERIZATION_CNTL, 0x6000u},
	    std::pair {SPI_PS_INPUT_ENA, 0x2b02u}, std::pair {SPI_PS_INPUT_ADDR, 0x2b02u},
	    std::pair {SPI_PS_IN_CONTROL, 13u}, std::pair {SPI_VS_OUT_CONFIG, 0x18u},
	    std::pair {PA_SC_AA_MASK_X0Y0_X1Y0, UINT32_MAX}, std::pair {PA_SC_AA_MASK_X0Y1_X1Y1, UINT32_MAX},
	};
	if (!std::ranges::all_of(context, [&](const auto& reg) { return draw.context.Value(reg.first) == reg.second; })) {
		return false;
	}
	for (uint32_t index = 0; index < Gs7f03PixelInputs.size(); ++index) {
		if (draw.context.Value(SPI_PS_INPUT_CNTL_0 + index) != Gs7f03PixelInputs[index]) {
			return false;
		}
	}
	for (uint32_t index = 0; index < 8u; ++index) {
		if (draw.shader.Value(SPI_SHADER_USER_DATA_GS_0 + index) !=
		    draw.shader.Value(SPI_SHADER_USER_DATA_PS_0 + index)) {
			return false;
		}
	}
	return true;
}

[[nodiscard]] inline bool IsStandaloneGs7f03(const NeoGraphics::FirstDraw& draw) {
	return HasThirteenInputStandaloneRaster(draw, 0x022c021bu, 0x38000000u);
}

[[nodiscard]] inline bool IsStandaloneGs8661(const NeoGraphics::FirstDraw& draw) {
	return HasThirteenInputStandaloneRaster(draw, 0x022c0216u, 0x58000000u);
}

[[nodiscard]] inline bool HasGs93f3Raster(const NeoGraphics::FirstDraw& draw) {
	using namespace Pm4;
	const auto& cx = draw.context;
	return draw.location.header == 0xc0032400u && draw.gs.rsrc1 == 0x022c028du &&
	       draw.gs.rsrc2 == 0x00090018u && draw.ps.rsrc1 == 0x022c0249u && draw.ps.rsrc2 == 0x18u &&
	       draw.uconfig.Value(GE_CNTL) == 0x201u &&
	       cx.Value(DB_STENCILREFMASK) == 0x01ffff00u && cx.Value(DB_STENCILREFMASK_BF) == 0x01000000u &&
	       cx.Value(PA_SC_AA_MASK_X0Y0_X1Y0) == UINT32_MAX && cx.Value(PA_SC_AA_MASK_X0Y1_X1Y1) == UINT32_MAX;
}

[[nodiscard]] inline bool IsAceIndexedGs93f3(const NeoGraphics::FirstDraw& draw) {
	const auto selector = draw.shader.Value(Pm4::SPI_SHADER_USER_DATA_GS_0 + 10u).value_or(0u);
	const auto mode = selector & 0xf8000000u;
	return (mode == 0x18000000u || mode == 0x38000000u) && HasGs93f3Raster(draw);
}

[[nodiscard]] inline bool IsAceFoldedGs93f3(const NeoGraphics::FirstDraw& draw) {
	const auto selector = draw.shader.Value(Pm4::SPI_SHADER_USER_DATA_GS_0 + 10u).value_or(0u);
	return (selector & 0xf8000000u) == 0x58000000u && HasGs93f3Raster(draw);
}

[[nodiscard]] inline bool IsStandaloneGs93f3(const NeoGraphics::FirstDraw& draw) {
	return draw.shader.Value(Pm4::SPI_SHADER_USER_DATA_GS_0 + 10u) == 0u &&
	       draw.shader.Value(Pm4::SPI_SHADER_USER_DATA_PS_0 + 10u) == 0u && HasGs93f3Raster(draw);
}

[[nodiscard]] inline bool IsIndirectC939(const NeoGraphics::FirstDraw& draw) {
	return draw.location.header == 0xc0032400u && draw.gs.rsrc1 == 0x022c02cau &&
	       draw.ps.rsrc1 == 0x022c0310u;
}

[[nodiscard]] inline bool IsIndirectBb19(const NeoGraphics::FirstDraw& draw) {
	return draw.location.header == 0xc0032400u && draw.gs.rsrc1 == 0x022c030cu &&
	       draw.gs.rsrc2 == 0x00090016u && draw.ps.rsrc1 == 0x022c0310u && draw.ps.rsrc2 == 0x18u;
}

[[nodiscard]] inline bool IsIndirectE075(const NeoGraphics::FirstDraw& draw) {
	using namespace Pm4;
	const auto selector = draw.shader.Value(SPI_SHADER_USER_DATA_GS_0 + 10u);
	if (draw.location.header != 0xc0032400u || draw.gs.rsrc1 != 0x022c02cau ||
	    draw.gs.rsrc2 != 0x00090018u || draw.ps.rsrc1 != 0x022c02cdu || draw.ps.rsrc2 != 0x18u ||
	    !selector || (*selector & 0xf8000000u) != 0x10000000u) {
		return false;
	}
	for (uint32_t word = 0; word < 12u; ++word) {
		const auto value = draw.shader.Value(SPI_SHADER_USER_DATA_GS_0 + word);
		if (!value || value != draw.shader.Value(SPI_SHADER_USER_DATA_PS_0 + word)) {
			return false;
		}
	}
	return true;
}

[[nodiscard]] inline bool IsIndirectLayered5a3d(const NeoGraphics::FirstDraw& draw) {
	return draw.location.header == 0xc0032400u && draw.gs.rsrc1 == 0x022c02d1u &&
	       draw.gs.rsrc2 == 0x00090016u && draw.ps.rsrc1 == 0x022c0314u && draw.ps.rsrc2 == 0x18u;
}

[[nodiscard]] inline bool IsIndirectC94d(const NeoGraphics::FirstDraw& draw) {
	return draw.location.header == 0xc0032400u && draw.ps.rsrc1 == 0x022c0109u &&
	       (draw.gs.rsrc1 == 0x022c029au || draw.gs.rsrc1 == 0x022c0253u);
}

[[nodiscard]] inline bool HasIndexedWorldState(const NeoGraphics::FirstDraw& draw,
                                               uint32_t gs_rsrc1, uint32_t ps_rsrc1) {
	using namespace Pm4;
	return draw.location.header == 0xc0032500u && !draw.indices && draw.primitive_type == 4u &&
	       draw.initiator == 0u && draw.shader_stages == 0x02002000u && draw.gs_back_program_guest_va == 0u &&
	       draw.gs.rsrc1 == gs_rsrc1 && draw.gs.rsrc2 == 0x00030010u &&
	       draw.ps.rsrc1 == ps_rsrc1 && draw.ps.rsrc2 == 0x10u &&
	       draw.uconfig.Value(VGT_INDEX_TYPE) == 0x400u;
}

[[nodiscard]] inline bool IsIndexedGs7756(const NeoGraphics::FirstDraw& draw) {
	return HasIndexedWorldState(draw, 0x622c0315u, 0x022c0186u);
}

[[nodiscard]] inline bool IsIndexedGs2897(const NeoGraphics::FirstDraw& draw) {
	return HasIndexedWorldState(draw, 0x622c0313u, 0x022c0188u);
}

[[nodiscard]] inline bool IsIndirectDecal(const NeoGraphics::FirstDraw& draw) {
	return draw.location.header == 0xc0032400u && draw.gs.rsrc1 == 0x022c02c9u &&
	       draw.ps.rsrc1 == 0x022c02cdu;
}

[[nodiscard]] inline bool IsIndirectDecalWave32(const NeoGraphics::FirstDraw& draw) {
	return draw.location.header == 0xc0032400u && draw.gs.rsrc1 == 0x022c02cau &&
	       draw.ps.rsrc1 == 0x022c02c6u;
}

[[nodiscard]] inline bool IsIndirectFfd6(const NeoGraphics::FirstDraw& draw) {
	return draw.location.header == 0xc0032400u && draw.gs.rsrc1 == 0x022c02c9u &&
	       draw.ps.rsrc1 == 0x022c020au;
}

[[nodiscard]] inline bool IsIndirectLayered(const NeoGraphics::FirstDraw& draw) {
	return draw.location.header == 0xc0032400u && draw.gs.rsrc1 == 0x022c02cdu &&
	       draw.ps.rsrc1 == 0x022c0311u;
}

[[nodiscard]] inline bool IsIndirect7aaeA93a(const NeoGraphics::FirstDraw& draw) {
	return draw.location.header == 0xc0032400u && draw.gs.rsrc1 == 0x022c02d0u &&
	       draw.gs.rsrc2 == 0x00090016u && draw.ps.rsrc1 == 0x022c0316u && draw.ps.rsrc2 == 0x18u;
}

[[nodiscard]] inline bool IsIndirectTerrainOverlay(const NeoGraphics::FirstDraw& draw) {
	return draw.location.header == 0xc0032400u && draw.gs.rsrc1 == 0x022c02ccu &&
	       draw.ps.rsrc1 == 0x022c02c9u;
}

[[nodiscard]] inline bool IsDirectDither(const NeoGraphics::FirstDraw& draw) {
	return draw.location.header == 0xc0012d00u && draw.gs.rsrc1 == 0x022c0248u &&
	       draw.ps.rsrc1 == 0x022c00c6u;
}

[[nodiscard]] inline bool HasStandaloneAtlasShaderState(const NeoGraphics::FirstDraw& draw, uint32_t gs_rsrc1) {
	using namespace Pm4;
	if (draw.location.header != 0xc0032400u || draw.gs.rsrc1 != gs_rsrc1 ||
	    draw.gs.rsrc2 != 0x90018u || draw.ps.rsrc1 != 0x022c0208u || draw.ps.rsrc2 != 0x18u ||
	    draw.shader.Value(SPI_SHADER_USER_DATA_GS_0 + 10u) != 0u) {
		return false;
	}
	for (uint32_t index = 0; index < 12u; ++index) {
		const auto value = draw.shader.Value(SPI_SHADER_USER_DATA_GS_0 + index);
		if (!value || value != draw.shader.Value(SPI_SHADER_USER_DATA_PS_0 + index)) {
			return false;
		}
	}
	return true;
}

[[nodiscard]] inline bool IsStandaloneGsA57e(const NeoGraphics::FirstDraw& draw) {
	return HasStandaloneAtlasShaderState(draw, 0x022c020fu);
}

[[nodiscard]] inline bool IsStandaloneGs6dce(const NeoGraphics::FirstDraw& draw) {
	return HasStandaloneAtlasShaderState(draw, 0x022c0194u);
}

[[nodiscard]] inline bool HasWindWorldShaderState(const NeoGraphics::FirstDraw& draw, uint32_t gs_rsrc1) {
	using namespace Pm4;
	if (draw.location.header != 0xc0032400u || draw.gs.rsrc1 != gs_rsrc1 ||
	    draw.gs.rsrc2 != 0x00090018u || draw.ps.rsrc1 != 0x022c028bu || draw.ps.rsrc2 != 0x18u) {
		return false;
	}
	for (uint32_t index = 0; index < 12u; ++index) {
		const auto value = draw.shader.Value(SPI_SHADER_USER_DATA_GS_0 + index);
		if (!value || value != draw.shader.Value(SPI_SHADER_USER_DATA_PS_0 + index)) {
			return false;
		}
	}
	return true;
}

[[nodiscard]] inline bool IsStandaloneGs175d(const NeoGraphics::FirstDraw& draw) {
	return draw.shader.Value(Pm4::SPI_SHADER_USER_DATA_GS_0 + 10u) == 0u &&
	       HasWindWorldShaderState(draw, 0x022c0320u);
}

[[nodiscard]] inline bool HasGsA209Raster(const NeoGraphics::FirstDraw& draw) {
	const auto selector = draw.shader.Value(Pm4::SPI_SHADER_USER_DATA_GS_0 + 10u).value_or(0u);
	return (selector & 0x18000000u) == 0x18000000u && HasWindWorldShaderState(draw, 0x022c031eu);
}

[[nodiscard]] inline bool IsAceIndexedGsA209(const NeoGraphics::FirstDraw& draw) {
	const auto selector = draw.shader.Value(Pm4::SPI_SHADER_USER_DATA_GS_0 + 10u).value_or(0u);
	return (selector & 0xf8000000u) == 0x18000000u && HasGsA209Raster(draw);
}

[[nodiscard]] inline bool IsAceFold3GsA209(const NeoGraphics::FirstDraw& draw) {
	const auto selector = draw.shader.Value(Pm4::SPI_SHADER_USER_DATA_GS_0 + 10u).value_or(0u);
	return (selector & 0xf8000000u) == 0x78000000u && HasGsA209Raster(draw);
}

[[nodiscard]] inline bool HasGs74dfRaster(const NeoGraphics::FirstDraw& draw, uint32_t selector_mode) {
	using namespace Pm4;
	const auto selector = draw.shader.Value(SPI_SHADER_USER_DATA_GS_0 + 10u).value_or(0u);
	if (draw.location.header != 0xc0032400u || draw.gs.rsrc1 != 0x022c028du ||
	    draw.gs.rsrc2 != 0x00090018u || draw.ps.rsrc1 != 0x022c0208u || draw.ps.rsrc2 != 0x18u ||
	    (selector & 0xf8000000u) != selector_mode) {
		return false;
	}
	for (uint32_t index = 0; index < 12u; ++index) {
		const auto value = draw.shader.Value(SPI_SHADER_USER_DATA_GS_0 + index);
		if (!value || value != draw.shader.Value(SPI_SHADER_USER_DATA_PS_0 + index)) {
			return false;
		}
	}
	return true;
}

[[nodiscard]] inline bool HasGs53efRaster(const NeoGraphics::FirstDraw& draw) {
	const auto selector = draw.shader.Value(Pm4::SPI_SHADER_USER_DATA_GS_0 + 10u).value_or(0u);
	return (selector & 0xf8000000u) == 0x10000000u && HasWindWorldShaderState(draw, 0x022c0293u);
}

[[nodiscard]] inline bool HasGsEaf9Raster(const NeoGraphics::FirstDraw& draw) {
	using namespace Pm4;
	const auto selector = draw.shader.Value(SPI_SHADER_USER_DATA_GS_0 + 10u).value_or(0u);
	if (draw.location.header != 0xc0032400u || draw.gs.rsrc1 != 0x022c02c7u ||
	    draw.gs.rsrc2 != 0x00090018u || draw.ps.rsrc1 != 0x022c030au || draw.ps.rsrc2 != 0x18u ||
	    (selector & 0xf8000000u) != 0x10000000u) {
		return false;
	}
	for (uint32_t index = 0; index < 12u; ++index) {
		const auto value = draw.shader.Value(SPI_SHADER_USER_DATA_GS_0 + index);
		if (!value || value != draw.shader.Value(SPI_SHADER_USER_DATA_PS_0 + index)) {
			return false;
		}
	}
	return true;
}

inline constexpr uint64_t CompactGs5aafHash = 0x5aaf5cf5e16f6934ull;
inline constexpr uint64_t CompactPs0d45Hash = 0x0d45b16f35449e9bull;
inline constexpr size_t CompactGs5aafWords = 780u;
inline constexpr size_t CompactPs0d45Words = 532u;

[[nodiscard]] inline bool HasAceCompactGs5aafRaster(const NeoGraphics::FirstDraw& draw) {
	using namespace Pm4;
	const auto selector = draw.shader.Value(SPI_SHADER_USER_DATA_GS_0 + 10u).value_or(0u);
	if (draw.location.header != 0xc0032400u || draw.indices || draw.gs_back_program_guest_va != 0u ||
	    draw.primitive_type != 1u || draw.initiator != 2u || draw.shader_stages != 0x82030u ||
	    draw.gs.rsrc1 != 0x022c018cu || draw.gs.rsrc2 != 0x00090016u ||
	    draw.ps.rsrc1 != 0x022c0185u || draw.ps.rsrc2 != 0x14u ||
	    (selector & 0xf8000000u) != 0x18000000u) {
		return false;
	}
	for (uint32_t index = 0; index < 10u; ++index) {
		const auto value = draw.shader.Value(SPI_SHADER_USER_DATA_GS_0 + index);
		if (!value || value != draw.shader.Value(SPI_SHADER_USER_DATA_PS_0 + index)) {
			return false;
		}
	}
	return true;
}

[[nodiscard]] inline bool HasGsE959Raster(const NeoGraphics::FirstDraw& draw) {
	using namespace Pm4;
	const auto selector = draw.shader.Value(SPI_SHADER_USER_DATA_GS_0 + 10u).value_or(0u);
	if (draw.location.header != 0xc0032400u || draw.gs.rsrc1 != 0x022c0284u ||
	    draw.gs.rsrc2 != 0x00090016u || draw.ps.rsrc1 != 0x022c0309u || draw.ps.rsrc2 != 0x18u ||
	    (selector & 0xf8000000u) != 0x10000000u ||
	    !draw.shader.Value(SPI_SHADER_USER_DATA_PS_0 + 11u)) {
		return false;
	}
	for (uint32_t index = 0; index < 11u; ++index) {
		const auto value = draw.shader.Value(SPI_SHADER_USER_DATA_GS_0 + index);
		if (!value || value != draw.shader.Value(SPI_SHADER_USER_DATA_PS_0 + index)) {
			return false;
		}
	}
	return true;
}

[[nodiscard]] inline bool HasEmptyGs74dfRaster(const NeoGraphics::FirstDraw& draw) {
	return HasGs74dfRaster(draw, 0x18000000u);
}

[[nodiscard]] inline bool HasGs9546ShaderState(const NeoGraphics::FirstDraw& draw) {
	using namespace Pm4;
	const auto gs_selector = draw.shader.Value(SPI_SHADER_USER_DATA_GS_0 + 10u).value_or(0u);
	if (draw.location.header != 0xc0032400u || draw.gs.rsrc1 != 0x022c02cbu ||
	    draw.gs.rsrc2 != 0x00090018u || draw.ps.rsrc1 != 0x022c0145u || draw.ps.rsrc2 != 0x14u ||
	    (gs_selector & 0xf8000000u) != 0x18000000u ||
	    !draw.shader.Value(SPI_SHADER_USER_DATA_GS_0 + 11u)) {
		return false;
	}
	for (uint32_t index = 0; index < 10u; ++index) {
		const auto value = draw.shader.Value(SPI_SHADER_USER_DATA_GS_0 + index);
		if (!value || value != draw.shader.Value(SPI_SHADER_USER_DATA_PS_0 + index)) {
			return false;
		}
	}
	return true;
}

[[nodiscard]] inline bool HasEmptyGs9546Raster(const NeoGraphics::FirstDraw& draw) {
	using namespace Pm4;
	const auto ps_selector = draw.shader.Value(SPI_SHADER_USER_DATA_PS_0 + 10u).value_or(0u);
	return HasGs9546ShaderState(draw) && (ps_selector & 0xf8000000u) == 0x58000000u &&
	       draw.shader.Value(SPI_SHADER_USER_DATA_PS_0 + 11u).has_value();
}

inline constexpr uint64_t CompactGs9546Hash = 0x9546ad488408e01cull;
inline constexpr uint64_t CompactPs2120Hash = 0x212022b8c78b0dc5ull;
inline constexpr size_t CompactGs9546Words = 776u;
inline constexpr size_t CompactPs2120Words = 520u;

[[nodiscard]] inline bool HasAceCompactGs9546Raster(const NeoGraphics::FirstDraw& draw) {
	// PS2120 declares ten user SGPRs. Later shadow registers can be absent.
	return !draw.indices && draw.gs_back_program_guest_va == 0u && draw.primitive_type == 1u &&
	       draw.initiator == 2u && draw.shader_stages == 0x82030u && HasGs9546ShaderState(draw);
}

[[nodiscard]] inline bool IsAceIndexedGs74df(const NeoGraphics::FirstDraw& draw) {
	return HasGs74dfRaster(draw, 0x58000000u);
}

[[nodiscard]] inline bool HasGs74dfFold3Raster(const NeoGraphics::FirstDraw& draw) {
	using namespace Pm4;
	const auto& cx = draw.context;
	return IsAceIndexedGs74df(draw) && cx.Value(DB_DEPTH_CONTROL) == 0x00700767u &&
	       cx.Value(DB_STENCILREFMASK) == 0x01ffff00u && cx.Value(DB_STENCILREFMASK_BF) == 0x01000000u;
}

namespace Detail {

[[nodiscard]] inline bool HasMeasuredRaster(const NeoGraphics::FirstDraw& draw, bool six_targets, bool dither,
                                           bool thirteen_inputs, bool ace_93f3, bool layered_5a3d,
                                           bool atlas_eight_inputs, bool bb19, bool wind_world, bool gs74df,
                                           bool gs9546, bool indexed, bool palette_color, bool gs_eaf9, bool gs_e959,
                                           bool ace_5aaf, bool gs74df_fold3, bool gs_e075) {
	using namespace Pm4;
	const bool direct = draw.location.header == 0xc0012d00u;
	const bool ffd6 = six_targets && IsIndirectFfd6(draw);
	const bool six_inputs = HasSixPixelInterpolants(draw) || ffd6 || palette_color;
	const bool palette = IsDirectPalette(draw) || palette_color;
	const bool front_face = !six_targets && IsIndirectFrontFace(draw);
	const bool decal_wave32 = six_targets && IsIndirectDecalWave32(draw);
	const bool decal_wave64 = six_targets && IsIndirectDecal(draw);
	const bool indirect_dither = !six_targets && (IsIndirectDither(draw) || ace_93f3 || gs74df || ace_5aaf || gs9546);
	const bool standalone_dither = !six_targets &&
	    (IsStandaloneDither(draw) || IsStandaloneDitherZeroOnly(draw) || IsStandaloneGs9302(draw) ||
	     thirteen_inputs || atlas_eight_inputs || wind_world);
	const bool wide_inputs = !six_targets && IsIndirectLayered(draw);
	const bool terrain_overlay = !six_targets && IsIndirectTerrainOverlay(draw);
	const bool c939 = six_targets && IsIndirectC939(draw);
	const bool a93a = six_targets && IsIndirect7aaeA93a(draw);
	const bool three_targets = IsIndirectC94d(draw) || indexed;
	const auto gs_rsrc2 = dither ? 0x00090014u : (terrain_overlay || c939 || three_targets || layered_5a3d || a93a || bb19 || gs_e959 || ace_5aaf) ? 0x00090016u : 0x00090018u;
	const bool valid_direct_count = (dither || palette) ? draw.vertex_count > 0u && draw.vertex_count <= 128u
	                                                   : draw.vertex_count == 14u;
	if ((!indexed && (draw.indices || (!direct && draw.location.header != 0xc0032400u) ||
	    draw.primitive_type != 1u || draw.initiator != 2u || draw.shader_stages != 0x82030u ||
	    draw.gs_back_program_guest_va != 0u || draw.gs.rsrc2 != gs_rsrc2 ||
	    draw.ps.rsrc2 != (three_targets || gs9546 || ace_5aaf ? 0x14u : 0x18u))) ||
	    (direct && (!valid_direct_count || draw.instance_count != 1u)) ||
	    (six_targets && (direct || (six_inputs && !ffd6))) ||
	    (!dither && !palette && !six_inputs && !front_face && !decal_wave32 && !decal_wave64 &&
	     !indirect_dither && !standalone_dither && !wide_inputs && !terrain_overlay && !c939 && !three_targets &&
	     !layered_5a3d && !a93a && !bb19 && !gs_eaf9 && !gs_e959 && !gs_e075 &&
	     (draw.gs.rsrc1 != (direct ? 0x022c0250u : 0x022c02c8u) ||
	      draw.ps.rsrc1 != (direct ? 0x022c0208u : 0x022c0209u))) ||
	    draw.color0.width != Width || draw.color0.height != Height) {
		return false;
	}
	const uint32_t mask = three_targets ? 0x000003ffu : six_targets ? 0x00f3ffffu : 0x0003ffffu;
	if (draw.context.Value(CB_TARGET_MASK) != mask || draw.context.Value(CB_SHADER_MASK) != mask ||
	    draw.context.Value(SPI_SHADER_COL_FORMAT) != (three_targets ? 0x00000444u : six_targets ? 0x00444444u : 0x00044444u)) {
		return false;
	}
	const bool uses_indirect_dither = indirect_dither || standalone_dither;
	const auto input_enable = dither || three_targets ? 0x2302u : uses_indirect_dither ? 0x2b02u : front_face ? 0x1b02u :
	                          (c939 || a93a || gs_e959) ? 0x302u : 0x0b02u;
	const auto depth_shader = three_targets ? 0x2061u : dither ? 0x50u : uses_indirect_dither ? 0x70u : 0x10u;
	const std::array raster {
	    std::pair {DB_SHADER_CONTROL, depth_shader},
	    std::pair {PA_SU_SC_MODE_CNTL, (dither || front_face || three_targets) ? 0x01000248u : 0x0100024au},
	    std::pair {PA_SC_CONSERVATIVE_RASTERIZATION_CNTL, dither ? 0x6001u : 0x6000u},
	    std::pair {SPI_PS_INPUT_ENA, input_enable}, std::pair {SPI_PS_INPUT_ADDR, input_enable},
	};
	if (!std::ranges::all_of(raster, [&](const auto& reg) { return draw.context.Value(reg.first) == reg.second; })) {
		return false;
	}
	const std::array context {
	    std::pair {DB_DEPTH_VIEW, 0u}, std::pair {DB_RENDER_OVERRIDE, three_targets ? 0x40u : 0u},
	    std::pair {DB_RENDER_OVERRIDE2, 0u}, std::pair {DB_DEPTH_SIZE_XY, 0x059f09ffu},
	    std::pair {DB_Z_INFO, 0x22900983u}, std::pair {DB_STENCIL_INFO, 0x20000181u},
	    std::pair {DB_DEPTH_CLEAR, 0u}, std::pair {DB_STENCIL_CLEAR, 7u},
	    std::pair {DB_STENCIL_CONTROL, 0x00030030u},
	    std::pair {DB_DEPTH_CONTROL, (gs74df && !gs74df_fold3) ? 0x00200267u : 0x00700767u},
	    std::pair {DB_SHADING_RATE_ENCODING, 0x40000u},
	    std::pair {PA_SC_SCREEN_SCISSOR_TL, 0u}, std::pair {PA_SC_SCREEN_SCISSOR_BR, 0x05a00a00u},
	    std::pair {PA_SU_HARDWARE_SCREEN_OFFSET, 0x002c0050u},
	    std::pair {PA_SC_GENERIC_SCISSOR_TL, 0x80000000u}, std::pair {PA_SC_GENERIC_SCISSOR_BR, 0x3fff3fffu},
	    std::pair {PA_SC_VPORT_SCISSOR_0_TL, 0x80000000u}, std::pair {PA_SC_VPORT_SCISSOR_0_BR, 0x05a00a00u},
	    std::pair {PA_SC_VPORT_ZMIN_0, 0u}, std::pair {PA_SC_VPORT_ZMAX_0, 0x3f800000u},
	    std::pair {PA_CL_VPORT_XSCALE, 0x44a00000u}, std::pair {PA_CL_VPORT_XOFFSET, 0x44a00000u},
	    std::pair {PA_CL_VPORT_YSCALE, 0xc4340000u}, std::pair {PA_CL_VPORT_YOFFSET, 0x44340000u},
	    std::pair {PA_CL_VPORT_ZSCALE, 0x3f800000u}, std::pair {PA_CL_VPORT_ZOFFSET, 0u},
	    std::pair {PA_CL_CLIP_CNTL, 0x80000u},
	    std::pair {PA_CL_VTE_CNTL, 0x43fu}, std::pair {PA_CL_VS_OUT_CNTL, (gs_eaf9 || gs_e959) ? 0x0040000fu : 0u},
	    std::pair {PA_CL_OBJPRIM_ID_CNTL, 0u},
	    std::pair {PA_CL_GB_VERT_CLIP_ADJ, 0x4231f49eu}, std::pair {PA_CL_GB_VERT_DISC_ADJ, 0x3f800000u},
	    std::pair {PA_CL_GB_HORZ_CLIP_ADJ, 0x41c4cccbu}, std::pair {PA_CL_GB_HORZ_DISC_ADJ, 0x3f800000u},
	    std::pair {PA_SC_SHADER_CONTROL, 0u},
	    std::pair {SPI_BARYC_CNTL, three_targets ? 0x01010000u : 0x01000000u},
	    std::pair {SPI_SHADER_IDX_FORMAT, 1u},
	    std::pair {SPI_SHADER_POS_FORMAT, (gs_eaf9 || gs_e959) ? 0x44u : 4u}, std::pair {SPI_SHADER_Z_FORMAT, three_targets ? 1u : 0u},
	    std::pair {VGT_GS_ONCHIP_CNTL, indexed ? 0x10020040u : 0x00400801u}, std::pair {VGT_GS_OUT_PRIM_TYPE, 2u},
	    std::pair {VGT_DRAW_PAYLOAD_CNTL, 0u}, std::pair {VGT_ESGS_RING_ITEMSIZE, 4u},
	    std::pair {VGT_GS_MAX_VERT_OUT, indexed ? 0u : 128u}, std::pair {VGT_GS_INSTANCE_CNT, 0u},
	    std::pair {GE_NGG_SUBGRP_CNTL, indexed ? 1u : 128u}, std::pair {GE_MAX_OUTPUT_PER_SUBGROUP, indexed ? 64u : 128u},
	};
	if (!std::ranges::all_of(context, [&](const auto& reg) { return draw.context.Value(reg.first) == reg.second; })) {
		return false;
	}
	constexpr std::array five_inputs {0u, 1u, 2u, 3u, 0x03080004u};
	constexpr std::array six_ps_inputs {0u, 1u, 2u, 3u, 4u, 0x03080005u};
	constexpr std::array gs_eaf9_inputs {0u, 1u, 2u, 3u, 4u, 5u};
	constexpr std::array gs_e959_inputs {0u, 1u, 2u};
	constexpr std::array gs_e075_inputs {1u, 2u, 3u, 4u, 5u, 0x03080006u};
	constexpr std::array dither_inputs {0u, 1u, 2u, 3u, 4u, 5u, 6u};
	constexpr std::array decal_inputs32 {1u, 2u, 3u, 4u, 5u, 6u, 0x03080007u, 0x408u};
	constexpr std::array decal_inputs64 {1u, 2u, 3u, 4u, 5u, 0x03080006u, 0x407u};
	constexpr std::array indirect_dither_inputs {0u, 1u, 2u, 3u, 0x03080004u, 0x405u};
	constexpr std::array gs9546_inputs {0u, 1u, 2u, 0x03080003u, 0x404u};
	constexpr std::array standalone_dither_inputs {0u, 1u, 2u, 3u, 4u, 0x03080005u, 0x406u};
	constexpr std::array atlas_inputs {0u, 1u, 2u, 3u, 4u, 5u, 0x03080006u, 0x407u};
	constexpr std::array wide_ps_inputs {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 10u};
	constexpr std::array terrain_ps_inputs {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u};
	constexpr std::array layered_5a3d_inputs {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 10u, 11u, 12u, 0x40cu};
	constexpr std::array bb19_inputs {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u};
	constexpr std::array a93a_ps_inputs {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 10u, 11u};
	constexpr std::array c939_ps_inputs {0u, 2u, 3u, 4u, 5u, 6u, 0x406u};
	constexpr std::array c94d_ps_inputs {0u, 1u, 2u, 3u, 4u, 5u, 6u, 0x407u, 0x408u, 0x409u};
	std::span<const uint32_t> ps_inputs = five_inputs;
	if (dither) {
		ps_inputs = dither_inputs;
	} else if (gs_eaf9) {
		ps_inputs = gs_eaf9_inputs;
	} else if (gs_e959) {
		ps_inputs = gs_e959_inputs;
	} else if (gs_e075) {
		ps_inputs = gs_e075_inputs;
	} else if (six_inputs) {
		ps_inputs = six_ps_inputs;
	} else if (decal_wave32) {
		ps_inputs = decal_inputs32;
	} else if (decal_wave64) {
		ps_inputs = decal_inputs64;
	} else if (gs9546) {
		ps_inputs = gs9546_inputs;
	} else if (indirect_dither) {
		ps_inputs = indirect_dither_inputs;
	} else if (thirteen_inputs) {
		ps_inputs = Gs7f03PixelInputs;
	} else if (atlas_eight_inputs) {
		ps_inputs = atlas_inputs;
	} else if (standalone_dither) {
		ps_inputs = standalone_dither_inputs;
	} else if (wide_inputs) {
		ps_inputs = wide_ps_inputs;
	} else if (terrain_overlay) {
		ps_inputs = terrain_ps_inputs;
	} else if (layered_5a3d) {
		ps_inputs = layered_5a3d_inputs;
	} else if (bb19) {
		ps_inputs = bb19_inputs;
	} else if (a93a) {
		ps_inputs = a93a_ps_inputs;
	} else if (c939) {
		ps_inputs = c939_ps_inputs;
	} else if (indexed) {
		ps_inputs = std::span(c94d_ps_inputs).first(9u);
	} else if (three_targets) {
		ps_inputs = c94d_ps_inputs;
	}
	const auto ps_control = ps_inputs.size() | (decal_wave32 ? 0x8000u : 0u);
	// The last 5A3D PS input aliases PARAM12. E075 exports PARAM0 without interpolating it.
	const auto vs_outputs = layered_5a3d ? 0x18u : gs_e075 ? 0xcu :
	                        2u * (ps_inputs.size() - (decal_wave32 || decal_wave64 ? 0u : 1u));
	if (draw.context.Value(SPI_PS_IN_CONTROL) != ps_control ||
	    draw.context.Value(SPI_VS_OUT_CONFIG) != vs_outputs) {
		return false;
	}
	for (uint32_t i = 0; i < ps_inputs.size(); ++i) {
		if (draw.context.Value(SPI_PS_INPUT_CNTL_0 + i) != ps_inputs[i]) {
			return false;
		}
	}
	// The measured register snapshot omits these controls. An explicit write must agree
	// with the tested single-sample, normal-render, full-window native state.
	constexpr std::array omitted {
	    std::pair {DB_RENDER_CONTROL, 0u}, std::pair {DB_COUNT_CONTROL, 0u},
	    std::pair {PA_SC_WINDOW_OFFSET, 0u}, std::pair {PA_SC_WINDOW_SCISSOR_TL, 0x80000000u},
	    std::pair {PA_SC_WINDOW_SCISSOR_BR, 0x3fff3fffu}, std::pair {PA_SC_CLIPRECT_RULE, 0xffffu},
	    std::pair {PA_SC_AA_CONFIG, 0u}, std::pair {PA_SC_MODE_CNTL_0, 0x22u},
	    std::pair {PA_SC_MODE_CNTL_1, 0x760201bcu}, std::pair {CB_COLOR_CONTROL, 0x00cc0010u},
	};
	return std::ranges::all_of(omitted, [&](const auto& reg) {
		       return draw.context.Value(reg.first).value_or(reg.second) == reg.second;
	       }) && draw.uconfig.Value(GE_CNTL) == (indexed ? 0x8040u : 0x201u) && draw.uconfig.Value(GE_INDX_OFFSET) == 0u &&
	       draw.uconfig.Value(GE_USER_VGPR_EN) == 0u;
}

[[nodiscard]] inline uint64_t Base(const NeoGraphics::RegisterBank& context, uint32_t low, uint32_t high) {
	const auto lo = context.Value(low);
	const auto hi = context.Value(high);
	return lo && hi && *hi <= 0xffu ? uint64_t {*lo} << 8u | uint64_t {*hi} << 40u : 0u;
}

[[nodiscard]] inline bool ValidRange(Range range, uint32_t alignment) {
	constexpr uint64_t AddressLimit = uint64_t {1} << 48u;
	return alignment != 0u && range.address != 0u && range.address % alignment == 0u &&
	       range.bytes != 0u && range.address < AddressLimit && range.bytes <= AddressLimit - range.address;
}

} // namespace Detail

enum class CheckedRaster { Default, Gs7f03, Gs8661, Gs93f3, Layered5A3d, GsA57e, Gs6dce, Bb19, Gs175d, GsA209, Gs53ef, EmptyGs74df, Gs74df, EmptyGs9546, IndexedGs7756, Gs16d7, GsEaf9, GsE959, AceCompactGs5aaf, Gs74dfFold3, AceCompactGs9546, GsE075, IndexedGs2897, Gs3e75 };

// This decodes attachment identity and layout. The caller verifies shader bytes, any
// indirect arguments, guest mappings, exclusive ownership, and the exact preceding writes.
[[nodiscard]] inline std::optional<Attachments> Decode(const NeoGraphics::FirstDraw& draw,
                                                        bool allow_six_targets = false,
                                                        bool allow_dither = false,
                                                        bool allow_c94d = false,
                                                        CheckedRaster raster = CheckedRaster::Default) {
	using namespace Pm4;
	using Prospero::BufferFormat;
	const bool six_targets = draw.context.Value(CB_TARGET_MASK) == 0x00f3ffffu;
	const bool dither = IsDirectDither(draw);
	const bool c94d = IsIndirectC94d(draw);
	const bool indexed = !six_targets &&
	    ((raster == CheckedRaster::IndexedGs7756 && IsIndexedGs7756(draw)) ||
	     (raster == CheckedRaster::IndexedGs2897 && IsIndexedGs2897(draw)));
	const bool three_targets = c94d || indexed;
	const bool thirteen_inputs = (raster == CheckedRaster::Gs7f03 && IsStandaloneGs7f03(draw)) ||
	                             (raster == CheckedRaster::Gs8661 && IsStandaloneGs8661(draw));
	const bool gs93f3 = raster == CheckedRaster::Gs93f3 &&
	                     (IsAceIndexedGs93f3(draw) || IsAceFoldedGs93f3(draw) || IsStandaloneGs93f3(draw));
	const bool layered_5a3d = raster == CheckedRaster::Layered5A3d && six_targets && IsIndirectLayered5a3d(draw);
	const bool bb19 = raster == CheckedRaster::Bb19 && six_targets && IsIndirectBb19(draw);
	const bool gs_e075 = raster == CheckedRaster::GsE075 && six_targets && IsIndirectE075(draw);
	const bool gs175d = raster == CheckedRaster::Gs175d && !six_targets && IsStandaloneGs175d(draw);
	const bool gs_a209 = raster == CheckedRaster::GsA209 && !six_targets && HasGsA209Raster(draw);
	const bool gs53ef = raster == CheckedRaster::Gs53ef && !six_targets && HasGs53efRaster(draw);
	const bool gs16d7 = raster == CheckedRaster::Gs16d7 && PaletteColorDiagnosticRaster(draw);
	const bool gs3e75 = raster == CheckedRaster::Gs3e75 && !six_targets && HasGs3e75Raster(draw);
	const bool gs_eaf9 = raster == CheckedRaster::GsEaf9 && !six_targets && HasGsEaf9Raster(draw);
	const bool ace_5aaf = raster == CheckedRaster::AceCompactGs5aaf && !six_targets && HasAceCompactGs5aafRaster(draw);
	const bool gs_e959 = raster == CheckedRaster::GsE959 && !six_targets && HasGsE959Raster(draw);
	const bool empty_74df = raster == CheckedRaster::EmptyGs74df && !six_targets && HasEmptyGs74dfRaster(draw);
	const bool folded_74df = raster == CheckedRaster::Gs74df && !six_targets && IsAceIndexedGs74df(draw);
	const bool gs9546 = !six_targets &&
	                    ((raster == CheckedRaster::EmptyGs9546 && HasEmptyGs9546Raster(draw)) ||
	                     (raster == CheckedRaster::AceCompactGs9546 && HasAceCompactGs9546Raster(draw)));
	const bool gs74df_fold3 = raster == CheckedRaster::Gs74dfFold3 && !six_targets && HasGs74dfFold3Raster(draw);
	const bool gs74df = empty_74df || folded_74df || gs74df_fold3;
	const bool wind_world = gs175d || gs_a209 || gs53ef;
	const bool atlas_raster = raster == CheckedRaster::GsA57e || raster == CheckedRaster::Gs6dce;
	const bool atlas_eight_inputs = !six_targets && !c94d &&
	    ((raster == CheckedRaster::GsA57e && IsStandaloneGsA57e(draw)) ||
	     (raster == CheckedRaster::Gs6dce && IsStandaloneGs6dce(draw)));
	if ((six_targets && !allow_six_targets) || (dither && !allow_dither) || (c94d && !allow_c94d) ||
	    (raster == CheckedRaster::Layered5A3d && !layered_5a3d) ||
	    (raster == CheckedRaster::Bb19 && !bb19) ||
	    (raster == CheckedRaster::GsE075 && !gs_e075) ||
	    (raster == CheckedRaster::Gs175d && !gs175d) ||
	    (raster == CheckedRaster::GsA209 && !gs_a209) ||
	    (raster == CheckedRaster::Gs53ef && !gs53ef) ||
	    (raster == CheckedRaster::Gs16d7 && !gs16d7) ||
	    (raster == CheckedRaster::Gs3e75 && !gs3e75) ||
	    (raster == CheckedRaster::GsEaf9 && !gs_eaf9) ||
	    (raster == CheckedRaster::AceCompactGs5aaf && !ace_5aaf) ||
	    (raster == CheckedRaster::GsE959 && !gs_e959) ||
	    (raster == CheckedRaster::EmptyGs74df && !empty_74df) ||
	    (raster == CheckedRaster::Gs74df && !folded_74df) ||
	    (raster == CheckedRaster::Gs74dfFold3 && !gs74df_fold3) ||
	    ((raster == CheckedRaster::EmptyGs9546 || raster == CheckedRaster::AceCompactGs9546) && !gs9546) ||
	    ((raster == CheckedRaster::IndexedGs7756 || raster == CheckedRaster::IndexedGs2897) && !indexed) ||
	    (atlas_raster && !atlas_eight_inputs) ||
	    !Detail::HasMeasuredRaster(draw, six_targets, dither, thirteen_inputs, gs93f3, layered_5a3d,
	                               atlas_eight_inputs, bb19, wind_world, gs74df, gs9546, indexed, gs16d7 || gs3e75, gs_eaf9, gs_e959,
	                               ace_5aaf, gs74df_fold3, gs_e075)) {
		return std::nullopt;
	}
	TileSizeAlign color {}, dcc {}, depth {}, stencil {}, htile {};
	const auto pitch = TileGetRenderTargetPitch(Width, ColorElementBytes);
	if (pitch != ColorPitch || !TileGetRenderTargetSize(Width, Height, pitch, ColorElementBytes, color) ||
	    !TileGetDccSize(Width, Height, 1u, ColorElementBytes, 1u, ColorTileMode, dcc) ||
	    !TileGetDepthSize(Width, Height, Prospero::DepthFormat::kZ32F, Prospero::StencilFormat::k8UInt, true,
	                      stencil, htile, depth) || color.size != ColorBytes || dcc.size != DccBytes ||
	    depth.size != NeoDepthTile::TiledBytes || stencil.size != StencilBytes || htile.size != NeoDepthTile::HtileBytes) {
		return std::nullopt;
	}
	constexpr uint32_t ColorStride = (CB_COLOR7_BASE - CB_COLOR0_BASE) / 7u;
	constexpr std::array Info {0x10008628u, 0x10008028u, 0x10008028u, 0x10008028u, 0x10040714u, 0x10008028u};
	constexpr std::array Formats {BufferFormat::k8_8_8_8Srgb, BufferFormat::k8_8_8_8UNorm, BufferFormat::k8_8_8_8UNorm,
	                              BufferFormat::k8_8_8_8UNorm, BufferFormat::k16_16Float, BufferFormat::k8_8_8_8UNorm};
	const auto& cx = draw.context;
	const bool fixed_stencil_41 = (!six_targets && IsIndirectTerrainOverlay(draw)) ||
	                              (six_targets && (IsIndirectC939(draw) || IsIndirect7aaeA93a(draw))) || layered_5a3d || bb19;
	const auto fixed_stencil = three_targets ? std::optional {3u} : wind_world ? std::optional {0x13u} :
	                           fixed_stencil_41 ? std::optional {0x41u} : gs_e959 ? std::optional {4u} :
	                           ace_5aaf ? std::optional {2u} : (gs9546 || gs_eaf9 || gs_e075) ? std::optional {0u} : std::nullopt;
	const bool standalone_dither = !six_targets && (IsStandaloneDither(draw) || IsStandaloneDitherZeroOnly(draw));
	const bool standalone_9302 = !six_targets && IsStandaloneGs9302(draw);
	const auto front_stencil = cx.Value(DB_STENCILREFMASK);
	if (gs74df ? front_stencil != (gs74df_fold3 ? 0x01ffff00u : 0x017f8000u)
	               : fixed_stencil ? front_stencil != (0x01ffff00u | *fixed_stencil)
	                               : (front_stencil != 0x01ffff00u && front_stencil != 0x01ffff40u)) {
		return std::nullopt;
	}
	const uint32_t stencil_reference = *front_stencil & 0xffu;
	if (cx.Value(DB_STENCILREFMASK_BF) != (0x01000000u | stencil_reference)) {
		return std::nullopt;
	}
	const auto sample_mask_y0 = cx.Value(PA_SC_AA_MASK_X0Y0_X1Y0);
	const auto sample_mask_y1 = cx.Value(PA_SC_AA_MASK_X0Y1_X1Y1);
	const bool full_sample_mask = sample_mask_y0 == UINT32_MAX && sample_mask_y1 == UINT32_MAX;
	const bool checked_53ef_mask =
	    (sample_mask_y0 == 0u && (sample_mask_y1 == 0x0000ffffu || sample_mask_y1 == 0xffff0000u)) ||
	    ((sample_mask_y0 == 0x0000ffffu || sample_mask_y0 == 0xffff0000u) && sample_mask_y1 == 0u);
	if (!sample_mask_y0 || !sample_mask_y1 ||
	    (draw.location.header == 0xc0012d00u && stencil_reference != (dither ? 0u : 0x40u)) ||
	    (standalone_9302 && stencil_reference != 0x40u) ||
	    ((draw.location.header == 0xc0012d00u || fixed_stencil || gs74df ||
	      standalone_dither || standalone_9302 || atlas_eight_inputs) &&
	     !full_sample_mask && !(gs53ef && checked_53ef_mask))) {
		return std::nullopt;
	}
	const auto base = [&](uint32_t low, uint32_t high) { return Detail::Base(cx, low, high); };
	Attachments result;
	result.color_count = three_targets ? 3u : six_targets ? MaxColors : 5u;
	result.stencil_reference = stencil_reference;
	result.sample_masks = {*sample_mask_y0, *sample_mask_y1};
	for (uint32_t slot = 0; slot < result.color_count; ++slot) {
		const auto offset = ColorStride * slot;
		const auto format_slot = three_targets && slot == 2u ? 4u : slot;
		const bool rg16 = format_slot == 4u;
		const auto clear = rg16 ? Rg16ClearWord : 0u;
		if (cx.Value(CB_COLOR0_INFO + offset) != Info[format_slot] || cx.Value(CB_COLOR0_VIEW + offset) != 0u ||
		    cx.Value(CB_COLOR0_ATTRIB + offset) != 0u || cx.Value(CB_COLOR0_ATTRIB2 + slot) != 0x027fc59fu ||
		    cx.Value(CB_COLOR0_ATTRIB3 + slot) != 0x4dc6c000u ||
		    cx.Value(CB_COLOR0_DCC_CONTROL + offset) != 0x00180028u ||
		    cx.Value(CB_COLOR0_CLEAR_WORD0 + offset) != clear || cx.Value(CB_COLOR0_CLEAR_WORD1 + offset) != 0u ||
		    cx.Value(CB_BLEND0_CONTROL + slot) != 0x20010001u) {
			return std::nullopt;
		}
		auto& view = result.colors[slot];
		view = {{base(CB_COLOR0_BASE + offset, CB_COLOR0_BASE_EXT + slot), color.size},
		        {base(CB_COLOR0_DCC_BASE + offset, CB_COLOR0_DCC_BASE_EXT + slot), dcc.size},
		        Formats[format_slot], rg16 ? 3u : 0xfu, clear};
		if (!Detail::ValidRange(view.color, color.align) || !Detail::ValidRange(view.dcc, dcc.align)) {
			return std::nullopt;
		}
	}
	result.depth = {base(DB_Z_READ_BASE, DB_Z_READ_BASE_HI), depth.size};
	result.stencil = {base(DB_STENCIL_READ_BASE, DB_STENCIL_READ_BASE_HI), stencil.size};
	result.htile = {base(DB_HTILE_DATA_BASE, DB_HTILE_DATA_BASE_HI), htile.size};
	if (result.colors[0].color.address != draw.color0.base_guest_va ||
	    result.depth.address != base(DB_Z_WRITE_BASE, DB_Z_WRITE_BASE_HI) ||
	    result.stencil.address != base(DB_STENCIL_WRITE_BASE, DB_STENCIL_WRITE_BASE_HI) ||
	    !Detail::ValidRange(result.depth, depth.align) || !Detail::ValidRange(result.stencil, stencil.align) ||
	    !Detail::ValidRange(result.htile, htile.align)) {
		return std::nullopt;
	}
	const auto ranges = result.Ranges();
	for (size_t i = 0; i < ranges.size(); ++i) {
		const auto current = ranges[i];
		if (std::ranges::any_of(std::span(ranges.begin(), i), [&](const auto other) {
			    return current.address < other.address + other.bytes && other.address < current.address + current.bytes;
		    })) {
			return std::nullopt;
		}
	}
	return result;
}

// Accept the exact measured hardware clear encodings. With the ordered initializer
// proved by the caller, view.clear_word is the logical word for every pixel.
[[nodiscard]] inline bool CheckInitialColor(const ColorView& view, std::span<const uint8_t> dcc,
                                          std::span<const uint8_t> tiled_color = {}) {
	using Prospero::BufferFormat;
	if (view.color.bytes != ColorBytes || view.dcc.bytes != DccBytes || dcc.size() != view.dcc.bytes) {
		return false;
	}
	const bool rg16 = view.format == BufferFormat::k16_16Float && view.clear_word == Rg16ClearWord;
	const bool rgba8 = (view.format == BufferFormat::k8_8_8_8Srgb || view.format == BufferFormat::k8_8_8_8UNorm) &&
	                   view.clear_word == 0u;
	if (!(rg16 || rgba8) || !std::ranges::all_of(dcc, [&](uint8_t value) { return value == (rg16 ? 0x10u : 0u); })) {
		return false;
	}
	if (rgba8) {
		return true;
	}
	if (tiled_color.size() != view.color.bytes || tiled_color.size() / ColorBytesPerDccByte != dcc.size()) {
		return false;
	}
	for (size_t block = 0; block < dcc.size(); ++block) {
		if (NeoDepthTile::ReadWord(tiled_color.data() + block * ColorBytesPerDccByte) != view.clear_word) {
			return false;
		}
	}
	return true;
}

} // namespace Libs::Graphics::NeoWorldMrt

#endif // GRAPHICS_GUEST_GPU_NEO_WORLD_MRT_H_
