#ifndef GRAPHICS_GUEST_GPU_NEO_DEPTH_TILE_H_
#define GRAPHICS_GUEST_GPU_NEO_DEPTH_TILE_H_

#include "graphics/guest_gpu/tile.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <functional>
#include <span>

namespace Libs::Graphics {

// Verified requires an ordered +0.0 clear for every active tile whose HTILE word is zero.
enum class DepthZeroClear { Disallow, Verified };

namespace NeoDepthTile {

inline constexpr uint32_t Width = 2560;
inline constexpr uint32_t Height = 1440;
inline constexpr uint32_t ElementBytes = 4;
inline constexpr uint32_t HtileSide = 8;
inline constexpr uint32_t BlockSide = 128;
inline constexpr uint32_t BlockBytes = 0x10000;
inline constexpr uint32_t TiledBytes = 0xf00000;
inline constexpr uint32_t HtileBytes = 0x48000;
inline constexpr size_t HtileColumns = Width / HtileSide;
inline constexpr size_t HtileTransitionBytes = HtileColumns * (Height / HtileSide) / 8;
inline constexpr uint32_t DepthOne = 0x3f800000;
inline constexpr uint32_t ExpandedHtile = 0xfffc000f; // ZMASK=f, minZ=0, maxZ=0x3fff.
inline constexpr uint32_t DepthOneHtile = 0xffffffff; // ZMASK=f, minZ=maxZ=0x3fff.

[[nodiscard]] inline bool CheckSpans(std::span<const uint8_t> logical_z,
                                     std::span<const uint8_t> tiled_z,
                                     std::span<const uint8_t> htile) {
	if (logical_z.size() != Width * Height * ElementBytes ||
	    tiled_z.size() != TiledBytes || htile.size() != HtileBytes) {
		return false;
	}
	const auto overlaps = [](std::span<const uint8_t> a, std::span<const uint8_t> b) {
		const std::less<const uint8_t*> before;
		return before(a.data(), b.data() + b.size()) && before(b.data(), a.data() + a.size());
	};
	return !overlaps(logical_z, tiled_z) && !overlaps(logical_z, htile) && !overlaps(tiled_z, htile);
}

struct DepthOffsets {
	std::array<uint32_t, BlockSide> x {}, y {};

	[[nodiscard]] bool Init() {
		TileBlockLayout block {};
		if (!TileGetBlockLayout(TileBlockFamily::Depth64KB, ElementBytes, block) ||
		    block.block_width != BlockSide || block.block_height != BlockSide ||
		    block.block_size != BlockBytes || block.block_depth != 1) {
			return false;
		}
		for (uint32_t i = 0; i < BlockSide; ++i) {
			if (!TileGetBlockOffset(block, i, 0, 0, x[i]) ||
			    !TileGetBlockOffset(block, 0, i, 0, y[i])) {
				return false;
			}
		}
		return true;
	}

	[[nodiscard]] uint32_t At(uint32_t px, uint32_t py) const {
		// The Z32 base uses slice 0 and zero pipe-bank XOR.
		const auto block = (py / BlockSide) * (Width / BlockSide) + px / BlockSide;
		return block * BlockBytes + (x[px % BlockSide] ^ y[py % BlockSide]);
	}
};

// AddrLib's pipe-aligned, one-sample HTILE for 16 pipes and zero pipe XOR.
// Bits contribute byte offsets within each 1024 x 512 block.
[[nodiscard]] inline uint32_t HtileOffset(uint32_t x, uint32_t y) {
	constexpr std::array<uint32_t, 7> HtileX {0x104, 0x200, 0x800, 0x410, 0x40, 0x1000, 0x4000};
	constexpr std::array<uint32_t, 6> HtileY {0x100, 0x208, 0x400, 0x820, 0x80, 0x2000};
	constexpr uint32_t HtileBlockBytes = 0x8000;
	constexpr uint32_t BlocksPerRow = (Width + 1023u) / 1024u;
	uint32_t local = 0;
	for (uint32_t bit = 0; bit < HtileX.size(); ++bit) {
		local ^= ((x >> (bit + 3u)) & 1u) * HtileX[bit];
	}
	for (uint32_t bit = 0; bit < HtileY.size(); ++bit) {
		local ^= ((y >> (bit + 3u)) & 1u) * HtileY[bit];
	}
	return ((y >> 9u) * BlocksPerRow + (x >> 10u)) * HtileBlockBytes + local;
}

[[nodiscard]] inline uint32_t LinearOffset(uint32_t x, uint32_t y) {
	return (y * Width + x) * ElementBytes;
}

[[nodiscard]] inline uint32_t ReadWord(const uint8_t* bytes) {
	return uint32_t {bytes[0]} | uint32_t {bytes[1]} << 8u |
	       uint32_t {bytes[2]} << 16u | uint32_t {bytes[3]} << 24u;
}

[[nodiscard]] inline bool NormalizedDepth(uint32_t word) {
	// Positive IEEE binary32 values sort by their bit pattern. Preserve the sign of zero.
	return word <= DepthOne || word == 0x80000000u;
}

[[nodiscard]] inline bool CheckBacking(const DepthOffsets& offsets, std::span<const uint8_t> tiled_z,
                                       std::span<const uint8_t> htile, DepthZeroClear zero_clear) {
	for (uint32_t y = 0; y < Height; y += HtileSide) {
		for (uint32_t x = 0; x < Width; x += HtileSide) {
			const auto metadata = ReadWord(htile.data() + HtileOffset(x, y));
			if (metadata == 0 && zero_clear == DepthZeroClear::Verified) {
				continue;
			}
			if (metadata != ExpandedHtile && metadata != DepthOneHtile) {
				return false;
			}
			for (uint32_t dy = 0; dy < HtileSide; ++dy) {
				for (uint32_t dx = 0; dx < HtileSide; ++dx) {
					const auto word = ReadWord(tiled_z.data() + offsets.At(x + dx, y + dy));
					if (!NormalizedDepth(word) || (metadata == DepthOneHtile && word != DepthOne)) {
						return false;
					}
				}
			}
		}
	}
	return true;
}

[[nodiscard]] inline size_t TransitionTile(uint32_t x, uint32_t y) {
	return y / HtileSide * HtileColumns + x / HtileSide;
}

[[nodiscard]] inline bool TileExpandedByBatch(std::span<const uint8_t> transitions,
                                               uint32_t x, uint32_t y) {
	const auto tile = TransitionTile(x, y);
	return !transitions.empty() && (transitions[tile / 8] & (1u << (tile % 8))) != 0u;
}

} // namespace NeoDepthTile

// Converts the captured D32 layout into tightly packed little-endian binary32. The caller
// must verify matching depth-only HTILE, the 16-pipe layout, and ordered attachment backing.
[[nodiscard]] inline bool DetileOrderedDepth(std::span<const uint8_t> tiled_z,
                                             std::span<const uint8_t> htile,
                                             std::span<uint8_t> logical_z,
                                             DepthZeroClear zero_clear) {
	using namespace NeoDepthTile;
	DepthOffsets offsets;
	if (!CheckSpans(logical_z, tiled_z, htile) || !offsets.Init() ||
	    !CheckBacking(offsets, tiled_z, htile, zero_clear)) {
		return false;
	}
	for (uint32_t y = 0; y < Height; y += HtileSide) {
		for (uint32_t x = 0; x < Width; x += HtileSide) {
			const bool clear = ReadWord(htile.data() + HtileOffset(x, y)) == 0;
			for (uint32_t dy = 0; dy < HtileSide; ++dy) {
				auto* row = logical_z.data() + LinearOffset(x, y + dy);
				if (clear) {
					std::memset(row, 0, HtileSide * ElementBytes);
					continue;
				}
				for (uint32_t dx = 0; dx < HtileSide; ++dx) {
					std::memcpy(row + dx * ElementBytes, tiled_z.data() + offsets.At(x + dx, y + dy),
					            ElementBytes);
				}
			}
		}
	}
	return true;
}

// Compares a complete native readback with the same ordered depth backing used for upload.
// Every changed HTILE tile gets all of its resolved depth samples before becoming expanded.
// Batch transition bits are in row-major 8x8 tile order. The caller provides them from
// the fenced intermediate depth results, including changes that the final draw reverted.
[[nodiscard]] inline bool RetileOrderedDepth(std::span<const uint8_t> logical_z,
                                             std::span<uint8_t> tiled_z, std::span<uint8_t> htile,
                                             DepthZeroClear zero_clear,
                                             std::span<const uint8_t> transitions) {
	using namespace NeoDepthTile;
	DepthOffsets offsets;
	if ((!transitions.empty() && transitions.size() != HtileTransitionBytes) ||
	    !CheckSpans(logical_z, tiled_z, htile) || !offsets.Init() ||
	    !CheckBacking(offsets, tiled_z, htile, zero_clear)) {
		return false;
	}
	for (uint32_t offset = 0; offset < logical_z.size(); offset += ElementBytes) {
		if (!NormalizedDepth(ReadWord(logical_z.data() + offset))) {
			return false;
		}
	}
	constexpr std::array<uint8_t, ElementBytes> ExpandedBytes {
	    ExpandedHtile & 0xffu, (ExpandedHtile >> 8u) & 0xffu,
	    (ExpandedHtile >> 16u) & 0xffu, ExpandedHtile >> 24u,
	};
	for (uint32_t y = 0; y < Height; y += HtileSide) {
		for (uint32_t x = 0; x < Width; x += HtileSide) {
			auto* metadata = htile.data() + HtileOffset(x, y);
			const bool clear = ReadWord(metadata) == 0;
			bool changed = TileExpandedByBatch(transitions, x, y);
			for (uint32_t dy = 0; dy < HtileSide && !changed; ++dy) {
				for (uint32_t dx = 0; dx < HtileSide; ++dx) {
					const auto previous =
					    clear ? 0u : ReadWord(tiled_z.data() + offsets.At(x + dx, y + dy));
					if (previous != ReadWord(logical_z.data() + LinearOffset(x + dx, y + dy))) {
						changed = true;
						break;
					}
				}
			}
			if (!changed) {
				continue;
			}
			for (uint32_t dy = 0; dy < HtileSide; ++dy) {
				for (uint32_t dx = 0; dx < HtileSide; ++dx) {
					std::memcpy(tiled_z.data() + offsets.At(x + dx, y + dy),
					            logical_z.data() + LinearOffset(x + dx, y + dy), ElementBytes);
				}
			}
			std::memcpy(metadata, ExpandedBytes.data(), ExpandedBytes.size());
		}
	}
	return true;
}

[[nodiscard]] inline bool RetileOrderedDepth(std::span<const uint8_t> logical_z,
                                             std::span<uint8_t> tiled_z, std::span<uint8_t> htile,
                                             DepthZeroClear zero_clear) {
	return RetileOrderedDepth(logical_z, tiled_z, htile, zero_clear, {});
}

// The captured single-sample Z32 draw overwrites two complete bands of depth tiles.
// Its expanded backing and depth-only HTILE both start at zero.
[[nodiscard]] inline bool RetileDepthRectangleBands(std::span<const uint8_t> logical_z,
                                                    std::span<uint8_t> tiled_z,
                                                    std::span<uint8_t> htile) {
	using namespace NeoDepthTile;
	constexpr uint32_t Band = 64;
	constexpr std::array<uint8_t, ElementBytes> Zero {};
	constexpr std::array<uint8_t, ElementBytes> One {0, 0, 0x80, 0x3f};
	const auto nonzero = [](uint8_t byte) { return byte != 0; };
	if (!CheckSpans(logical_z, tiled_z, htile) ||
	    std::ranges::any_of(tiled_z, nonzero) || std::ranges::any_of(htile, nonzero)) {
		return false;
	}
	for (uint32_t y = 0; y < Height; ++y) {
		const auto& expected = y < Band || y >= Height - Band ? One : Zero;
		const auto row = logical_z.subspan(y * Width * ElementBytes, Width * ElementBytes);
		for (uint32_t x = 0; x < Width; ++x) {
			if (std::memcmp(row.data() + x * ElementBytes, expected.data(), ElementBytes) != 0) {
				return false;
			}
		}
	}
	DepthOffsets offsets;
	if (!offsets.Init()) {
		return false;
	}

	for (const auto first_row: std::array {0u, Height - Band}) {
		for (uint32_t y = first_row; y < first_row + Band; ++y) {
			for (uint32_t x = 0; x < Width; ++x) {
				std::memcpy(tiled_z.data() + offsets.At(x, y), One.data(), One.size());
			}
		}
		for (uint32_t y = first_row; y < first_row + Band; y += HtileSide) {
			for (uint32_t x = 0; x < Width; x += HtileSide) {
				// Z-only maximum and minimum are both 0x3fff and ZMASK is expanded.
				std::memset(htile.data() + HtileOffset(x, y), 0xff, ElementBytes);
			}
		}
	}
	return true;
}

namespace NeoDepthAtlasTile {

inline constexpr uint32_t Width = 32;
inline constexpr uint32_t Height = 8;
inline constexpr uint32_t ElementBytes = 2;
inline constexpr size_t LogicalBytes = Width * Height * ElementBytes;
inline constexpr size_t TiledBytes = 0x10000;
inline constexpr size_t HtileBytes = 0x8000;
inline constexpr uint32_t FastClearOne = 0xfffffff0;

struct Offsets {
	std::array<uint32_t, Width> x {};
	std::array<uint32_t, Height> y {};

	[[nodiscard]] bool Init() {
		TileBlockLayout block {};
		if (!TileGetBlockLayout(TileBlockFamily::Depth64KB, ElementBytes, block) ||
		    block.block_width != 256u || block.block_height != 128u ||
		    block.block_size != TiledBytes || block.block_depth != 1u) {
			return false;
		}
		for (uint32_t px = 0; px < Width; ++px) {
			if (!TileGetBlockOffset(block, px, 0, 0, x[px])) return false;
		}
		for (uint32_t py = 0; py < Height; ++py) {
			if (!TileGetBlockOffset(block, 0, py, 0, y[py])) return false;
		}
		return true;
	}

	[[nodiscard]] uint32_t At(uint32_t px, uint32_t py) const { return x[px] ^ y[py]; }
};

[[nodiscard]] inline bool Detile(std::span<const uint8_t> z, std::span<const uint8_t> htile,
                                 std::span<uint8_t> logical) {
	Offsets offsets;
	if (z.size() != TiledBytes || htile.size() != HtileBytes ||
	    logical.size() != LogicalBytes || !offsets.Init()) {
		return false;
	}
	for (uint32_t x = 0; x < Width; x += NeoDepthTile::HtileSide) {
		const auto word = NeoDepthTile::ReadWord(htile.data() + NeoDepthTile::HtileOffset(x, 0));
		if (word != FastClearOne && word != NeoDepthTile::ExpandedHtile) {
			return false;
		}
		for (uint32_t y = 0; y < Height; ++y) {
			auto* row = logical.data() + (y * Width + x) * ElementBytes;
			for (uint32_t dx = 0; dx < NeoDepthTile::HtileSide; ++dx) {
				auto* pixel = row + dx * ElementBytes;
				if (word == FastClearOne) {
					std::memset(pixel, 0xff, ElementBytes);
				} else {
					std::memcpy(pixel, z.data() + offsets.At(x + dx, y), ElementBytes);
				}
			}
		}
	}
	return true;
}

[[nodiscard]] inline bool Retile(std::span<const uint8_t> logical, std::span<uint8_t> z,
                                 std::span<uint8_t> htile) {
	if (logical.size() != LogicalBytes) {
		return false;
	}
	Offsets offsets;
	std::array<uint8_t, LogicalBytes> previous {};
	if (!offsets.Init() || !Detile(z, htile, previous)) {
		return false;
	}
	for (uint32_t x = 0; x < Width; x += NeoDepthTile::HtileSide) {
		constexpr size_t RowBytes = NeoDepthTile::HtileSide * ElementBytes;
		bool changed = false;
		for (uint32_t y = 0; y < Height; ++y) {
			const auto offset = (y * Width + x) * ElementBytes;
			changed |= std::memcmp(logical.data() + offset, previous.data() + offset, RowBytes) != 0;
		}
		if (!changed) {
			continue;
		}
		for (uint32_t y = 0; y < Height; ++y) {
			const auto* row = logical.data() + (y * Width + x) * ElementBytes;
			for (uint32_t dx = 0; dx < NeoDepthTile::HtileSide; ++dx) {
				std::memcpy(z.data() + offsets.At(x + dx, y), row + dx * ElementBytes, ElementBytes);
			}
		}
		// All samples in the tile are materialized with conservative depth bounds.
		constexpr auto Expanded = NeoDepthTile::ExpandedHtile;
		constexpr std::array<uint8_t, 4> metadata {
		    Expanded & 0xffu, (Expanded >> 8u) & 0xffu, (Expanded >> 16u) & 0xffu, Expanded >> 24u,
		};
		std::memcpy(htile.data() + NeoDepthTile::HtileOffset(x, 0), metadata.data(), metadata.size());
	}
	return true;
}

} // namespace NeoDepthAtlasTile

} // namespace Libs::Graphics

#endif /* GRAPHICS_GUEST_GPU_NEO_DEPTH_TILE_H_ */
