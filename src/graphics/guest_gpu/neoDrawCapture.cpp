#include "graphics/guest_gpu/neoDrawCapture.h"

#include "common/emulatorConfig.h"
#include "common/file.h"
#include "graphics/guest_gpu/gpu_format.h"
#include "graphics/guest_gpu/neoComputeCapture.h"
#include "graphics/guest_gpu/neoQueue.h"
#include "graphics/guest_gpu/neoWorldMrt.h"
#include "graphics/guest_gpu/pm4.h"
#include "graphics/guest_gpu/tile.h"
#include "graphics/shader/shader.h"
#include "graphics/shader/shaderBindings.h"
#include "kernel/memory.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fmt/format.h>
#include <initializer_list>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

namespace Libs::Graphics {
namespace {

constexpr size_t MaxFileBytes  = 64u * 1024u;
constexpr size_t MaxQueueBytes = 8u * 1024u * 1024u;
constexpr size_t MaxDraws      = 16u;
constexpr size_t MaxVanityTextureQueueBytes = 16u * 1024u * 1024u;
constexpr size_t MaxVanityTextureBytes = 4u * 1024u * 1024u;
constexpr size_t MaxAlphaRectangleTextureQueueBytes = 68u * 1024u * 1024u;
constexpr size_t MaxAlphaRectangleTextureBytes = 32u * 1024u * 1024u;
constexpr size_t MaxNavigationTextureQueueBytes = 32u * 1024u * 1024u;
constexpr size_t MaxNavigationTextureBytes = 16u * 1024u * 1024u;
constexpr size_t MaxFiveTargetTextureQueueBytes = 32u * 1024u * 1024u;
constexpr size_t MaxFiveTargetTextureBytes = 16u * 1024u * 1024u;
constexpr size_t MaxTileListColorCaptureBytes = 16u * 1024u * 1024u;
constexpr size_t MaxTileListStencilCaptureBytes = 0xf00000u + 0x3c0000u + 0x48000u;
constexpr size_t MaxOrderedPointGeometryBytes = 1024u * 1024u;
constexpr size_t MaxCullCheckpointPointBytes = 2u * 1024u * 1024u;
constexpr uint64_t IndirectPointDirectMeshGeometry = 0x27b37a65c752fcd1ull;
constexpr uint64_t IndirectPointCompactMeshGeometry = 0xe9e7c98dc38fe0d5ull;
constexpr uint64_t DirectSkinnedPointGeometry = 0xa0f7a4b2e5c3e780ull;
constexpr uint64_t DepthAtlasGeometry = 0xd1fd3c74f981ae5full;
constexpr uint64_t DepthAtlasExtendedUserGeometry = 0x703e50a6d2352bfbull;
constexpr uint64_t DepthAtlasSkinnedGeometry = 0x10d452c232b244acull;
constexpr uint64_t DepthAtlasWeightedGeometry = 0x8d0f94fdc0135705ull;
constexpr uint64_t DepthAtlasPixel = 0xfeb8c37bb0434d6dull;
constexpr uint64_t OffscreenColorGeometry = 0x66a7be2556b0a46aull;
constexpr uint64_t OffscreenColorPixel = 0xd06ec3f556a93781ull;
constexpr uint64_t DisplayColorPixel = 0xc586e9d7fe32135dull;
constexpr uint64_t TileListColorPixel = 0x79132751b4e86efdull;
constexpr uint64_t IndirectPaletteColorGeometry = 0x3e75849c96c0a322ull;

bool IsIndirectPointGeometry(uint64_t hash) {
	return hash == IndirectPointDirectMeshGeometry || hash == IndirectPointCompactMeshGeometry ||
	       hash == 0x26ba5d68c73d4754ull || hash == 0xdfe6e460fb1c3985ull;
}

constexpr uint64_t BasicGeometry = 0x9bc7c8ab44dd29c3ull;
constexpr uint64_t StencilPointGeometry = 0x0e34cf3532eb4481ull;
constexpr uint64_t ShortStencilPointGeometry = 0x304924a38a19e43full;
constexpr uint64_t StencilPointPixel = 0x4937508ca7e6a749ull;
constexpr uint32_t PointMaterialStride = 0x130u;
constexpr uint32_t MaxPointMaterialRecords = 29u;
constexpr uint32_t MaxFullscreenMaterialRecords = 19u;
constexpr std::array VideoTextureOffsets {0x18u, 0x38u, 0x58u, 0x78u};
constexpr uint32_t CompositeTextureOffset = 0x10u;
constexpr uint32_t ColorRegisterStride = (Pm4::CB_COLOR7_BASE - Pm4::CB_COLOR0_BASE) / 7u;

struct PriorWrite {
	NeoLutResources::Range range;
	NeoPm4::PacketLocation location;
	bool alpha_mask = false;
};

struct TextureCaptureBudget {
	size_t remaining;
	std::map<std::pair<uint64_t, uint64_t>, std::filesystem::path> files;
};

class DrawCapture {
public:
	DrawCapture(std::filesystem::path folder, size_t& remaining)
	    : m_folder(std::move(folder)), m_remaining(remaining) {
		Common::File::CreateDirectories(m_folder);
		m_manifest.Create(m_folder / "manifest.txt");
	}

	[[nodiscard]] bool IsOpen() const { return !m_manifest.IsInvalid(); }
	const std::filesystem::path& Folder() const { return m_folder; }
	Common::File&      Manifest() { return m_manifest; }

	bool Write(std::string_view name, uint64_t address, std::span<const std::byte> bytes,
	           size_t max_bytes = MaxFileBytes, size_t* budget = nullptr) {
		auto& remaining = budget ? *budget : m_remaining;
		if (bytes.empty() || bytes.size() > max_bytes || bytes.size() > remaining) {
			m_manifest.Printf("%.*s VA 0x%" PRIx64 " size %zu exceeds capture budget\n",
			                  static_cast<int>(name.size()), name.data(), address, bytes.size());
			return false;
		}
		Common::File file;
		uint32_t     written = 0;
		if (file.Create(m_folder / std::string(name))) {
			file.Write(bytes.data(), static_cast<uint32_t>(bytes.size()), &written);
		}
		remaining -= written;
		m_manifest.Printf("%.*s VA 0x%" PRIx64 " size %zu written %u\n",
		                  static_cast<int>(name.size()), name.data(), address, bytes.size(),
		                  written);
		return written == bytes.size();
	}

	bool Read(std::string_view name, uint64_t address, std::span<std::byte> bytes,
	          size_t max_bytes = MaxFileBytes, size_t* budget = nullptr) {
		if (address == 0 || bytes.empty() || bytes.size() > max_bytes ||
		    bytes.size() > (budget ? *budget : m_remaining) ||
		    address > std::numeric_limits<uint64_t>::max() - bytes.size() ||
		    !LibKernel::Memory::TryCopyGuestMemory(address, bytes.data(), bytes.size())) {
			m_manifest.Printf("%.*s VA 0x%" PRIx64 " size %zu unavailable\n",
			                  static_cast<int>(name.size()), name.data(), address, bytes.size());
			return false;
		}
		return Write(name, address, bytes, max_bytes, budget);
	}

	bool ReadRange(std::string_view name, uint64_t address, size_t bytes,
	               size_t max_bytes = MaxFileBytes, size_t* budget = nullptr) {
		if (bytes == 0 || bytes > max_bytes || bytes > (budget ? *budget : m_remaining)) {
			m_manifest.Printf("%.*s VA 0x%" PRIx64 " size %zu exceeds capture budget\n",
			                  static_cast<int>(name.size()), name.data(), address, bytes);
			return false;
		}
		std::vector<std::byte> data(bytes);
		return Read(name, address, data, max_bytes, budget);
	}

	uint64_t Shader(const char* stage, const NeoGraphics::ShaderState& shader,
	                size_t max_dwords = MaxFileBytes / sizeof(uint32_t), size_t exact_dwords = 0u,
	                std::optional<Prospero::ShaderBinaryType> type = std::nullopt) {
		m_manifest.Printf("%s program 0x%" PRIx64 " rsrc1 0x%08x rsrc2 0x%08x\n", stage,
		                  shader.program_guest_va, shader.rsrc1, shader.rsrc2);
		const auto program = ShaderCopyGuestProgram(shader.program_guest_va, max_dwords);
		if (!program) {
			m_manifest.Printf("%s verified shader unavailable\n", stage);
			return 0;
		}
		m_manifest.Printf("%s hash %016" PRIx64 " dwords %zu scratch %u\n", stage, program->hash,
		                  program->words.size(), program->scratch_size_dwords);
		Write(fmt::format("{}_{:016x}.bin", stage, program->hash), shader.program_guest_va,
		      std::as_bytes(std::span(program->words)));
		if (type && program->type != *type) {
			return 0;
		}
		return exact_dwords == 0u || (program->words.size() == exact_dwords && program->scratch_size_dwords == 0u)
		           ? program->hash : 0u;
	}

private:
	std::filesystem::path m_folder;
	size_t&               m_remaining;
	Common::File          m_manifest;
};

uint64_t AddOffset(uint64_t address, uint32_t offset) {
	return address != 0 && address <= std::numeric_limits<uint64_t>::max() - offset
	           ? address + offset
	           : 0;
}

uint64_t UserPointer(const NeoGraphics::FirstDraw& draw, uint32_t reg) {
	const auto lo = draw.shader.Value(reg);
	const auto hi = draw.shader.Value(reg + 1u);
	return lo && hi ? NeoPm4::DecodeAddress(*lo, *hi) : 0;
}

class ResourceReader {
public:
	explicit ResourceReader(NeoDrawResources::Inputs& inputs)
	    : ResourceReader(inputs.ranges, inputs.error) {}
	ResourceReader(std::vector<NeoDrawResources::ReadRange>& ranges, const char*& error)
	    : m_ranges(ranges), m_error(error) {}

	bool Read(const char* name, uint64_t address, void* output, size_t bytes,
	          size_t maximum_bytes = 16u * 1024u) {
		constexpr uint64_t GuestAddressLimit = uint64_t {1} << 48u;
		if (address == 0 || bytes == 0 || bytes > maximum_bytes ||
		    address >= GuestAddressLimit || bytes > GuestAddressLimit - address) {
			return Fail("unsupported bounded guest resource range");
		}
		std::vector<uint8_t> data(bytes);
		if (!LibKernel::Memory::TryCopyGuestMemory(address, data.data(), data.size())) {
			return Fail("unreadable checked guest draw resource");
		}
		// Adjacent attribute captures can overlap. Reject contradictory snapshots instead
		// of assigning one guest address more than one value during native binding.
		for (const auto& prior: m_ranges) {
			const auto begin = std::max(address, prior.address);
			const auto end   = std::min(address + bytes, prior.address + prior.bytes.size());
			if (begin < end &&
			    std::memcmp(data.data() + (begin - address),
			                prior.bytes.data() + (begin - prior.address), end - begin) != 0) {
				return Fail("overlapping guest draw snapshots changed during capture");
			}
		}
		if (output != nullptr) {
			std::memcpy(output, data.data(), data.size());
		}
		m_ranges.push_back({name, address, std::move(data)});
		return true;
	}

	bool Fail(const char* reason) {
		m_error = reason;
		return false;
	}

private:
	std::vector<NeoDrawResources::ReadRange>& m_ranges;
	const char*&                              m_error;
};

bool CopyVertexTables(ResourceReader& reader, uint64_t table_va, uint64_t attribute_va,
                      uint16_t max_vertex_index, size_t attribute_count = 3,
                      bool allow_alternate_vertex_id = true,
                      bool require_transform_index_format = false,
                      size_t maximum_vertex_bytes = 16u * 1024u) {
	std::array<ShaderBufferResource, 32> table {};
	std::array<uint32_t, 3>              attributes {};
	static_assert(sizeof(table) == 512 && sizeof(attributes) == 12);
	if ((table_va & 15u) != 0 || (attribute_va & 7u) != 0 ||
	    attribute_count == 0 || attribute_count > attributes.size()) {
		return reader.Fail("unsupported vertex table alignment");
	}
	if (!reader.Read("gs-vsharp-table.bin", table_va, table.data(), sizeof(table)) ||
	    !reader.Read("gs-attribute-table.bin", attribute_va, attributes.data(),
	                 attribute_count * sizeof(attributes[0]))) {
		return false;
	}
	// The indexed image-load GS derives its transform record from the Z lane.
	// A four-component RGBA8_UNORM override confines that index to the captured 16 KiB table.
	if (require_transform_index_format && ((attributes[1] >> 5u) & 0x1ffu) != ((56u << 2u) | 3u)) {
		return reader.Fail("indexed image load requires normalized 8-bit transform indices");
	}
	constexpr std::array names {
	    "gs-vertex-attribute-0.bin",
	    "gs-vertex-attribute-1.bin",
	    "gs-vertex-attribute-2.bin",
	};
	for (size_t attribute = 0; attribute < attribute_count; ++attribute) {
		const auto  meta       = attributes[attribute];
		const auto& resource   = table[meta & 31u];
		const auto  format     = (meta >> 7u) & 0x7fu;
		const auto  offset     = (meta >> 14u) & 0xfffu;
		const bool  alternate  = (meta & (1u << 26u)) != 0;
		if (alternate && !allow_alternate_vertex_id) {
			return reader.Fail("unchecked alternate vertex ID in indexed texture shader");
		}
		const auto  last_index = alternate ? 0u : max_vertex_index;
		const auto  buffer_format =
            format == 0 ? resource.Format() : static_cast<Prospero::BufferFormat>(format);
		const auto element = Prospero::NumBytesPerElement(buffer_format);
		const auto bytes   = uint64_t {last_index} * resource.Stride() + element;
		if (element == 0 || resource.SwizzleEnabled() || resource.AddTid() ||
		    resource.Type() != 0 || bytes > resource.GetSize() ||
		    offset > resource.GetSize() - bytes) {
			return reader.Fail("unsupported or out-of-range guest vertex descriptor");
		}
		if (!reader.Read(names[attribute], AddOffset(resource.Base48(), offset), nullptr, bytes,
		                 maximum_vertex_bytes)) {
			return false;
		}
	}
	return true;
}

std::optional<uint16_t> CopyIndexData(ResourceReader& reader, const NeoGraphics::FirstDraw& draw,
                                      const NeoDrawResources::Inputs& inputs) {
	if (!draw.indices || draw.instance_count != 1 || draw.vertex_count == 0 ||
	    draw.vertex_count > draw.indices->capacity || draw.vertex_count % 3 != 0) {
		reader.Fail("unsupported indexed vertex or instance count");
		return std::nullopt;
	}
	if (draw.indices->element_bytes != sizeof(uint16_t)) {
		reader.Fail("indexed vertex snapshots require U16 indices");
		return std::nullopt;
	}
	if (!reader.Read("u16-indices.bin", draw.indices->guest_va, nullptr,
	                 size_t {draw.indices->capacity} * 2u)) {
		return std::nullopt;
	}
	const auto& indices = inputs.ranges.back().bytes;
	uint16_t max_vertex_index = 0;
	for (uint32_t index = 0; index < draw.vertex_count; ++index) {
		const auto offset = size_t {index} * 2u;
		const auto value = static_cast<uint16_t>(indices[offset] |
		                                         (uint16_t {indices[offset + 1]} << 8u));
		max_vertex_index = std::max(max_vertex_index, value);
	}
	return max_vertex_index;
}

bool CopyIndexed(ResourceReader& reader, const NeoGraphics::FirstDraw& draw,
                 NeoDrawResources::Inputs& inputs, size_t constants_bytes, bool textured = false) {
	const auto max_vertex_index = CopyIndexData(reader, draw, inputs);
	if (!max_vertex_index) {
		return false;
	}
	const auto gs_user = Pm4::SPI_SHADER_USER_DATA_GS_0;
	inputs.gs_root        = UserPointer(draw, gs_user + 2u);
	inputs.gs_descriptors = UserPointer(draw, gs_user + 4u);
	inputs.gs_metadata    = UserPointer(draw, gs_user + 6u);
	if ((inputs.gs_root & 7u) != 0) {
		return reader.Fail("unaligned indexed GS constants root");
	}
	std::array<uint32_t, 2> root {};
	if (!reader.Read("gs-indexed-constants-root.bin", inputs.gs_root, root.data(), sizeof(root))) {
		return false;
	}
	const auto constants = NeoPm4::DecodeAddress(root[0], root[1]);
	if ((constants & 7u) != 0) {
		return reader.Fail("unaligned indexed GS constants");
	}
	return reader.Read("gs-indexed-constants.bin", constants, nullptr, constants_bytes) &&
	       CopyVertexTables(reader, inputs.gs_descriptors, inputs.gs_metadata, *max_vertex_index,
	                       textured ? 2u : 3u, !textured);
}

size_t IndexedConstantsBytes(uint64_t gs, uint64_t ps) {
	if (ps == NeoDrawResources::IndexedPixel) {
		if (gs == NeoDrawResources::IndexedGeometry) {
			return 32u;
		}
		if (gs == NeoDrawResources::IndexedConstantTableGeometry) {
			return NeoDrawResources::IndexedConstantTableBytes;
		}
	}
	if (ps == NeoDrawResources::IndexedFourParamPixel) {
		if (gs == NeoDrawResources::IndexedLargeConstantTableGeometry) {
			return NeoDrawResources::IndexedLargeConstantTableBytes;
		}
		if (gs == NeoDrawResources::IndexedFourParamGeometry) {
			return NeoDrawResources::IndexedFourParamConstantBytes;
		}
	}
	return 0;
}

bool CopyGeometryConstants(ResourceReader& reader, std::span<const uint32_t> root,
                           size_t frame_pointer_word) {
	ShaderBufferResource object;
	std::memcpy(object.fields, root.data(), sizeof(object.fields));
	if (object.Type() != 0 || object.GetSize() < 64 || object.SwizzleEnabled() || object.AddTid()) {
		return reader.Fail("unsupported guest draw object-constant descriptor");
	}
	const auto frame =
	    AddOffset(NeoPm4::DecodeAddress(root[frame_pointer_word], root[frame_pointer_word + 1]), 0x160u);
	return reader.Read("gs-object-constants.bin", object.Base48(), nullptr, 64) &&
	       reader.Read("gs-frame-constants-plus-0160.bin", frame, nullptr, 64);
}

ShaderTextureResource CaptureTextureDescriptor(DrawCapture& capture, const char* name,
                                               uint64_t root_address,
                                               std::span<const uint32_t, 8> words,
                                               uint32_t offset) {
	ShaderTextureResource texture {};
	std::memcpy(texture.fields, words.data(), sizeof(texture.fields));
	capture.Write(name, root_address + offset, std::as_bytes(words));
	capture.Manifest().Printf(
	    "%s base 0x%" PRIx64 " format %u type %u tile %u extent %ux%ux%u mips %u..%u "
	    "meta_compress %u write_compress %u meta 0x%" PRIx64 " selectors 0x%03x\n",
	    name, texture.Base40(), unsigned(texture.Format()), unsigned(texture.Type()),
	    unsigned(texture.TileMode()), unsigned(texture.Width5()) + 1u,
	    unsigned(texture.Height5()) + 1u,
	    texture.Type() == Prospero::ImageType::kColor3D ? unsigned(texture.Depth()) + 1u : 1u,
	    texture.BaseLevel(), texture.LastLevel(), texture.MetaCompress(), texture.WriteCompress(),
	    texture.MetaAddr() << 8u, texture.DstSelXYZW());
	return texture;
}

std::optional<NeoDrawResources::IndexedTextureStorage>
DescribeTextureStorage(const ShaderTextureResource& texture, bool describe_dcc_color = false) {
	const auto width = uint32_t {texture.Width5()} + 1u;
	const auto height = uint32_t {texture.Height5()} + 1u;
	const auto levels = uint32_t {texture.MaxMip()} + 1u;
	const auto format = texture.Format();
	const auto tile = texture.TileMode();
	TileTextureElementLayout elements {};
	if (texture.Type() != Prospero::ImageType::kColor2D || width > 4096 || height > 4096 ||
	    texture.BaseLevel() > texture.LastLevel() || texture.LastLevel() >= levels ||
	    texture.fields[4] != 0 || texture.ArrayPitch() != 0 || texture.BCSwizzle() != 0 ||
	    (!describe_dcc_color &&
	     (texture.MetaCompress() || texture.WriteCompress() || texture.MetaAddr() != 0)) ||
	    !TileGetTextureElementLayout(format, elements)) {
		return std::nullopt;
	}

	uint64_t pitch = 0;
	uint64_t bytes = 0;
	uint32_t alignment = 0;
	if (tile == Prospero::TileMode::kLinear) {
		TileSizeAlign size {};
		std::array<TilePaddedSize, 16> extents {};
		TileGetTextureSize(format, width, height, levels, tile, &size, nullptr, extents.data());
		bytes = size.size;
		alignment = size.align;
		pitch = uint64_t {extents[0].width} / elements.texel_width * elements.bytes;
	} else {
		const TileSurfaceDescription desc {format, tile, TileSurfaceDimension::Dim2D, width, height,
		                                  1, levels, 1};
		TileSurfaceLayout layout {};
		std::array<TileMipLayout, 16> mips {};
		if (tile == Prospero::TileMode::kDepth || !TileGetTiledTextureLayout(desc, layout, mips.data())) {
			return std::nullopt;
		}
		bytes = layout.total_size;
		alignment = layout.texture.block.block_size;
		pitch = uint64_t {mips[0].pitch} * elements.bytes;
	}
	const auto address = texture.Base40();
	constexpr uint64_t GuestAddressLimit = uint64_t {1} << 48u;
	if (address == 0 || bytes == 0 || alignment == 0 || (address & (alignment - 1u)) != 0 ||
	    address >= GuestAddressLimit || bytes > GuestAddressLimit - address) {
		return std::nullopt;
	}
	return NeoDrawResources::IndexedTextureStorage {address, bytes, pitch, alignment};
}

void CaptureIndexedTextureBacking(DrawCapture& capture, const ShaderTextureResource& texture) {
	auto& manifest = capture.Manifest();
	const auto storage = DescribeTextureStorage(texture);
	if (!storage) {
		manifest.Printf("indexed texture backing outside checked uncompressed-storage 2D views\n");
		return;
	}
	const auto [address, bytes, pitch, alignment] = *storage;
	const bool readable = LibKernel::Memory::CheckGuestMemoryRange(address, bytes, false);
	manifest.Printf("indexed texture guest backing VA 0x%" PRIx64 " bytes %" PRIu64
	                " mip0 pitch %" PRIu64 " alignment %u readable %u, before rejected submission\n",
	                address, bytes, pitch, alignment, readable);
	if (!readable) {
		return;
	}
	if (bytes <= MaxFileBytes) {
		capture.ReadRange("ps-texture-before.storage.bin", address, static_cast<size_t>(bytes));
	} else {
		capture.ReadRange("ps-texture-before.prefix.bin", address, 4096u);
	}
}

void LogPriorWrites(Common::File& manifest, std::string_view role, uint64_t address,
                    uint64_t bytes, std::span<const PriorWrite> earlier) {
	for (const auto& write: earlier) {
		const auto prior = write.range.address;
		const bool overlaps = address <= prior ? prior - address < bytes
		                                       : address - prior < write.range.bytes;
		if (write.range.bytes != 0 && overlaps) {
			if (write.location.header == 0u) {
				manifest.Printf("%.*s overlaps an intervening suffix write at VA 0x%" PRIx64 "+%" PRIu64 "\n",
				                static_cast<int>(role.size()), role.data(), prior, write.range.bytes);
				continue;
			}
			manifest.Printf("%.*s overlaps prior planned %sopcode 0x%02x at 0x%" PRIx64
			                "+DWORD 0x%zx; rejected submission did not execute this producer\n",
			                static_cast<int>(role.size()), role.data(),
			                write.alpha_mask ? "A8 producer " : "", write.location.Opcode(),
			                write.location.buffer_guest_va,
			                write.location.dword_offset);
		}
	}
}

void CaptureImageLoadBacking(DrawCapture& capture, const char* role, uint64_t address,
                             uint64_t bytes, std::span<const PriorWrite> earlier,
                             size_t max_snapshot = MaxFileBytes) {
	constexpr uint64_t GuestAddressLimit = uint64_t {1} << 48u;
	const bool valid =
	    address != 0 && bytes != 0 && address < GuestAddressLimit && bytes <= GuestAddressLimit - address;
	const bool readable = valid && LibKernel::Memory::CheckGuestMemoryRange(address, bytes, false);
	auto& manifest = capture.Manifest();
	manifest.Printf("%s backing VA 0x%" PRIx64 " bytes %" PRIu64 " readable %u before submission\n",
	                role, address, bytes, readable);
	if (!valid) {
		return;
	}
	LogPriorWrites(manifest, role, address, bytes, earlier);
	if (readable) {
		const bool complete = bytes <= max_snapshot;
		capture.ReadRange(fmt::format("{}-before.{}.bin", role, complete ? "storage" : "prefix"),
		                  address, complete ? static_cast<size_t>(bytes)
		                                    : std::min<size_t>(4096u, max_snapshot),
		                  max_snapshot);
	}
}

bool IsMrtCaptureCandidate(const NeoGraphics::FirstDraw& draw) {
	const auto mask = draw.context.Value(Pm4::CB_TARGET_MASK);
	const bool three_targets = draw.ps.rsrc1 == 0x022c01c7u && (mask == 0xfffu || mask == 0xf0f0fu);
	const bool two_targets = draw.ps.rsrc1 == 0x022c0146u && mask == 0xf0fu;
	return !draw.indices && draw.vertex_count == 3u && draw.instance_count == 1u &&
	       draw.initiator == 2u && draw.primitive_type == 4u &&
	       draw.gs.rsrc1 == 0x622c0042u && draw.gs.rsrc2 == 0x00030000u &&
	       draw.ps.rsrc2 == 0x0000000cu && (three_targets || two_targets) &&
	       draw.context.Value(Pm4::SPI_PS_INPUT_ENA) == 0x302u;
}

bool IsDe3fAtlasCaptureState(const NeoGraphics::FirstDraw& draw) {
	using namespace Pm4;
	const auto& context = draw.context;
	if (draw.indices || draw.location.header != 0xc0012d00u || draw.vertex_count != 3u ||
	    draw.instance_count != 1u || draw.primitive_type != 4u || draw.initiator != 2u ||
	    draw.shader_stages != 0x02002000u || draw.gs.rsrc1 != 0x622c0042u || draw.gs.rsrc2 != 0x00030000u ||
	    draw.ps.rsrc1 != 0x022c01c9u || draw.ps.rsrc2 != 0x0000000cu ||
	    context.Value(CB_TARGET_MASK) != 0xf0fffu || context.Value(CB_SHADER_MASK) != 0xf0fffu ||
	    context.Value(SPI_SHADER_COL_FORMAT) != 0x4444u || context.Value(SPI_PS_INPUT_ENA) != 0x302u ||
	    context.Value(SPI_PS_INPUT_ADDR) != 0x302u || context.Value(SPI_PS_IN_CONTROL) != 1u ||
	    context.Value(PA_SC_SCREEN_SCISSOR_BR) != 0x01000100u ||
	    context.Value(PA_SC_VPORT_SCISSOR_0_BR) != 0x01000100u) {
		return false;
	}
	return std::ranges::all_of(std::array {0u, 1u, 2u, 4u}, [&](uint32_t slot) {
		const auto offset = slot * ColorRegisterStride;
		return context.Value(CB_COLOR0_VIEW + offset) == 0x0c000000u &&
		       context.Value(CB_COLOR0_INFO + offset) == (slot == 0u ? 0x10008628u : 0x10008028u) &&
		       context.Value(CB_COLOR0_DCC_CONTROL + offset) == 0x00180028u &&
		       context.Value(CB_COLOR0_ATTRIB2 + slot) == 0xb1ffc7ffu &&
		       context.Value(CB_COLOR0_ATTRIB3 + slot) == 0x4dc6c000u;
	});
}

bool HasWorldDepthCaptureState(const NeoGraphics::FirstDraw& draw, bool dither = false,
                               bool six_targets = false, uint32_t ps_in_control = 5u,
                               uint32_t vs_out_config = 8u, bool indirect_dither = false,
                               bool front_face = false, bool skinned_indirect = false, bool layered_7aae = false,
                               bool layered_5a3d = false, bool ps_c939 = false, bool ps_e959 = false,
                               bool ps_e27b = false) {
	const auto geometry_rsrc2 = dither ? 0x00090014u :
	                           (skinned_indirect || layered_7aae || layered_5a3d || ps_c939 || ps_e959) ? 0x00090016u : 0x00090018u;
	if (draw.indices || draw.primitive_type != 1u || draw.initiator != 2u ||
	    draw.shader_stages != 0x82030u || draw.gs.rsrc2 != geometry_rsrc2 || draw.ps.rsrc2 != 0x18u ||
	    draw.color0.width != 2560u || draw.color0.height != 1440u) {
		return false;
	}
	const uint32_t input = (layered_7aae || ps_c939 || ps_e959) ? 0x302u : (indirect_dither || ps_e27b) ? 0x2b02u :
	                       dither ? 0x2302u : front_face ? 0x1b02u : 0x0b02u;
	const uint32_t depth_shader_control = indirect_dither ? 0x70u : (dither || ps_e27b) ? 0x50u : 0x10u;
	constexpr std::array context {
	    std::pair {Pm4::SPI_SHADER_Z_FORMAT, 0u},
	    std::pair {Pm4::PA_CL_VPORT_XSCALE, 0x44a00000u},
	    std::pair {Pm4::PA_CL_VPORT_XOFFSET, 0x44a00000u},
	    std::pair {Pm4::PA_CL_VPORT_YSCALE, 0xc4340000u},
	    std::pair {Pm4::PA_CL_VPORT_YOFFSET, 0x44340000u},
	    std::pair {Pm4::PA_CL_VPORT_ZSCALE, 0x3f800000u},
	    std::pair {Pm4::PA_CL_VPORT_ZOFFSET, 0u},
	    std::pair {Pm4::PA_SC_VPORT_SCISSOR_0_TL, 0x80000000u},
	    std::pair {Pm4::PA_SC_VPORT_SCISSOR_0_BR, 0x05a00a00u},
	    std::pair {Pm4::DB_DEPTH_VIEW, 0u},
	    std::pair {Pm4::DB_Z_INFO, 0x22900983u},
	    std::pair {Pm4::DB_STENCIL_INFO, 0x20000181u},
	    std::pair {Pm4::DB_DEPTH_SIZE_XY, 0x059f09ffu},
	    std::pair {Pm4::DB_DEPTH_CONTROL, 0x00700767u},
	    std::pair {Pm4::DB_STENCIL_CONTROL, 0x00030030u},
	};
	const auto mask = six_targets ? 0x00f3ffffu : 0x0003ffffu;
	if (draw.context.Value(Pm4::CB_TARGET_MASK) != mask || draw.context.Value(Pm4::CB_SHADER_MASK) != mask ||
	    draw.context.Value(Pm4::SPI_SHADER_COL_FORMAT) != (six_targets ? 0x00444444u : 0x00044444u) ||
	    draw.context.Value(Pm4::SPI_PS_INPUT_ENA) != input || draw.context.Value(Pm4::SPI_PS_INPUT_ADDR) != input ||
	    draw.context.Value(Pm4::DB_SHADER_CONTROL) != depth_shader_control ||
	    !std::ranges::all_of(context, [&](const auto& reg) { return draw.context.Value(reg.first) == reg.second; })) {
		return false;
	}
	constexpr std::array color_info {0x10008628u, 0x10008028u, 0x10008028u, 0x10008028u, 0x10040714u, 0x10008028u};
	for (uint32_t slot = 0; slot < (six_targets ? 6u : 5u); ++slot) {
		const auto offset = slot * ColorRegisterStride;
		if (draw.context.Value(Pm4::CB_COLOR0_INFO + offset) != color_info[slot] ||
		    draw.context.Value(Pm4::CB_COLOR0_VIEW + offset) != 0u ||
		    draw.context.Value(Pm4::CB_COLOR0_ATTRIB + offset) != 0u ||
		    draw.context.Value(Pm4::CB_COLOR0_DCC_CONTROL + offset) != 0x00180028u ||
		    draw.context.Value(Pm4::CB_COLOR0_ATTRIB2 + slot) != 0x027fc59fu ||
		    draw.context.Value(Pm4::CB_COLOR0_ATTRIB3 + slot) != 0x4dc6c000u) {
			return false;
		}
	}
	if (layered_7aae || layered_5a3d || ps_c939) {
		if (!six_targets || draw.gs_back_program_guest_va != 0u ||
		    draw.context.Value(Pm4::DB_STENCILREFMASK) != 0x01ffff41u ||
		    draw.context.Value(Pm4::DB_STENCILREFMASK_BF) != 0x01000041u ||
		    draw.context.Value(Pm4::PA_SU_SC_MODE_CNTL) != 0x0100024au ||
		    draw.context.Value(Pm4::PA_SC_CONSERVATIVE_RASTERIZATION_CNTL) != 0x6000u ||
		    draw.context.Value(Pm4::PA_SC_AA_MASK_X0Y0_X1Y0) != UINT32_MAX ||
		    draw.context.Value(Pm4::PA_SC_AA_MASK_X0Y1_X1Y1) != UINT32_MAX) {
			return false;
		}
		constexpr std::array C939Inputs {0u, 2u, 3u, 4u, 5u, 6u, 0x406u};
		if (ps_c939 && ps_in_control != C939Inputs.size()) {
			return false;
		}
		for (uint32_t interpolation = 0; interpolation < ps_in_control; ++interpolation) {
			const auto value = ps_c939 ? C939Inputs[interpolation] :
			                   layered_5a3d && interpolation == 13u ? 0x40cu : interpolation;
			if (draw.context.Value(Pm4::SPI_PS_INPUT_CNTL_0 + interpolation) != value) {
				return false;
			}
		}
		for (uint32_t slot = 0; slot < 5u; ++slot) {
			if (draw.context.Value(Pm4::CB_BLEND0_CONTROL + slot) != 0x20010001u) {
				return false;
			}
		}
	}
	if (six_targets) {
		constexpr uint32_t Cb5 = 5u * ColorRegisterStride;
		return draw.context.Value(Pm4::SPI_PS_IN_CONTROL) == ps_in_control &&
		       draw.context.Value(Pm4::SPI_VS_OUT_CONFIG) == vs_out_config &&
		       draw.context.Value(Pm4::CB_COLOR0_CLEAR_WORD0 + Cb5) == 0u &&
		       draw.context.Value(Pm4::CB_COLOR0_CLEAR_WORD1 + Cb5) == 0u &&
		       draw.context.Value(Pm4::CB_BLEND0_CONTROL + 5u) == 0x20010001u;
	}
	if (indirect_dither || front_face || ps_e27b || ps_in_control != 5u || vs_out_config != 8u) {
		return draw.context.Value(Pm4::SPI_PS_IN_CONTROL) == ps_in_control &&
		       draw.context.Value(Pm4::SPI_VS_OUT_CONFIG) == vs_out_config &&
		       (!front_face || draw.context.Value(Pm4::PA_SU_SC_MODE_CNTL) == 0x01000248u);
	}
	return true;
}

bool HasWorldBb19CaptureState(const NeoGraphics::FirstDraw& draw) {
	using namespace Pm4;
	return draw.location.header == 0xc0032400u && draw.gs.rsrc1 == 0x022c030cu &&
	       draw.ps.rsrc1 == 0x022c0310u &&
	       draw.uconfig.Value(GE_CNTL) == 0x201u && draw.uconfig.Value(GE_INDX_OFFSET) == 0u &&
	       draw.uconfig.Value(GE_USER_VGPR_EN) == 0u &&
	       HasWorldDepthCaptureState(draw, false, true, 10u, 0x12u, false, false, false, false, true);
}

bool HasWorldC939CaptureState(const NeoGraphics::FirstDraw& draw) {
	return draw.gs.rsrc1 == 0x022c02cau && draw.ps.rsrc1 == 0x022c0310u &&
	       HasWorldDepthCaptureState(draw, false, true, 7u, 0xcu, false, false, false, false, false, true);
}

bool IsGs8661WorldCaptureState(const NeoGraphics::FirstDraw& draw) {
	using namespace Pm4;
	const auto selector = draw.shader.Value(SPI_SHADER_USER_DATA_GS_0 + 10u);
	const auto& context = draw.context;
	if (draw.location.header != 0xc0032400u || draw.gs_back_program_guest_va != 0u ||
	    draw.gs.rsrc1 != 0x022c0216u || draw.ps.rsrc1 != 0x022c0311u ||
	    !selector || (*selector & 0xf8000000u) != 0x58000000u || draw.uconfig.Value(GE_CNTL) != 0x201u ||
	    context.Value(DB_STENCILREFMASK) != 0x01ffff40u || context.Value(DB_STENCILREFMASK_BF) != 0x01000040u ||
	    context.Value(PA_SU_SC_MODE_CNTL) != 0x0100024au || context.Value(PA_SC_CONSERVATIVE_RASTERIZATION_CNTL) != 0x6000u ||
	    context.Value(PA_SC_AA_MASK_X0Y0_X1Y0) != UINT32_MAX || context.Value(PA_SC_AA_MASK_X0Y1_X1Y1) != UINT32_MAX ||
	    !HasWorldDepthCaptureState(draw, false, false, 13u, 0x18u, true)) {
		return false;
	}
	for (uint32_t index = 0; index < NeoWorldMrt::Gs7f03PixelInputs.size(); ++index) {
		if (context.Value(SPI_PS_INPUT_CNTL_0 + index) != NeoWorldMrt::Gs7f03PixelInputs[index]) {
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

bool HasSelectorZeroAtlasCaptureRaster(const NeoGraphics::FirstDraw& draw) {
	using namespace Pm4;
	const auto& context = draw.context;
	const auto stencil = context.Value(DB_STENCILREFMASK);
	const auto stencil_back = context.Value(DB_STENCILREFMASK_BF);
	const bool stencil_matches = (stencil == 0x01ffff00u && stencil_back == 0x01000000u) ||
	                             (stencil == 0x01ffff40u && stencil_back == 0x01000040u);
	if (draw.gs_back_program_guest_va != 0u ||
	    draw.uconfig.Value(GE_CNTL) != 0x201u || !stencil_matches ||
	    context.Value(PA_SU_SC_MODE_CNTL) != 0x0100024au ||
	    context.Value(PA_SC_CONSERVATIVE_RASTERIZATION_CNTL) != 0x6000u ||
	    context.Value(PA_SC_AA_MASK_X0Y0_X1Y0) != UINT32_MAX ||
	    context.Value(PA_SC_AA_MASK_X0Y1_X1Y1) != UINT32_MAX ||
	    !HasWorldDepthCaptureState(draw, false, false, 8u, 0xeu, true)) {
		return false;
	}
	constexpr std::array interpolation {0u, 1u, 2u, 3u, 4u, 5u, 0x03080006u, 0x407u};
	for (uint32_t index = 0; index < interpolation.size(); ++index) {
		if (context.Value(SPI_PS_INPUT_CNTL_0 + index) != interpolation[index]) {
			return false;
		}
	}
	return true;
}

bool IsGsA57eWorldCaptureState(const NeoGraphics::FirstDraw& draw) {
	return NeoWorldMrt::IsStandaloneGsA57e(draw) && HasSelectorZeroAtlasCaptureRaster(draw);
}

bool IsGs6dceWorldCaptureState(const NeoGraphics::FirstDraw& draw) {
	return NeoWorldMrt::IsStandaloneGs6dce(draw) && HasSelectorZeroAtlasCaptureRaster(draw);
}

bool HasWorldE959CaptureState(const NeoGraphics::FirstDraw& draw) {
	using namespace Pm4;
	const auto& cx = draw.context;
	return draw.location.header == 0xc0032400u && draw.gs.rsrc1 == 0x022c0284u &&
	       draw.ps.rsrc1 == 0x022c0309u && draw.gs_back_program_guest_va == 0u &&
	       HasWorldDepthCaptureState(draw, false, false, 3u, 4u, false, false, false, false, false, false, true) &&
	       cx.Value(DB_STENCILREFMASK) == 0x01ffff04u && cx.Value(DB_STENCILREFMASK_BF) == 0x01000004u &&
	       cx.Value(PA_CL_VS_OUT_CNTL) == 0x0040000fu && cx.Value(SPI_SHADER_POS_FORMAT) == 0x44u &&
	       cx.Value(PA_SC_AA_MASK_X0Y0_X1Y0) == UINT32_MAX && cx.Value(PA_SC_AA_MASK_X0Y1_X1Y1) == UINT32_MAX &&
	       cx.Value(SPI_PS_INPUT_CNTL_0) == 0u && cx.Value(SPI_PS_INPUT_CNTL_0 + 1u) == 1u &&
	       cx.Value(SPI_PS_INPUT_CNTL_0 + 2u) == 2u;
}

bool IsFiveTargetDepthCapture(const NeoGraphics::FirstDraw& draw) {
	// 1126_5673_buffer_ci.log and the live 14-point variant at +0x87.
	const bool geometry = (draw.vertex_count == 39u && draw.gs.rsrc1 == 0x022c020fu) ||
	                      (draw.vertex_count == 14u && draw.gs.rsrc1 == 0x022c0250u);
	return geometry && draw.location.header == 0xc0012d00u && draw.instance_count == 1u &&
	       draw.ps.rsrc1 == 0x022c0208u && HasWorldDepthCaptureState(draw);
}

enum class DirectWorldPalettePair { Legacy, Ordinary };

std::optional<DirectWorldPalettePair> GetDirectWorldPalettePair(const NeoGraphics::FirstDraw& draw) {
	if (draw.indices || draw.location.header != 0xc0012d00u || draw.primitive_type != 1u ||
	    draw.initiator != 2u || draw.shader_stages != 0x82030u || draw.instance_count != 1u ||
	    draw.vertex_count == 0u || draw.vertex_count > 39u ||
	    draw.gs.rsrc2 != 0x00090018u || draw.ps.rsrc2 != 0x18u) {
		return std::nullopt;
	}
	if (draw.gs.rsrc1 == 0x022c020fu && draw.ps.rsrc1 == 0x022c0208u) {
		return DirectWorldPalettePair::Legacy;
	}
	if (draw.gs.rsrc1 == 0x022c020du && draw.ps.rsrc1 == 0x022c0209u) {
		return DirectWorldPalettePair::Ordinary;
	}
	return std::nullopt;
}

bool IsFiveTargetDitherCapture(const NeoGraphics::FirstDraw& draw) {
	if (draw.location.header != 0xc0012d00u || draw.instance_count != 1u || draw.vertex_count == 0u ||
	    draw.vertex_count > 128u || draw.gs.rsrc1 != 0x022c0248u || draw.ps.rsrc1 != 0x022c00c6u ||
	    draw.context.Value(Pm4::SPI_PS_IN_CONTROL) != 7u || draw.context.Value(Pm4::SPI_VS_OUT_CONFIG) != 0xcu ||
	    !HasWorldDepthCaptureState(draw, true)) {
		return false;
	}
	for (uint32_t i = 0; i < 7u; ++i) {
		if (draw.context.Value(Pm4::SPI_PS_INPUT_CNTL_0 + i) != i) {
			return false;
		}
	}
	return true;
}

void CaptureMrtPrefix(DrawCapture& capture, std::string_view role, uint64_t address,
                      size_t bytes, std::span<const PriorWrite> earlier, size_t max_bytes = 256u) {
	constexpr uint64_t GuestAddressLimit = uint64_t {1} << 48u;
	if (address == 0 || address >= GuestAddressLimit || bytes > GuestAddressLimit - address) {
		capture.Manifest().Printf("%.*s has no valid prefix address\n",
		                          static_cast<int>(role.size()), role.data());
		return;
	}
	LogPriorWrites(capture.Manifest(), role, address, bytes, earlier);
	capture.ReadRange(fmt::format("{}-before.prefix.bin", role), address, bytes, max_bytes);
}

void CaptureMrtResources(DrawCapture& capture, const NeoGraphics::FirstDraw& draw,
                         std::span<const PriorWrite> earlier, bool capture_prefixes = true) {
	auto& manifest = capture.Manifest();
	if (capture_prefixes) {
		manifest.Printf("Multiple render targets. Prefixes are pre-submission bytes. Provenance lists "
		                "recognized earlier writes and may omit unresolved producers.\n");
	}
	const auto context = [&](std::string_view name, uint32_t reg) {
		const auto value = draw.context.Value(reg);
		if (value) {
			manifest.Printf("%.*s 0x%08x\n", static_cast<int>(name.size()), name.data(), *value);
		} else {
			manifest.Printf("%.*s unavailable\n", static_cast<int>(name.size()), name.data());
		}
		return value;
	};
	constexpr std::array raster {
	    std::pair {"CB_TARGET_MASK", Pm4::CB_TARGET_MASK},
	    std::pair {"CB_SHADER_MASK", Pm4::CB_SHADER_MASK},
	    std::pair {"DB_DEPTH_CONTROL", Pm4::DB_DEPTH_CONTROL},
	    std::pair {"DB_SHADER_CONTROL", Pm4::DB_SHADER_CONTROL},
	    std::pair {"PA_SU_SC_MODE_CNTL", Pm4::PA_SU_SC_MODE_CNTL},
	    std::pair {"PA_CL_CLIP_CNTL", Pm4::PA_CL_CLIP_CNTL},
	    std::pair {"PA_CL_VTE_CNTL", Pm4::PA_CL_VTE_CNTL},
	    std::pair {"PA_SC_SCREEN_SCISSOR_TL", Pm4::PA_SC_SCREEN_SCISSOR_TL},
	    std::pair {"PA_SC_SCREEN_SCISSOR_BR", Pm4::PA_SC_SCREEN_SCISSOR_BR},
	    std::pair {"PA_SC_WINDOW_SCISSOR_TL", Pm4::PA_SC_WINDOW_SCISSOR_TL},
	    std::pair {"PA_SC_WINDOW_SCISSOR_BR", Pm4::PA_SC_WINDOW_SCISSOR_BR},
	    std::pair {"PA_SC_VPORT_SCISSOR_0_TL", Pm4::PA_SC_VPORT_SCISSOR_0_TL},
	    std::pair {"PA_SC_VPORT_SCISSOR_0_BR", Pm4::PA_SC_VPORT_SCISSOR_0_BR},
	    std::pair {"PA_CL_VPORT_XSCALE", Pm4::PA_CL_VPORT_XSCALE},
	    std::pair {"PA_CL_VPORT_XOFFSET", Pm4::PA_CL_VPORT_XOFFSET},
	    std::pair {"PA_CL_VPORT_YSCALE", Pm4::PA_CL_VPORT_YSCALE},
	    std::pair {"PA_CL_VPORT_YOFFSET", Pm4::PA_CL_VPORT_YOFFSET},
	    std::pair {"PA_CL_VPORT_ZSCALE", Pm4::PA_CL_VPORT_ZSCALE},
	    std::pair {"PA_CL_VPORT_ZOFFSET", Pm4::PA_CL_VPORT_ZOFFSET},
	    std::pair {"SPI_PS_INPUT_ENA", Pm4::SPI_PS_INPUT_ENA},
	    std::pair {"SPI_PS_INPUT_ADDR", Pm4::SPI_PS_INPUT_ADDR},
	    std::pair {"SPI_PS_IN_CONTROL", Pm4::SPI_PS_IN_CONTROL},
	    std::pair {"SPI_PS_INPUT_CNTL_0", Pm4::SPI_PS_INPUT_CNTL_0},
	    std::pair {"SPI_SHADER_COL_FORMAT", Pm4::SPI_SHADER_COL_FORMAT},
	    std::pair {"SPI_SHADER_Z_FORMAT", Pm4::SPI_SHADER_Z_FORMAT},
	};
	for (const auto& [name, reg]: raster) {
		context(name, reg);
	}
	const auto address = [](std::optional<uint32_t> lo, std::optional<uint32_t> hi) -> uint64_t {
		return lo && hi && *hi <= 0xffu ? uint64_t {*lo} << 8u | uint64_t {*hi} << 40u : 0;
	};
	TileSizeAlign color_size {}, dcc_size {};
	if (!capture_prefixes) {
		const auto& color = draw.color0;
		const auto pitch = TileGetRenderTargetPitch(color.width, 4u);
		TileGetRenderTargetSize(color.width, color.height, pitch, 4u, color_size);
		TileGetDccSize(color.width, color.height, 1u, 4u, 1u, Prospero::TileMode::kRenderTarget, dcc_size);
	}
	const auto log_owner = [&](const std::string& role, uint64_t base, uint32_t bytes) {
		if (base != 0 && bytes != 0) {
			manifest.Printf("%s VA 0x%" PRIx64 " bytes %u\n", role.c_str(), base, bytes);
			LogPriorWrites(manifest, role, base, bytes, earlier);
		}
	};
	const auto mask = draw.context.Value(Pm4::CB_TARGET_MASK).value_or(0);
	for (uint32_t slot = 0; slot < 8u; ++slot) {
		if (((mask >> (4u * slot)) & 0xfu) == 0) {
			continue;
		}
		const auto cb = [&](std::string_view name, uint32_t reg, uint32_t stride = ColorRegisterStride) {
			return context(fmt::format("CB_COLOR{}_{}", slot, name), reg + slot * stride);
		};
		const auto lo = cb("BASE", Pm4::CB_COLOR0_BASE);
		const auto hi = cb("BASE_EXT", Pm4::CB_COLOR0_BASE_EXT, 1u);
		const auto dcc_lo = cb("DCC_BASE", Pm4::CB_COLOR0_DCC_BASE);
		const auto dcc_hi = cb("DCC_BASE_EXT", Pm4::CB_COLOR0_DCC_BASE_EXT, 1u);
		const auto view = cb("VIEW", Pm4::CB_COLOR0_VIEW);
		const auto info = cb("INFO", Pm4::CB_COLOR0_INFO);
		cb("ATTRIB", Pm4::CB_COLOR0_ATTRIB);
		cb("ATTRIB2", Pm4::CB_COLOR0_ATTRIB2, 1u);
		cb("ATTRIB3", Pm4::CB_COLOR0_ATTRIB3, 1u);
		cb("DCC_CONTROL", Pm4::CB_COLOR0_DCC_CONTROL);
		cb("CLEAR_WORD0", Pm4::CB_COLOR0_CLEAR_WORD0);
		cb("CLEAR_WORD1", Pm4::CB_COLOR0_CLEAR_WORD1);
		context(fmt::format("CB_BLEND{}_CONTROL", slot), Pm4::CB_BLEND0_CONTROL + slot);
		const auto base = address(lo, hi);
		const auto dcc = address(dcc_lo, dcc_hi);
		if (view) {
			manifest.Printf("MRT CB%u allocation VA 0x%" PRIx64 " DCC allocation VA 0x%" PRIx64
			                " mip %u slices %u..%u\n", slot, base, dcc,
			                KYTY_PM4_GET(*view, CB_COLOR0_VIEW, MIP_LEVEL),
			                KYTY_PM4_GET(*view, CB_COLOR0_VIEW, SLICE_START),
			                KYTY_PM4_GET(*view, CB_COLOR0_VIEW, SLICE_MAX));
		}
		if (capture_prefixes) {
			CaptureMrtPrefix(capture, fmt::format("mrt-cb{}-allocation", slot), base, 128u, earlier);
			if (info && KYTY_PM4_GET(*info, CB_COLOR0_INFO, DCC_ENABLE) != 0) {
				CaptureMrtPrefix(capture, fmt::format("mrt-cb{}-dcc-allocation", slot), dcc, 128u, earlier);
			}
		} else {
			log_owner(fmt::format("mrt-cb{}-allocation", slot), base, color_size.size);
			log_owner(fmt::format("mrt-cb{}-dcc-allocation", slot), dcc, dcc_size.size);
		}
	}
	if (capture_prefixes) {
		for (uint32_t slot = 0; slot < 6u; slot += 2u) {
			const auto guest_va = UserPointer(draw, Pm4::SPI_SHADER_USER_DATA_PS_0 + slot);
			CaptureMrtPrefix(capture, fmt::format("mrt-ps-user-{:02x}", slot), guest_va, 256u, earlier);
		}
	}
}

void LogUniformBacking(DrawCapture& capture, const char* role, uint64_t address, uint64_t bytes) {
	if (address == 0 || bytes == 0 || (bytes & 3u) != 0 || bytes > 16u * 1024u * 1024u ||
	    !LibKernel::Memory::CheckGuestMemoryRange(address, bytes, false)) {
		return;
	}
	std::array<uint32_t, 4096> block;
	uint32_t first = 0;
	for (uint64_t offset = 0; offset < bytes;) {
		const auto count = std::min<uint64_t>(bytes - offset, sizeof(block));
		if (!LibKernel::Memory::TryCopyGuestMemory(address + offset, block.data(), count)) {
			return;
		}
		if (offset == 0) {
			first = block.front();
		}
		const auto values = std::span(block).first(count / sizeof(uint32_t));
		const auto mismatch = std::ranges::find_if(values, [first](uint32_t value) { return value != first; });
		if (mismatch != values.end()) {
			capture.Manifest().Printf("%s pre-submission contents vary at byte offset 0x%" PRIx64 "\n",
			                          role, offset + static_cast<uint64_t>(mismatch - values.begin()) * sizeof(uint32_t));
			return;
		}
		offset += count;
	}
	capture.Manifest().Printf("%s entire pre-submission backing repeats DWORD 0x%08x for %" PRIu64 " bytes\n",
	                          role, first, bytes);
}

void CaptureStencilPointTargets(DrawCapture& capture, const NeoGraphics::FirstDraw& draw,
                                std::span<const PriorWrite> earlier, bool capture_backing = true) {
	const auto context = [&](uint32_t reg) { return draw.context.Value(reg).value_or(0); };
	constexpr std::array registers {
	    std::pair {"DB_RENDER_CONTROL", Pm4::DB_RENDER_CONTROL},
	    std::pair {"DB_DEPTH_CONTROL", Pm4::DB_DEPTH_CONTROL},
	    std::pair {"DB_SHADER_CONTROL", Pm4::DB_SHADER_CONTROL},
	    std::pair {"DB_DEPTH_VIEW", Pm4::DB_DEPTH_VIEW},
	    std::pair {"DB_Z_INFO", Pm4::DB_Z_INFO},
	    std::pair {"DB_STENCIL_INFO", Pm4::DB_STENCIL_INFO},
	    std::pair {"DB_STENCIL_CONTROL", Pm4::DB_STENCIL_CONTROL},
	    std::pair {"DB_STENCILREFMASK", Pm4::DB_STENCILREFMASK},
	    std::pair {"DB_STENCILREFMASK_BF", Pm4::DB_STENCILREFMASK_BF},
	    std::pair {"DB_DEPTH_SIZE_XY", Pm4::DB_DEPTH_SIZE_XY},
	    std::pair {"DB_STENCIL_CLEAR", Pm4::DB_STENCIL_CLEAR},
	    std::pair {"DB_DEPTH_CLEAR", Pm4::DB_DEPTH_CLEAR},
	    std::pair {"DB_SHADING_RATE_ENCODING", Pm4::DB_SHADING_RATE_ENCODING},
	    std::pair {"CB_SHADER_MASK", Pm4::CB_SHADER_MASK},
	    std::pair {"SPI_SHADER_COL_FORMAT", Pm4::SPI_SHADER_COL_FORMAT},
	    std::pair {"SPI_PS_INPUT_ENA", Pm4::SPI_PS_INPUT_ENA},
	    std::pair {"SPI_PS_INPUT_ADDR", Pm4::SPI_PS_INPUT_ADDR},
	};
	auto& manifest = capture.Manifest();
	for (const auto& [name, reg]: registers) {
		if (const auto value = draw.context.Value(reg)) {
			manifest.Printf("%s 0x%08x\n", name, *value);
		}
	}
	const auto extent = context(Pm4::DB_DEPTH_SIZE_XY);
	const auto width  = KYTY_PM4_GET(extent, DB_DEPTH_SIZE_XY, X_MAX) + 1u;
	const auto height = KYTY_PM4_GET(extent, DB_DEPTH_SIZE_XY, Y_MAX) + 1u;
	const auto z_info = context(Pm4::DB_Z_INFO);
	const auto s_info = context(Pm4::DB_STENCIL_INFO);
	const auto base = [&](uint32_t low, uint32_t high) -> uint64_t {
		return uint64_t {context(low)} << 8u | uint64_t {context(high) & 0xffu} << 40u;
	};
	const auto z_read  = base(Pm4::DB_Z_READ_BASE, Pm4::DB_Z_READ_BASE_HI);
	const auto z_write = base(Pm4::DB_Z_WRITE_BASE, Pm4::DB_Z_WRITE_BASE_HI);
	const auto s_read  = base(Pm4::DB_STENCIL_READ_BASE, Pm4::DB_STENCIL_READ_BASE_HI);
	const auto s_write = base(Pm4::DB_STENCIL_WRITE_BASE, Pm4::DB_STENCIL_WRITE_BASE_HI);
	const auto htile   = base(Pm4::DB_HTILE_DATA_BASE, Pm4::DB_HTILE_DATA_BASE_HI);
	manifest.Printf("DB %ux%u Z read 0x%" PRIx64 " write 0x%" PRIx64
	                " S8 read 0x%" PRIx64 " write 0x%" PRIx64 " HTILE 0x%" PRIx64 "\n",
	                width, height, z_read, z_write, s_read, s_write, htile);
	// These register combinations establish the captured single-layer DB allocation layouts.
	TileSizeAlign depth {}, stencil {}, metadata {};
	const bool depth_1440 = width == 2560u && height == 1440u;
	if ((((width == 2048u || width == 256u) && width == height) || depth_1440) &&
	    z_info == 0x22900983u && s_info == 0x20000181u &&
	    context(Pm4::DB_DEPTH_VIEW) == 0u &&
	    TileGetDepthSize(width, height, Prospero::DepthFormat::kZ32F, Prospero::StencilFormat::k8UInt,
	                     true, stencil, metadata, depth)) {
		const auto report = [&](const char* role, uint64_t base, uint64_t bytes, size_t cap) {
			if (capture_backing) {
				CaptureImageLoadBacking(capture, role, base, bytes, earlier, cap);
			} else if (base != 0 && bytes != 0) {
				manifest.Printf("%s VA 0x%" PRIx64 " bytes %" PRIu64 "\n", role, base, bytes);
				LogPriorWrites(manifest, role, base, bytes, earlier);
			}
		};
		const auto max_plane = depth_1440 ? 4096u : MaxFileBytes;
		report("db-z-read", z_read, depth.size, max_plane);
		if (z_write != z_read) {
			report("db-z-write", z_write, depth.size, max_plane);
		}
		report("db-stencil-read", s_read, stencil.size, max_plane);
		if (s_write != s_read) {
			report("db-stencil-write", s_write, stencil.size, max_plane);
		}
		const auto max_metadata = depth_1440 && draw.vertex_count != 6u ? 4096u : MaxFileBytes;
		report("db-htile", htile, metadata.size, max_metadata);
		if (capture_backing && depth_1440 && draw.vertex_count == 6u) {
			LogUniformBacking(capture, "db-z-read", z_read, depth.size);
			LogUniformBacking(capture, "db-htile", htile, metadata.size);
		}
	}
	if (!capture_backing) {
		return;
	}
	const auto& color = draw.color0;
	if (color.write_mask != 0 && color.width == 2048u && color.height == 2048u &&
	    color.info == 0x10008628u && color.attrib3 == 0x4dc6c000u) {
		TileSizeAlign color_size {}, dcc_size {};
		if (TileGetRenderTargetSize(color.width, color.height, TileGetRenderTargetPitch(color.width, 4),
		                            4, color_size)) {
			CaptureImageLoadBacking(capture, "point-cb0", color.base_guest_va, color_size.size, earlier);
		}
		if (TileGetDccSize(color.width, color.height, 1, 4, (color.attrib2 >> 28u) + 1u,
		                   Prospero::TileMode::kRenderTarget, dcc_size)) {
			CaptureImageLoadBacking(capture, "point-cb0-dcc",
			                        base(Pm4::CB_COLOR0_DCC_BASE, Pm4::CB_COLOR0_DCC_BASE_EXT),
			                        dcc_size.size, earlier);
		}
	}
}

bool IsPointBuffer(const ShaderBufferResource& resource) {
	return resource.Base48() != 0 && resource.Type() == 0 && !resource.SwizzleEnabled() &&
	       !resource.AddTid();
}

void CaptureDepthAtlasPointTargets(DrawCapture& capture, const NeoGraphics::FirstDraw& draw,
                                   std::span<const PriorWrite> earlier) {
	CaptureStencilPointTargets(capture, draw, earlier);
	const auto context = [&](uint32_t reg) { return draw.context.Value(reg).value_or(0); };
	const auto depth_base = [&](uint32_t low, uint32_t high) {
		return uint64_t {context(low)} << 8u | uint64_t {context(high) & 0xffu} << 40u;
	};
	TileSizeAlign depth {}, stencil {}, metadata {};
	if (context(Pm4::DB_DEPTH_SIZE_XY) == 0x0007001fu && context(Pm4::DB_Z_INFO) == 0xa0000181u &&
	    context(Pm4::DB_STENCIL_INFO) == 0x20000180u &&
	    TileGetDepthSize(32u, 8u, Prospero::DepthFormat::kZ16, Prospero::StencilFormat::kInvalid,
	                     true, stencil, metadata, depth)) {
		const auto z = depth_base(Pm4::DB_Z_READ_BASE, Pm4::DB_Z_READ_BASE_HI);
		const auto htile = depth_base(Pm4::DB_HTILE_DATA_BASE, Pm4::DB_HTILE_DATA_BASE_HI);
		CaptureImageLoadBacking(capture, "depth-atlas-z", z, depth.size, earlier);
		CaptureImageLoadBacking(capture, "depth-atlas-htile", htile, metadata.size, earlier);
	}
}

void CaptureDepthAtlasPointResources(DrawCapture& capture, const NeoGraphics::FirstDraw& draw,
                                     uint32_t packed_user_offset, std::span<const PriorWrite> earlier) {
	CaptureDepthAtlasPointTargets(capture, draw, earlier);
	constexpr auto user = Pm4::SPI_SHADER_USER_DATA_GS_0;
	const auto root_va = UserPointer(draw, user + 4u);
	std::array<uint32_t, 0x38u / 4u> root {};
	LogPriorWrites(capture.Manifest(), "depth-atlas-srt", root_va, sizeof(root), earlier);
	if (!capture.Read("depth-atlas-srt.bin", root_va, std::as_writable_bytes(std::span(root)))) {
		return;
	}
	ShaderBufferResource mesh {}, model {};
	std::memcpy(mesh.fields, root.data() + 4u, sizeof(mesh));
	std::memcpy(model.fields, root.data() + 8u, sizeof(model));
	if (IsPointBuffer(mesh)) {
		CaptureImageLoadBacking(capture, "depth-atlas-mesh", mesh.Base48(), mesh.GetSize(),
		                        earlier, MaxOrderedPointGeometryBytes);
	}
	if (IsPointBuffer(model) && model.GetSize() >= 64u) {
		CaptureImageLoadBacking(capture, "depth-atlas-model", model.Base48(), 64u, earlier);
	}
	const auto frame = NeoPm4::DecodeAddress(root[0x30u / 4u], root[0x34u / 4u]);
	CaptureImageLoadBacking(capture, "depth-atlas-frame-matrix", AddOffset(frame, 0x160u), 64u, earlier);
	const auto low = draw.shader.Value(user + packed_user_offset).value_or(0);
	const auto high = draw.shader.Value(user + packed_user_offset + 1u).value_or(0);
	const auto packed = (uint64_t {high & 0xfffu} << 36u) | (uint64_t {low} << 4u);
	const auto bytes = uint64_t {high >> 12u} << 4u;
	if (bytes >= 0x7cu) {
		const auto packed_limit = draw.vertex_count == 244u ? 0x109530u : MaxOrderedPointGeometryBytes;
		CaptureImageLoadBacking(capture, "depth-atlas-packed", packed, bytes, earlier, packed_limit);
	}
}

void CaptureDirectSkinnedPointResources(DrawCapture& capture, const NeoGraphics::FirstDraw& draw,
                                        std::span<const PriorWrite> earlier) {
	constexpr uint64_t GuestAddressLimit = uint64_t {1} << 48u;
	constexpr auto GsUser = Pm4::SPI_SHADER_USER_DATA_GS_0;
	auto& log = capture.Manifest();
	log.Printf("Direct skinned points use hardware vertex IDs. Captures are CPU-visible bytes at rejection; "
	           "earlier queued writers may still need to run.\n");
	const auto read = [&](const char* name, uint64_t address, std::span<std::byte> bytes) {
		if (address == 0 || address >= GuestAddressLimit || bytes.size() > GuestAddressLimit - address ||
		    (address & 3u) != 0) {
			log.Printf("%s has no valid guest range\n", name);
			return false;
		}
		LogPriorWrites(log, name, address, bytes.size(), earlier);
		return capture.Read(name, address, bytes);
	};

	std::optional<uint32_t> first_transform;
	const auto root = UserPointer(draw, GsUser + 4u);
	std::array<uint32_t, 0x58u / sizeof(uint32_t)> srt {};
	if (read("direct-skinned-gs-srt.bin", root, std::as_writable_bytes(std::span(srt)))) {
		const auto view = [&](uint32_t offset) {
			ShaderBufferResource descriptor {};
			std::memcpy(descriptor.fields, srt.data() + offset / sizeof(uint32_t), sizeof(descriptor));
			return descriptor;
		};
		const auto base_index = view(0);
		if (IsPointBuffer(base_index) && base_index.GetSize() >= 0x34u) {
			uint32_t index = 0;
			if (read("direct-skinned-gs-transform-base.bin", AddOffset(base_index.Base48(), 0x30u),
			         std::as_writable_bytes(std::span(&index, 1u)))) {
				first_transform = index;
			}
		}
		const auto mesh = view(0x20u);
		if (IsPointBuffer(mesh) && mesh.Stride() == 1u && mesh.GetSize() >= 12u) {
			CaptureImageLoadBacking(capture, "direct-skinned-gs-mesh", mesh.Base48(), mesh.GetSize(),
			                        earlier, MaxOrderedPointGeometryBytes);
		}
		const auto object_matrix = view(0x40u);
		if (IsPointBuffer(object_matrix) && object_matrix.GetSize() >= 64u) {
			std::array<std::byte, 64> matrix {};
			read("direct-skinned-gs-object-matrix.bin", object_matrix.Base48(), matrix);
		}
		const auto frame = NeoPm4::DecodeAddress(srt[0x50u / sizeof(uint32_t)], srt[0x54u / sizeof(uint32_t)]);
		std::array<std::byte, 64> matrix {};
		read("direct-skinned-gs-frame-matrix-plus-0160.bin", AddOffset(frame, 0x160u), matrix);
	}

	ShaderBufferResource transforms {};
	const auto transform_view = AddOffset(UserPointer(draw, GsUser + 2u), 0x50u);
	if (read("direct-skinned-gs-transform-vsharp.bin", transform_view,
	         std::as_writable_bytes(std::span(&transforms, 1u))) && first_transform &&
	    IsPointBuffer(transforms) && transforms.Stride() >= 48u && transforms.Stride() <= 256u &&
	    *first_transform < transforms.NumRecords() && *first_transform <= UINT32_MAX - 4095u) {
		// Each reachable joint index is the scalar base plus a masked 12-bit value.
		// Capture this bounded descriptor-backed window without inferring the active joints.
		const auto records = std::min(4096u, transforms.NumRecords() - *first_transform);
		const auto first = uint64_t {*first_transform} * transforms.Stride();
		const auto bytes = uint64_t {records - 1u} * transforms.Stride() + 48u;
		log.Printf("Bone transform V# base 0x%" PRIx64 " stride %u records %u, captured indices %u..%u\n",
		           transforms.Base48(), transforms.Stride(), transforms.NumRecords(), *first_transform,
		           *first_transform + records - 1u);
		CaptureImageLoadBacking(capture, "direct-skinned-gs-transforms", transforms.Base48() + first,
		                        bytes, earlier, MaxOrderedPointGeometryBytes);
	} else {
		log.Printf("Bone transforms lack a bounded scalar base and linear 48-byte record view\n");
	}

	const auto packed = UserPointer(draw, GsUser + 8u);
	const auto packed_address = (packed << 4u) & (GuestAddressLimit - 1u);
	const auto packed_bytes = (packed >> 44u) << 4u;
	if (packed_bytes >= 0x7cu) {
		CaptureImageLoadBacking(capture, "direct-skinned-gs-packed", packed_address, packed_bytes, earlier,
		                        MaxOrderedPointGeometryBytes);
	}

	if (draw.ps.rsrc2 == 0u) {
		return;
	}
	std::array<uint32_t, 2> ps_root {};
	if (read("direct-skinned-ps-root.bin", UserPointer(draw, Pm4::SPI_SHADER_USER_DATA_PS_0),
	         std::as_writable_bytes(std::span(ps_root)))) {
		std::array<std::byte, 16> constants {};
		read("direct-skinned-ps-constants-plus-0020.bin",
		     AddOffset(NeoPm4::DecodeAddress(ps_root[0], ps_root[1]), 0x20u), constants);
	}
}

struct CullCheckpointPointSource {
	NeoQueue::SnapshotRange completed_list;
	std::span<const NeoQueue::SnapshotRange> intervening_writes;
};

bool OverlapsInterveningWrite(std::span<const NeoQueue::SnapshotRange> writes,
                              uint64_t address, size_t bytes) {
	return std::ranges::any_of(writes, [&](const auto& range) {
		if (bytes == 0 || range.bytes == 0) {
			return false;
		}
		return address >= range.address ? address - range.address < range.bytes
		                                : range.address - address < bytes;
	});
}

bool CaptureIndirectPointResources(DrawCapture& capture, const NeoGraphics::FirstDraw& draw,
                                   uint64_t gs_hash, uint64_t ps_hash,
                                   std::span<const PriorWrite> earlier,
                                   const std::array<uint32_t, 4>* ordered_args,
                                   const CullCheckpointPointSource* checkpoint = nullptr) {
	constexpr uint64_t GuestAddressLimit = uint64_t {1} << 48u;
	const auto pixel = NeoDrawResources::GetDepthPointPixel(draw);
	if (draw.primitive_type != 1u || !pixel || ps_hash != pixel->hash ||
	    !IsIndirectPointGeometry(gs_hash)) {
		return false;
	}
	auto& manifest = capture.Manifest();
	manifest.Printf("Indirect point resources use %s bytes.\n",
	                checkpoint ? "completed cull checkpoint" :
	                ordered_args ? "ordered pre-draw" : "pre-submission");
	bool reads_complete = true;
	const auto read = [&](const char* name, uint64_t address, std::span<std::byte> output,
	                      size_t limit = MaxFileBytes) {
		if (address == 0 || address >= GuestAddressLimit || output.size() > GuestAddressLimit - address) {
			manifest.Printf("%s has no valid guest range\n", name);
			reads_complete = false;
			return false;
		}
		if (checkpoint && OverlapsInterveningWrite(checkpoint->intervening_writes, address, output.size())) {
			manifest.Printf("%s VA 0x%" PRIx64 " size %zu has an intervening suffix write\n",
			                name, address, output.size());
			reads_complete = false;
			return false;
		}
		if (!ordered_args) {
			LogPriorWrites(manifest, name, address, output.size(), earlier);
		}
		const auto captured = capture.Read(name, address, output, limit);
		reads_complete &= captured;
		return captured;
	};
	constexpr auto GsUser = Pm4::SPI_SHADER_USER_DATA_GS_0;
	const auto global_address = UserPointer(draw, GsUser);
	std::array<ShaderBufferResource, 3> global {};
	const uint32_t selector = draw.shader.Value(GsUser + 10u).value_or(0);
	bool list_complete = false;
	const bool list_mode = checkpoint ? (selector & 0xf8000000u) == 0x10000000u :
	                                   (selector & (1u << 28u)) != 0;
	if (read("point-indirect-gs-global.bin", global_address, std::as_writable_bytes(std::span(global))) &&
	    list_mode) {
		const auto slot = selector & 0x3ffu;
		const auto first = ((selector >> 10u) & 0x1ffffu) * 16u;
		const auto& table = global[2];
		manifest.Printf("Indirect point selector 0x%08x, list V# slot %u, first element %u\n",
		                selector, slot, first);
		ShaderBufferResource list {};
		if (IsPointBuffer(table) && table.Stride() == sizeof(list) && slot < table.NumRecords() &&
		    (!checkpoint || (table.fields[3] == 0x5204u && table.NumRecords() == 196608u)) &&
		    read("point-indirect-gs-list-vsharp.bin", AddOffset(table.Base48(), slot * sizeof(list)),
		         std::as_writable_bytes(std::span(&list, 1u)))) {
			manifest.Printf("Indirect point list V# base 0x%" PRIx64 " stride %u elements %u, "
			                "raw %08x %08x %08x %08x\n", list.Base48(), list.Stride(), list.NumRecords(),
			                list.fields[0], list.fields[1], list.fields[2], list.fields[3]);
			if (ordered_args && (*ordered_args)[0] != 0u) {
				const auto& [count, instances, first_vertex, first_instance] = *ordered_args;
				constexpr uint32_t ElementBytes = sizeof(uint32_t);
				const auto offset = uint64_t {first} * ElementBytes;
				const auto bytes = uint64_t {count} * ElementBytes;
				const bool published =
				    !checkpoint || (list.Base48() == checkpoint->completed_list.address &&
				                    offset <= checkpoint->completed_list.bytes &&
				                    bytes <= checkpoint->completed_list.bytes - offset);
				if (published && instances == 1u && first_vertex == 0u && first_instance == 0u &&
				    IsPointBuffer(list) && list.Stride() == ElementBytes &&
				    (!checkpoint || (list.fields[3] == 0x14204u && list.NumRecords() == 524288u)) &&
				    list.Format() == Prospero::BufferFormat::k32UInt && list.DstSelX() == 4u &&
				    first < list.NumRecords() && count <= list.NumRecords() - first &&
				    count <= MaxFileBytes / ElementBytes) {
					std::vector<uint32_t> items(count);
					list_complete = read("point-indirect-gs-ordered-list.bin",
					                     AddOffset(list.Base48(), first * ElementBytes),
					                     std::as_writable_bytes(std::span(items)));
				} else {
					manifest.Printf("No bounded, published U32 work-list range for this draw\n");
				}
			}
		}
	}

	const auto capture_geometry = [&](const char* name, uint64_t address, size_t bytes) {
		if (bytes > MaxOrderedPointGeometryBytes) {
			manifest.Printf("%s VA 0x%" PRIx64 " size %zu exceeds ordered point capture scope\n",
			                name, address, bytes);
			return false;
		}
		std::vector<std::byte> data(bytes);
		return read(name, address, data, MaxOrderedPointGeometryBytes);
	};
	const auto srt = UserPointer(draw, GsUser + 4u);
	const bool compact = gs_hash == IndirectPointCompactMeshGeometry;
	const uint32_t mesh_offset = compact || gs_hash == IndirectPointDirectMeshGeometry ? 0u : 0x20u;
	const uint32_t matrix_offset = mesh_offset + (compact ? 0x10u : 0x20u);
	ShaderBufferResource mesh {};
	bool mesh_complete = false;
	if (read("point-indirect-gs-mesh-vsharp.bin", AddOffset(srt, mesh_offset),
	         std::as_writable_bytes(std::span(&mesh, 1u))) &&
	    IsPointBuffer(mesh) && mesh.GetSize() >= 8u) {
		if (list_complete && mesh.Stride() == 1u && mesh.fields[3] == 0x30005004u && mesh.GetSize() >= 12u) {
			mesh_complete = capture_geometry("point-indirect-gs-mesh-ordered.bin", mesh.Base48(), mesh.GetSize());
		} else {
			std::array<uint32_t, 2> mesh_header {};
			read("point-indirect-gs-mesh-header.bin", mesh.Base48(),
			     std::as_writable_bytes(std::span(mesh_header)));
		}
	}
	ShaderBufferResource matrix {};
	bool matrix_complete = false;
	if (read("point-indirect-gs-matrix-vsharp.bin", AddOffset(srt, matrix_offset),
	         std::as_writable_bytes(std::span(&matrix, 1u))) &&
	    IsPointBuffer(matrix) && matrix.GetSize() >= 64u &&
	    (!checkpoint || (matrix.Stride() == 1u && matrix.fields[3] == 0x30005004u &&
	                     matrix.GetSize() == 128u))) {
		std::array<std::byte, 64> values {};
		matrix_complete = read("point-indirect-gs-matrix.bin", matrix.Base48(), values);
	}
	std::array<uint32_t, 2> frame {};
	bool frame_complete = false;
	if (read("point-indirect-gs-frame-pointer.bin", AddOffset(srt, matrix_offset + 0x10u),
	         std::as_writable_bytes(std::span(frame)))) {
		std::array<std::byte, 64> values {};
		frame_complete = read("point-indirect-gs-frame-matrix-plus-0160.bin",
		                      AddOffset(NeoPm4::DecodeAddress(frame[0], frame[1]), 0x160u), values);
	}

	const auto packed = UserPointer(draw, GsUser + 8u);
	const auto positions = (packed << 4u) & (GuestAddressLimit - 1u);
	const auto position_bytes = (packed >> 44u) << 4u;
	manifest.Printf("Indirect point packed positions VA 0x%" PRIx64 " bytes %" PRIu64 "\n",
	                positions, position_bytes);
	bool positions_complete = false;
	if (positions != 0 && position_bytes >= 0x7cu && position_bytes <= GuestAddressLimit - positions) {
		if (list_complete) {
			positions_complete = capture_geometry("point-indirect-gs-packed-positions-ordered.bin",
			                                     positions, position_bytes);
		} else {
			std::array<std::byte, 4> header {};
			std::array<std::byte, 0x1c> controls {};
			read("point-indirect-gs-packed-position-header.bin", positions, header);
			read("point-indirect-gs-packed-position-controls.bin", AddOffset(positions, 0x60u), controls);
		}
	}

	bool pixel_complete = ps_hash != NeoDrawResources::RectanglePixel;
	if (!pixel_complete) {
		std::array<uint32_t, 2> ps_root {};
		if (read("point-indirect-ps-root.bin", UserPointer(draw, Pm4::SPI_SHADER_USER_DATA_PS_0),
		         std::as_writable_bytes(std::span(ps_root)))) {
			std::array<std::byte, 16> constants {};
			pixel_complete = read("point-indirect-ps-constants-plus-0020.bin",
			                      AddOffset(NeoPm4::DecodeAddress(ps_root[0], ps_root[1]), 0x20u), constants);
		}
	}
	return reads_complete && list_complete && mesh_complete && matrix_complete && frame_complete &&
	       positions_complete && pixel_complete;
}

uint64_t SharedPointUserPointer(const NeoGraphics::FirstDraw& draw, uint32_t index) {
	const auto gs = UserPointer(draw, Pm4::SPI_SHADER_USER_DATA_GS_0 + index);
	const auto ps = UserPointer(draw, Pm4::SPI_SHADER_USER_DATA_PS_0 + index);
	return gs == ps && (gs & 7u) == 0 ? gs : 0;
}

bool ReadFiveTargetInput(DrawCapture& capture, std::string_view role, uint64_t address,
                         std::span<std::byte> bytes, std::span<const PriorWrite> earlier,
                         size_t max_bytes = MaxFileBytes, size_t* budget = nullptr) {
	constexpr uint64_t GuestAddressLimit = uint64_t {1} << 48u;
	auto& manifest = capture.Manifest();
	if (address == 0 || (address & 3u) != 0 || address >= GuestAddressLimit ||
	    bytes.size() > GuestAddressLimit - address) {
		manifest.Printf("%.*s has no valid guest range\n", static_cast<int>(role.size()), role.data());
		return false;
	}
	LogPriorWrites(manifest, role, address, bytes.size(), earlier);
	if (std::ranges::any_of(earlier, [&](const PriorWrite& write) {
		    const auto prior = write.range.address;
		    return write.range.bytes != 0 &&
		           (address <= prior ? prior - address < bytes.size() : address - prior < write.range.bytes);
	    })) {
		manifest.Printf("%.*s requires an ordered snapshot\n", static_cast<int>(role.size()), role.data());
		return false;
	}
	return capture.Read(role, address, bytes, max_bytes, budget);
}

bool ReadFiveTargetBuffer(DrawCapture& capture, std::string_view role, const ShaderBufferResource& buffer,
                          uint64_t offset, std::span<std::byte> bytes, std::span<const PriorWrite> earlier,
                          size_t max_bytes = MaxFileBytes, size_t* budget = nullptr) {
	const auto extent = buffer.GetSize();
	if (!IsPointBuffer(buffer) || offset > UINT32_MAX || bytes.size() > uint64_t {UINT32_MAX} + 1u - offset ||
	    offset > extent || bytes.size() > extent - offset) {
		capture.Manifest().Printf("%.*s lacks a checked V# window at offset 0x%" PRIx64 "\n",
		                          static_cast<int>(role.size()), role.data(), offset);
		return false;
	}
	return ReadFiveTargetInput(capture, role, AddOffset(buffer.Base48(), static_cast<uint32_t>(offset)),
	                           bytes, earlier, max_bytes, budget);
}

void CaptureFiveTargetTextureBacking(DrawCapture& capture, const std::string& role,
                                     const ShaderTextureResource& texture, std::span<const PriorWrite> earlier,
                                     TextureCaptureBudget& budget, bool material, size_t max_color_bytes);

void CaptureWorldLayerTextureBacking(DrawCapture& capture, const std::string& role,
                                     const ShaderTextureResource& texture,
                                     std::span<const PriorWrite> earlier, TextureCaptureBudget& budget,
                                     bool material);

void CaptureIndexedIndirectSrtInputs(DrawCapture& capture, const NeoGraphics::FirstDraw& draw,
                                     uint64_t gs_hash, uint64_t ps_hash,
                                     const Pm4::DrawIndexedIndirectCommand& args, bool ordered,
                                     std::span<const PriorWrite> earlier) {
	const bool profile_2897 = gs_hash == 0x28973f426186d0c7ull && ps_hash == 0xb59194f89c4ea96cull &&
	                          draw.gs.rsrc1 == 0x622c0313u && draw.ps.rsrc1 == 0x022c0188u;
	const bool profile_7756 = gs_hash == 0x77560f8a0144a150ull && ps_hash == 0x390ebd89de223b84ull &&
	                          draw.gs.rsrc1 == 0x622c0315u && draw.ps.rsrc1 == 0x022c0186u;
	const bool exact_pair = (profile_2897 || profile_7756) && draw.gs.rsrc2 == 0x00030010u &&
	                        draw.ps.rsrc2 == 0x10u && draw.primitive_type == 4u &&
	                        draw.shader_stages == 0x02002000u && draw.location.header == 0xc0032500u;
	// Published instances are the ordered GPU-produced argument word. Restrict
	// this diagnostic to the largest counts seen for each original pair.
	const uint32_t max_instances = profile_2897 ? 3u : 7u;
	const bool measured_instances = args.instance_count != 0u && args.instance_count <= max_instances;
	const bool ordered_candidate = exact_pair && ordered && args.index_count == (profile_2897 ? 48u : 6u) &&
	                              measured_instances && args.first_index == 0u && args.vertex_offset == 0 &&
	                              args.first_instance == 0u && draw.context.Value(Pm4::CB_TARGET_MASK) == 0x3ffu &&
	                              draw.context.Value(Pm4::CB_SHADER_MASK) == 0x3ffu &&
	                              draw.context.Value(Pm4::SPI_PS_INPUT_ENA) == 0x2302u &&
	                              draw.context.Value(Pm4::SPI_PS_INPUT_ADDR) == 0x2302u;
	if (!exact_pair && (args.index_count == 0u || args.instance_count == 0u)) {
		return;
	}
	capture.Manifest().Printf("Indexed SRT inputs %s. Pending writers require separate ordered snapshots.\n",
	                          ordered ? "at rejection" : "before execution");
	const auto pointer = [](uint32_t lo, uint32_t hi) {
		return hi <= 0xffffu && (lo & 7u) == 0u ? NeoPm4::DecodeAddress(lo, hi) : 0u;
	};
	const auto shared_root = [&](uint32_t index) {
		const auto base = [&](uint32_t first) {
			const auto lo = draw.shader.Value(first + index);
			const auto hi = draw.shader.Value(first + index + 1u);
			return lo && hi ? pointer(*lo, *hi) : 0u;
		};
		const auto gs = base(Pm4::SPI_SHADER_USER_DATA_GS_0);
		const auto ps = base(Pm4::SPI_SHADER_USER_DATA_PS_0);
		return gs == ps ? gs : 0u;
	};
	const auto gs_sgprs = KYTY_PM4_GET(draw.gs.rsrc2, SPI_SHADER_PGM_RSRC2_GS, USER_SGPR) +
	                      (KYTY_PM4_GET(draw.gs.rsrc2, SPI_SHADER_PGM_RSRC2_GS, USER_SGPR_MSB) << 5u);
	const auto ps_sgprs = KYTY_PM4_GET(draw.ps.rsrc2, SPI_SHADER_PGM_RSRC2_PS, USER_SGPR) +
	                      (KYTY_PM4_GET(draw.ps.rsrc2, SPI_SHADER_PGM_RSRC2_PS, USER_SGPR_MSB) << 5u);
	const auto shared_sgprs = std::min(gs_sgprs, ps_sgprs);
	const auto read = [&](std::string_view name, uint64_t address, auto& values) {
		return ReadFiveTargetInput(capture, name, address, std::as_writable_bytes(std::span(values)),
		                           earlier);
	};
	const auto global = shared_sgprs >= 2u ? shared_root(0u) : 0u;
	const auto scene = shared_sgprs >= 4u ? shared_root(2u) : 0u;
	const auto local = shared_sgprs >= 6u ? shared_root(4u) : 0u;
	if (!exact_pair) {
		std::array<uint32_t, 8> values {};
		for (const auto& [index, root]: {std::pair {0u, global}, std::pair {2u, scene},
		                                std::pair {4u, local}}) {
			if (root != 0u) {
				read(fmt::format("indexed-shared-u{}-opaque.bin", index), root, values);
			}
		}
		return;
	}

	const auto prefix = profile_2897 ? "indexed-2897-b591" : "indexed-7756-390e";
	const auto name = [&](std::string_view role) { return fmt::format("{}-{}", prefix, role); };
	const auto geometry_name = [&](std::string_view role) {
		return fmt::format("{}-{}", profile_2897 ? "indexed-2897" : "indexed-7756", role);
	};
	std::array<uint32_t, 0x20u / 4u> global_words {};
	const bool have_global = read(name("global.bin"), global, global_words);
	std::array<uint32_t, 0xd0u / 4u> local_words {};
	const bool have_local = read(name("local.bin"), local, local_words);
	const auto vsharp = [](const auto& words, uint32_t offset) {
		ShaderBufferResource result {};
		std::memcpy(result.fields, words.data() + offset / sizeof(uint32_t), sizeof(result.fields));
		return result;
	};
	const auto remap = vsharp(local_words, 0x60u);
	const auto models = vsharp(local_words, 0x30u);
	const auto bounded_models = [&](const ShaderBufferResource& view, uint32_t stride) {
		return IsPointBuffer(view) && view.Stride() == stride && view.fields[3] == 0x5204u &&
		       view.NumRecords() != 0u && view.NumRecords() <= 7u;
	};
	const bool ordered_positive = ordered_candidate && have_local && bounded_models(remap, 4u) &&
	                              bounded_models(models, 64u) && args.instance_count <= remap.NumRecords();
	if (ordered_candidate && !ordered_positive) {
		capture.Manifest().Printf("Ordered %u GPU-produced instances lack checked remap/model V# windows\n",
		                          args.instance_count);
	}
	if (ordered_positive) {
		capture.Manifest().Printf("Bounded positive inputs captured after earlier graphics operations: "
		                          "%u GPU-produced instances, %u remap rows, %u model rows\n",
		                          args.instance_count, remap.NumRecords(), models.NumRecords());
	}
	TextureCaptureBudget textures {ordered_positive ? MaxFiveTargetTextureQueueBytes : 0u, {}};
	const auto backing = [&](const std::string& role, const auto& words, bool material) {
		if (!ordered_positive) {
			return;
		}
		ShaderTextureResource texture {};
		std::memcpy(texture.fields, words.data(), sizeof(texture.fields));
		CaptureWorldLayerTextureBacking(capture, role, texture, earlier, textures, material);
	};
	const auto fixed = [&](std::string_view name, uint64_t base, uint32_t offset, size_t bytes) {
		std::array<std::byte, 64> values {};
		return ReadFiveTargetInput(capture, name, AddOffset(base, offset), std::span(values).first(bytes), earlier);
	};
	const auto window = [&](std::string_view name, const ShaderBufferResource& view,
	                        uint32_t offset, size_t bytes) {
		std::array<std::byte, 0x610> values {};
		return ReadFiveTargetBuffer(capture, name, view, offset, std::span(values).first(bytes), earlier);
	};
	const auto full_view = [&](const std::string& role, const ShaderBufferResource& view, size_t max_bytes) {
		const auto bytes = view.GetSize();
		if (!IsPointBuffer(view) || bytes == 0u || bytes > max_bytes) {
			capture.Manifest().Printf("%s has no bounded full V# window\n", role.c_str());
			return;
		}
		std::vector<std::byte> values(static_cast<size_t>(bytes));
		ReadFiveTargetBuffer(capture, role, view, 0u, values, earlier, max_bytes);
	};
	const auto texture_slot = [&](const std::string& role, const ShaderBufferResource& table, uint32_t slot) {
		std::array<uint32_t, 8> words {};
		if (table.Stride() == sizeof(words) && slot < table.NumRecords() &&
		    ReadFiveTargetBuffer(capture, role + "-tsharp.bin", table, uint64_t {slot} * sizeof(words),
		                         std::as_writable_bytes(std::span(words)), earlier)) {
			backing(role, words, true);
		}
	};
	if (have_local) {
		const auto frame = pointer(local_words[0xc0u / 4u], local_words[0xc4u / 4u]);
		const auto constants = pointer(local_words[0xc8u / 4u], local_words[0xccu / 4u]);
		fixed(name("frame-00a0-00df.bin"), frame, 0xa0u, 64u);
		fixed(name("constants-0000-002f.bin"), constants, 0u, 48u);
		if (ordered_positive) {
			// Merged NGG users 6/7 are the byte-addressed position V# packed
			// into address/size units of 16, used by both exact GS programs.
			const auto user = Pm4::SPI_SHADER_USER_DATA_GS_0;
			const auto lo = draw.shader.Value(user + 6u);
			const auto hi = draw.shader.Value(user + 7u);
			const uint32_t packed_limit = profile_2897 ? 0x1e0u : 0x90u;
			if (lo && hi && (*hi >> 12u) * 16u == packed_limit) {
				const auto address = (uint64_t {*hi & 0xfffu} << 36u) | (uint64_t {*lo} << 4u);
				std::array<std::byte, 0x1e0u> packed {};
				ReadFiveTargetInput(capture, name("packed-positions.bin"), address,
				                    std::span(packed).first(packed_limit), earlier);
			} else {
				capture.Manifest().Printf("Indexed packed position V# differs from its captured extent\n");
			}
			fixed(name("frame-0054.bin"), frame, 0x54u, 4u);
			fixed(name("frame-0160-019f.bin"), frame, 0x160u, 64u);
			fixed(name("frame-01a0-01df.bin"), frame, 0x1a0u, 64u);
			fixed(name("constants-0030-0037.bin"), constants, 0x30u, 8u);
			if (profile_2897) {
				fixed(name("constants-ordered.bin"), constants, 0u, 0x44u);
			}
			for (const auto& [offset, max_bytes] : {std::pair {0x00u, 0x10000u}, {0x10u, 0x1000u},
			                                      {0x20u, 0x1000u}, {0x30u, 0x20000u}, {0x40u, 0x100000u},
			                                      {0x50u, 0x1000u}, {0x60u, 0x10000u}, {0x70u, 0x40000u}}) {
				full_view(name(fmt::format("local-{:04x}-ordered.bin", offset)), vsharp(local_words, offset), max_bytes);
			}
			// The authentic NGG VS reads local+0x60 at v8 (instance ID) and
			// uses the low 16 bits to load its model from local+0x30.
			std::array<uint32_t, 7> reached {};
			const auto records = std::span(reached).first(args.instance_count);
			if (ReadFiveTargetBuffer(capture, name("reached-remap.bin"), remap, 0u,
			                         std::as_writable_bytes(records), earlier)) {
				for (size_t index = 0; index < records.size(); ++index) {
					const auto model = records[index] & 0xffffu;
					capture.Manifest().Printf("Indexed instance %zu remap word 0x%08x model %u within V# %u\n",
					                          index, records[index], model, model < models.NumRecords());
				}
			}
			backing(name("inline-0080"), std::span(local_words).subspan(0x80u / sizeof(uint32_t), 8u), false);
		}
		std::array<uint32_t, 3> slots {};
		const auto pixel_prefix = profile_2897 ? "indexed-b591" : "indexed-390e";
		if (read(fmt::format("{}-texture-ids.bin", pixel_prefix), AddOffset(constants, 0x38u), slots) && have_global) {
			const auto texture_table = vsharp(global_words, 0x10u);
			for (size_t field = 0u; field < slots.size(); ++field) {
				texture_slot(fmt::format("{}-material-{:02x}", pixel_prefix, 0x38u + field * 4u),
				             texture_table, slots[field]);
			}
		}
		const auto ps_controls = vsharp(local_words, 0x10u);
		const auto ps_values = vsharp(local_words, 0x50u);
		window(fmt::format("{}-controls-0000.bin", pixel_prefix), ps_controls, 0u, 4u);
		window(fmt::format("{}-controls-0020.bin", pixel_prefix), ps_controls, 0x20u, 4u);
		window(fmt::format("{}-values-0008.bin", pixel_prefix), ps_values, 8u, 8u);
		window(fmt::format("{}-values-0044.bin", pixel_prefix), ps_values, 0x44u, 8u);
	}
	std::optional<uint32_t> layer_count;
	for (const auto offset: {0x1c0u, 0x200u, 0x370u, 0x530u}) {
		std::array<uint32_t, 4> words {};
		if (!read(name(fmt::format("scene-{:04x}-vsharp.bin", offset)),
		          AddOffset(scene, offset), words)) {
			continue;
		}
		const auto view = vsharp(words, 0u);
		if (offset == 0x370u) {
			window("indexed-b591-scene-0370-052c.bin", view, 0x52cu, 4u);
			window("indexed-b591-scene-0370-05f0.bin", view, 0x5f0u, 4u);
		}
		if (!ordered_positive) {
			if (offset == 0x1c0u) {
				window("indexed-2897-scene-01c0-data-prefix.bin", view, 0u, 0x60cu);
			}
			continue;
		}
		if (offset == 0x1c0u) {
			std::array<uint32_t, 0x550u / sizeof(uint32_t)> wind {};
			if (view.Stride() == 0x2a8u && view.NumRecords() == 2u && view.fields[3] == 0x5204u &&
			    ReadFiveTargetBuffer(capture, geometry_name("scene-01c0-data.bin"), view, 0u,
			                         std::as_writable_bytes(std::span(wind)), earlier)) {
				layer_count = wind[0];
			}
		} else if (offset == 0x200u) {
			full_view(geometry_name("scene-0200-data.bin"), view, 0x78u);
		} else if (offset == 0x370u) {
			// Both GS programs rebind the scene +0x370 V# before the +0x608 read.
			window(geometry_name("scene-0370-0608.bin"), view, 0x608u, 4u);
		} else if (have_global && layer_count && view.Stride() == 0x90u && view.NumRecords() == 4u &&
		           view.fields[3] == 0x5204u && *layer_count <= view.NumRecords()) {
			const auto table = vsharp(global_words, 0x10u);
			for (uint32_t row = 0u; row < *layer_count; ++row) {
				std::array<uint32_t, 0x90u / sizeof(uint32_t)> values {};
				const auto role = geometry_name(fmt::format("scene-0530-row-{:02x}", row));
				if (ReadFiveTargetBuffer(capture, role + ".bin", view, uint64_t {row} * sizeof(values),
				                         std::as_writable_bytes(std::span(values)), earlier)) {
					texture_slot(role + "-texture", table, values[0x8cu / sizeof(uint32_t)]);
				}
			}
		}
	}
	for (const auto offset: {0x930u, 0x990u, 0xc90u, 0xd50u, 0xd90u, 0x10d0u, 0x1110u, 0x1130u}) {
		std::array<uint32_t, 8> words {};
		const auto role = geometry_name(fmt::format("scene-{:04x}", offset));
		if (read(role + "-tsharp.bin", AddOffset(scene, offset), words)) {
			backing(role, words, false);
		}
	}
	std::array<uint32_t, 2> light {};
	if (read(name("scene-11a0-pointer.bin"), AddOffset(scene, 0x11a0u), light)) {
		const auto child = pointer(light[0], light[1]);
		if (ordered_positive) {
			fixed(name("scene-11a0-values-000c.bin"), child, 0x0cu, 20u);
		}
		fixed(name("scene-11a0-values.bin"), child, 0x20u, 32u);
	}
}

struct SkinnedDepthAtlasCaptureProfile {
	uint64_t geometry_hash;
	size_t geometry_words;
	std::string_view prefix;
	size_t packed_limit;
};

bool IsElevenWordDepthAtlasCaptureState(const NeoGraphics::FirstDraw& draw) {
	using namespace Pm4;
	return !draw.indices && draw.location.header == 0xc0012d00u && draw.instance_count == 1u &&
	       draw.primitive_type == 1u && draw.initiator == 2u && draw.shader_stages == 0x82030u &&
	       draw.gs_back_program_guest_va == 0u && draw.gs.rsrc2 == 0x00090016u &&
	       draw.ps.rsrc1 == 0x022c0000u && draw.ps.rsrc2 == 4u &&
	       draw.shader.Value(SPI_SHADER_USER_DATA_GS_0 + 10u) == 0u && draw.color0.write_mask == 0u &&
	       draw.context.Value(CB_TARGET_MASK) == 0u && draw.context.Value(CB_SHADER_MASK) == 0u &&
	       draw.context.Value(DB_DEPTH_CONTROL) == 0x00700736u &&
	       draw.context.Value(DB_DEPTH_SIZE_XY) == 0x0007001fu &&
	       draw.context.Value(DB_Z_INFO) == 0xa0000181u && draw.context.Value(DB_STENCIL_INFO) == 0x20000180u &&
	       draw.context.Value(PA_SC_SCREEN_SCISSOR_BR) == 0x00080020u && draw.uconfig.Value(GE_CNTL) == 0x201u;
}

bool IsDepthAtlasExtendedUserCapture(const NeoGraphics::FirstDraw& draw) {
	return IsElevenWordDepthAtlasCaptureState(draw) && draw.gs.rsrc1 == 0x022c01c3u &&
	       draw.vertex_count >= 1u && draw.vertex_count <= 244u &&
	       draw.context.Value(Pm4::DB_DEPTH_VIEW) == 0x02000000u;
}

const SkinnedDepthAtlasCaptureProfile* GetSkinnedDepthAtlasCapture(const NeoGraphics::FirstDraw& draw) {
	static constexpr SkinnedDepthAtlasCaptureProfile SingleWeight {
	    DepthAtlasSkinnedGeometry, 644u, "depth-atlas-10d4", MaxOrderedPointGeometryBytes,
	};
	static constexpr SkinnedDepthAtlasCaptureProfile FourWeights {
	    DepthAtlasWeightedGeometry, 812u, "depth-atlas-8d0f", 0x1049d0u,
	};
	if (!IsElevenWordDepthAtlasCaptureState(draw)) {
		return nullptr;
	}
	if (draw.gs.rsrc1 == 0x022c014au && draw.vertex_count >= 1u && draw.vertex_count <= 128u) {
		return &SingleWeight;
	}
	if (draw.gs.rsrc1 == 0x022c010au && draw.vertex_count == 143u) {
		return &FourWeights;
	}
	return nullptr;
}

void CaptureSkinnedDepthAtlasResources(DrawCapture& capture, const NeoGraphics::FirstDraw& draw,
                                       const SkinnedDepthAtlasCaptureProfile& profile,
                                       std::span<const PriorWrite> earlier) {
	constexpr auto user = Pm4::SPI_SHADER_USER_DATA_GS_0;
	constexpr auto geometry_limit = MaxOrderedPointGeometryBytes;
	auto& manifest = capture.Manifest();
	manifest.Printf("Skinned depth atlas direct points %u, selector 0, 32x8 Z16+HTILE. "
	                "Resources are bounded candidates before replay.\n", draw.vertex_count);
	CaptureDepthAtlasPointTargets(capture, draw, earlier);
	const auto filename = [&](std::string_view suffix) { return fmt::format("{}-{}", profile.prefix, suffix); };
	const auto read = [&](std::string_view name, uint64_t address, auto& value) {
		return ReadFiveTargetInput(capture, filename(name), address,
		                           std::as_writable_bytes(std::span(&value, 1u)), earlier);
	};
	const auto read_view = [&](std::string_view name, const ShaderBufferResource& view, uint64_t offset, auto& value) {
		return ReadFiveTargetBuffer(capture, filename(name), view, offset,
		                            std::as_writable_bytes(std::span(&value, 1u)), earlier);
	};
	const auto save_range = [&](std::string_view name, const ShaderBufferResource& view, uint64_t offset,
	                            uint64_t bytes, size_t limit) {
		const auto role = filename(name);
		const auto available = view.GetSize();
		manifest.Printf("%.*s V# VA 0x%" PRIx64 " bytes %" PRIu64 " stride %u candidate 0x%" PRIx64 "+%" PRIu64 "\n",
		                static_cast<int>(role.size()), role.data(), view.Base48(), uint64_t {available},
		                view.Stride(), offset, bytes);
		if (!IsPointBuffer(view) || offset >= available || bytes == 0u) {
			return;
		}
		const auto extent = std::min<uint64_t>(bytes, available - offset);
		const bool complete = extent <= limit;
		std::vector<std::byte> result(complete ? extent : 4096u);
		ReadFiveTargetBuffer(capture, fmt::format("{}-before.{}.bin", role, complete ? "storage" : "prefix"),
		                     view, offset, result, earlier, limit);
	};
	std::array<uint32_t, 0x58u / 4u> local {};
	if (!read("local.bin", UserPointer(draw, user + 4u), local)) {
		return;
	}
	const auto local_view = [&](size_t offset) {
		ShaderBufferResource view {};
		std::memcpy(view.fields, local.data() + offset / sizeof(uint32_t), sizeof(view));
		return view;
	};
	const auto mesh = local_view(0x30u);
	const auto packed_low = draw.shader.Value(user + 8u).value_or(0u);
	const auto packed_high = draw.shader.Value(user + 9u).value_or(0u);
	const auto packed = (uint64_t {packed_high & 0xfffu} << 36u) | (uint64_t {packed_low} << 4u);
	const auto packed_bytes = uint64_t {packed_high >> 12u} << 4u;
	bool packed_captured = false;
	if (packed_bytes >= 0x7cu && packed_bytes <= profile.packed_limit) {
		std::vector<std::byte> bytes(packed_bytes);
		packed_captured = ReadFiveTargetInput(capture, filename("packed-before.storage.bin"), packed, bytes,
		                                      earlier, profile.packed_limit);
	} else {
		manifest.Printf("%.*s-packed VA 0x%" PRIx64 " size %" PRIu64 " outside snapshot bound\n",
		                static_cast<int>(profile.prefix.size()), profile.prefix.data(), packed, packed_bytes);
	}
	if (profile.geometry_hash == DepthAtlasWeightedGeometry && !packed_captured && packed_bytes >= 0x7cu) {
		// These words identify the position, weight, joint and optional pose streams.
		std::array<uint32_t, 0x7cu / sizeof(uint32_t)> header {};
		read("packed-header.bin", packed, header);
	}
	save_range("mesh", mesh, 0u, mesh.GetSize(), geometry_limit);
	uint32_t mesh_header = 0;
	if (read_view("mesh-header.bin", mesh, 0u, mesh_header)) {
		manifest.Printf("Skinned depth atlas mesh header 0x%08x, %u clusters\n", mesh_header, mesh_header & 0x1ffffu);
	}
	std::array<uint32_t, 16> matrix {};
	read_view("model.bin", local_view(0x40u), 0u, matrix);
	const auto frame = NeoPm4::DecodeAddress(local[0x50u / 4u], local[0x54u / 4u]);
	read("frame-plus-0160.bin", AddOffset(frame, 0x160u), matrix);
	std::array<uint32_t, 9> quantization {};
	read_view("quantization.bin", local_view(0x10u), 0u, quantization);
	const auto object = local_view(0u);
	const auto mode = local_view(0x20u);
	uint32_t transform_base = 0, remap_base = 0, entity = 0, pose_mode = 0, remap_offset = UINT32_MAX;
	const bool have_transform = read_view("transform-base.bin", object, 0x30u, transform_base);
	read_view("remap-base.bin", object, 0x54u, remap_base);
	const bool have_remap = read_view("remap-offset.bin", object, 0x74u, remap_offset);
	const bool have_entity = read_view("entity.bin", mode, 0x14u, entity);
	const bool have_pose_mode = read_view("pose-mode.bin", mode, 0x30u, pose_mode);
	const auto scene = UserPointer(draw, user + 2u);
	const auto scene_view = [&](uint32_t offset) {
		ShaderBufferResource view {};
		read(fmt::format("scene-{:04x}-vsharp.bin", offset), AddOffset(scene, offset), view);
		return view;
	};
	const auto transforms = scene_view(0x20u);
	const auto pose_indices = scene_view(0x220u);
	const auto pose_data = scene_view(0x310u);
	const auto entities = scene_view(0x3b0u);
	const auto pose_rows = scene_view(0x340u);
	const auto remap = scene_view(0x3a0u);
	if (have_transform && transforms.Stride() != 0u) {
		// The original shader adds a 12-bit selector and loads 48 bytes at the resulting record.
		const uint64_t stride = transforms.Stride();
		save_range("transforms", transforms, transform_base * stride,
		           4095u * stride + 48u, geometry_limit);
	}
	if (have_remap && remap_offset != UINT32_MAX) {
		// The source group is an eight-bit index into this DWORD mask table.
		save_range("remap-masks", remap, remap_offset, 256u * 4u, 1024u);
	}
	uint32_t entity_record = 0;
	std::array<uint32_t, 3> pose_row {};
	if (have_entity && entity <= INT32_MAX &&
	    read_view("entity-row.bin", entities, uint64_t {entity} * 48u + 0x24u, entity_record) &&
	    read_view("pose-row.bin", pose_rows,
	              uint64_t {entity_record >> 16u} * 0x62cu + 0x604u, pose_row)) {
		const auto pose_index = pose_row[2];
		if (pose_indices.Stride() != 0u && pose_index != UINT32_MAX) {
			const uint64_t stride = pose_indices.Stride();
			save_range("pose-index-header", pose_indices, pose_index * stride,
			           stride + 16u, MaxFileBytes);
			save_range("pose-indices", pose_indices, pose_index * stride,
			           pose_indices.GetSize(), geometry_limit);
		}
		const auto pose_base = pose_row[pose_mode == 0u ? 0u : 1u];
		if (have_pose_mode && pose_data.Stride() != 0u && pose_base != UINT32_MAX) {
			const uint64_t stride = pose_data.Stride();
			save_range("pose-data", pose_data, pose_base * stride,
			           0xffffu * stride + 16u, geometry_limit);
		}
	}
}

bool IsFfrIndexedCapture(const NeoGraphics::FirstDraw& draw, uint64_t gs, uint64_t ps) {
	return gs == 0xcd7ca5a40506f688ull && ps == 0x49d846d29d9fce56ull &&
	       draw.location.header == 0xc0033500u && draw.indices &&
	       draw.indices->element_bytes == sizeof(uint32_t) && draw.indices->capacity == 6u &&
	       draw.vertex_count == 6u && draw.instance_count == 1u && draw.primitive_type == 4u &&
	       draw.initiator == 0u && draw.shader_stages == 0x02002000u &&
	       draw.gs.rsrc1 == 0x622c0186u && draw.gs.rsrc2 == 0x00030010u &&
	       draw.ps.rsrc1 == 0x022c0082u && draw.ps.rsrc2 == 0x20u;
}

void CaptureFfrIndexedInputs(DrawCapture& capture, const NeoGraphics::FirstDraw& draw,
                             std::span<const uint32_t> indices, std::span<const PriorWrite> earlier) {
	capture.Manifest().Printf("FFR indexed resources before execution. Inline user data has no guest VA.\n");
	constexpr auto Gs = Pm4::SPI_SHADER_USER_DATA_GS_0;
	constexpr auto Ps = Pm4::SPI_SHADER_USER_DATA_PS_0;
	const auto read = [&](std::string_view name, uint64_t address, auto& words) {
		return ReadFiveTargetInput(capture, name, address, std::as_writable_bytes(std::span(words)), earlier);
	};
	const auto inline_words = [&](std::string_view name, uint32_t first, auto& words) {
		for (size_t index = 0; index < words.size(); ++index) {
			const auto value = draw.shader.Value(first + static_cast<uint32_t>(index));
			if (!value) {
				capture.Manifest().Printf("%.*s lacks inline user data\n", static_cast<int>(name.size()), name.data());
				return false;
			}
			words[index] = *value;
		}
		return capture.Write(name, 0, std::as_bytes(std::span(words)));
	};
	std::array<uint32_t, 8> geometry {};
	if (inline_words("ffr-gs-inline-user-data.bin", Gs, geometry)) {
		ShaderBufferResource constants {};
		std::memcpy(constants.fields, geometry.data(), sizeof(constants.fields));
		if (constants.Stride() == 16u && constants.NumRecords() == 4u && constants.fields[3] == 0x0004dfacu) {
			std::array<std::byte, 64> values {};
			ReadFiveTargetBuffer(capture, "ffr-gs-constants-before.bin", constants, 0u, values, earlier);
		}
		std::array<uint32_t, 5> attributes {};
		const auto table = UserPointer(draw, Gs + 4u);
		const auto metadata = UserPointer(draw, Gs + 6u);
		constexpr std::array<uint32_t, 6> Quad {0, 1, 2, 2, 1, 3};
		if (read("ffr-gs-attributes-before.bin", metadata, attributes) && (table & 15u) == 0u) {
			for (size_t index = 0; index < attributes.size(); ++index) {
				const auto attribute = attributes[index];
				const auto role = fmt::format("ffr-gs-attribute-{}", index);
				ShaderBufferResource view {};
				if (!read(role + "-vsharp-before.bin", AddOffset(table, (attribute & 31u) * 16u), view.fields) ||
				    !std::ranges::equal(indices, Quad)) {
					continue;
				}
				const auto override = (attribute >> 7u) & 0x7fu;
				const auto format = override == 0u ? view.Format() : static_cast<Prospero::BufferFormat>(override);
				const auto element = Prospero::NumBytesPerElement(format);
				const auto offset = (attribute >> 14u) & 0xfffu;
				const auto last = (attribute & (1u << 26u)) != 0u ? 0u : Quad.back();
				const auto bytes = last * view.Stride() + element;
				constexpr size_t MaxAttributeBytes = 0x1000u;
				if (element != 0u && bytes <= MaxAttributeBytes) {
					std::vector<std::byte> values(bytes);
					ReadFiveTargetBuffer(capture, role + "-before.bin", view, offset, values, earlier, MaxAttributeBytes);
				}
			}
		}
	}
	std::array<uint32_t, 16> pixel {};
	if (inline_words("ffr-ps-inline-user-data.bin", Ps, pixel)) {
		ShaderTextureResource texture {};
		std::memcpy(texture.fields, pixel.data(), sizeof(texture.fields));
		const auto tile = texture.TileMode();
		if (texture.Format() == Prospero::BufferFormat::k8_8_8_8UNorm &&
		    (tile == Prospero::TileMode::kStandard256B || tile == Prospero::TileMode::kStandard4KB) &&
		    texture.Width5() == 0u &&
		    texture.Height5() == 0u && texture.MaxMip() == 0u && texture.DstSelXYZW() == 0xfacu) {
			const size_t expected_bytes = tile == Prospero::TileMode::kStandard256B ? 256u : 4096u;
			if (const auto storage = DescribeTextureStorage(texture); storage && storage->bytes == expected_bytes) {
				std::array<std::byte, 4096> values {};
				ReadFiveTargetInput(capture, "ffr-ps-texture-before.storage.bin", storage->address,
				                    std::span(values).first(expected_bytes), earlier);
			}
		}
		ShaderBufferResource constants {};
		std::memcpy(constants.fields, pixel.data() + 12u, sizeof(constants.fields));
		if (constants.Stride() == 16u && constants.NumRecords() == 1u && constants.fields[3] == 0x0004dfacu) {
			std::array<std::byte, 16> values {};
			ReadFiveTargetBuffer(capture, "ffr-ps-constants-before.bin", constants, 0u, values, earlier);
		}
	}
}

void CaptureAceGroupedSelectedResources(DrawCapture& capture, const NeoGraphics::FirstDraw& draw,
                                        const ShaderBufferResource& instance_table,
                                        const ShaderBufferResource& mesh,
                                        const ShaderBufferResource& remap,
                                        const ShaderBufferResource& pixel_material, uint32_t active, bool dd03,
                                        std::span<const PriorWrite> earlier, TextureCaptureBudget& budget);
void CaptureFiveTargetTextureBacking(DrawCapture& capture, const std::string& role,
                                     const ShaderTextureResource& texture,
                                     std::span<const PriorWrite> earlier, TextureCaptureBudget& budget,
                                     bool material, size_t max_color_bytes);

struct WindWorldPixelCaptureProfile {
	const char* pair;
	uint32_t lighting_offset, frame_offset;
	uint32_t control_offset = 0x10u;
	uint32_t entity_offset = 0x30u;
	uint32_t draw_constants_shift = 0u;
};

constexpr WindWorldPixelCaptureProfile Gs175dPixel {"175D/3DA5", 0x70u, 0xe0u};
constexpr WindWorldPixelCaptureProfile GsA209Pixel {"A209/99F7", 0x60u, 0xc0u};
constexpr WindWorldPixelCaptureProfile Gs53efPixel {"53EF/B402", 0x50u, 0x90u, 0u, 0x20u, 0x10u};

// Call only for an authenticated wind-deformed world pair and supply pending producer ranges.
void CaptureWindWorldPixelInputs(DrawCapture& capture, const NeoGraphics::FirstDraw& draw,
                                 std::span<const PriorWrite> earlier, TextureCaptureBudget& budget,
                                 const WindWorldPixelCaptureProfile& profile) {
	constexpr auto Ps = Pm4::SPI_SHADER_USER_DATA_PS_0;
	const auto global = SharedPointUserPointer(draw, 0u);
	const auto scene = SharedPointUserPointer(draw, 2u);
	const auto local = SharedPointUserPointer(draw, 4u);
	const auto parameters = SharedPointUserPointer(draw, 6u);
	const auto material_offset = draw.shader.Value(Ps + 11u);
	if (global == 0u || scene == 0u || local == 0u || parameters == 0u || !material_offset ||
	    (*material_offset & 3u) != 0u || draw.location.header != 0xc0032400u ||
	    draw.ps.rsrc1 != 0x022c028bu || draw.ps.rsrc2 != 0x18u) {
		return;
	}
	capture.Manifest().Printf("%s pixel inputs before replay. Match all writer-dependent spans to the ordered draw.\n",
	                          profile.pair);
	const auto read = [&](std::string_view name, uint64_t address, auto& words) {
		return ReadFiveTargetInput(capture, name, address, std::as_writable_bytes(std::span(words)), earlier);
	};
	const auto window = [&](std::string_view name, const ShaderBufferResource& view,
	                        uint64_t offset, auto& words) {
		return ReadFiveTargetBuffer(capture, name, view, offset, std::as_writable_bytes(std::span(words)), earlier);
	};
	const auto view = [&](std::string_view role, uint64_t base, uint32_t offset) {
		ShaderBufferResource buffer {};
		return read(fmt::format("175d-3da5-ps-{}-{:04x}-vsharp.bin", role, offset), AddOffset(base, offset),
		            buffer.fields) ? buffer : ShaderBufferResource {};
	};
	const auto read_pointer = [&](std::string_view name, uint64_t address) {
		std::array<uint32_t, 2> words {};
		return read(name, address, words) && words[1] <= 0xffffu && (words[0] & 7u) == 0u
		           ? NeoPm4::DecodeAddress(words[0], words[1]) : uint64_t {0};
	};
	const auto typed = [](const ShaderBufferResource& buffer, uint32_t stride) {
		return IsPointBuffer(buffer) && buffer.Stride() == stride && buffer.fields[3] == 0x5204u;
	};
	const auto raw = [](const ShaderBufferResource& buffer) {
		return IsPointBuffer(buffer) && buffer.Stride() == 1u && buffer.fields[3] == 0x30005004u;
	};
	const auto texture = [&](const std::string& name, uint64_t address, bool material) {
		ShaderTextureResource descriptor {};
		if (read(name + "-tsharp.bin", address, descriptor.fields)) {
			CaptureFiveTargetTextureBacking(capture, name, descriptor, earlier, budget, material,
			                                MaxFiveTargetTextureBytes);
		}
	};

	const auto samplers = view("global", global, 0u);
	const auto textures = view("global", global, 0x10u);
	if (typed(samplers, 16u)) {
		for (const auto slot: {0x42u, 0x43u, 0x4bu, 0x52u}) {
			std::array<uint32_t, 4> words {};
			window(fmt::format("175d-3da5-ps-sampler-{:02x}.bin", slot), samplers, slot * 16u, words);
		}
	}

	const auto local_control = view("local", local, profile.control_offset);
	const auto local_entity = view("local", local, profile.entity_offset);
	const auto local_lighting = view("local", local, profile.lighting_offset);
	std::array<uint32_t, 1> local_mode {};
	std::array<uint32_t, 6> local_parameters {};
	std::array<uint32_t, 17> coefficients {};
	if (raw(local_control)) {
		window(fmt::format("175d-3da5-ps-local-{:04x}-0020.bin", profile.control_offset),
		       local_control, 0x20u, local_mode);
	}
	const bool have_entity = raw(local_entity) &&
	    window(fmt::format("175d-3da5-ps-local-{:04x}-0000.bin", profile.entity_offset), local_entity, 0u, local_parameters);
	if (raw(local_lighting)) {
		window(fmt::format("175d-3da5-ps-local-{:04x}-0010.bin", profile.lighting_offset),
		       local_lighting, 0x10u, coefficients);
	}
	const auto frame = read_pointer(fmt::format("175d-3da5-ps-local-{:04x}-pointer.bin", profile.frame_offset),
	                                AddOffset(local, profile.frame_offset));
	std::array<uint32_t, 4> frame_constants {};
	read("175d-3da5-ps-frame-00c0.bin", AddOffset(frame, 0xc0u), frame_constants);
	const auto draw_constants = read_pointer("175d-3da5-ps-parameter-pointer.bin", parameters);
	std::array<uint32_t, (0x12cu - 0x20u) / 4u> constants {};
	const auto shift = profile.draw_constants_shift / sizeof(uint32_t);
	auto constants_window = std::span(constants).first((0x11cu - 0x20u) / 4u + shift);
	const bool have_constants = read("175d-3da5-ps-parameters-0020.bin",
	                                AddOffset(draw_constants, 0x20u), constants_window);
	const bool flat_array = have_constants && constants[(0xd8u - 0x20u) / 4u + shift] == 0x41c00000u &&
	                                           constants[(0xdcu - 0x20u) / 4u + shift] == 0x41c00000u;
	const bool gradient = !flat_array &&
	                      (!have_constants || (constants[(0xe8u - 0x20u) / 4u + shift] & 0x7fffffffu) != 0u);

	const auto scene_control = view("scene", scene, 0x320u);
	std::array<uint32_t, (0x228u - 0x94u) / 4u> control {};
	if (window("175d-3da5-ps-scene-0320-0094.bin", scene_control, 0x94u, control)) {
		const auto shadow = (control[(0x214u - 0x94u) / 4u] & 1u) != 0u ? 0xe70u : 0xe90u;
		texture(fmt::format("175d-3da5-ps-scene-{:04x}", shadow), AddOffset(scene, shadow), false);
	}
	texture("175d-3da5-ps-scene-0670", AddOffset(scene, 0x670u), false);
	if (gradient) {
		texture("175d-3da5-ps-scene-0df0", AddOffset(scene, 0xdf0u), false);
	}

	const auto scene_lighting = view("scene", scene, 0x370u);
	std::array<uint32_t, 6> lighting {};
	std::array<uint32_t, 2> light_pair {};
	window("175d-3da5-ps-scene-0370-0130.bin", scene_lighting, 0x130u, lighting);
	window("175d-3da5-ps-scene-0370-05f0.bin", scene_lighting, 0x5f0u, local_mode);
	window("175d-3da5-ps-scene-0370-0620.bin", scene_lighting, 0x620u, local_mode);
	window("175d-3da5-ps-scene-0370-06c0.bin", scene_lighting, 0x6c0u, light_pair);

	const auto arena = view("scene", scene, 0x560u);
	std::array<uint32_t, 6> material {};
	if (raw(arena) && window("175d-3da5-ps-material-row.bin", arena, *material_offset, material) &&
	    typed(textures, 32u)) {
		for (const auto field: {0u, 4u, 0xcu, 0x10u, 0x14u}) {
			const auto slot = material[field / 4u];
			if ((field == 0xcu && flat_array) || slot >= textures.NumRecords() ||
			    slot > UINT32_MAX / 32u) {
				continue;
			}
			ShaderTextureResource descriptor {};
			const auto role = fmt::format("175d-3da5-ps-material-{:04x}-slot-{:05x}", field, slot);
			if (window(role + "-tsharp.bin", textures, 32u * slot, descriptor.fields)) {
				CaptureFiveTargetTextureBacking(capture, role, descriptor, earlier, budget,
				                                true, MaxFiveTargetTextureBytes);
			}
		}
	}

	const auto entities = view("scene", scene, 0x590u);
	const auto volume_control = view("scene", scene, 0x90u);
	const auto volumes = view("scene", scene, 0x190u);
	const auto volume_parameters = view("scene", scene, 0x470u);
	std::array<uint32_t, 11> volume_flags {};
	if (!typed(volume_control, 0x2cu) ||
	    !window("175d-3da5-ps-scene-0090-data.bin", volume_control, 0u, volume_flags) ||
	    !have_entity || !typed(entities, 0x30u) || !typed(volumes, 0x4cu)) {
		return;
	}
	std::array<uint32_t, 1> volume_row {};
	const auto entity = local_parameters[0x14u / 4u];
	if (entity >= entities.NumRecords() ||
	    !window("175d-3da5-ps-entity-0024.bin", entities, uint64_t {entity} * 0x30u + 0x24u, volume_row)) {
		return;
	}
	const auto row = volume_row[0] & 0xffffu;
	std::array<uint32_t, 19> volume_list {};
	if (row >= volumes.NumRecords() ||
	    !window("175d-3da5-ps-selected-volume-list.bin", volumes, uint64_t {row} * 0x4cu, volume_list) ||
	    (volume_flags[0x28u / 4u] & 1u) == 0u || (volume_list[0x48u / 4u] & 16u) != 0u ||
	    volume_list[0] > volume_list.size() - 1u || !typed(volume_parameters, 0x54u)) {
		return;
	}
	std::array<uint32_t, 0x54u / 4u> volume {};
	std::set<uint32_t> rows;
	// The VCCZ branch can fall through on a partial wave even after it clears EXEC.
	// Its scalar loads then read the first entry when the vector loop has no work.
	const auto scalar_reads = std::max(1u, volume_list[0]);
	for (size_t index = 1u; index <= scalar_reads; ++index) {
		const auto id = volume_list[index];
		if (id < volume_parameters.NumRecords() && rows.insert(id).second) {
			window(fmt::format("175d-3da5-ps-volume-{:04x}.bin", id), volume_parameters,
			       uint64_t {id} * 0x54u, volume);
		}
	}
}


void CaptureAceIndexedWorldResources(DrawCapture& capture, const NeoGraphics::FirstDraw& draw,
                                     std::span<const PriorWrite> earlier, TextureCaptureBudget& budget) {
	constexpr auto Gs = Pm4::SPI_SHADER_USER_DATA_GS_0;
	const auto global = UserPointer(draw, Gs);
	const auto scene = UserPointer(draw, Gs + 2u);
	const auto local = UserPointer(draw, Gs + 4u);
	const auto selector = draw.shader.Value(Gs + 10u).value_or(0u);
	if ((selector & 0xf8000000u) != 0x58000000u) {
		return;
	}
	auto& manifest = capture.Manifest();
	manifest.Printf("Indexed ACE world inputs before replay. Match written ranges against the ACE ledger.\n");
	const auto read = [&](std::string_view name, uint64_t address, auto& data) {
		return ReadFiveTargetInput(capture, name, address, std::as_writable_bytes(std::span(data)), earlier);
	};
	const auto view = [&](std::string_view name, uint64_t root, uint32_t offset) -> std::optional<ShaderBufferResource> {
		std::array<ShaderBufferResource, 1> result {};
		if (!read(name, AddOffset(root, offset), result) || !IsPointBuffer(result[0])) {
			return std::nullopt;
		}
		return result[0];
	};
	const auto window = [&](std::string_view name, const ShaderBufferResource& resource,
	                        uint64_t offset, auto& data) {
		return ReadFiveTargetBuffer(capture, name, resource, offset,
		                            std::as_writable_bytes(std::span(data)), earlier);
	};
	std::array<std::byte, 0x1200> scene_root {};
	if (read("ace-indexed-scene.bin", scene, scene_root)) {
		for (const auto offset: {0x670u, 0xe70u, 0xe90u}) {
			ShaderTextureResource texture {};
			std::memcpy(texture.fields, scene_root.data() + offset, sizeof(texture.fields));
			CaptureFiveTargetTextureBacking(capture, fmt::format("ace-indexed-scene-{:04x}", offset),
			                                texture, earlier, budget, false, MaxFiveTargetTextureBytes);
		}
	}
	std::array<ShaderBufferResource, 10> local_root {};
	const bool have_local = read("ace-indexed-local.bin", local, local_root);
	if (have_local) {
		const auto backing = [&](std::string_view name, size_t index, size_t limit) {
			const auto& resource = local_root[index];
			const auto size = resource.GetSize();
			if (IsPointBuffer(resource) && size != 0u && size <= limit) {
				std::vector<std::byte> data(size);
				window(name, resource, 0u, data);
			}
		};
		backing("ace-indexed-transforms.bin", 1u, 0xc0u);
		backing("ace-indexed-bounds.bin", 2u, 0x44u);
		if (!std::ranges::equal(local_root[1].fields, local_root[3].fields)) {
			backing("ace-indexed-secondary-transforms.bin", 3u, 0xc0u);
		}
		backing("ace-indexed-mesh.bin", 4u, 0xa0u);
		backing("ace-indexed-mesh-controls.bin", 5u, 0x120u);
		backing("ace-indexed-remap.bin", 6u, 12u);
		backing("ace-indexed-mask.bin", 7u, 0x400u);
		const auto matrix = NeoPm4::DecodeAddress(local_root[9].fields[0], local_root[9].fields[1]);
		std::array<std::byte, 0x120> data {};
		read("ace-indexed-matrices.bin", AddOffset(matrix, 0xc0u), data);
	}
	const auto packed_hi = draw.shader.Value(Gs + 9u).value_or(0u);
	const auto packed_bytes = uint64_t {packed_hi >> 12u} << 4u;
	if (packed_bytes == 0x350u || packed_bytes == 0x2c0u) {
		const auto packed = (UserPointer(draw, Gs + 8u) << 4u) & 0xffffffffffffull;
		std::array<std::byte, 0x350> data {};
		auto packed_span = std::span(data).first(packed_bytes);
		read("ace-indexed-packed.bin", packed, packed_span);
	}
	if (const auto samplers = view("ace-indexed-samplers-vsharp.bin", global, 0u);
	    samplers && samplers->Stride() == 16u && samplers->NumRecords() == 128u) {
		std::array<std::byte, 0x800> data {};
		window("ace-indexed-samplers.bin", *samplers, 0u, data);
	}
	// The authenticated D450 pixel shader has its own bindings in the shared roots.
	// Save these before geometry's compact layout check so the rejected packet is useful.
	if (draw.ps.rsrc1 == 0x022c0208u && draw.ps.rsrc2 == 0x18u) {
		constexpr auto Ps = Pm4::SPI_SHADER_USER_DATA_PS_0;
		const auto ps_global = UserPointer(draw, Ps);
		const auto ps_scene = UserPointer(draw, Ps + 2u);
		const auto ps_local = UserPointer(draw, Ps + 4u);
		const auto parameters = UserPointer(draw, Ps + 6u);
		std::array<uint32_t, 2> child {};
		if (read("ace-indexed-d450-parameter-pointer.bin", parameters, child) &&
		    child[1] <= 0xffffu && (child[0] & 7u) == 0u) {
			const auto base = NeoPm4::DecodeAddress(child[0], child[1]);
			std::array<uint32_t, (0xbcu - 0x28u) / 4u> constants {};
			read("ace-indexed-d450-parameters-0028.bin", AddOffset(base, 0x28u), constants);
		}
		if (const auto dither = view("ace-indexed-d450-local-0000-vsharp.bin", ps_local, 0u);
		    dither && dither->Stride() == 1u && dither->fields[3] == 0x30005004u) {
			std::array<uint32_t, 1> control {};
			window("ace-indexed-d450-local-0000-0020.bin", *dither, 0x20u, control);
		}

		if (const auto state = view("ace-indexed-d450-scene-0320-vsharp.bin", ps_scene, 0x320u);
		    state && state->Stride() == 0x7fcu && state->NumRecords() == 1u &&
		    state->fields[3] == 0x5204u) {
			std::array<uint32_t, (0x228u - 0x94u) / 4u> constants {};
			window("ace-indexed-d450-scene-0320-0094.bin", *state, 0x94u, constants);
		}
		if (const auto lighting = view("ace-indexed-d450-scene-0370-vsharp.bin", ps_scene, 0x370u);
		    lighting && lighting->Stride() == 0x800u && lighting->NumRecords() == 1u &&
		    lighting->fields[3] == 0x5204u) {
			for (const auto [offset, bytes]: {std::pair {0x130u, 24u}, std::pair {0x5f0u, 4u},
			                                 std::pair {0x620u, 4u}, std::pair {0x6c0u, 8u}}) {
				std::array<std::byte, 24> buffer {};
				auto values = std::span(buffer).first(bytes);
				window(fmt::format("ace-indexed-d450-scene-0370-{:04x}.bin", offset), *lighting, offset,
				       values);
			}
		}

		const auto materials = view("ace-indexed-d450-materials-vsharp.bin", ps_scene, 0x560u);
		const auto textures = view("ace-indexed-d450-textures-vsharp.bin", ps_global, 0x10u);
		const auto material_offset = draw.shader.Value(Ps + 11u);
		std::array<uint32_t, 5> slots {};
		if (materials && materials->Stride() == 1u && materials->fields[3] == 0x30005004u &&
		    textures && textures->Stride() == 32u && textures->NumRecords() == 0x20000u &&
		    textures->fields[3] == 0x5204u && material_offset && (*material_offset & 3u) == 0u &&
		    window("ace-indexed-d450-material-row.bin", *materials, *material_offset, slots)) {
			for (const auto field: {0u, 4u, 0xcu, 0x10u}) {
				const auto slot = slots[field / 4u];
				if (slot >= textures->NumRecords()) {
					continue;
				}
				ShaderTextureResource texture {};
				const auto role = fmt::format("ace-indexed-d450-material-{:04x}-slot-{:05x}", field, slot);
				if (window(role + "-tsharp.bin", *textures, slot * 32u, texture.fields)) {
					CaptureFiveTargetTextureBacking(capture, role, texture, earlier, budget, true,
					                                MaxFiveTargetTextureBytes);
				}
			}
		}
	}

	const auto arena = view("ace-indexed-arena-vsharp.bin", scene, 0x560u);
	const auto list_selector = view("ace-indexed-list-selector-vsharp.bin", scene, 0x320u);
	const auto tables = view("ace-indexed-list-table-vsharp.bin", global, 0x20u);
	std::array<uint32_t, 1> tag {}, index {};
	if (list_selector) {
		std::array<uint32_t, 1> controls {};
		window("ace-indexed-sample-control.bin", *list_selector, 0x214u, controls);
	}
	const auto tag_offset = (selector << 2u) & 0x1ffffffcu;
	const auto typed = [](const ShaderBufferResource& resource, uint32_t stride) {
		return resource.Stride() == stride && resource.fields[3] == 0x5204u;
	};
	if (const auto material = draw.shader.Value(Gs + 11u); arena && material) {
		std::array<uint32_t, 1> slot {};
		const auto textures = view("ace-indexed-gs-texture-table.bin", global, 0x10u);
		ShaderTextureResource texture {};
		if (window("ace-indexed-material.bin", *arena, uint64_t {*material} + 8u, slot) &&
		    textures && typed(*textures, 32u) && textures->NumRecords() == 0x20000u &&
		    slot[0] < textures->NumRecords() &&
		    window("ace-indexed-gs-atlas-tsharp.bin", *textures, uint64_t {slot[0]} * 32u, texture.fields)) {
			const auto width = uint32_t {texture.Width5()} + 1u;
			if (texture.Type() == Prospero::ImageType::kColor1D &&
			    texture.TileMode() == Prospero::TileMode::kLinear &&
			    texture.Format() == Prospero::BufferFormat::k8_8_8_8Srgb && width <= 4096u &&
			    texture.Height5() == 0u && texture.BaseLevel() == 0u && texture.LastLevel() == 0u &&
			    texture.MaxMip() == 0u && texture.fields[4] == 0u && texture.ArrayPitch() == 0u &&
			    texture.BCSwizzle() == 0u && !texture.MetaCompress() && !texture.WriteCompress() &&
			    texture.MetaAddr() == 0u) {
				TileSizeAlign size {};
				TileGetTextureSize(texture.Format(), width, 1u, 1u, texture.TileMode(), &size, nullptr, nullptr);
				constexpr size_t Limit = 0x5000u;
				if (size.size != 0u && size.size <= Limit && size.size <= budget.remaining &&
				    size.align != 0u && texture.Base40() % size.align == 0u) {
					std::vector<std::byte> values(size.size);
					if (ReadFiveTargetInput(capture, "ace-indexed-gs-atlas-before.storage.bin", texture.Base40(),
					                        values, earlier, Limit)) {
						budget.remaining -= size.size;
					}
				}
			}
		}
	}
	if (have_local && local_root[2].Stride() == 1u && local_root[2].fields[3] == 0x30005004u) {
		const auto entities = view("ace-indexed-gs-entity-table.bin", scene, 0x590u);
		const auto coefficients = view("ace-indexed-gs-uv-table.bin", scene, 0x300u);
		std::array<uint32_t, 2> child {};
		std::array<uint32_t, 1> entity {}, row {}, mode {};
		const auto parameters = UserPointer(draw, Gs + 6u);
		const bool have_mode = read("ace-indexed-gs-parameter-pointer.bin", parameters, child) &&
		    child[1] <= 0xffffu && (child[0] & 7u) == 0u &&
		    read("ace-indexed-gs-uv-mode.bin", AddOffset(NeoPm4::DecodeAddress(child[0], child[1]), 0x24u), mode);
		if (entities && typed(*entities, 48u) &&
		    window("ace-indexed-gs-entity-index.bin", local_root[2], 0x14u, entity) &&
		    entity[0] < entities->NumRecords() &&
		    window("ace-indexed-gs-entity-uv.bin", *entities, uint64_t {entity[0]} * 48u + 4u, row) &&
		    have_mode && coefficients && typed(*coefficients, 96u)) {
			const auto component = std::bit_cast<float>(mode[0]);
			const auto uv_row = row[0] >> 16u;
			if (component >= 0.f && component < 4.f && uv_row < coefficients->NumRecords()) {
				const auto offset = uint64_t {uv_row} * 96u + static_cast<uint32_t>(component) * 12u;
				std::array<uint32_t, 3> uv {};
				window("ace-indexed-gs-uv-current.bin", *coefficients, offset, uv);
				window("ace-indexed-gs-uv-previous.bin", *coefficients, offset + 48u, uv);
			}
		}
	}
	if (!arena || arena->Stride() != 1u || arena->fields[3] != 0x30005004u ||
	    !list_selector || !typed(*list_selector, 0x7fcu) || list_selector->NumRecords() != 1u ||
	    !tables || !typed(*tables, 16u) ||
	    !window("ace-indexed-tag.bin", *arena, tag_offset, tag) ||
	    ((tag[0] & 0x7fffu) >= 0x4000u ||
	     ((tag[0] >> 15u) != 1u && ((tag[0] >> 15u) != 3u ||
	                                (tag[0] != 0x00018000u && !NeoWorldMrt::HasGs74dfFold3Raster(draw))))) ||
	    !window("ace-indexed-list-selector.bin", *list_selector, 0x7f8u, index)) {
		return;
	}
	// With one GFX point, a one-member folded draw consumes its first compact word.
	// The standard-depth Fold3 draw consumes three words in the same allocation block.
	std::array<ShaderBufferResource, 1> list {};
	if (index[0] < tables->NumRecords() &&
	    window("ace-indexed-list-vsharp.bin", *tables, uint64_t {index[0]} * 16u, list) &&
	    list[0].Stride() == 4u && (list[0].fields[3] == 0x5204u || list[0].fields[3] == 0x14204u)) {
		const auto offset = uint64_t {tag[0] & 0x7fffu} * 16u * sizeof(uint32_t);
		std::array<uint32_t, 3> entries {};
		auto entry_span = std::span(entries).first(tag[0] >> 15u);
		window("ace-indexed-list.bin", list[0], offset, entry_span);
	}

}

void CaptureAceCompactWorldResources(DrawCapture& capture, const NeoGraphics::FirstDraw& draw,
                                     const std::array<uint32_t, 4>& args,
                                     std::span<const PriorWrite> earlier, TextureCaptureBudget& budget,
                                     bool capture_9546 = false) {
	constexpr auto Gs = Pm4::SPI_SHADER_USER_DATA_GS_0;
	constexpr auto Ps = Pm4::SPI_SHADER_USER_DATA_PS_0;
	constexpr size_t CompactBlockWords = 16;
	constexpr size_t CompactMaxWords = 2 * CompactBlockWords;
	const auto [count, instances, first_vertex, first_instance] = args;
	const auto selector = draw.shader.Value(Gs + 10u).value_or(0u);
	if (count > CompactMaxWords || instances != 1u ||
	    first_vertex != 0u || first_instance != 0u ||
	    (selector & 0xf8000000u) != 0x18000000u || draw.location.header != 0xc0032400u || draw.indices ||
	    draw.primitive_type != 1u || draw.initiator != 2u || draw.shader_stages != 0x82030u ||
	    draw.context.Value(Pm4::CB_TARGET_MASK) != 0x0003ffffu ||
	    draw.context.Value(Pm4::CB_SHADER_MASK) != 0x0003ffffu) {
		return;
	}
	const auto global = SharedPointUserPointer(draw, 0u);
	const auto scene = SharedPointUserPointer(draw, 2u);
	const auto local = SharedPointUserPointer(draw, 4u);
	if (global == 0u || scene == 0u || local == 0u) {
		return;
	}
	capture.Manifest().Printf("%s inputs before replay. Match arena and compact bytes to the ordered ACE writers.\n",
	                          capture_9546 ? "9546/2120" : "5AAF/0D45");
	const auto read = [&](std::string_view name, uint64_t address, auto& data) {
		return ReadFiveTargetInput(capture, name, address, std::as_writable_bytes(std::span(data)), earlier);
	};
	const auto view = [&](std::string_view name, uint64_t root, uint32_t offset, ShaderBufferResource& descriptor) {
		return read(name, AddOffset(root, offset), descriptor.fields) && IsPointBuffer(descriptor);
	};
	using Window = std::pair<uint32_t, uint32_t>;
	const auto buffer_windows = [&](std::string_view name, const ShaderBufferResource& descriptor,
	                                std::span<const Window> windows) {
		std::array<std::byte, 64> data {};
		for (const auto& [offset, size]: windows) {
			ReadFiveTargetBuffer(capture, fmt::format("{}-{:04x}.bin", name, offset), descriptor,
			                     offset, std::span(data).first(size), earlier);
		}
	};
	ShaderBufferResource arena {}, table {}, compact {};
	std::array<uint32_t, 1> token {};
	const bool have_arena = view("ace-compact-arena-vsharp.bin", scene, 0x560u, arena);
	const auto token_offset = (selector << 2u) & 0x1ffffffcu;
	const bool have_token = have_arena && arena.Stride() == 1u && arena.fields[3] == 0x30005004u &&
	    ReadFiveTargetBuffer(capture, "ace-compact-token.bin", arena, token_offset,
	                         std::as_writable_bytes(std::span(token)), earlier);
	if (count == 0u) {
		return;
	}
	CaptureMrtResources(capture, draw, earlier, false);
	ShaderBufferResource scene_constants {};
	std::array<uint32_t, 1> texture_mode {}, compact_index {};
	bool have_texture_mode = false;
	bool have_compact_index = false;
	if (view("ace-compact-scene-0320-vsharp.bin", scene, 0x320u, scene_constants)) {
		constexpr std::array windows {Window {0x94u, 0x30u}, Window {0xe8u, 4u}, Window {0x1d4u, 8u},
		                              Window {0x1f8u, 4u}, Window {0x218u, 4u}, Window {0x224u, 4u}};
		buffer_windows("ace-compact-scene-0320", scene_constants, windows);
		have_texture_mode = ReadFiveTargetBuffer(capture, "ace-compact-scene-0320-0214.bin", scene_constants, 0x214u,
		                                         std::as_writable_bytes(std::span(texture_mode)), earlier);
		have_compact_index = ReadFiveTargetBuffer(capture, "ace-compact-scene-0320-07f8.bin", scene_constants, 0x7f8u,
		                                          std::as_writable_bytes(std::span(compact_index)), earlier);
	}
	ShaderBufferResource lighting {};
	if (view("ace-compact-scene-0370-vsharp.bin", scene, 0x370u, lighting)) {
		constexpr std::array windows {Window {0x5f0u, 4u}, Window {0x620u, 4u}, Window {0x6c0u, 8u}};
		buffer_windows("ace-compact-scene-0370", lighting, windows);
	}
	const auto branch_texture = (texture_mode[0] & 1u) != 0u ? 0xe70u : 0xe90u;
	for (const auto offset: {0x670u, 0xe70u, 0xe90u}) {
		ShaderTextureResource texture {};
		const auto role = fmt::format("ace-compact-scene-{:04x}", offset);
		if (read(role + "-tsharp.bin", AddOffset(scene, offset), texture.fields) &&
		    (offset == 0x670u || (have_texture_mode && offset == branch_texture))) {
			CaptureFiveTargetTextureBacking(capture, role, texture, earlier, budget, true, MaxFiveTargetTextureBytes);
		}
	}
	ShaderBufferResource samplers {};
	if (view("ace-compact-global-samplers-vsharp.bin", global, 0u, samplers) && samplers.Stride() == 16u) {
		constexpr std::array windows {Window {0x420u, 16u}};
		buffer_windows("ace-compact-sampler", samplers, windows);
	}

	const bool have_table = view("ace-compact-global-table-vsharp.bin", global, 0x20u, table);
	if (have_token &&
	    (token[0] & ~0x7fffu) == 0x80000000u && have_table && have_compact_index &&
	    table.Stride() == 16u && table.fields[3] == 0x5204u && compact_index[0] < table.NumRecords() &&
	    ReadFiveTargetBuffer(capture, "ace-compact-list-vsharp.bin", table, uint64_t {compact_index[0]} * 16u,
	                         std::as_writable_bytes(std::span(&compact, 1u)), earlier) &&
	    compact.Stride() == 4u &&
	    (compact.fields[3] == 0x5204u ||
	     (compact.fields[3] == 0x14204u && (capture_9546 || compact.NumRecords() == 0x40000u)))) {
		// The measured mode checks only one contiguous run of DWORDs in the selected block.
		const auto offset = uint64_t {token[0] & 0x7fffu} * CompactBlockWords * sizeof(uint32_t);
		std::array<uint32_t, CompactMaxWords> words {};
		ReadFiveTargetBuffer(capture, "ace-compact-list-before.bin", compact, offset,
		                     std::as_writable_bytes(std::span(words).first(count)), earlier);
	}

	if (capture_9546) {
		ShaderBufferResource draw_textures {};
		const auto material = draw.shader.Value(Gs + 11u);
		std::array<uint32_t, 1> slot {};
		if (have_arena && arena.Stride() == 1u && arena.fields[3] == 0x30005004u && material &&
		    ReadFiveTargetBuffer(capture, "9546-gs-atlas-slot.bin", arena, uint64_t {*material} + 4u,
		                         std::as_writable_bytes(std::span(slot)), earlier) &&
		    view("9546-gs-textures-vsharp.bin", global, 0x10u, draw_textures) &&
		    draw_textures.Stride() == 32u && draw_textures.fields[3] == 0x5204u &&
		    slot[0] < draw_textures.NumRecords()) {
			ShaderTextureResource texture {};
			if (ReadFiveTargetBuffer(capture, "9546-gs-atlas-tsharp.bin", draw_textures, uint64_t {slot[0]} * 32u,
			                         std::as_writable_bytes(std::span(texture.fields)), earlier)) {
				const auto width = uint32_t {texture.Width5()} + 1u;
				if (texture.Type() == Prospero::ImageType::kColor1D &&
				    texture.TileMode() == Prospero::TileMode::kLinear &&
				    (texture.Format() == Prospero::BufferFormat::k8_8_8_8Srgb ||
				     texture.Format() == Prospero::BufferFormat::k8_8_8_8UNorm) && width <= 4096u &&
				    texture.Height5() == 0u && texture.BaseLevel() == 0u && texture.LastLevel() == 0u &&
				    texture.MaxMip() == 0u && texture.fields[4] == 0u && texture.ArrayPitch() == 0u &&
				    texture.BCSwizzle() == 0u && !texture.MetaCompress() && !texture.WriteCompress() &&
				    texture.MetaAddr() == 0u) {
					TileSizeAlign size {};
					TileGetTextureSize(texture.Format(), width, 1u, 1u, texture.TileMode(), &size, nullptr, nullptr);
					constexpr size_t Limit = 0x5000u;
					if (size.size != 0u && size.size <= Limit && size.size <= budget.remaining &&
					    size.align != 0u && texture.Base40() % size.align == 0u) {
						std::vector<std::byte> backing(size.size);
						if (ReadFiveTargetInput(capture, "9546-gs-atlas-before.storage.bin", texture.Base40(),
						                        backing, earlier, Limit)) {
							budget.remaining -= backing.size();
						}
					}
				}
			}
		}
	}

	std::array<std::byte, 0x98> local_root {};
	if (read("ace-compact-local.bin", local, local_root)) {
		struct LocalBuffer {
			uint32_t offset, stride, format, limit;
		};
		constexpr std::array<LocalBuffer, 8> buffers {{
		    {0x00u, 1u, 0x30005004u, 0x80u}, {0x10u, 64u, 0x5204u, 0x4000u},
		    {0x20u, 1u, 0x30005004u, 0x44u}, {0x30u, 64u, 0x5204u, 0x4000u},
		    {0x40u, 1u, 0x30005004u, 0x10000u}, {0x50u, 1u, 0x30005004u, 0x120u},
		    {0x60u, 4u, 0x5204u, 0x4000u}, {0x70u, 4u, 0x5204u, 0x4000u},
		}};
		for (const auto& [offset, stride, format, limit]: buffers) {
			ShaderBufferResource descriptor {};
			std::memcpy(descriptor.fields, local_root.data() + offset, sizeof(descriptor.fields));
			const auto size = descriptor.GetSize();
			if (IsPointBuffer(descriptor) && descriptor.Stride() == stride && descriptor.fields[3] == format &&
			    size != 0u && size <= limit) {
				std::vector<std::byte> data(size);
				ReadFiveTargetBuffer(capture, fmt::format("ace-compact-local-{:04x}-before.storage.bin", offset),
				                     descriptor, 0u, data, earlier);
			}
		}
		std::array<uint32_t, 2> frame {};
		std::memcpy(frame.data(), local_root.data() + 0x90u, sizeof(frame));
		const auto frame_base = NeoPm4::DecodeAddress(frame[0], frame[1]);
		std::array<std::byte, 0x20> frame_constants {};
		std::array<std::byte, 0x80> matrices {};
		read("ace-compact-frame-00c0.bin", AddOffset(frame_base, 0xc0u), frame_constants);
		read("ace-compact-frame-0160.bin", AddOffset(frame_base, 0x160u), matrices);
	}
	std::array<uint32_t, 2> parameters {};
	if (read("ace-compact-ps-parameter-pointer.bin", UserPointer(draw, Ps + 6u), parameters)) {
		const auto address = NeoPm4::DecodeAddress(parameters[0], parameters[1]);
		const auto offsets = capture_9546 ? std::array {0x24u, 0x28u, 0x2cu, 0x34u, 0x38u, 0x88u}
		                                  : std::array {0x2cu, 0x30u, 0x34u, 0x3cu, 0x40u, 0x88u};
		for (const auto offset: offsets) {
			std::array<uint32_t, 1> value {};
			read(fmt::format("ace-compact-ps-parameter-{:04x}.bin", offset), AddOffset(address, offset), value);
		}
	}
	const auto packed = (UserPointer(draw, Gs + 8u) << 4u) & 0xffffffffffffull;
	const auto packed_size = uint64_t {draw.shader.Value(Gs + 9u).value_or(0u) >> 12u} << 4u;
	if (packed_size != 0u && packed_size <= MaxFileBytes) {
		std::vector<std::byte> data(packed_size);
		read("ace-compact-packed-before.storage.bin", packed, data);
	}
}

void CaptureAceAtlasWorldResources(DrawCapture& capture, const NeoGraphics::FirstDraw& draw,
                                   const std::array<uint32_t, 4>& args,
                                   std::span<const PriorWrite> earlier, TextureCaptureBudget& budget) {
	constexpr auto Gs = Pm4::SPI_SHADER_USER_DATA_GS_0;
	constexpr auto Ps = Pm4::SPI_SHADER_USER_DATA_PS_0;
	const auto selector = draw.shader.Value(Gs + 10u).value_or(0u);
	const auto mode = selector & 0xf8000000u;
	const bool selector_zero = draw.shader.Value(Gs + 10u) == 0u;
	const bool folded_eight = mode == 0x58000000u && args == std::array {2u, 1u, 0u, 0u};
	const auto material = draw.shader.Value(Gs + 11u);
	if ((!folded_eight && (args != std::array {1u, 1u, 0u, 0u} ||
	                      (!selector_zero && mode != 0x18000000u && mode != 0x38000000u))) ||
	    !material || draw.shader.Value(Ps + 11u) != material || draw.location.header != 0xc0032400u ||
	    draw.indices || draw.primitive_type != 1u || draw.initiator != 2u || draw.shader_stages != 0x82030u ||
	    draw.gs.rsrc1 != 0x022c028du || draw.gs.rsrc2 != 0x00090018u || draw.ps.rsrc1 != 0x022c0249u ||
	    draw.ps.rsrc2 != 0x18u || draw.context.Value(Pm4::SPI_PS_IN_CONTROL) != 6u ||
	    draw.context.Value(Pm4::CB_TARGET_MASK) != 0x0003ffffu || draw.context.Value(Pm4::CB_SHADER_MASK) != 0x0003ffffu) {
		return;
	}
	const auto global = SharedPointUserPointer(draw, 0u);
	const auto scene = SharedPointUserPointer(draw, 2u);
	const auto local = SharedPointUserPointer(draw, 4u);
	const auto parameters = SharedPointUserPointer(draw, 6u);
	if (global == 0u || scene == 0u || local == 0u || parameters == 0u) {
		return;
	}
	capture.Manifest().Printf("93F3/FDC8 inputs before replay, selector 0x%08x and material offset 0x%08x. %s\n",
	                          selector, *material, selector_zero
	                              ? "The geometry shader bypasses the arena token and compact list."
	                              : "Check the arena token and list snapshots against the released ACE writers.");
	CaptureMrtResources(capture, draw, earlier, false);
	const auto read = [&](std::string_view name, uint64_t address, auto& data) {
		return ReadFiveTargetInput(capture, name, address, std::as_writable_bytes(std::span(data)), earlier);
	};
	const auto descriptor = [&](const std::string& role, uint64_t root, uint32_t offset) {
		ShaderBufferResource result {};
		if (!read(role + "-vsharp.bin", AddOffset(root, offset), result.fields)) {
			return ShaderBufferResource {};
		}
		return result;
	};
	using Window = std::pair<uint32_t, uint32_t>;
	const auto windows = [&](std::string_view role, const ShaderBufferResource& view, std::span<const Window> ranges) {
		std::array<std::byte, 64> values {};
		for (const auto& [offset, size]: ranges) {
			ReadFiveTargetBuffer(capture, fmt::format("{}-{:04x}.bin", role, offset), view, offset,
			                     std::span(values).first(size), earlier);
		}
	};
	const auto typed = [](const ShaderBufferResource& view, uint32_t stride, uint32_t format) {
		return IsPointBuffer(view) && view.Stride() == stride && view.fields[3] == format;
	};
	const auto samplers = descriptor("ace-93f3-global-0000", global, 0x00u);
	const auto textures = descriptor("ace-93f3-global-0010", global, 0x10u);
	const auto tables = descriptor("ace-93f3-global-0020", global, 0x20u);
	if (typed(samplers, 16u, 0x5204u) && samplers.NumRecords() == 0x80u) {
		constexpr std::array sampler_ranges {Window {0x420u, 16u}, Window {0x430u, 16u}, Window {0x4b0u, 16u}, Window {0x520u, 16u}};
		windows("ace-93f3-sampler", samplers, sampler_ranges);
	}
	const auto arena = descriptor("ace-93f3-scene-0560", scene, 0x560u);
	const auto controls = descriptor("ace-93f3-scene-0320", scene, 0x320u);
	const auto lighting = descriptor("ace-93f3-scene-0370", scene, 0x370u);
	const auto entities = descriptor("ace-93f3-scene-0590", scene, 0x590u);
	const auto coefficients = descriptor("ace-93f3-scene-0300", scene, 0x300u);
	constexpr std::array control_ranges {Window {0x94u, 0x30u}, Window {0xe8u, 4u}, Window {0x1d4u, 8u},
	                                     Window {0x1f8u, 4u}, Window {0x218u, 4u}, Window {0x224u, 4u}};
	constexpr std::array lighting_ranges {Window {0x130u, 0x18u}, Window {0x5f0u, 4u}, Window {0x620u, 4u}, Window {0x6c0u, 8u}};
	windows("ace-93f3-scene-0320", controls, control_ranges);
	windows("ace-93f3-scene-0370", lighting, lighting_ranges);
	std::array<uint32_t, 1> texture_mode {}, compact_index {}, token {};
	const bool have_texture_mode = ReadFiveTargetBuffer(capture, "ace-93f3-scene-0320-0214.bin", controls, 0x214u,
	                                                    std::as_writable_bytes(std::span(texture_mode)), earlier);
	const bool have_compact_index = !selector_zero &&
	    ReadFiveTargetBuffer(capture, "ace-93f3-scene-0320-07f8.bin", controls, 0x7f8u,
	                         std::as_writable_bytes(std::span(compact_index)), earlier);
	const auto token_offset = (selector << 2u) & 0x1ffffffcu;
	const bool have_token = !selector_zero && typed(arena, 1u, 0x30005004u) &&
	                        ReadFiveTargetBuffer(capture, "ace-93f3-arena-token.bin", arena, token_offset,
	                                             std::as_writable_bytes(std::span(token)), earlier);
	const bool checked_token = have_token && (token[0] & 0x7fffu) != 0x7fffu &&
	    (mode == 0x18000000u ? (token[0] & ~0x7fffu) == 0x80000000u : token[0] >> 15u == (folded_eight ? 8u : 1u));
	ShaderBufferResource list {};
	if (checked_token && have_compact_index && typed(tables, 16u, 0x5204u) &&
	    compact_index[0] < tables.NumRecords() &&
	    ReadFiveTargetBuffer(capture, "ace-93f3-list-vsharp.bin", tables, uint64_t {compact_index[0]} * 16u,
	                         std::as_writable_bytes(std::span(&list, 1u)), earlier) &&
	    IsPointBuffer(list) && list.Stride() == 4u && (list.fields[3] == 0x5204u || list.fields[3] == 0x14204u)) {
		std::array<uint32_t, 8> entries {};
		const auto offset = uint64_t {token[0] & 0x7fffu} * 16u * sizeof(uint32_t);
		ReadFiveTargetBuffer(capture, "ace-93f3-list-before.bin", list, offset,
		                     std::as_writable_bytes(std::span(entries).first(folded_eight ? 8u : 1u)), earlier);
	}

	std::array<uint32_t, 2> parameter_pointer {};
	std::array<uint32_t, 0xe8u / sizeof(uint32_t)> parameter_words {};
	const bool have_parameters = read("ace-93f3-parameter-pointer.bin", parameters, parameter_pointer) &&
	    read("ace-93f3-parameter-0024.bin", AddOffset(NeoPm4::DecodeAddress(parameter_pointer[0], parameter_pointer[1]), 0x24u), parameter_words);
	std::array<uint32_t, 2> gs_parameter_pointer {};
	std::array<uint32_t, 1> gs_uv_mode {};
	const bool have_gs_uv_mode = read("ace-93f3-gs-parameter-pointer.bin", AddOffset(parameters, 8u), gs_parameter_pointer) &&
	    read("ace-93f3-gs-uv-mode.bin", AddOffset(NeoPm4::DecodeAddress(gs_parameter_pointer[0], gs_parameter_pointer[1]), 0x24u), gs_uv_mode);
	const bool samples_gradient = have_parameters && (parameter_words[(0xd8u - 0x24u) / 4u] & 0x7fffffffu) != 0u &&
	    (parameter_words[(0xc8u - 0x24u) / 4u] != 0x41c00000u || parameter_words[(0xccu - 0x24u) / 4u] != 0x41c00000u);
	const auto shadow_offset = (texture_mode[0] & 1u) != 0u ? 0xe70u : 0xe90u;
	for (const auto offset: {0x670u, 0xe70u, 0xe90u, 0xdf0u}) {
		ShaderTextureResource texture {};
		const auto role = fmt::format("ace-93f3-scene-{:04x}", offset);
		if (read(role + "-tsharp.bin", AddOffset(scene, offset), texture.fields) &&
		    (offset == 0x670u || (have_texture_mode && offset == shadow_offset) || (offset == 0xdf0u && samples_gradient))) {
			CaptureFiveTargetTextureBacking(capture, role, texture, earlier, budget, true, MaxFiveTargetTextureBytes);
		}
	}
	std::array<uint32_t, 7> material_words {};
	if (typed(arena, 1u, 0x30005004u) && typed(textures, 32u, 0x5204u) &&
	    ReadFiveTargetBuffer(capture, "ace-93f3-material-row.bin", arena, *material,
	                         std::as_writable_bytes(std::span(material_words)), earlier)) {
		for (size_t field = 0u; field < material_words.size(); ++field) {
			const auto index = material_words[field];
			ShaderTextureResource texture {};
			const auto role = fmt::format("ace-93f3-material-{:04x}", field * 4u);
			if (index >= textures.NumRecords() || !ReadFiveTargetBuffer(capture, role + "-tsharp.bin", textures,
			         uint64_t {index} * 32u, std::as_writable_bytes(std::span(texture.fields)), earlier)) {
				continue;
			}
			if (field != 2u) {
				CaptureFiveTargetTextureBacking(capture, role, texture, earlier, budget, true, MaxFiveTargetTextureBytes);
				continue;
			}
			using Prospero::BufferFormat;
			const auto width = uint32_t {texture.Width5()} + 1u;
			if (texture.Type() == Prospero::ImageType::kColor1D && texture.TileMode() == Prospero::TileMode::kLinear &&
			    (texture.Format() == BufferFormat::k8_8_8_8Srgb || texture.Format() == BufferFormat::k8_8_8_8UNorm) &&
			    width <= 4096u && texture.Height5() == 0u && texture.BaseLevel() == 0u && texture.LastLevel() == 0u &&
			    texture.MaxMip() == 0u && texture.fields[4] == 0u && texture.ArrayPitch() == 0u && texture.BCSwizzle() == 0u &&
			    !texture.MetaCompress() && !texture.WriteCompress() && texture.MetaAddr() == 0u) {
				TileSizeAlign size {};
				TileGetTextureSize(texture.Format(), width, 1u, 1u, texture.TileMode(), &size, nullptr, nullptr);
				constexpr size_t Limit = 0x5000u;
				if (size.size != 0u && size.size <= Limit && size.size <= budget.remaining && size.align != 0u &&
				    texture.Base40() % size.align == 0u) {
					std::vector<std::byte> values(size.size);
					if (ReadFiveTargetInput(capture, role + "-before.storage.bin", texture.Base40(), values, earlier, Limit)) {
						budget.remaining -= size.size;
					}
				}
			}
		}
	}

	std::array<std::byte, 0x98> local_root {};
	if (read("ace-93f3-local.bin", local, local_root)) {
		const auto local_view = [&](size_t offset) {
			ShaderBufferResource view {};
			std::memcpy(view.fields, local_root.data() + offset, sizeof(view.fields));
			return view;
		};
		for (const auto offset: {0u, 0x10u, 0x20u, 0x30u, 0x40u, 0x50u, 0x60u, 0x70u}) {
			const auto view = local_view(offset);
			const auto size = view.GetSize();
			if (IsPointBuffer(view) && size != 0u && size <= MaxFileBytes) {
				std::vector<std::byte> data(size);
				ReadFiveTargetBuffer(capture, fmt::format("ace-93f3-local-{:04x}-before.storage.bin", offset), view, 0u, data, earlier);
			}
		}
		std::array<uint32_t, 2> frame {};
		std::memcpy(frame.data(), local_root.data() + 0x90u, sizeof(frame));
		const auto frame_base = NeoPm4::DecodeAddress(frame[0], frame[1]);
		std::array<std::byte, 0x20> frame_constants {};
		std::array<std::byte, 0x80> matrices {};
		read("ace-93f3-frame-00c0.bin", AddOffset(frame_base, 0xc0u), frame_constants);
		read("ace-93f3-frame-0160.bin", AddOffset(frame_base, 0x160u), matrices);

		std::array<uint32_t, 1> entity {}, uv_row {};
		if (ReadFiveTargetBuffer(capture, "ace-93f3-entity-index.bin", local_view(0x20u), 0x14u,
		                         std::as_writable_bytes(std::span(entity)), earlier) &&
		    ReadFiveTargetBuffer(capture, "ace-93f3-entity-value.bin", entities, uint64_t {entity[0]} * 48u + 4u,
		                         std::as_writable_bytes(std::span(uv_row)), earlier)) {
			const auto component = std::bit_cast<float>(gs_uv_mode[0]);
			if (have_gs_uv_mode && component >= 0.f && component < 4.f) {
				const auto offset = uint64_t {uv_row[0] >> 16u} * 96u + static_cast<uint32_t>(component) * 12u;
				std::array<std::byte, 12> uv {};
				ReadFiveTargetBuffer(capture, "ace-93f3-gs-uv-first.bin", coefficients, offset, uv, earlier);
				ReadFiveTargetBuffer(capture, "ace-93f3-gs-uv-second.bin", coefficients, offset + 48u, uv, earlier);
			}
		}
	}
	const auto packed = (UserPointer(draw, Gs + 8u) << 4u) & 0xffffffffffffull;
	const auto packed_size = uint64_t {draw.shader.Value(Gs + 9u).value_or(0u) >> 12u} << 4u;
	if (packed_size >= 0x7cu && packed_size <= MaxFileBytes) {
		std::vector<std::byte> data(packed_size);
		read("ace-93f3-packed-before.storage.bin", packed, data);
	}
}

void CaptureAceGroupedWorldResources(DrawCapture& capture, const NeoGraphics::FirstDraw& draw,
                                     const std::array<uint32_t, 4>& args,
                                     bool dd03, std::span<const PriorWrite> earlier,
                                     TextureCaptureBudget& budget) {
	const auto [count, instances, first_vertex, first_instance] = args;
	constexpr auto Gs = Pm4::SPI_SHADER_USER_DATA_GS_0;
	constexpr auto Ps = Pm4::SPI_SHADER_USER_DATA_PS_0;
	const auto selector = draw.shader.Value(Gs + 10u).value_or(0u);
	if (count > 256u || instances != 1u || first_vertex != 0u || first_instance != 0u ||
	    (selector & 0xf8000000u) != 0x38000000u ||
	    draw.context.Value(Pm4::CB_TARGET_MASK) != 0x3ffu ||
	    draw.context.Value(Pm4::CB_SHADER_MASK) != 0x3ffu) {
		return;
	}
	CaptureMrtResources(capture, draw, earlier, false);
	capture.Manifest().Printf("Grouped world input snapshots at rejection. Match arena writes against the ACE publication.\n");
	const auto scene = UserPointer(draw, Gs + 2u);
	ShaderBufferResource arena {};
	const auto arena_offset = (selector << 2u) & 0x1ffffffcu;
	uint32_t tag = 0;
	const bool have_tag =
	    ReadFiveTargetInput(capture, "ace-grouped-gs-arena-vsharp.bin", AddOffset(scene, 0x560u),
	                        std::as_writable_bytes(std::span(&arena, 1u)), earlier) &&
	    arena.Stride() == 1u && arena.fields[3] == 0x30005004u &&
	    ReadFiveTargetBuffer(capture, "ace-grouped-gs-arena-tag.bin", arena, arena_offset,
	                         std::as_writable_bytes(std::span(&tag, 1u)), earlier);
	if (have_tag) {
		capture.Manifest().Printf("Grouped world selector 0x%08x, arena tag offset 0x%08x value 0x%08x\n",
		                          selector, arena_offset, tag);
	}

	const auto geometry_local = UserPointer(draw, Gs + 4u);
	std::array<std::byte, 0x90> local {};
	if (count == 0u ||
	    !ReadFiveTargetInput(capture, "ace-grouped-gs-local.bin", geometry_local, local, earlier)) {
		return;
	}
	const auto capture_backing = [&](std::string_view name, uint64_t address, uint64_t bytes, size_t limit) {
		if (bytes == 0 || bytes > limit) {
			capture.Manifest().Printf("%.*s VA 0x%" PRIx64 " size %" PRIu64 " exceeds capture limit\n",
			                          static_cast<int>(name.size()), name.data(), address, bytes);
			return;
		}
		std::vector<std::byte> data(static_cast<size_t>(bytes));
		ReadFiveTargetInput(capture, name, address, data, earlier, limit);
	};
	const auto packed = UserPointer(draw, Gs + 8u);
	const auto packed_hi = draw.shader.Value(Gs + 9u).value_or(0u);
	const auto packed_address = (packed << 4u) & 0xffffffffffffull;
	const auto packed_bytes = uint64_t {packed_hi >> 12u} << 4u;
	capture_backing("ace-grouped-gs-packed-before.storage.bin", packed_address, packed_bytes, 0x40000u);
	const auto backing = [&](const char* role, const ShaderBufferResource& view, uint32_t stride,
	                         uint32_t format, size_t limit) {
		if (IsPointBuffer(view) && view.Stride() == stride && view.fields[3] == format) {
			CaptureImageLoadBacking(capture, role, view.Base48(), view.GetSize(), earlier, limit);
		}
	};
	const auto local_view = [&](size_t offset) {
		ShaderBufferResource view {};
		std::memcpy(view.fields, local.data() + offset, sizeof(view.fields));
		return view;
	};
	const auto instance_table = local_view(0x20u);
	const auto mesh = local_view(0x30u);
	const auto remap = local_view(0x50u);
	const auto active = tag >> 15u;
	const bool measured_161 = count == 161u && (active == 321u || active == 322u);
	const bool measured_191 = count == 191u && tag == 0x00beffffu;
	const size_t remap_prefix = measured_191 ? 0x5f4cu : 0x5094u;
	const uint32_t instance_records = measured_191 ? 0x1ff0u : 0x1ff6u;
	if (dd03 && have_tag && (measured_161 || measured_191) &&
	    arena.GetSize() == 0xae00000u && IsPointBuffer(instance_table) &&
	    instance_table.Stride() == 16u && instance_table.NumRecords() == instance_records &&
	    instance_table.fields[3] == 0x5204u && IsPointBuffer(mesh) && mesh.Stride() == 1u &&
	    mesh.GetSize() == 0x120u && mesh.fields[3] == 0x30005004u && packed_address != 0u &&
	    packed_bytes == 0x360u && mesh.Base48() == packed_address + packed_bytes &&
	    IsPointBuffer(remap) && remap.Stride() == 4u && remap.NumRecords() == instance_records &&
	    remap.fields[3] == 0x5204u && remap.Base48() >= arena.Base48() &&
	    remap.Base48() - arena.Base48() <= arena.GetSize() - remap_prefix) {
		const auto remap_offset = remap.Base48() - arena.Base48();
		if (remap_offset + remap_prefix <= arena_offset || arena_offset + sizeof(tag) <= remap_offset) {
			// The archived 70F0 writer covered this prefix. Verify the current publication separately.
			capture.Manifest().Printf("DD03 %u-point raw remap snapshot requires a matching ordered ACE writer\n", count);
			std::vector<std::byte> prefix(remap_prefix);
			ReadFiveTargetBuffer(capture, "ace-grouped-gs-list-before.prefix.bin", remap, 0u,
			                     prefix, earlier, remap_prefix);
		}
		capture_backing("ace-grouped-gs-instances-before.storage.bin", instance_table.Base48(),
		                instance_table.GetSize(), 0x40000u);
		capture_backing("ace-grouped-gs-mesh-before.storage.bin", mesh.Base48(), mesh.GetSize(), 0x40000u);
	} else {
		backing("ace-grouped-gs-instances", instance_table, 16u, 0x5204u, 0x40000u);
		backing("ace-grouped-gs-mesh", mesh, 1u, 0x30005004u, 0x40000u);
		if (!dd03 && have_tag && (tag & 0x7fffu) == 0x7fffu && active >= 3u &&
		    active <= 0x1ff6u / 16u && count == (active + 1u) / 2u &&
		    IsPointBuffer(remap) && remap.Stride() == 4u && remap.fields[3] == 0x5204u &&
		    remap.NumRecords() == instance_table.NumRecords() && remap.NumRecords() <= 0x2000u &&
		    remap.NumRecords() > (active - 1u) * 16u) {
			const auto bytes = std::min(remap.NumRecords(), active * 16u) * sizeof(uint32_t);
			capture.Manifest().Printf("GS907E %u-point remap snapshot requires a matching ordered ACE writer\n", count);
			std::vector<std::byte> prefix(bytes);
			ReadFiveTargetBuffer(capture, "ace-grouped-gs-list-before.prefix.bin", remap, 0u,
			                     prefix, earlier, bytes);
		} else {
			backing("ace-grouped-gs-list", remap, 4u, 0x5204u, 0x2000u);
		}
	}
	ShaderBufferResource material {};
	const auto pixel_scene = UserPointer(draw, Ps + 2u);
	const auto pixel_local = UserPointer(draw, Ps + 4u);
	const auto fixed = [&](std::string_view name, uint64_t base, uint32_t offset, size_t bytes) {
		std::array<std::byte, 64> values {};
		ReadFiveTargetInput(capture, name, AddOffset(base, offset), std::span(values).first(bytes), earlier);
	};
	const auto fixed_vsharp = [&](std::string_view name, uint64_t base, uint32_t offset,
	                             uint32_t child_offset, size_t bytes) {
		ShaderBufferResource view {};
		std::array<std::byte, 24> values {};
		if (ReadFiveTargetInput(capture, fmt::format("{}-vsharp.bin", name), AddOffset(base, offset),
		                        std::as_writable_bytes(std::span(&view, 1u)), earlier)) {
			ReadFiveTargetBuffer(capture, fmt::format("{}-{:04x}.bin", name, child_offset), view,
			                     child_offset, std::span(values).first(bytes), earlier);
		}
	};
	std::array<uint32_t, 2> frame {};
	std::memcpy(frame.data(), local.data() + 0x80u, sizeof(frame));
	if (frame[1] <= 0xffffu) {
		const auto base = NeoPm4::DecodeAddress(frame[0], frame[1]);
		for (const auto& [offset, bytes]: {std::pair {0x54u, 4u}, std::pair {0xa0u, 16u},
		                                     std::pair {0xc0u, 16u}, std::pair {0xd0u, 16u},
		                                     std::pair {0x160u, 64u}, std::pair {0x1a0u, 64u}}) {
			fixed(fmt::format("ace-grouped-gs-frame-{:04x}.bin", offset), base, offset, bytes);
		}
	}
	if (geometry_local != pixel_local) {
		fixed_vsharp("ace-grouped-gs-local-0040", geometry_local, 0x40u, 0x44u, 8u);
	}
	std::array<uint32_t, 2> scene_lighting {};
	if (ReadFiveTargetInput(capture, "ace-grouped-gs-scene-11a0-pointer.bin", AddOffset(scene, 0x11a0u),
	                        std::as_writable_bytes(std::span(scene_lighting)), earlier) &&
	    scene_lighting[1] <= 0xffffu) {
		const auto base = NeoPm4::DecodeAddress(scene_lighting[0], scene_lighting[1]);
		fixed("ace-grouped-gs-scene-11a0-0010.bin", base, 0x10u, 16u);
		if (dd03) {
			fixed("ace-grouped-gs-scene-11a0-000c.bin", base, 0xcu, 4u);
			fixed("ace-grouped-gs-scene-11a0-0038.bin", base, 0x38u, 8u);
		}
	}
	for (const auto offset: {0u, 0x80u, 0x1d0u, 0x590u}) {
		fixed(fmt::format("ace-grouped-gs-scene-{:04x}-vsharp.bin", offset), scene, offset, 16u);
	}
	if (dd03) {
		fixed_vsharp("ace-grouped-gs-scene-01c0", scene, 0x1c0u, 0xa0u, 24u);
		fixed_vsharp("ace-grouped-gs-scene-0370", scene, 0x370u, 0x608u, 4u);
		fixed("ace-grouped-gs-scene-0930-tsharp.bin", scene, 0x930u, 32u);
	}
	if (pixel_scene != scene) {
		fixed("ace-grouped-ps-scene-0000-vsharp.bin", pixel_scene, 0u, 16u);
	}
	fixed_vsharp("ace-grouped-ps-local-0000", pixel_local, 0u, 0u, 4u);
	fixed("ace-grouped-ps-global-0010-vsharp.bin", UserPointer(draw, Ps), 0x10u, 16u);
	std::array<uint32_t, 8> inline_texture {};
	if (ReadFiveTargetInput(capture, "ace-grouped-ps-inline-tsharp.bin", AddOffset(pixel_local, 0x60u),
	                        std::as_writable_bytes(std::span(inline_texture)), earlier)) {
		constexpr std::array Controls {0xcb100000u, 0x003fc03fu, 0x9056022cu, 0u, 0x00700060u, 0u, 0u};
		const std::array controls {inline_texture[1] & ~0xffu, inline_texture[2], inline_texture[3],
		                           inline_texture[4], inline_texture[5], inline_texture[6], inline_texture[7]};
		ShaderTextureResource texture {};
		std::memcpy(texture.fields, inline_texture.data(), sizeof(texture.fields));
		const auto storage = controls == Controls ? DescribeTextureStorage(texture) : std::nullopt;
		if (storage && storage->bytes == 0x16000u) {
			capture_backing("ace-grouped-ps-inline-before.storage.bin", storage->address, storage->bytes, 0x16000u);
		} else {
			capture.Manifest().Printf("Grouped PS inline texture differs from the checked BC5 storage\n");
		}
	}
	if (ReadFiveTargetInput(capture, "ace-grouped-ps-material-vsharp.bin",
	                        AddOffset(pixel_scene, 0xf0u),
	                        std::as_writable_bytes(std::span(&material, 1u)), earlier) &&
	    IsPointBuffer(material)) {
		CaptureImageLoadBacking(capture, "ace-grouped-ps-material", material.Base48(), material.GetSize(),
		                        earlier, 0x140000u);
	}
	for (const auto& [name, address, offset, child_offset, bytes]: {
	         std::tuple {"scene-11a0", pixel_scene, 0x11a0u, 0x20u, 24u},
	         std::tuple {"local-0080", pixel_local, 0x80u, 0xa0u, 16u},
	     }) {
		std::array<uint32_t, 2> pointer {};
		std::array<std::byte, 24> values {};
		if (ReadFiveTargetInput(capture, fmt::format("ace-grouped-ps-{}-pointer.bin", name),
		                        AddOffset(address, offset), std::as_writable_bytes(std::span(pointer)), earlier) &&
		    pointer[1] <= 0xffffu) {
			const auto base = NeoPm4::DecodeAddress(pointer[0], pointer[1]);
			ReadFiveTargetInput(capture, fmt::format("ace-grouped-ps-{}-values.bin", name),
			                    AddOffset(base, child_offset),
			                    std::span(values).first(bytes), earlier);
		}
	}
	for (const auto& [name, address, offset, lo, hi, bytes]: {
	         std::tuple {"scene-0370", pixel_scene, 0x370u, 0x52cu, 0x5f0u, 4u},
	         std::tuple {"local-0040", pixel_local, 0x40u, 8u, 0x44u, 8u},
	     }) {
		ShaderBufferResource vsharp {};
		if (ReadFiveTargetInput(capture, fmt::format("ace-grouped-ps-{}-vsharp.bin", name),
		                        AddOffset(address, offset), std::as_writable_bytes(std::span(&vsharp, 1u)), earlier)) {
			for (const auto window: {lo, hi}) {
				std::array<std::byte, 8> values {};
				ReadFiveTargetBuffer(capture, fmt::format("ace-grouped-ps-{}-{:04x}.bin", name, window),
				                     vsharp, window, std::span(values).first(bytes), earlier);
			}
		}
	}
	if (count == 1u && (dd03 ? active == 1u || active == 2u : have_tag && (tag == 0xffffu || tag == 0x17fffu))) {
		CaptureAceGroupedSelectedResources(capture, draw, instance_table, mesh, remap, material, active, dd03, earlier, budget);
	}
}

std::optional<NeoDrawResources::IndexedImageLoadTextureStorage>
DescribeImageLoadStorage(const ShaderTextureResource& texture);

void CaptureBoundedTextureBacking(DrawCapture& capture, const char* role,
                                  const NeoDrawResources::IndexedTextureStorage& storage,
                                  std::span<const PriorWrite> earlier, TextureCaptureBudget& budget,
                                  size_t max_bytes);

std::optional<NeoDrawResources::IndexedTextureStorage>
DescribeFiveTargetArrayStorage(const ShaderTextureResource& texture) {
	const auto tile = texture.TileMode();
	const auto width = uint32_t {texture.Width5()} + 1u;
	const auto height = uint32_t {texture.Height5()} + 1u;
	const auto levels = uint32_t {texture.MaxMip()} + 1u;
	const auto layers = uint32_t {texture.Depth()} + 1u;
	if (texture.Type() != Prospero::ImageType::kColor2DArray || width > 4096u || height > 4096u ||
	    texture.fields[4] != texture.Depth() || texture.ArrayPitch() != 0 || texture.BCSwizzle() != 0 ||
	    texture.MsaaDepth() || texture.MetaCompress() || texture.WriteCompress() || texture.MetaAddr() != 0 ||
	    texture.BaseLevel() > texture.LastLevel() || texture.LastLevel() >= levels ||
	    (tile != Prospero::TileMode::kStandard256B && tile != Prospero::TileMode::kStandard4KB &&
	     tile != Prospero::TileMode::kStandard64KB)) {
		return std::nullopt;
	}
	const TileSurfaceDescription description {texture.Format(), tile, TileSurfaceDimension::Dim2D,
	                                          width, height, 1u, levels, layers};
	TileSurfaceLayout layout {};
	std::array<TileMipLayout, 16> mips {};
	TileTextureElementLayout elements {};
	if (!TileGetTextureElementLayout(texture.Format(), elements) ||
	    !TileGetTiledTextureLayout(description, layout, mips.data())) {
		return std::nullopt;
	}
	const auto address = texture.Base40();
	const auto alignment = layout.texture.block.block_size;
	constexpr uint64_t GuestAddressLimit = uint64_t {1} << 48u;
	if (address == 0 || address >= GuestAddressLimit || alignment == 0 ||
	    (address & (alignment - 1u)) != 0 || layout.total_size == 0 ||
	    layout.total_size > GuestAddressLimit - address) {
		return std::nullopt;
	}
	return NeoDrawResources::IndexedTextureStorage {
	    address, layout.total_size, uint64_t {mips[0].pitch} * elements.bytes, alignment};
}

std::optional<NeoDrawResources::IndexedTextureStorage>
DescribeFiveTargetMaterialMips(const ShaderTextureResource& texture) {
	using Prospero::TileMode;
	struct Profile {
		unsigned format;
		TileMode tile;
		uint32_t width, height, first, last;
		uint64_t prefix;
	};
	constexpr std::array profiles {
	    Profile {169u, TileMode::kStandard4KB, 256u, 1024u, 3u, 6u, 0x3000u},
	    Profile {170u, TileMode::kStandard4KB, 256u, 1024u, 3u, 6u, 0x3000u},
	    Profile {169u, TileMode::kStandard4KB, 512u, 512u, 1u, 7u, 0xb000u},
	    Profile {170u, TileMode::kStandard4KB, 512u, 512u, 1u, 7u, 0xb000u},
	    Profile {169u, TileMode::kStandard4KB, 512u, 512u, 3u, 7u, 0x1000u},
	    Profile {169u, TileMode::kStandard4KB, 512u, 1024u, 1u, 7u, 0x17000u},
	    Profile {170u, TileMode::kStandard4KB, 512u, 1024u, 1u, 7u, 0x17000u},
	    Profile {169u, TileMode::kStandard4KB, 512u, 1024u, 3u, 7u, 0x3000u},
	    Profile {170u, TileMode::kStandard4KB, 512u, 1024u, 3u, 7u, 0x3000u},
	    Profile {169u, TileMode::kStandard4KB, 1024u, 512u, 3u, 7u, 0x2000u},
	    Profile {169u, TileMode::kStandard4KB, 1024u, 1024u, 1u, 8u, 0x2b000u},
	    Profile {170u, TileMode::kStandard4KB, 1024u, 1024u, 1u, 8u, 0x2b000u},
	    Profile {169u, TileMode::kStandard4KB, 1024u, 1024u, 2u, 8u, 0xb000u},
	    Profile {170u, TileMode::kStandard4KB, 1024u, 1024u, 2u, 8u, 0xb000u},
	    Profile {169u, TileMode::kStandard4KB, 1024u, 1024u, 3u, 8u, 0x3000u},
	    Profile {170u, TileMode::kStandard4KB, 1024u, 1024u, 3u, 8u, 0x3000u},
	    Profile {169u, TileMode::kStandard64KB, 2048u, 2048u, 1u, 9u, 0xb0000u},
	    Profile {170u, TileMode::kStandard64KB, 2048u, 2048u, 1u, 9u, 0xb0000u},
	    Profile {169u, TileMode::kStandard64KB, 2048u, 2048u, 3u, 9u, 0x10000u},
	    Profile {169u, TileMode::kStandard64KB, 2048u, 2048u, 2u, 9u, 0x30000u},
	    Profile {169u, TileMode::kStandard64KB, 2048u, 4096u, 3u, 9u, 0x30000u},
	    Profile {169u, TileMode::kStandard64KB, 4096u, 4096u, 2u, 10u, 0xb0000u},
	    Profile {169u, TileMode::kStandard64KB, 4096u, 4096u, 3u, 10u, 0x30000u},
	    Profile {169u, TileMode::kStandard64KB, 1024u, 2048u, 2u, 8u, 0x30000u},
	    Profile {170u, TileMode::kStandard64KB, 1024u, 2048u, 2u, 8u, 0x30000u},
	    Profile {169u, TileMode::kStandard64KB, 1024u, 2048u, 3u, 8u, 0x10000u},
	    Profile {170u, TileMode::kStandard64KB, 1024u, 2048u, 3u, 8u, 0x10000u},
	    Profile {177u, TileMode::kStandard4KB, 512u, 512u, 1u, 7u, 0x16000u},
	    Profile {177u, TileMode::kStandard4KB, 512u, 512u, 3u, 7u, 0x2000u},
	    Profile {177u, TileMode::kStandard4KB, 512u, 1024u, 3u, 7u, 0x3000u},
	    Profile {177u, TileMode::kStandard64KB, 1024u, 1024u, 3u, 8u, 0x10000u},
	    Profile {181u, TileMode::kStandard4KB, 512u, 512u, 3u, 7u, 0x2000u},
	    Profile {181u, TileMode::kStandard4KB, 1024u, 512u, 3u, 7u, 0x4000u},
	    Profile {181u, TileMode::kStandard4KB, 512u, 1024u, 3u, 7u, 0x3000u},
	    Profile {181u, TileMode::kStandard64KB, 1024u, 1024u, 1u, 8u, 0x60000u},
	    Profile {181u, TileMode::kStandard64KB, 1024u, 1024u, 3u, 8u, 0x10000u},
	    Profile {181u, TileMode::kStandard64KB, 2048u, 2048u, 3u, 9u, 0x20000u},
	    Profile {182u, TileMode::kStandard4KB, 256u, 256u, 1u, 6u, 0x6000u},
	    Profile {182u, TileMode::kStandard4KB, 512u, 512u, 1u, 7u, 0x16000u},
	    Profile {182u, TileMode::kStandard4KB, 512u, 512u, 2u, 7u, 0x6000u},
	    Profile {182u, TileMode::kStandard4KB, 512u, 512u, 3u, 7u, 0x2000u},
	    Profile {182u, TileMode::kStandard4KB, 512u, 1024u, 2u, 7u, 0xb000u},
	    Profile {182u, TileMode::kStandard4KB, 512u, 1024u, 3u, 7u, 0x3000u},
	    Profile {182u, TileMode::kStandard64KB, 1024u, 1024u, 1u, 8u, 0x60000u},
	    Profile {182u, TileMode::kStandard64KB, 1024u, 1024u, 3u, 8u, 0x10000u},
	};
	const auto profile = std::ranges::find_if(profiles, [&](const auto& candidate) {
		return unsigned(texture.Format()) == candidate.format && texture.TileMode() == candidate.tile &&
		       texture.Width5() == candidate.width - 1u && texture.Height5() == candidate.height - 1u &&
		       texture.BaseLevel() == candidate.first && texture.LastLevel() == candidate.last &&
		       texture.MaxMip() == candidate.last;
	});
	if (profile == profiles.end() || texture.DstSelXYZW() != (profile->format == 177u ? 0x22cu : 0xfacu)) {
		return std::nullopt;
	}
	auto storage = DescribeTextureStorage(texture);
	if (!storage) {
		return std::nullopt;
	}
	const TileSurfaceDescription description {texture.Format(), profile->tile, TileSurfaceDimension::Dim2D,
	                                          profile->width, profile->height, 1u, profile->last + 1u, 1u};
	TileSurfaceLayout layout {};
	std::array<TileMipLayout, 16> mips {};
	if (!TileGetTiledTextureLayout(description, layout, mips.data()) || layout.total_size != storage->bytes) {
		return std::nullopt;
	}
	// Standard tiled storage places the selected smaller mips first, sharing one tile in the tail.
	const auto prefix = mips[profile->first - 1u].offset;
	const auto levels = std::span(mips).first(profile->last + 1u);
	if (prefix != profile->prefix || std::ranges::any_of(levels.first(profile->first), [&](const auto& mip) {
		    return mip.offset < prefix;
	    }) ||
	    std::ranges::any_of(levels.subspan(profile->first), [&](const auto& mip) {
		    return mip.offset >= prefix || mip.size > prefix - mip.offset;
	    })) {
		return std::nullopt;
	}
	storage->bytes = prefix;
	return storage;
}

void CaptureFiveTargetTextureBacking(DrawCapture& capture, const std::string& role,
                                     const ShaderTextureResource& texture,
                                     std::span<const PriorWrite> earlier, TextureCaptureBudget& budget,
                                     bool material = false, size_t max_color_bytes = MaxFiveTargetTextureBytes) {
	std::optional<NeoDrawResources::IndexedImageLoadTextureStorage> storage;
	const auto active_mips = material ? DescribeFiveTargetMaterialMips(texture) : std::nullopt;
	if (active_mips) {
		storage = NeoDrawResources::IndexedImageLoadTextureStorage {*active_mips};
		capture.Manifest().Printf("%s backing covers physical mips %u..%u in the sampled view\n",
		                          role.c_str(), texture.BaseLevel(), texture.LastLevel());
	} else if (const auto array = DescribeFiveTargetArrayStorage(texture)) {
		storage = NeoDrawResources::IndexedImageLoadTextureStorage {*array};
	} else if (!texture.MsaaDepth()) {
		storage = DescribeImageLoadStorage(texture);
	}
	if (!storage) {
		capture.Manifest().Printf("%s has no checked standard texture backing layout\n", role.c_str());
		return;
	}
	const auto& color = storage->color;
	const auto prior_write = [&](uint64_t address, uint64_t bytes) {
		return std::ranges::any_of(earlier, [&](const auto& write) {
			const auto prior = write.range.address;
			return bytes != 0 && write.range.bytes != 0 &&
			       (address <= prior ? prior - address < bytes : address - prior < write.range.bytes);
		});
	};
	const auto metadata_role = role + "-dcc";
	if (prior_write(color.address, color.bytes) || prior_write(storage->dcc_address, storage->dcc_bytes)) {
		LogPriorWrites(capture.Manifest(), role, color.address, color.bytes, earlier);
		LogPriorWrites(capture.Manifest(), metadata_role, storage->dcc_address, storage->dcc_bytes, earlier);
		capture.Manifest().Printf("%s needs the ordered producer before backing capture\n", role.c_str());
		return;
	}
	if (storage->dcc_bytes != 0 &&
	    (storage->dcc_address >= color.address ? storage->dcc_address - color.address < color.bytes
	                                           : color.address - storage->dcc_address < storage->dcc_bytes)) {
		capture.Manifest().Printf("%s has overlapping color and DCC backing\n", role.c_str());
		return;
	}
	CaptureBoundedTextureBacking(capture, role.c_str(), color, earlier, budget, max_color_bytes);
	if (storage->dcc_bytes != 0) {
		const NeoDrawResources::IndexedTextureStorage metadata {
		    storage->dcc_address, storage->dcc_bytes, 0u, storage->dcc_alignment};
		CaptureBoundedTextureBacking(capture, metadata_role.c_str(), metadata, earlier, budget, MaxFileBytes);
	}
}

void CaptureAceGroupedSelectedResources(DrawCapture& capture, const NeoGraphics::FirstDraw& draw,
                                        const ShaderBufferResource& instance_table,
                                        const ShaderBufferResource& mesh,
                                        const ShaderBufferResource& remap,
                                        const ShaderBufferResource& pixel_material, uint32_t active, bool dd03,
                                        std::span<const PriorWrite> earlier, TextureCaptureBudget& budget) {
	const auto typed = [](const ShaderBufferResource& view, uint32_t stride) {
		return IsPointBuffer(view) && view.Stride() == stride && view.fields[3] == 0x5204u;
	};
	std::array<std::array<uint32_t, 4>, 32> rows {};
	const auto count = instance_table.NumRecords();
	if (!typed(instance_table, 16u) || count == 0u || !typed(pixel_material, 4u)) {
		return;
	}
	size_t captured_rows = 0;
	if (dd03) {
		if (count > rows.size() ||
		    !ReadFiveTargetBuffer(capture, "ace-grouped-gs-instances-selected-input.bin", instance_table, 0u,
		                         std::as_writable_bytes(std::span(rows).first(count)), earlier)) {
			return;
		}
		captured_rows = count;
	} else {
		// Each GS907E item uses one 64-lane mesh and up to sixteen remap
		// records. Its first record also serves as that item's fallback.
		constexpr std::array measured_mesh {0x80000001u, 32u, 64u};
		std::array<uint32_t, measured_mesh.size()> header {};
		std::array<uint32_t, 32> prefix {};
		if (active == 0u || active > 2u || !IsPointBuffer(mesh) || mesh.Stride() != 1u || mesh.GetSize() != 0x120u ||
		    mesh.fields[3] != 0x30005004u ||
		    !ReadFiveTargetBuffer(capture, "ace-907e-gs-mesh-header.bin", mesh, 0u,
		                         std::as_writable_bytes(std::span(header)), earlier) || header != measured_mesh ||
		    !typed(remap, 4u) || remap.NumRecords() <= (active - 1u) * 16u) {
			return;
		}
		const auto reached = std::span(prefix).first(std::min(remap.NumRecords(), active * 16u));
		if (!ReadFiveTargetBuffer(capture, "ace-907e-gs-remap-before.prefix.bin", remap, 0u,
		                         std::as_writable_bytes(reached), earlier)) {
			return;
		}
		std::set<uint32_t> instances;
		for (uint32_t item = 0; item < active; ++item) {
			instances.insert(reached[item * 16u] & 0xffffu);
		}
		for (const auto token: reached) {
			const auto candidate = token & 0xffffu;
			if (candidate != 0xffffu) {
				instances.insert(candidate);
			}
		}
		for (const auto index: instances) {
			if (index >= count ||
			    !ReadFiveTargetBuffer(capture, fmt::format("ace-907e-gs-instance-{:04x}.bin", index),
			                         instance_table, uint64_t {index} * instance_table.Stride(),
			                         std::as_writable_bytes(std::span(rows[captured_rows])), earlier)) {
				return;
			}
			++captured_rows;
		}
	}
	std::set<uint32_t> ids {0u};
	for (const auto& row: std::span(rows).first(captured_rows)) {
		ids.insert(row[3] >> 16u);
	}
	constexpr auto Gs = Pm4::SPI_SHADER_USER_DATA_GS_0;
	constexpr auto Ps = Pm4::SPI_SHADER_USER_DATA_PS_0;
	const auto gs_scene = UserPointer(draw, Gs + 2u);
	const auto ps_scene = UserPointer(draw, Ps + 2u);
	const auto descriptor = [&](std::string_view name, uint64_t root, uint32_t offset) {
		ShaderBufferResource view {};
		ReadFiveTargetInput(capture, name, AddOffset(root, offset),
		                    std::as_writable_bytes(std::span(&view, 1u)), earlier);
		return view;
	};
	const auto pixel_texture = descriptor("ace-grouped-ps-global-0010-vsharp.bin", UserPointer(draw, Ps), 0x10u);
	const auto pixel_object = descriptor("ace-grouped-ps-scene-0000-vsharp.bin", ps_scene, 0u);
	const auto gs_object = gs_scene == ps_scene ? pixel_object
	                                            : descriptor("ace-grouped-gs-scene-0000-vsharp.bin", gs_scene, 0u);
	ShaderBufferResource gs_material {}, gs_parameters {};
	if (dd03) {
		gs_material = gs_scene == ps_scene ? pixel_material
		                                  : descriptor("ace-grouped-gs-scene-00f0-vsharp.bin", gs_scene, 0xf0u);
		gs_parameters = descriptor("ace-grouped-gs-global-0020-vsharp.bin", UserPointer(draw, Gs), 0x20u);
	}
	{
		const auto local = descriptor("ace-grouped-gs-local-0010-vsharp.bin", UserPointer(draw, Gs + 4u), 0x10u);
		const auto entities = descriptor("ace-grouped-gs-scene-0590-vsharp.bin", gs_scene, 0x590u);
		const auto config = descriptor("ace-grouped-gs-scene-01d0-vsharp.bin", gs_scene, 0x1d0u);
		if (IsPointBuffer(local) && local.Stride() == 1u && local.fields[3] == 0x30005004u) {
			std::array<std::byte, 8> controls {};
			ReadFiveTargetBuffer(capture, "ace-grouped-gs-local-0010-0028.bin", local, 0x28u, controls, earlier);
			uint32_t entity = 0;
			uint32_t config_word = 0;
			if (ReadFiveTargetBuffer(capture, "ace-grouped-gs-local-0010-0014.bin", local, 0x14u,
			                         std::as_writable_bytes(std::span(&entity, 1u)), earlier) &&
			    typed(entities, 48u) && entity < entities.NumRecords() &&
			    ReadFiveTargetBuffer(capture, fmt::format("ace-grouped-gs-entity-{:04x}-0008.bin", entity),
			                         entities, uint64_t {entity} * entities.Stride() + 8u,
			                         std::as_writable_bytes(std::span(&config_word, 1u)), earlier)) {
				const auto index = config_word >> 16u;
				if (typed(config, 64u) && index < config.NumRecords()) {
					std::array<std::byte, 16> values {};
					const auto base = uint64_t {index} * config.Stride();
					for (const auto& [offset, bytes]: {std::pair {0u, 16u}, std::pair {0x10u, 8u}, std::pair {0x1cu, 8u}}) {
						ReadFiveTargetBuffer(capture, fmt::format("ace-grouped-gs-config-{:04x}-{:04x}.bin", index, offset),
						                     config, base + offset, std::span(values).first(bytes), earlier);
					}
				}
			}
		}
		const auto normals = descriptor("ace-grouped-gs-scene-0080-vsharp.bin", gs_scene, 0x80u);
		if (typed(normals, 48u) && normals.NumRecords() == 72u) {
			std::set<uint32_t> normal_rows;
			for (const auto& row: std::span(rows).first(captured_rows)) {
				normal_rows.insert(((row[3] >> 8u) & 0xffu) % normals.NumRecords());
			}
			for (const auto index: normal_rows) {
				std::array<std::byte, 12> values {};
				ReadFiveTargetBuffer(capture, fmt::format("ace-grouped-gs-normal-{:04x}.bin", index),
				                     normals, uint64_t {index} * normals.Stride(), values, earlier);
			}
		}
	}
	std::set<uint32_t> slots;
	for (const auto id: ids) {
		std::array<uint32_t, 3> material_slots {};
		if (ReadFiveTargetBuffer(capture, fmt::format("ace-grouped-ps-material-row-{:04x}.bin", id),
		                         pixel_material, uint64_t {id} * 20u,
		                         std::as_writable_bytes(std::span(material_slots)), earlier)) {
			slots.insert(material_slots.begin(), material_slots.end());
		}
		if (typed(pixel_object, 64u)) {
			std::array<std::byte, 20> values {};
			const auto row = uint64_t {id} * pixel_object.Stride();
			ReadFiveTargetBuffer(capture, fmt::format("ace-grouped-ps-object-{:04x}-0018.bin", id),
			                     pixel_object, row + 0x18u, std::span(values).first<4>(), earlier);
			ReadFiveTargetBuffer(capture, fmt::format("ace-grouped-ps-object-{:04x}-0024.bin", id),
			                     pixel_object, row + 0x24u, values, earlier);
		}
		if (typed(gs_object, 64u)) {
			std::array<std::byte, 16> values {};
			const auto base = uint64_t {id} * gs_object.Stride();
			ReadFiveTargetBuffer(capture, fmt::format("ace-grouped-gs-object-{:04x}-0000.bin", id),
			                     gs_object, base, values, earlier);
			ReadFiveTargetBuffer(capture, fmt::format("ace-grouped-gs-object-{:04x}-0018.bin", id),
			                     gs_object, base + 0x18u, std::span(values).first<12>(), earlier);
			ReadFiveTargetBuffer(capture, fmt::format("ace-grouped-gs-object-{:04x}-0038.bin", id),
			                     gs_object, base + 0x38u, std::span(values).first<4>(), earlier);
		}
		uint32_t parameter_word = 0;
		if (dd03 && typed(gs_material, 4u) && typed(gs_parameters, 16u) &&
		    ReadFiveTargetBuffer(capture, fmt::format("ace-grouped-gs-material-{:04x}-000c.bin", id),
		                         gs_material, uint64_t {id} * 20u + 12u,
		                         std::as_writable_bytes(std::span(&parameter_word, 1u)), earlier)) {
			const auto index = parameter_word & 0xfffffu;
			std::array<uint32_t, 2> pointer {};
			if (ReadFiveTargetBuffer(capture, fmt::format("ace-grouped-gs-parameter-{:05x}.bin", index),
			                         gs_parameters, uint64_t {index} * gs_parameters.Stride(),
			                         std::as_writable_bytes(std::span(pointer)), earlier) &&
			    (pointer[1] & 0x8000u) == 0u) {
				const auto base = NeoPm4::DecodeAddress(pointer[0], pointer[1] & 0xffffu);
				const auto end = AddOffset(base, (parameter_word >> 20u) * 80u);
				if (base >= 4096u && end >= 4096u + 80u) {
					std::array<std::byte, 80> block {};
					ReadFiveTargetInput(capture, fmt::format("ace-grouped-gs-material-{:04x}-block.bin", id),
					                    end - block.size(), block, earlier);
				}
			}
		}
	}
	if (typed(pixel_texture, 32u)) {
		for (const auto slot: slots) {
			const auto role = fmt::format("ace-grouped-ps-slot-{:05x}", slot);
			ShaderTextureResource texture {};
			if (ReadFiveTargetBuffer(capture, role + "-tsharp.bin", pixel_texture, uint64_t {slot} * 32u,
			                         std::as_writable_bytes(std::span(texture.fields)), earlier)) {
				CaptureFiveTargetTextureBacking(capture, role, texture, earlier, budget, true);
			}
		}
	}
	if (dd03) {
		ShaderTextureResource inline_texture {};
		if (ReadFiveTargetInput(capture, "ace-grouped-gs-scene-0930-tsharp.bin", AddOffset(gs_scene, 0x930u),
		                        std::as_writable_bytes(std::span(inline_texture.fields)), earlier)) {
			constexpr std::array Controls {0xc3800000u, 0x0080007fu, 0x90500f2eu, 0u, 0x00700000u, 0u, 0u};
			const std::array controls {inline_texture.fields[1] & ~0xffu, inline_texture.fields[2], inline_texture.fields[3],
			                           inline_texture.fields[4], inline_texture.fields[5], inline_texture.fields[6],
			                           inline_texture.fields[7]};
			if (controls == Controls) {
				CaptureFiveTargetTextureBacking(capture, "ace-grouped-gs-scene-0930", inline_texture, earlier, budget);
			}
		}
	}
}

struct FiveTargetProfiles {
	bool skinned = false;
	bool indirect = false;
	bool new_pixel = false;
	bool six_targets = false;
	bool direct_palette = false;
	bool ps81d2 = false;
	bool psffd6 = false;
	bool ps2d3f = false;
	bool ps_e27b = false;
};

struct FiveTargetPixelArrays {
	bool material = false;
	bool mask = false;
	bool second_material = false;
	bool second_mask = false;
};

void CaptureFiveTargetPixelResources(DrawCapture& capture, const NeoGraphics::FirstDraw& draw,
                                     std::span<const PriorWrite> earlier, FiveTargetProfiles profile,
                                     FiveTargetPixelArrays arrays, TextureCaptureBudget& budget,
                                     std::span<const uint32_t> draw_constants) {
	const bool wants_backing = profile.skinned || profile.indirect || profile.direct_palette;
	auto& manifest = capture.Manifest();
	const auto read = [&](std::string_view role, uint64_t address, auto& words) {
		return ReadFiveTargetInput(capture, role, address, std::as_writable_bytes(std::span(words)), earlier);
	};
	const auto descriptor = [&](std::span<const uint32_t> root, uint64_t root_va, bool captured,
	                            std::string_view role, uint32_t offset) {
		ShaderBufferResource buffer {};
		if (captured) {
			std::copy_n(root.data() + offset / 4u, std::size(buffer.fields), buffer.fields);
		} else if (!read(fmt::format("gx-five-target-ps-{}-{:04x}-vsharp.bin", role, offset),
		                 AddOffset(root_va, offset), buffer.fields)) {
			return ShaderBufferResource {};
		}
		return buffer;
	};
	const auto read_window = [&](std::string_view role, const ShaderBufferResource& buffer,
	                             uint64_t offset, auto& words) {
		constexpr uint64_t ScalarOffsetLimit = uint64_t {1} << 32u;
		const auto bytes = std::as_writable_bytes(std::span(words));
		const auto extent = buffer.GetSize();
		if (!IsPointBuffer(buffer) || offset >= ScalarOffsetLimit || bytes.size() > ScalarOffsetLimit - offset ||
		    offset > extent || bytes.size() > extent - offset) {
			manifest.Printf("%.*s lacks a checked V# window at offset 0x%" PRIx64 "\n",
			                static_cast<int>(role.size()), role.data(), offset);
			return false;
		}
		return ReadFiveTargetInput(capture, role, AddOffset(buffer.Base48(), static_cast<uint32_t>(offset)),
		                           bytes, earlier);
	};
	const auto capture_windows = [&](std::string_view role, const ShaderBufferResource& buffer,
	                                 unsigned offset, unsigned bytes) {
		std::array<uint32_t, 12> words {};
		auto window = std::span(words).first(bytes / sizeof(uint32_t));
		read_window(fmt::format("gx-five-target-ps-{}-{:04x}-before.bin", role, offset),
		            buffer, offset, window);
	};
	std::array<uint32_t, 0x20u / 4u> global {};
	std::array<uint32_t, 0xeb0u / 4u> scene {};
	std::array<uint32_t, 0x78u / 4u> frame {};
	auto frame_words = std::span(frame).first((profile.skinned ? 0x78u : 0x58u) / 4u);
	const auto global_va = SharedPointUserPointer(draw, 0u);
	const auto scene_va = SharedPointUserPointer(draw, 2u);
	const auto frame_va = SharedPointUserPointer(draw, 4u);
	const bool have_global = read("gx-five-target-shared-user-00-before.prefix.bin", global_va, global);
	const bool have_scene = read("gx-five-target-shared-user-02-before.prefix.bin", scene_va, scene);
	const bool have_frame = read("gx-five-target-shared-user-04-before.prefix.bin", frame_va, frame_words);
	const auto scene_buffer = [&](uint32_t offset) {
		return descriptor(scene, scene_va, have_scene, "scene", offset);
	};
	const auto sampler = descriptor(global, global_va, have_global, "global", 0u);
	for (const auto slot: {0x42u, 0x43u, 0x4bu, 0x52u}) {
		capture_windows("samplers", sampler, slot * 16u, 16u);
	}
	const auto state = scene_buffer(0x320u);
	if (profile.ps_e27b) {
		capture_windows("scene-0320", state, 4u, 4u);
	}
	constexpr std::array<std::pair<unsigned, unsigned>, 6> state_windows {{
	    {0x94u, 0x30u}, {0xe8u, 4u}, {0x1d4u, 8u}, {0x1f8u, 4u}, {0x218u, 4u}, {0x224u, 4u},
	}};
	for (const auto& [offset, bytes]: state_windows) {
		capture_windows("scene-0320", state, offset, bytes);
	}
	if (profile.ps2d3f) {
		capture_windows("scene-0320", state, 0x160u, 4u);
	}
	if (profile.psffd6) {
		if (draw_constants.size() > 0x28u / 4u && draw_constants[0x28u / 4u] != 0u) {
			capture_windows("scene-0320", state, 0x3dcu, 8u);
		}
	} else if (profile.six_targets) {
		capture_windows("scene-0320", state, 0x134u, 4u);
	}
	std::array<uint32_t, 1> branch {};
	const bool have_selector = !profile.ps2d3f &&
	                           read_window("gx-five-target-ps-scene-0320-0214-before.bin", state, 0x214u, branch);
	if (have_selector) {
		manifest.Printf("%s captured scene selector 0x%08x bit0 %u\n",
		                profile.psffd6 ? "PSFFD6" : profile.six_targets ? "PS3590" : profile.skinned ? "PS3A0B" :
			                profile.ps81d2 ? "PS81D2" : profile.ps_e27b ? "PSE27B" : profile.new_pixel ? "PS8403" : "PS317A",
		                branch[0], branch[0] & 1u);
	}
	// The inactive comparison view and the optional array remain descriptor-only.
	for (const auto offset: {0x670u, 0xdf0u, 0xe70u, 0xe90u}) {
		if (profile.ps2d3f && offset >= 0xe70u) {
			continue;
		}
		const auto role = fmt::format("gx-five-target-ps-scene-{:04x}", offset);
		const auto name = role + "-tsharp.bin";
		ShaderTextureResource texture {};
		if (have_scene) {
			texture = CaptureTextureDescriptor(capture, name.c_str(), scene_va,
			                                   std::span<const uint32_t, 8>(scene.data() + offset / 4u, 8u), offset);
		} else if (!read(name, AddOffset(scene_va, offset), texture.fields)) {
			continue;
		}
		const auto shadow_slot = (branch[0] & 1u) != 0 ? 0xe70u : 0xe90u;
		if (wants_backing && (offset == 0x670u || (offset == 0xdf0u && (arrays.mask || arrays.second_mask || profile.ps_e27b)) ||
		                  (have_selector && offset == shadow_slot))) {
			CaptureFiveTargetTextureBacking(capture, role, texture, earlier, budget);
		}
	}
	const auto constants = scene_buffer(0x370u);
	constexpr std::array<std::pair<unsigned, unsigned>, 4> constants_windows {{
	    {0x130u, 0x18u}, {0x5f0u, 4u}, {0x620u, 4u}, {0x6c0u, 8u},
	}};
	for (const auto& [offset, bytes]: constants_windows) {
		capture_windows("scene-0370", constants, offset, bytes);
	}
	const auto material_offset = draw.shader.Value(Pm4::SPI_SHADER_USER_DATA_PS_0 + 11u);
	if (material_offset) {
		const auto material = scene_buffer(0x560u);
		const auto textures = descriptor(global, global_va, have_global, "global", 0x10u);
		constexpr std::array ordinary_fields {0u, 4u, 0xcu, 0x10u, 0x14u, 0x18u};
		constexpr std::array wide_fields {0u, 8u, 0xcu, 0x10u, 0x14u, 0x18u, 0x1cu, 0x20u, 0x24u, 0x28u, 0x2cu};
		const auto fields = profile.ps2d3f ? std::span<const uint32_t>(wide_fields) : std::span<const uint32_t>(ordinary_fields);
		for (const auto offset: fields) {
			if (profile.psffd6 && offset == 0xcu) {
				continue;
			}
			if (profile.new_pixel && !profile.psffd6 && offset == 0x18u) {
				break;
			}
			std::array<uint32_t, 1> index {};
			const auto name = fmt::format("gx-five-target-ps-material-{:04x}", offset);
			if (!read_window(name + "-index-before.bin", material, uint64_t {*material_offset} + offset, index)) {
				continue;
			}
			manifest.Printf("%s selects global T# slot 0x%08x in the captured state\n", name.c_str(), index[0]);
			ShaderTextureResource texture {};
			const auto array_slot = (profile.new_pixel && !profile.psffd6) || profile.ps2d3f ? 0xcu : 0x10u;
			if (read_window(name + "-tsharp.bin", textures, uint64_t {index[0]} * 32u, texture.fields) &&
			    wants_backing && (offset != array_slot || arrays.material || arrays.second_material || profile.ps_e27b)) {
				CaptureFiveTargetTextureBacking(capture, name, texture, earlier, budget, true);
			}
		}
	} else {
		manifest.Printf("Five-target PS material row offset (user SGPR 11) unavailable\n");
	}
	const auto scalars = descriptor(frame, frame_va, have_frame, "frame", 0x10u);
	capture_windows("frame-0010", scalars, 0u, 4u);
	capture_windows("frame-0010", scalars, 0xcu, 4u);
	if (profile.ps_e27b) {
		capture_windows("frame-0000", descriptor(frame, frame_va, have_frame, "frame", 0u), 0u, 4u);
		std::array<uint32_t, 1> entity {}, flags {};
		if (read_window("gx-e27b-alpha-entity-before.bin", scalars, 0x14u, entity) &&
		    read_window("gx-e27b-alpha-row-before.bin", scene_buffer(0x590u), uint64_t {entity[0]} * 48u + 0xcu, flags)) {
			capture_windows("e27b-alpha-attribute", scene_buffer(0xe0u), (flags[0] >> 16u) * 32u + 0x18u, 4u);
		}
	}
	const auto coeff_slot = profile.skinned ? 0x50u : 0x30u;
	const auto coeff_role = fmt::format("frame-{:04x}", coeff_slot);
	const auto coeffs = descriptor(frame, frame_va, have_frame, "frame", coeff_slot);
	capture_windows(coeff_role, coeffs, 0x10u, 0x24u);
	capture_windows(coeff_role, coeffs, 0x44u, 0x10u);
	const auto pointer_slot = profile.skinned ? 0x70u : 0x50u;
	std::array<uint32_t, 2> pointer {frame[pointer_slot / 4u], frame[pointer_slot / 4u + 1u]};
	if (have_frame || read(fmt::format("gx-five-target-ps-frame-{:04x}-pointer-before.bin", pointer_slot),
	                       AddOffset(frame_va, pointer_slot), pointer)) {
		std::array<uint32_t, 4> frame_constants {};
		read(fmt::format("gx-five-target-ps-frame-{:04x}-00c0-before.bin", pointer_slot),
		     AddOffset(NeoPm4::DecodeAddress(pointer[0], pointer[1]), 0xc0u), frame_constants);
	}
	if (profile.new_pixel) {
		if (profile.indirect) {
			capture_windows(coeff_role, coeffs, 0x30u, 4u);
		}
		capture_windows("frame-0010", scalars, 0x14u, 4u);
		return;
	}
	std::array<uint32_t, 1> entity {};
	if (!read_window("gx-five-target-ps-frame-0010-0014-before.bin", scalars, 0x14u, entity)) {
		return;
	}
	const auto entities = scene_buffer(0x590u);
	const auto row = uint64_t {entity[0]} * 48u;
	std::array<uint32_t, 1> attribute {};
	if (read_window("gx-five-target-ps-scene-0590-entity-000c-before.bin", entities, row + 0xcu, attribute)) {
		capture_windows("scene-00e0-selected", scene_buffer(0xe0u), (attribute[0] >> 16u) * 32u, 4u);
	}
	std::array<uint32_t, 1> remap {};
	std::array<uint32_t, 1> coefficients {};
	const bool selects_coefficients = !profile.ps2d3f ||
	    (draw_constants.size() > 0xd8u / 4u && (draw_constants[0xd8u / 4u] & 0x7fffffffu) != 0u);
	if (selects_coefficients &&
	    read_window("gx-five-target-ps-scene-0590-candidate-0010-before.bin", entities, row + 0x10u, remap) &&
	    read_window("gx-five-target-ps-scene-0230-candidate-before.bin", scene_buffer(0x230u),
	                (remap[0] & 0xffffu) * 8u, coefficients) &&
	    (coefficients[0] & 0x80000000u) == 0) {
		std::array<uint32_t, 9> values {};
		read_window("gx-five-target-ps-scene-0330-candidate-before.bin", scene_buffer(0x330u),
		            uint64_t {coefficients[0]} * 36u, values);
	}
}

bool CaptureFiveTargetMesh(DrawCapture& capture, const NeoGraphics::FirstDraw& draw,
                           const ShaderBufferResource& mesh, std::span<const uint32_t> clusters_from_list,
                           std::vector<uint16_t>* vertex_ids, const auto& window) {
	std::array<uint32_t, 2> header {};
	if (!window("gx-five-target-gs-mesh-header-before.bin", mesh, 0u, std::span(header))) {
		return false;
	}
	if (mesh.Stride() > 1u) {
		capture.Manifest().Printf("Five-target GS mesh needs a verified byte-addressed V# stride\n");
		return false;
	}
	// Direct point IDs outside the declared mesh count resolve to cluster zero.
	const auto clusters = header[0] & 0x1ffffu;
	const bool indirect = !clusters_from_list.empty();
	const auto selected = indirect ? clusters_from_list.size() :
	                      std::min(draw.vertex_count, std::max(clusters, 1u));
	const uint64_t payload = 12u + 16u * uint64_t {clusters};
	constexpr size_t MaxEntries = 128u;
	std::array<uint32_t, MaxEntries> indices {};
	bool complete_vertices = true;
	for (uint32_t i = 0; i < selected; ++i) {
		const auto id = indirect ? clusters_from_list[i] : i;
		if (indirect && id >= clusters) {
			capture.Manifest().Printf("Five-target ordered cluster %u is outside the checked mesh count %u\n",
			                          id, clusters);
			continue;
		}
		std::array<uint32_t, 2> entry {};
		if (!window(fmt::format("gx-five-target-gs-mesh-{:02d}-header-before.bin", id), mesh,
		            12u + 16u * id, std::span(entry))) {
			complete_vertices = false;
			continue;
		}
		const auto [counts, offsets] = entry;
		const auto triangles = ((counts >> 7u) & 0x7fu) + 1u;
		const auto vertices = (counts & 0x7fu) + 1u;
		const auto first_triangle = (offsets >> 16u) | ((counts << 1u) & 0x10000u);
		const auto first_vertex = (offsets & 0xffffu) | ((counts << 2u) & 0x10000u);
		const auto triangle_start = payload + 4u * uint64_t {first_triangle};
		window(fmt::format("gx-five-target-gs-mesh-{:02d}-triangles-before.bin", id), mesh,
		       triangle_start, std::span(indices).first(triangles));

		// The hardware fetches a DWORD containing each selected 16-bit vertex index.
		const auto start = payload + 4u * uint64_t {header[1]} + 2u * first_vertex;
		const auto end = start + 2u * vertices;
		if (end > 0x80000000ull) {
			capture.Manifest().Printf("Five-target GS mesh cluster %u vertex offsets exceed the checked domain\n", id);
			complete_vertices = false;
			continue;
		}
		const auto start_word = start & ~uint64_t {3};
		const auto end_word = (end + 3u) & ~uint64_t {3};
		const auto vertex_words = std::span(indices).first((end_word - start_word) / sizeof(uint32_t));
		if (!window(fmt::format("gx-five-target-gs-mesh-{:02d}-vertices-before.bin", id), mesh,
		            start_word, vertex_words)) {
			complete_vertices = false;
			continue;
		}
		if (vertex_ids) {
			const auto bytes = std::as_bytes(vertex_words).subspan(start - start_word);
			for (uint32_t i = 0; i < vertices; ++i) {
				uint16_t index;
				std::memcpy(&index, bytes.data() + i * sizeof(index), sizeof(index));
				vertex_ids->push_back(index);
			}
		}
	}
	return complete_vertices;
}

void CaptureFiveTargetGeometryResources(DrawCapture& capture, const NeoGraphics::FirstDraw& draw,
                                        std::span<const PriorWrite> earlier, FiveTargetProfiles profile,
                                        std::span<const uint32_t> packed, std::span<const uint32_t> clusters_from_list,
                                        std::span<const uint32_t> draw_constants, TextureCaptureBudget& budget) {
	const bool live_pair = profile.skinned;
	const bool capture_palette = live_pair || profile.direct_palette;
	constexpr auto GsUser = Pm4::SPI_SHADER_USER_DATA_GS_0;
	const auto local = UserPointer(draw, GsUser + 4u);
	const auto scene = UserPointer(draw, GsUser + 2u);
	const auto read = [&](std::string_view name, uint64_t address, auto& words) {
		return ReadFiveTargetInput(capture, name, address, std::as_writable_bytes(std::span(words)), earlier);
	};
	const auto descriptor = [&](uint64_t root, std::string_view role, uint32_t slot) {
		ShaderBufferResource buffer {};
		if (!read(fmt::format("gx-five-target-gs-{}-{:04x}-vsharp.bin", role, slot),
		          AddOffset(root, slot), buffer.fields)) {
			return ShaderBufferResource {};
		}
		return buffer;
	};
	const auto window = [&](std::string_view name, const ShaderBufferResource& buffer, uint64_t offset,
	                        auto words) {
		return ReadFiveTargetBuffer(capture, name, buffer, offset, std::as_writable_bytes(words), earlier);
	};

	const auto base = profile.indirect ? ShaderBufferResource {} : descriptor(local, "local", 0x00u);
	const auto object = descriptor(local, "local", 0x10u);
	const auto mesh = descriptor(local, "local", live_pair ? 0x30u : 0x20u);
	const auto scale_slot = live_pair ? 0x50u : 0x30u;
	const auto model_slot = live_pair ? 0x60u : 0x40u;
	const auto scale = descriptor(local, "local", scale_slot);
	const auto model = descriptor(local, "local", model_slot);
	std::array<uint32_t, 2> pair {};
	std::array<uint32_t, 1> entity {};
	std::array<uint32_t, 1> flag {};
	std::array<uint32_t, 32> matrices {};
	std::array<uint32_t, 2> palette_bases {};
	const bool have_palette_bases = !profile.indirect &&
	    window("gx-five-target-gs-local-0000-0030-before.bin", base, 0x30u, std::span(palette_bases));
	const bool have_previous = !profile.indirect &&
	    window("gx-five-target-gs-local-0000-0058-before.bin", base, 0x58u, std::span(flag));
	const bool previous = have_previous && (flag[0] & 1u) != 0;
	const bool have_entity = window("gx-five-target-gs-local-0010-0014-before.bin",
	                                object, 0x14u, std::span(entity));
	window(fmt::format("gx-five-target-gs-local-{:04x}-0044-before.bin", scale_slot), scale, 0x44u,
	       std::span(pair));
	window(fmt::format("gx-five-target-gs-local-{:04x}-before.bin", model_slot), model, 0u, std::span(matrices));
	if (read("gx-five-target-gs-frame-pointer.bin", AddOffset(local, live_pair ? 0x70u : 0x50u), pair)) {
		read("gx-five-target-gs-frame-0160-before.bin",
		     AddOffset(NeoPm4::DecodeAddress(pair[0], pair[1]), 0x160u), matrices);
	}
	ShaderBufferResource alternate_pose {}, primary_pose {};
	std::array<uint32_t, 0x4cu / 4u> pose {};
	bool have_pose = false;
	if (live_pair) {
		alternate_pose = descriptor(local, "alternate-pose", 0x20u);
		primary_pose = descriptor(local, "primary-pose", 0x40u);
		if (read("gx-five-target-gs-aux-pose-pointer.bin", AddOffset(local, 0x78u), pair)) {
			have_pose = read("gx-five-target-gs-aux-pose-before.bin", NeoPm4::DecodeAddress(pair[0], pair[1]), pose);
		}
	}

	// Both geometry programs read material and entity selectors independently of the pixel stage.
	const auto palette = profile.indirect ? ShaderBufferResource {} : descriptor(scene, "joint-table", 0x50u);
	const auto uv = descriptor(scene, "uv-table", 0x300u);
	const auto material = descriptor(scene, "scene", 0x560u);
	const auto records = descriptor(scene, "scene", 0x590u);
	if (const auto material_offset = draw.shader.Value(GsUser + 11u)) {
		std::array<uint32_t, 1> index {};
		const auto field = profile.ps2d3f ? 4u : 8u;
		const auto name = fmt::format("gx-five-target-gs-material-{:04x}", field);
		if (window(name + "-index-before.bin", material, uint64_t {*material_offset} + field, std::span(index))) {
			const auto textures = descriptor(UserPointer(draw, GsUser), "global", 0x10u);
			ShaderTextureResource texture {};
			if (window(name + "-tsharp.bin", textures, uint64_t {index[0]} * 32u,
			           std::span(texture.fields)) && (capture_palette || profile.indirect)) {
				constexpr std::array LinearMaterialControls {0x80000facu, 0u, 0x00700000u, 0u, 0u};
				// Width occupies word 1 bits 30..31 and word 2 bits 0..11.
				if ((texture.fields[1] & ~0xc00000ffu) == 0x08200000u && (texture.fields[2] & ~0xfffu) == 0u &&
				    std::ranges::equal(std::span(texture.fields).subspan(3), LinearMaterialControls)) {
					const auto address = texture.Base40();
					const auto width = uint32_t {texture.Width5()} + 1u;
					TileSizeAlign size {};
					TileGetTextureSize(texture.Format(), width, 1u, 1u, texture.TileMode(), &size, nullptr, nullptr);
					if (address != 0u && size.align == 256u && address % size.align == 0u &&
					    size.size != 0u && size.size <= MaxFileBytes) {
						std::vector<std::byte> storage(size.size);
						ReadFiveTargetInput(capture, name + "-before.storage.bin",
						                    address, storage, earlier);
					} else if (profile.direct_palette) {
						capture.Manifest().Printf("Five-target GS linear material backing is unavailable\n");
					}
				} else if (profile.direct_palette) {
					capture.Manifest().Printf("Five-target GS material T# differs from the measured 1D layout\n");
				}
			}
		}
	}
	if (have_entity && window("gx-five-target-gs-scene-0590-row-before.bin", records,
	                          uint64_t {entity[0]} * 48u, std::span(pair))) {
		const auto fallback = descriptor(scene, "scene", 0x490u);
		window("gx-five-target-gs-scene-0490-selector-before.bin", fallback,
		       uint64_t {pair[0] & 0xffffu} * 8u, std::span(flag));
		if (!profile.ps2d3f && (profile.indirect || profile.direct_palette) && draw_constants.size() > 2u) {
			const auto layer = std::bit_cast<float>(draw_constants[2]);
			if (std::isfinite(layer) && layer >= 0.0f && layer < 0x1p31f) {
				const auto offset = uint64_t {pair[1] >> 16u} * 96u + uint64_t {static_cast<uint32_t>(layer)} * 12u;
				std::array<uint32_t, 3> coeffs {};
				window("gx-five-target-gs-scene-0300-selected-before.bin", uv, offset, std::span(coeffs));
				window("gx-five-target-gs-scene-0300-selected-plus30-before.bin", uv, offset + 48u, std::span(coeffs));
			}
		}
	}
	if (profile.psffd6 && have_entity) {
		const auto selector_view = descriptor(scene, "scene", 0x40u);
		std::array<uint32_t, 1> row {}, selector {}, image {};
		if (window("gx-world-gs-entity-002c-before.bin", records, uint64_t {entity[0]} * 48u + 0x2cu,
		           std::span(row)) &&
		    window("gx-world-gs-secondary-selector-before.bin", selector_view, uint64_t {row[0] >> 16u} * 8u,
		           std::span(selector)) &&
		    std::bit_cast<float>(selector[0]) >= 0.0f) {
			const auto global = UserPointer(draw, GsUser);
			const auto samplers = descriptor(global, "global", 0u);
			std::array<uint32_t, 4> sampler {};
			window("gx-world-gs-sampler-0410-before.bin", samplers, 0x410u, std::span(sampler));
			if (const auto material_offset = draw.shader.Value(GsUser + 11u);
			    material_offset && window("gx-world-gs-secondary-index-before.bin", material,
			                              uint64_t {*material_offset} + 0xcu, std::span(image))) {
				const auto textures = descriptor(global, "global", 0x10u);
				ShaderTextureResource texture {};
				if (window("gx-world-gs-secondary-tsharp.bin", textures, uint64_t {image[0]} * 32u,
				           std::span(texture.fields))) {
					CaptureFiveTargetTextureBacking(capture, "gx-world-gs-secondary", texture, earlier, budget, true);
				}
			}
		}
	}

	std::vector<uint16_t> vertex_ids;
	const bool native_mesh = profile.direct_palette || (profile.indirect && (profile.new_pixel || profile.ps2d3f));
	const auto mesh_limit = profile.ps2d3f ? 0x20000u : MaxFileBytes;
	if (native_mesh && mesh.Stride() == 1u && mesh.GetSize() <= mesh_limit) {
		std::vector<std::byte> bytes(mesh.GetSize());
		ReadFiveTargetBuffer(capture, "gx-five-target-gs-mesh-before.storage.bin", mesh, 0u, bytes, earlier,
		                     mesh_limit);
	}
	const bool complete_vertices =
	    CaptureFiveTargetMesh(capture, draw, mesh, clusters_from_list, capture_palette ? &vertex_ids : nullptr, window);
	if (!capture_palette) {
		return;
	}
	if (!complete_vertices || packed.size_bytes() < 0x80u || (live_pair && packed[8] != 0x0024008cu)) {
		capture.Manifest().Printf("Five-target skin windows need complete cluster indices and the checked joint stream\n");
		return;
	}
	const auto deduplicate = [](auto& values) {
		std::ranges::sort(values);
		values.erase(std::ranges::unique(values).begin(), values.end());
	};
	deduplicate(vertex_ids);
	std::vector<uint32_t> joints;
	std::vector<uint64_t> pose_rows;
	const auto packed_bytes = std::as_bytes(packed);
	const auto stream_offset = [](uint32_t header, uint16_t index) {
		return uint64_t {(header >> 7u) & ~3u} + uint64_t {index} * ((header >> 3u) & 60u);
	};
	const bool byte_joints = profile.direct_palette && (packed[8] & 0xfu) == 5u;
	const size_t joint_bytes = byte_joints ? 4u : 16u;
	for (const auto index: vertex_ids) {
		const auto offset = stream_offset(packed[8], index);
		std::array<uint32_t, 4> record {};
		if (offset > packed_bytes.size() || joint_bytes > packed_bytes.size() - offset) {
			capture.Manifest().Printf("Five-target vertex %u has no checked packed joint record\n", index);
			return;
		}
		if (profile.direct_palette) {
			const auto weight_offset = stream_offset(packed[6], index);
			if (weight_offset > packed_bytes.size() || 4u > packed_bytes.size() - weight_offset) {
				capture.Manifest().Printf("Five-target vertex %u has no checked packed joint weights\n", index);
				return;
			}
			if (byte_joints) {
				std::ranges::transform(packed_bytes.subspan(offset, 4u), record.begin(), std::to_integer<uint32_t>);
			} else {
				std::memcpy(record.data(), packed_bytes.data() + offset, sizeof(record));
			}
			// The first joint is read unconditionally. Each other joint is gated by its UNORM weight.
			for (size_t lane = 0; lane < record.size(); ++lane) {
				if (lane == 0u || packed_bytes[weight_offset + lane] != std::byte {0}) {
					joints.push_back(record[lane] & 0xfffu);
				}
			}
			continue;
		}
		std::memcpy(record.data(), packed_bytes.data() + offset, sizeof(record));
		for (const auto value: record) {
			joints.push_back(value & 0xfffu);
		}
		if (!have_pose || pose[0] == UINT32_MAX || pose[16] != 0u ||
		    (record[3] >> 20u) != 0xb21u) {
			continue;
		}
		for (const auto value: std::span(record).first<3>()) {
			if (const auto one_based = value >> 20u; one_based != 0u) {
				const auto relative = one_based - 1u;
				pose_rows.push_back(uint64_t {pose[0]} + relative);
				pose_rows.push_back(uint64_t {pose[0]} + pose[8] + (relative >> 4u));
			}
		}
	}
	deduplicate(joints);
	deduplicate(pose_rows);
	constexpr size_t MaxJointRows = 128u;
	const auto max_palette_rows = profile.direct_palette ? size_t {1024} : MaxJointRows;
	if (have_palette_bases && (have_previous || profile.direct_palette) && palette.Stride() == 48u &&
	    joints.size() <= max_palette_rows) {
		for (uint32_t which = 0; which <= unsigned(previous); ++which) {
			for (const auto joint: joints) {
				const uint64_t row = uint64_t {palette_bases[which]} + joint;
				std::array<uint32_t, 12> matrix {};
				window(fmt::format("gx-five-target-gs-palette-{}-{:05x}-before.bin",
				                   which == 0 ? "current" : "previous", row),
				       palette, row * 48u, std::span(matrix));
			}
		}
	} else if (profile.direct_palette) {
		capture.Manifest().Printf("Five-target palette capture lacks checked controls or exceeds its row limit\n");
	}
	// The measured primary and alternate views alias; merge only consecutive rows.
	if (pose_rows.empty() || pose_rows.size() > MaxJointRows || primary_pose.Stride() != 16u ||
	    !std::ranges::equal(primary_pose.fields, alternate_pose.fields)) {
		return;
	}
	for (size_t first = 0; first < pose_rows.size();) {
		auto end = first + 1u;
		while (end < pose_rows.size() && pose_rows[end] == pose_rows[end - 1u] + 1u) {
			++end;
		}
		std::array<std::byte, MaxJointRows * 16u> bytes {};
		window(fmt::format("gx-five-target-gs-aliased-pose-{:04x}-before.bin", pose_rows[first]),
		       primary_pose, pose_rows[first] * 16u, std::span(bytes).first((end - first) * 16u));
		first = end;
	}
}

void CapturePaletteColorPixelResources(DrawCapture& capture, const NeoGraphics::FirstDraw& draw,
                                       std::span<const PriorWrite> earlier, TextureCaptureBudget& budget,
                                       FiveTargetPixelArrays arrays) {
	constexpr auto Ps = Pm4::SPI_SHADER_USER_DATA_PS_0;
	const auto global = UserPointer(draw, Ps);
	const auto scene = UserPointer(draw, Ps + 2u);
	const auto local = UserPointer(draw, Ps + 4u);
	const auto read = [&](std::string_view name, uint64_t address, auto& data) {
		return ReadFiveTargetInput(capture, name, address, std::as_writable_bytes(std::span(data)), earlier);
	};
	const auto view = [&](std::string_view role, uint64_t root, uint32_t offset) {
		ShaderBufferResource descriptor {};
		if (!read(fmt::format("gx-5c68-{}-{:04x}-vsharp.bin", role, offset), AddOffset(root, offset),
		          descriptor.fields)) {
			return ShaderBufferResource {};
		}
		return descriptor;
	};
	const auto window = [&](std::string_view name, const ShaderBufferResource& descriptor, uint64_t offset,
	                        auto& data) {
		return ReadFiveTargetBuffer(capture, name, descriptor, offset, std::as_writable_bytes(std::span(data)),
		                            earlier);
	};
	using Window = std::pair<uint32_t, uint32_t>;
	const auto windows = [&](std::string_view role, const ShaderBufferResource& descriptor,
	                         std::span<const Window> ranges) {
		std::array<std::byte, 0x64> bytes {};
		for (const auto [offset, size]: ranges) {
			ReadFiveTargetBuffer(capture, fmt::format("gx-5c68-{}-{:04x}-before.bin", role, offset),
			                     descriptor, offset, std::span(bytes).first(size), earlier);
		}
	};
	const auto scalars = view("local", local, 0x10u);
	constexpr std::array scalar_windows {Window {0u, 4u}, Window {0xcu, 4u}, Window {0x14u, 4u}};
	windows("local-0010", scalars, scalar_windows);
	const auto scale = view("local", local, 0x30u);
	constexpr std::array scale_windows {Window {0x10u, 0x24u}, Window {0x44u, 0x10u}};
	windows("local-0030", scale, scale_windows);
	std::array<uint32_t, 2> frame {};
	if (read("gx-5c68-frame-pointer.bin", AddOffset(local, 0x50u), frame) && frame[1] <= 0xffffu) {
		std::array<uint32_t, 2> constants {};
		read("gx-5c68-frame-00c0-before.bin", AddOffset(NeoPm4::DecodeAddress(frame[0], frame[1]), 0xc0u),
		     constants);
	}

	const auto state = view("scene", scene, 0x320u);
	constexpr std::array state_windows {Window {0xe8u, 4u}, Window {0x160u, 4u}, Window {0x180u, 32u},
	                                   Window {0x1f8u, 4u}, Window {0x218u, 16u}, Window {0x2fcu, 0x64u}};
	windows("scene-0320", state, state_windows);
	const auto lighting = view("scene", scene, 0x370u);
	constexpr std::array lighting_windows {Window {0x130u, 0x18u}, Window {0x5f0u, 4u},
	                                      Window {0x620u, 4u}, Window {0x6c0u, 8u}};
	windows("scene-0370", lighting, lighting_windows);
	for (const auto offset: {0x670u, 0xa90u, 0xad0u, 0xdf0u}) {
		ShaderTextureResource texture {};
		const auto role = fmt::format("gx-5c68-scene-{:04x}", offset);
		if (read(role + "-tsharp.bin", AddOffset(scene, offset), texture.fields) &&
		    (offset != 0xdf0u || arrays.mask)) {
			CaptureFiveTargetTextureBacking(capture, role, texture, earlier, budget);
		}
	}
	const auto samplers = view("global", global, 0u);
	if (samplers.Stride() == 16u) {
		for (const auto slot: {0x40u, 0x42u, 0x43u, 0x4bu, 0x52u}) {
			std::array<uint32_t, 4> sampler {};
			if (slot < samplers.NumRecords()) {
				window(fmt::format("gx-5c68-sampler-{:04x}-before.bin", slot), samplers, slot * 16u, sampler);
			}
		}
	}
	const auto materials = view("scene", scene, 0x560u);
	const auto textures = view("global", global, 0x10u);
	const auto material = draw.shader.Value(Ps + 11u);
	std::array<uint32_t, 6> slots {};
	if (!material || materials.Stride() != 1u || materials.fields[3] != 0x30005004u ||
	    !window("gx-5c68-material-row-before.bin", materials, *material, slots) ||
	    textures.Stride() != 32u || textures.fields[3] != 0x5204u) {
		return;
	}
	for (const auto offset: {0u, 4u, 0xcu, 0x10u, 0x14u}) {
		const auto slot = slots[offset / 4u];
		ShaderTextureResource texture {};
		const auto role = fmt::format("gx-5c68-material-{:04x}-slot-{:05x}", offset, slot);
		if (slot < textures.NumRecords() &&
		    window(role + "-tsharp.bin", textures, uint64_t {slot} * 32u, texture.fields) &&
		    (offset != 0xcu || arrays.material)) {
			CaptureFiveTargetTextureBacking(capture, role, texture, earlier, budget, true);
		}
	}
}

void CaptureFiveTargetDepthResources(DrawCapture& capture, const NeoGraphics::FirstDraw& draw,
                                     uint64_t gs_hash, uint64_t ps_hash,
                                     std::span<const PriorWrite> earlier, TextureCaptureBudget& budget,
	                                     std::span<const uint32_t> clusters_from_list = {}, bool direct_palette = false) {
	const bool archived_pair = gs_hash == 0xaf1ac0519108175aull && ps_hash == 0x317a8fb83ac12c49ull &&
	                           draw.vertex_count == 39u;
	const bool live_pair = gs_hash == 0xb39ef5d1c4fc4b24ull && ps_hash == 0x3a0bef9f8b7854b2ull &&
	                       draw.vertex_count == 14u;
	const bool indirect = !clusters_from_list.empty();
	const bool ps2d3f = ps_hash == 0x2d3f6d3f7dd75b0aull;
	const bool psffd6 = ps_hash == 0xffd6220c2f6cc3f8ull;
	const bool six_targets = ps_hash == 0x3590e9cae3667829ull || psffd6;
	const bool ps81d2 = ps_hash == 0x81d2bc6af84295e6ull;
	const bool ps_e27b = ps_hash == 0xe27bcc1c18ec99acull;
	const bool palette_color = ps_hash == NeoWorldMrt::PaletteColorDiagnosticPsHash &&
	    ((direct_palette && gs_hash == NeoWorldMrt::PaletteColorDiagnosticGsHash) ||
	     (indirect && gs_hash == IndirectPaletteColorGeometry));
	const FiveTargetProfiles profile {live_pair, indirect,
	                                  six_targets || live_pair || ps81d2 || palette_color || ps_e27b || ps_hash == 0x8403aafa7d30950dull,
	                                  six_targets, direct_palette, ps81d2, psffd6, ps2d3f, ps_e27b};
	constexpr uint64_t GuestAddressLimit = uint64_t {1} << 48u;
	auto& manifest = capture.Manifest();
	manifest.Printf(indirect ? "%s-target indirect draw. Resource bytes are from the completed cull checkpoint.\n"
	                         : "%s-target depth draw. Captured bytes precede this submission. "
	                           "Recognized earlier writes may be incomplete.\n",
	                six_targets ? "Six" : "Five");
	CaptureMrtResources(capture, draw, earlier, false);
	CaptureStencilPointTargets(capture, draw, earlier, false);
	if (!archived_pair && !live_pair && !indirect && !direct_palette) {
		manifest.Printf("Five-target shader hashes differ from the measured pairs. Capturing opaque root prefixes.\n");
		for (const auto slot: {0u, 2u, 4u, 6u}) {
			CaptureMrtPrefix(capture, fmt::format("gx-five-target-shared-user-{:02x}", slot),
			                 SharedPointUserPointer(draw, slot), 256u, earlier);
		}
		return;
	}
	FiveTargetPixelArrays arrays;
	std::array<uint32_t, 0x1ec / 4u> constants {};
	std::span<const uint32_t> draw_constants;
	std::array<uint32_t, 2> pointer {};
	if (ReadFiveTargetInput(capture, "gx-five-target-shared-user-06-before.prefix.bin",
	                        SharedPointUserPointer(draw, 6u), std::as_writable_bytes(std::span(pointer)), earlier)) {
		const auto bytes = ps2d3f ? 0x1ecu :
		                   psffd6 ? 0x14cu : six_targets ? 0x11cu : ps81d2 ? 0x10cu : profile.new_pixel ? 0xfcu : 0x14cu;
		const auto words = std::span(constants).first(bytes / 4u);
		if (ReadFiveTargetInput(capture, "gx-five-target-shared-user-06-constants-before.prefix.bin",
		                        NeoPm4::DecodeAddress(pointer[0], pointer[1]),
		                        std::as_writable_bytes(words), earlier)) {
			draw_constants = words;
			if (live_pair || indirect || direct_palette) {
				constexpr uint32_t TwentyFour = 0x41c00000u;
				const auto scale = ps2d3f ? 0x158u : six_targets && !psffd6 ? 0xd8u :
				                   ps81d2 ? 0xc8u : profile.new_pixel && !psffd6 ? 0xb8u : 0x108u;
				const auto weight = scale + 0x10u;
				arrays.material = constants[scale / 4u] != TwentyFour || constants[scale / 4u + 1u] != TwentyFour;
				arrays.mask = arrays.material && (constants[weight / 4u] & 0x7fffffffu) != 0u;
				if (ps2d3f) {
					arrays.second_material = constants[0x1a8u / 4u] != TwentyFour ||
					                         constants[0x1acu / 4u] != TwentyFour;
					arrays.second_mask = arrays.second_material && (constants[0x1b8u / 4u] & 0x7fffffffu) != 0u;
				}
			}
		}
	}
	if (palette_color) {
		CapturePaletteColorPixelResources(capture, draw, earlier, budget, arrays);
	} else {
		CaptureFiveTargetPixelResources(capture, draw, earlier, profile, arrays, budget, draw_constants);
	}
	std::vector<uint32_t> packed;
	const auto low = draw.shader.Value(Pm4::SPI_SHADER_USER_DATA_GS_0 + 8u);
	const auto high = draw.shader.Value(Pm4::SPI_SHADER_USER_DATA_GS_0 + 9u);
	if (!low || !high) {
		manifest.Printf("Five-target GS packed stream words are absent\n");
	} else {
		const auto base = (NeoPm4::DecodeAddress(*low, *high) << 4u) & (GuestAddressLimit - 1u);
		const auto bytes = uint64_t {*high >> 12u} << 4u;
		const bool measured_packed_stream = gs_hash == 0x85419e1f6c0ee832ull &&
		                                    ps_hash == 0x8403aafa7d30950dull && bytes == 0x4fe00u;
		const size_t max_packed_bytes = ps2d3f ? 0x90000u :
		                                measured_packed_stream ? 0x4fe00u : 256u * 1024u;
		manifest.Printf("Five-target GS packed stream words %08x %08x VA 0x%" PRIx64 " bytes %" PRIu64 "\n",
		                *low, *high, base, bytes);
		if (bytes > max_packed_bytes) {
			manifest.Printf("Five-target GS packed stream exceeds capture limit of %zu bytes\n", max_packed_bytes);
		} else if (live_pair || indirect || direct_palette) {
			packed.resize(bytes / sizeof(uint32_t));
			if (!ReadFiveTargetInput(capture, "gx-five-target-gs-packed-stream-before.storage.bin", base,
			                         std::as_writable_bytes(std::span(packed)), earlier, max_packed_bytes)) {
				packed.clear();
			}
		} else {
			CaptureImageLoadBacking(capture, "gx-five-target-gs-packed-stream", base, bytes, earlier,
			                          max_packed_bytes);
		}
	}
	CaptureFiveTargetGeometryResources(capture, draw, earlier, profile, packed, clusters_from_list, draw_constants, budget);
}

enum class ExtendedWorldProfile { D851, Ps129b, Ps4a9b };

void CaptureExtendedWorldResources(DrawCapture& capture, const NeoGraphics::FirstDraw& draw,
                                   std::span<const PriorWrite> earlier, TextureCaptureBudget& budget,
                                   std::span<const uint32_t> list, ExtendedWorldProfile profile) {
	const bool d851 = profile == ExtendedWorldProfile::D851;
	const bool ps4a9b = profile == ExtendedWorldProfile::Ps4a9b;
	const auto read = [&](std::string_view name, uint64_t address, auto words) {
		return ReadFiveTargetInput(capture, name, address, std::as_writable_bytes(words), earlier);
	};
	const auto window = [&](std::string_view name, const ShaderBufferResource& view, uint64_t offset,
	                        auto words) {
		return ReadFiveTargetBuffer(capture, name, view, offset, std::as_writable_bytes(words), earlier);
	};
	const auto descriptor = [&](std::string_view name, uint64_t root, uint32_t offset) {
		ShaderBufferResource view {};
		if (!read(name, AddOffset(root, offset), std::span(view.fields))) {
			return ShaderBufferResource {};
		}
		return view;
	};
	const auto pointer = [&](std::string_view name, uint64_t address) {
		std::array<uint32_t, 2> words {};
		return read(name, address, std::span(words)) ? NeoPm4::DecodeAddress(words[0], words[1]) : 0u;
	};
	const auto view_window = [&](std::string_view role, const ShaderBufferResource& view, uint32_t offset,
	                             size_t count) {
		std::array<uint32_t, 16> bytes {};
		return window(fmt::format("gx-world-{}-{:04x}-before.bin", role, offset), view, offset,
		              std::span(bytes).first(count));
	};
	const auto global = SharedPointUserPointer(draw, 0u);
	const auto scene = SharedPointUserPointer(draw, 2u);
	const auto frame = SharedPointUserPointer(draw, 4u);
	const auto draw_root = SharedPointUserPointer(draw, 6u);
	std::array<uint32_t, 0xeb0u / 4u> scene_words {};
	std::array<uint32_t, 0x68u / 4u> frame_words {};
	read("gx-world-scene-before.prefix.bin", scene, std::span(scene_words));
	read("gx-world-frame-before.prefix.bin", frame, std::span(frame_words));
	const auto draws = pointer("gx-world-draw-pointer.bin", draw_root);
	std::array<uint32_t, 0x16cu / 4u> constants {};
	const auto draw_bytes = ps4a9b ? 0x11cu : d851 ? 0x16cu : 0x15cu;
	const bool have_draw = read("gx-world-draw-constants-before.bin", draws,
	                            std::span(constants).first(draw_bytes / 4u));
	const auto images = descriptor("gx-world-global-0010-vsharp.bin", global, 0x10u);
	const auto samplers = descriptor("gx-world-global-0000-vsharp.bin", global, 0u);
	for (const auto slot : {0x42u, 0x43u, 0x4bu, 0x52u}) {
		view_window("samplers", samplers, slot * 16u, 4u);
	}
	const auto state = descriptor("gx-world-scene-0320-vsharp.bin", scene, 0x320u);
	for (const auto [offset, count] : std::array {std::pair {0x94u, 12u}, std::pair {0xe8u, 1u},
	          std::pair {0x1d4u, 2u}, std::pair {0x1f8u, 1u}, std::pair {0x218u, 1u}, std::pair {0x224u, 1u}}) {
		view_window("state", state, offset, count);
	}
	if (d851) view_window("state", state, 0x3c4u, 1u);
	std::array<uint32_t, 1> shadow {}, decal_count {};
	const bool have_shadow = window("gx-world-state-0214-before.bin", state, 0x214u, std::span(shadow));
	const bool have_decal_count = !ps4a9b &&
	    window("gx-world-state-022c-before.bin", state, 0x22cu, std::span(decal_count));
	const auto lighting = descriptor("gx-world-scene-0370-vsharp.bin", scene, 0x370u);
	for (const auto [offset, count] : std::array {std::pair {0x130u, 6u}, std::pair {0x5f0u, 1u},
	          std::pair {0x620u, 1u}}) {
		view_window("lighting", lighting, offset, count);
	}
	if (ps4a9b) {
		const auto dither = descriptor("gx-world-frame-0000-vsharp.bin", frame, 0u);
		view_window("dither", dither, 0x20u, 1u);
		view_window("lighting", lighting, 0x6c0u, 2u);
	} else {
		const auto mode = descriptor("gx-world-scene-0290-vsharp.bin", scene, 0x290u);
		view_window("mode", mode, 4u, 1u);
		view_window("lighting", lighting, 0x628u, 1u);
	}
	const auto scalar = descriptor("gx-world-frame-0010-vsharp.bin", frame, 0x10u);
	for (const auto offset : {0u, 0xcu, 0x14u}) view_window("scalar", scalar, offset, 1u);
	const auto scale = descriptor("gx-world-frame-0040-vsharp.bin", frame, 0x40u);
	for (const auto [offset, count] : std::array {std::pair {0x10u, 8u}, std::pair {0x30u, 1u},
	          std::pair {0x44u, 4u}}) {
		view_window("scale", scale, offset, count);
	}
	const auto matrices = pointer("gx-world-frame-0060-pointer.bin", AddOffset(frame, 0x60u));
	std::array<uint32_t, 32> transform {};
	read("gx-world-frame-matrix-00c0-before.bin", AddOffset(matrices, 0xc0u), std::span(transform).first<8>());
	read("gx-world-frame-matrix-0160-before.bin", AddOffset(matrices, 0x160u), std::span(transform));
	window("gx-world-model-before.bin", scale, 0u, std::span(transform));

	const auto scales = (ps4a9b ? 0xd8u : d851 ? 0x128u : 0x118u) / 4u;
	const bool sample_array = have_draw && (constants[scales] != 0x41c00000u || constants[scales + 1u] != 0x41c00000u);
	const auto gradient = (ps4a9b ? 0xe8u : d851 ? 0x138u : 0x128u) / 4u;
	const bool sample_gradient = sample_array && (constants[gradient] & 0x7fffffffu) != 0u;
	capture.Manifest().Printf("World material array scales %08x %08x, gradient weight %08x, shadow selector %08x\n",
	                          constants[scales], constants[scales + 1u], constants[gradient], shadow[0]);
	for (const auto offset : {0x670u, 0xb70u, 0xdf0u, 0xe70u, 0xe90u}) {
		if (offset == 0xb70u && profile != ExtendedWorldProfile::Ps129b) continue;
		ShaderTextureResource texture {};
		const auto role = fmt::format("gx-world-scene-{:04x}", offset);
		if (read(role + "-tsharp.bin", AddOffset(scene, offset), std::span(texture.fields)) &&
		    (offset == 0x670u || offset == 0xb70u || (offset == 0xdf0u && sample_gradient) ||
		     (have_shadow && offset == ((shadow[0] & 1u) != 0u ? 0xe70u : 0xe90u)))) {
			CaptureFiveTargetTextureBacking(capture, role, texture, earlier, budget);
		}
	}
	const auto capture_slot = [&](const std::string& role, uint32_t slot) {
		ShaderTextureResource texture {};
		if (images.Stride() != sizeof(texture.fields) || slot >= images.NumRecords() ||
		    !window(role + "-tsharp.bin", images, uint64_t {slot} * sizeof(texture.fields), std::span(texture.fields))) {
			return;
		}
		constexpr std::array LinearAtlasControls {0x80000facu, 0u, 0x00700000u, 0u, 0u};
		if ((texture.fields[1] & ~0xc00000ffu) == 0x08200000u && (texture.fields[2] & ~0xfffu) == 0u &&
		    std::ranges::equal(std::span(texture.fields).subspan(3), LinearAtlasControls)) {
			TileSizeAlign layout {};
			TileGetTextureSize(texture.Format(), uint32_t {texture.Width5()} + 1u, 1u, 1u, texture.TileMode(),
			                   &layout, nullptr, nullptr);
			if (layout.align == 256u && texture.Base40() % layout.align == 0u &&
			    layout.size != 0u && layout.size <= MaxFileBytes) {
				std::vector<std::byte> bytes(layout.size);
				ReadFiveTargetInput(capture, role + "-before.storage.bin", texture.Base40(), bytes, earlier);
			}
		} else {
			CaptureFiveTargetTextureBacking(capture, role, texture, earlier, budget, true);
		}
	};
	const auto materials = descriptor("gx-world-scene-0560-vsharp.bin", scene, 0x560u);
	if (const auto material = draw.shader.Value(Pm4::SPI_SHADER_USER_DATA_PS_0 + 11u)) {
		for (const auto offset : {0u, 4u, 8u, 0xcu, 0x10u, 0x14u, 0x18u}) {
			if ((offset == 0xcu && !sample_array) || (offset == 0x18u && ps4a9b)) continue;
			std::array<uint32_t, 1> slot {};
			const auto role = fmt::format("gx-world-material-{:04x}", offset);
			if (window(role + "-index-before.bin", materials, uint64_t {*material} + offset, std::span(slot))) {
				capture_slot(role, slot[0]);
			}
		}
	}

	const auto records = descriptor("gx-world-frame-0030-vsharp.bin", frame, 0x30u);
	const auto decals = ps4a9b ? ShaderBufferResource {} : descriptor("gx-world-scene-03a0-vsharp.bin", scene, 0x3a0u);
	const auto fallback = ps4a9b ? ShaderBufferResource {} : descriptor("gx-world-scene-0410-vsharp.bin", scene, 0x410u);
	std::vector<uint32_t> clusters, rows;
	for (const auto entry : list) {
		clusters.push_back(entry & 0xffffu);
		rows.push_back(entry >> 16u);
	}
	for (auto* ids : {&clusters, &rows}) {
		std::ranges::sort(*ids);
		ids->erase(std::ranges::unique(*ids).begin(), ids->end());
	}
	if (records.Stride() == 128u) {
		for (const auto row : rows) {
			std::array<uint32_t, 32> record {};
			const auto role = fmt::format("gx-world-frame-0030-row-{:04x}", row);
			if (row >= records.NumRecords() ||
			    !window(role + "-before.bin", records, uint64_t {row} * 128u, std::span(record)) || ps4a9b) continue;
			const auto flags = record[0x74u / 4u];
			const auto index = flags & ~0x8000u;
			if (have_decal_count && flags <= 0x7fffffffu && (flags & 0x8000u) != 0u &&
			    index < decal_count[0] && index < decals.NumRecords() && decals.Stride() >= 16u) {
				std::array<uint32_t, 4> decal {};
				if (window(role + "-decal-before.bin", decals, uint64_t {index} * decals.Stride(), std::span(decal))) {
					capture_slot(role + "-decal-color", decal[2]);
					capture_slot(role + "-decal-mask", decal[3]);
				}
			} else if (const auto fallback_index = flags & 0xffffu;
			           fallback_index < 384u && fallback_index < fallback.NumRecords() && fallback.Stride() >= 16u) {
				std::array<uint32_t, 4> values {};
				window(role + "-fallback-before.bin", fallback, uint64_t {fallback_index} * fallback.Stride(),
				       std::span(values));
			}
		}
	}
	const auto mesh = descriptor("gx-world-frame-0020-mesh-vsharp.bin", frame, 0x20u);
	if (mesh.Stride() == 1u) {
		if (mesh.GetSize() <= MaxFileBytes) {
			std::vector<std::byte> bytes(mesh.GetSize());
			ReadFiveTargetBuffer(capture, "gx-world-gs-mesh-before.storage.bin", mesh, 0u, bytes, earlier);
		}
		CaptureFiveTargetMesh(capture, draw, mesh, clusters, nullptr, window);
	}
	const auto low = draw.shader.Value(Pm4::SPI_SHADER_USER_DATA_GS_0 + 8u);
	const auto high = draw.shader.Value(Pm4::SPI_SHADER_USER_DATA_GS_0 + 9u);
	if (low && high) {
		constexpr uint64_t AddressMask = (uint64_t {1} << 48u) - 1u;
		constexpr size_t MaxPackedBytes = 256u * 1024u;
		const auto base = (NeoPm4::DecodeAddress(*low, *high) << 4u) & AddressMask;
		const auto bytes = uint64_t {*high >> 12u} << 4u;
		if (bytes != 0u && bytes <= MaxPackedBytes) {
			std::vector<std::byte> packed(static_cast<size_t>(bytes));
			ReadFiveTargetInput(capture, "gx-world-gs-packed-stream-before.storage.bin", base, packed, earlier,
			                    MaxPackedBytes);
		}
	}
	const auto object = descriptor("gx-world-frame-0010-object-vsharp.bin", frame, 0x10u);
	const auto entities = descriptor("gx-world-scene-0590-vsharp.bin", scene, 0x590u);
	const auto uv = descriptor("gx-world-scene-0300-vsharp.bin", scene, 0x300u);
	const auto selectors = descriptor("gx-world-scene-0490-vsharp.bin", scene, 0x490u);
	std::array<uint32_t, 1> entity {}, ignored {};
	std::array<uint32_t, 2> entry {};
	if (window("gx-world-object-0014-before.bin", object, 0x14u, std::span(entity)) &&
	    window("gx-world-entity-row-before.bin", entities, uint64_t {entity[0]} * 48u, std::span(entry))) {
		window("gx-world-entity-fallback-before.bin", selectors, uint64_t {entry[0] & 0xffffu} * 8u,
		       std::span(ignored));
		const auto layer = std::bit_cast<float>(constants[2]);
		if (have_draw && std::isfinite(layer) && layer >= 0.0f && layer < 0x1p31f) {
			const auto offset = uint64_t {entry[1] >> 16u} * 96u + uint64_t {static_cast<uint32_t>(layer)} * 12u;
			std::array<uint32_t, 3> coefficients {};
			window("gx-world-entity-uv-before.bin", uv, offset, std::span(coefficients));
			window("gx-world-entity-uv-plus30-before.bin", uv, offset + 48u, std::span(coefficients));
		}
	}
	CaptureMrtResources(capture, draw, earlier, false);
	CaptureStencilPointTargets(capture, draw, earlier, false);
}

enum class StandaloneWorldCaptureProfile { F7ca, Gs9302, Gs7f03, Gs8661, GsA57e, Gs6dce };

void CaptureStandaloneWorldResources(DrawCapture& capture, const NeoGraphics::FirstDraw& draw,
                              std::span<const PriorWrite> earlier, TextureCaptureBudget& budget,
                              uint32_t points, StandaloneWorldCaptureProfile profile) {
	constexpr auto GsUser = Pm4::SPI_SHADER_USER_DATA_GS_0;
	constexpr auto PsUser = Pm4::SPI_SHADER_USER_DATA_PS_0;
	const auto selector = draw.shader.Value(GsUser + 10u).value_or(UINT32_MAX);
	const bool gs9302 = profile == StandaloneWorldCaptureProfile::Gs9302;
	const bool gs7f03 = profile == StandaloneWorldCaptureProfile::Gs7f03;
	const bool gs8661 = profile == StandaloneWorldCaptureProfile::Gs8661;
	const bool gs6dce = profile == StandaloneWorldCaptureProfile::Gs6dce;
	const bool atlas_pixel = profile == StandaloneWorldCaptureProfile::GsA57e || gs6dce;
	const bool skinned_group = gs9302 || gs7f03 || gs6dce;
	const bool extended_pixel = gs7f03 || gs8661;
	const bool packed_list = gs8661 || (!skinned_group && (NeoWorldMrt::IsF7caGroupedSelector(selector) ||
	                                                     NeoWorldMrt::IsStandaloneDitherZeroOnly(draw)));
	if (points == 0u || points > 128u || (selector != 0u && !packed_list && !skinned_group)) {
		return;
	}
	const auto read = [&](std::string_view role, uint64_t address, auto bytes) {
		return ReadFiveTargetInput(capture, role, address, std::as_writable_bytes(bytes), earlier);
	};
	const auto window = [&](std::string_view role, const ShaderBufferResource& view, uint64_t offset, auto bytes) {
		return ReadFiveTargetBuffer(capture, role, view, offset, std::as_writable_bytes(bytes), earlier);
	};
	const auto descriptor = [&](std::string_view role, uint64_t root, uint32_t offset) {
		ShaderBufferResource view {};
		read(role, AddOffset(root, offset), std::span(view.fields));
		return view;
	};
	const auto snapshot = [&](std::string_view role, const ShaderBufferResource& view, uint64_t offset,
	                          uint64_t size, size_t cap) {
		if (size == 0u || size > cap || offset > view.GetSize() || size > view.GetSize() - offset) {
			capture.Manifest().Printf("%.*s has no bounded V# span\n", static_cast<int>(role.size()), role.data());
			return false;
		}
		std::vector<std::byte> bytes(size);
		return ReadFiveTargetBuffer(capture, role, view, offset, bytes, earlier, cap);
	};
	const auto pointer = [&](std::string_view role, uint64_t address) {
		std::array<uint32_t, 2> words {};
		return read(role, address, std::span(words)) ? NeoPm4::DecodeAddress(words[0], words[1]) : 0u;
	};
	const auto texture_backing = [&](const std::string& role, const ShaderTextureResource& view, bool material) {
		if (view.Type() != Prospero::ImageType::kColor1D) {
			CaptureFiveTargetTextureBacking(capture, role, view, earlier, budget, material);
			return;
		}
		const auto width = uint32_t {view.Width5()} + 1u;
		if (view.Format() != Prospero::BufferFormat::k8_8_8_8Srgb ||
		    view.TileMode() != Prospero::TileMode::kLinear || width > 4096u || view.Height5() != 0u ||
		    view.BaseLevel() != 0u || view.LastLevel() != 0u || view.MaxMip() != 0u ||
		    view.fields[4] != 0u || view.ArrayPitch() != 0u || view.BCSwizzle() != 0u ||
		    view.MsaaDepth() || view.MetaCompress() || view.WriteCompress() || view.MetaAddr() != 0u) {
			capture.Manifest().Printf("%s lacks a checked linear 1D backing\n", role.c_str());
			return;
		}
		TileSizeAlign size {};
		TileGetTextureSize(view.Format(), width, 1u, 1u, view.TileMode(), &size, nullptr, nullptr);
		const auto base = view.Base40();
		if (size.size == 0u || size.size > 0x5000u || size.align == 0u || base == 0u || base % size.align != 0u ||
		    budget.remaining < size.size) {
			return;
		}
		std::vector<std::byte> data(size.size);
		if (ReadFiveTargetInput(capture, role + "-before.storage.bin", base, data, earlier, 0x5000u)) {
			budget.remaining -= size.size;
		}
	};
	const auto texture = [&](const std::string& role, uint64_t address, bool material = false) {
		ShaderTextureResource view {};
		if (read(role + "-tsharp.bin", address, std::span(view.fields))) {
			texture_backing(role, view, material);
		}
	};

	const auto global = SharedPointUserPointer(draw, 0u);
	const auto scene = SharedPointUserPointer(draw, 2u);
	const auto frame = SharedPointUserPointer(draw, 4u);
	const auto draw_root = SharedPointUserPointer(draw, 6u);
	std::array<std::byte, 0x20> global_words {};
	std::array<std::byte, 0xeb0> scene_words {};
	std::array<std::byte, 0xb8> frame_words {};
	read("gx-world-global-before.prefix.bin", global, std::span(global_words));
	read("gx-world-scene-before.prefix.bin", scene, std::span(scene_words));
	read("gx-world-frame-before.prefix.bin", frame, std::span(frame_words).first(skinned_group ? 0xb8u : 0x98u));
	const auto draw_constants = pointer("gx-world-draw-pointer.bin", draw_root);
	std::array<uint32_t, 0x20c / 4> controls {};
	const bool have_controls = read("gx-world-draw-constants-before.bin", draw_constants,
	                                std::span(controls).first((extended_pixel ? 0x20cu :
	                                                           atlas_pixel ? 0x15cu : 0x11cu) / 4u));

	std::array<ShaderBufferResource, 10> local {};
	for (uint32_t index = 0; index < (skinned_group ? local.size() : 8u); ++index) {
		const auto offset = index * 16u;
		local[index] = descriptor(fmt::format("gx-world-frame-{:04x}-vsharp.bin", offset), frame, offset);
	}
	std::array<uint32_t, 1> object_flags {};
	window("gx-world-ps-frame-0000-0020-before.bin", local[0], 0x20u, std::span(object_flags));
	std::array<uint32_t, 6> frame_scalars {};
	const bool have_entity = window("gx-world-frame-0020-before.prefix.bin", local[2], 0u, std::span(frame_scalars));
	if (extended_pixel || atlas_pixel) {
		snapshot("gx-world-ps-frame-0020-0024-before.bin", local[2], 0x24u, 4u, 4u);
	}
	const auto scale_slot = skinned_group ? 6u : 5u;
	const auto matrix_offset = gs7f03 ? 0xa0u : gs9302 || gs6dce ? 0xb0u : gs8661 ? 0x80u : 0x90u;
	std::array<uint32_t, 14> scale {};
	window(fmt::format("gx-world-frame-{:04x}-0010-before.bin", scale_slot * 16u),
	       local[scale_slot], 0x10u, std::span(scale));
	std::array<uint32_t, 4> scale_tail {};
	window(fmt::format("gx-world-frame-{:04x}-0044-before.bin", scale_slot * 16u),
	       local[scale_slot], 0x44u, std::span(scale_tail));
	const auto matrices = pointer(fmt::format("gx-world-frame-{:04x}-pointer.bin", matrix_offset),
	                              AddOffset(frame, matrix_offset));
	std::array<std::byte, 32> origins {};
	std::array<std::byte, 128> transforms {};
	read(fmt::format("gx-world-frame-{:04x}-00c0-before.bin", matrix_offset),
	     AddOffset(matrices, 0xc0u), std::span(origins));
	read("gx-world-frame-matrix-0160-before.bin", AddOffset(matrices, 0x160u), std::span(transforms));

	const auto low = draw.shader.Value(GsUser + 8u).value_or(0u);
	const auto high = draw.shader.Value(GsUser + 9u).value_or(0u);
	const uint64_t packed_size = uint64_t {high >> 12u} << 4u;
	const uint64_t max_packed_bytes = gs9302 ? 0x20000u : 0x90000u;
	std::vector<std::byte> packed_bytes;
	if (packed_size >= 128u && packed_size <= max_packed_bytes) {
		const auto packed = (NeoPm4::DecodeAddress(low, high) << 4u) & ((uint64_t {1} << 48u) - 1u);
		packed_bytes.resize(packed_size);
		if (!ReadFiveTargetInput(capture, "gx-world-gs-packed-stream-before.storage.bin", packed,
		                         packed_bytes, earlier, max_packed_bytes)) {
			packed_bytes.clear();
		}
	}
	const auto mesh_slot = skinned_group ? 5u : 4u;
	snapshot(fmt::format("gx-world-frame-{:04x}-before.storage.bin", mesh_slot * 16u),
	         local[mesh_slot], 0u, local[mesh_slot].GetSize(), 0x20000u);

	// Selector zero bypasses the global cull list. Each point's mesh quotient
	// selects an original +0x60 DWORD, whose low U16 selects both 64-byte rows.
	std::array<uint32_t, 2> mesh_header {};
	if (!skinned_group && !packed_list &&
	    window("gx-world-gs-mesh-header-before.bin", local[4], 0u, std::span(mesh_header))) {
		const auto clusters = mesh_header[0] & 0x1ffffu;
		if (clusters != 0u && local[6].Stride() == 4u && local[1].Stride() == 64u && local[3].Stride() == 64u) {
			const auto rows = 1u + (points - 1u) / clusters;
			std::set<uint32_t> selected;
			for (uint32_t i = 0u; i < rows; ++i) {
				std::array<uint32_t, 1> remap {};
				if (window(fmt::format("gx-world-gs-object-remap-{:02x}-before.bin", i), local[6], i * 4u,
				           std::span(remap))) {
					selected.insert(remap[0] & 0xffffu);
				}
			}
			std::set<uint32_t> mask_groups;
			for (const auto index : selected) {
				const auto role = fmt::format("gx-world-gs-object-{:04x}", index);
				snapshot(role + "-0010-before.bin", local[1], index * 64u, 48u, 64u);
				snapshot(role + "-0030-before.bin", local[3], index * 64u, 64u, 64u);
				mask_groups.insert(index >> 5u);
			}
			if (local[7].Stride() == 4u) {
				for (const auto group : mask_groups) {
					snapshot(fmt::format("gx-world-gs-object-mask-{:04x}-before.bin", group),
					         local[7], group * 4u, 4u, 4u);
				}
			}
		} else {
			capture.Manifest().Printf("Standalone GS per-object rows differ from the checked capture strides\n");
		}
	}

	const auto entities = descriptor("gx-world-scene-0590-vsharp.bin", scene, 0x590u);
	const auto uv = descriptor("gx-world-scene-0300-vsharp.bin", scene, 0x300u);
	std::array<uint32_t, 1> entity {};
	if ((extended_pixel || atlas_pixel) && have_entity) {
		const auto entity_offset = uint64_t {frame_scalars[5]} * 48u;
		const auto fallback = descriptor("gx-world-scene-00e0-vsharp.bin", scene, 0xe0u);
		if (entities.Stride() == 48u &&
		    window("gx-world-ps-entity-000c-before.bin", entities,
		           entity_offset + 0xcu, std::span(entity)) &&
		    fallback.Stride() == 32u) {
			snapshot("gx-world-ps-fallback-before.bin", fallback, uint64_t {entity[0] >> 16u} * 32u, 4u, 4u);
		}
		// A nonzero draw control can reach the secondary entity lookup on active pixels.
		const auto remap_control = atlas_pixel ? 0x6cu : 0xe4u;
		if (entities.Stride() == 48u &&
		    (!have_controls || (controls[remap_control / 4u] & 0x7fffffffu) != 0u) &&
		    window("gx-world-ps-entity-0010-before.bin", entities, entity_offset + 0x10u, std::span(entity))) {
			const auto selectors = descriptor("gx-world-ps-scene-0230-vsharp.bin", scene, 0x230u);
			std::array<uint32_t, 1> selected_row {};
			if (selectors.Stride() == 8u &&
			    window("gx-world-ps-scene-0230-selected-before.bin", selectors,
			           uint64_t {entity[0] & 0xffffu} * 8u, std::span(selected_row)) &&
			    std::bit_cast<int32_t>(selected_row[0]) >= 0) {
				const auto table = descriptor("gx-world-ps-scene-0330-vsharp.bin", scene, 0x330u);
				if (table.Stride() == 36u) {
					snapshot("gx-world-ps-scene-0330-selected-before.bin", table,
					         uint64_t {selected_row[0]} * 36u, 36u, 36u);
				}
			}
		}
	}
	if (!extended_pixel && have_entity && window("gx-world-gs-entity-0004-before.bin", entities,
	                                             uint64_t {frame_scalars[5]} * 48u + 4u, std::span(entity)) &&
	    have_controls) {
		const auto component = std::bit_cast<float>(controls[0x2cu / 4u]);
		if (std::isfinite(component) && component >= 0.0f && component < 0x1p31f) {
			const auto offset = uint64_t {entity[0] >> 16u} * 96u + uint64_t {static_cast<uint32_t>(component)} * 12u;
			std::array<uint32_t, 3> coeffs {};
			window("gx-world-gs-uv-current-before.bin", uv, offset, std::span(coeffs));
			window("gx-world-gs-uv-previous-before.bin", uv, offset + 48u, std::span(coeffs));
		}
	}

	const auto state = descriptor("gx-world-scene-0320-vsharp.bin", scene, 0x320u);
	const auto lighting = descriptor("gx-world-scene-0370-vsharp.bin", scene, 0x370u);
	snapshot("gx-world-state-before.prefix.bin", state, 0u, std::min<uint64_t>(0x228u, state.GetSize()), 0x228u);
	snapshot("gx-world-lighting-before.prefix.bin", lighting, 0u, std::min<uint64_t>(0x6c8u, lighting.GetSize()), 0x6c8u);
	const auto samplers = descriptor("gx-world-global-0000-vsharp.bin", global, 0u);
	if (samplers.Stride() == 16u) {
		for (const auto slot : {0x42u, 0x43u, 0x4bu, 0x52u}) {
			snapshot(fmt::format("gx-world-sampler-{:04x}-before.bin", slot), samplers, slot * 16u, 16u, 16u);
		}
	}
	texture("gx-world-scene-0670", AddOffset(scene, 0x670u));
	std::array<uint32_t, 1> shadow_selector {};
	if (window("gx-world-state-0214-before.bin", state, 0x214u, std::span(shadow_selector))) {
		const uint32_t slot = (shadow_selector[0] & 1u) != 0u ? 0xe70u : 0xe90u;
		texture(fmt::format("gx-world-scene-{:04x}", slot), AddOffset(scene, slot));
	}

	const auto array_scale = atlas_pixel ? 0x118u : 0xd8u;
	const auto gradient_control = atlas_pixel ? 0x128u : 0xe8u;
	const bool material_array = have_controls &&
	                            (controls[array_scale / 4u] != 0x41c00000u ||
	                             controls[array_scale / 4u + 1u] != 0x41c00000u);
	if (extended_pixel || (atlas_pixel && !have_controls) ||
	    (material_array && (controls[gradient_control / 4u] & 0x7fffffffu) != 0u)) {
		texture("gx-world-scene-0df0", AddOffset(scene, 0xdf0u));
	}
	const auto material_view = descriptor("gx-world-scene-0560-vsharp.bin", scene, 0x560u);
	if (packed_list) {
		const auto lists = descriptor("gx-world-global-0020-vsharp.bin", global, 0x20u);
		std::array<uint32_t, 1> record {};
		const auto offset = (selector << 2u) & 0x1ffffffcu;
		if (window("gx-world-gs-packed-list-control-before.bin", material_view, offset, std::span(record))) {
			const auto first = record[0] & 0x7fffu;
			const auto count = gs8661 ? std::min(record[0] >> 15u, points << (selector >> 29u)) :
			                   (selector >> 29u) == 0u ? points : record[0] >> 15u;
			std::array<uint32_t, 1> slot {};
			if (first != 0x7fffu && count != 0u &&
			    window("gx-world-state-07f8-before.bin", state, 0x7f8u, std::span(slot))) {
				ShaderBufferResource list {};
				if (lists.Stride() == 16u && slot[0] < lists.NumRecords() &&
				    window("gx-world-gs-packed-list-vsharp.bin", lists, uint64_t {slot[0]} * 16u, std::span(list.fields))) {
					if (!gs8661 || list.Stride() == 4u) {
						snapshot("gx-world-gs-packed-list-before.bin", list, uint64_t {first} * 16u * 4u,
						         uint64_t {count} * 4u, gs8661 ? 16u : 0x40000u);
					}
				}
			}
		}
		for (const auto index : {1u, 3u, 6u, 7u}) {
			snapshot(fmt::format("gx-world-frame-{:04x}-before.storage.bin", index * 16u), local[index],
			         0u, local[index].GetSize(), 0x20000u);
		}
	}
	if (skinned_group) {
		const auto palette = descriptor("gx-world-scene-0050-vsharp.bin", scene, 0x50u);
		std::array<uint32_t, 2> defaults {};
		std::array<uint32_t, 1> pose_mode {};
		const bool have_pose = window("gx-world-frame-0000-0030-before.bin", local[0], 0x30u, std::span(defaults)) &&
		                       (gs7f03 ||
		                        window("gx-world-frame-0000-0058-before.bin", local[0], 0x58u, std::span(pose_mode)));
		std::array<uint32_t, 1> tag {};
		const auto tag_offset = (selector << 2u) & 0x1ffffffcu;
		if ((selector == 0u || window("gx-world-gs-group-tag-before.bin", material_view, tag_offset, std::span(tag))) &&
		    window("gx-world-gs-mesh-header-before.bin", local[5], 0u, std::span(mesh_header)) &&
		    ((mesh_header[0] & 0x1ffffu) == 1u ||
		     ((selector == 0u || gs7f03) && (mesh_header[0] & 0x1ffffu) != 0u)) &&
		    local[8].Stride() == 4u &&
		    local[1].Stride() == 64u && local[4].Stride() == 64u) {
			const auto cluster_count = mesh_header[0] & 0x1ffffu;
			const auto items = std::min(tag[0] >> 15u, (gs7f03 ? points : 1u) << (selector >> 29u));
			// Logical items step across the mesh clusters before advancing the remap row.
			const auto objects = selector == 0u ? 1u + (points - 1u) / cluster_count
			                     : gs7f03 ? (items + cluster_count - 1u) / cluster_count : items;
			std::set<uint32_t> selected;
			for (uint32_t object = 0u; object < objects; ++object) {
				std::array<uint32_t, 1> remap {};
				if (window(fmt::format("gx-world-gs-object-remap-{:02x}-before.bin", object),
				           local[8], object * 4u, std::span(remap))) {
					selected.insert(remap[0] & 0xffffu);
				}
			}
			std::vector<uint16_t> vertices;
			const auto reached_clusters = std::min(cluster_count, gs6dce ? points :
			                                       gs7f03 ? items : std::min(points, 2u));
			std::vector<uint32_t> clusters(reached_clusters);
			std::iota(clusters.begin(), clusters.end(), 0u);
			std::set<uint32_t> joints;
			if (objects != 0u && !packed_bytes.empty() &&
			    CaptureFiveTargetMesh(capture, draw, local[5], clusters, &vertices, window)) {
				uint32_t control {};
				std::memcpy(&control, packed_bytes.data() + 0x20u, sizeof(control));
				const auto start = (control >> 7u) & ~uint32_t {3};
				const auto stride = (control >> 3u) & 60u;
				const bool byte_joints = (control & 15u) == 5u;
				const auto bytes = byte_joints ? 4u : 16u;
				for (const auto vertex : vertices) {
					const auto offset = uint64_t {start} + uint64_t {vertex} * stride;
					if (offset > packed_bytes.size() || bytes > packed_bytes.size() - offset) {
						capture.Manifest().Printf("Grouped GS vertex %u has no checked joint index span\n", vertex);
						continue;
					}
					// The weight branch can omit secondary joints. Capture all four
					// bounded candidates as resource snapshots for the fixture.
					for (uint32_t component = 0u; component < 4u; ++component) {
						uint32_t joint {};
						if (byte_joints) {
							joint = std::to_integer<uint32_t>(packed_bytes[offset + component]);
						} else {
							std::memcpy(&joint, packed_bytes.data() + offset + component * 4u, sizeof(joint));
						}
						joints.insert(joint & 0xfffu);
					}
				}
			}
			std::set<uint32_t> mask_groups;
			std::set<uint64_t> palette_rows;
			for (const auto object : selected) {
				const auto role = fmt::format("gx-world-gs-object-{:04x}", object);
				snapshot(role + "-0040-before.bin", local[4], object * 64u, 64u, 64u);
				mask_groups.insert(object >> 5u);
				const bool previous = gs7f03 || (have_pose && (pose_mode[0] & 1u) != 0u);
				if (previous) {
					snapshot(role + "-0010-before.bin", local[1], object * 64u, 48u, 48u);
				}
				for (const auto slot : {7u, 3u}) {
					if (slot == 3u && !previous) {
						continue;
					}
					std::array<uint32_t, 1> base {};
					if (local[slot].Stride() == 4u &&
					    window(fmt::format("{}-{:04x}-before.bin", role, slot * 16u),
					           local[slot], object * 4u, std::span(base)) && have_pose) {
						const auto first = base[0] != UINT32_MAX ? base[0] : defaults[slot == 7u ? 0u : 1u];
						for (const auto joint : joints) {
							palette_rows.insert(uint64_t {first} + joint);
						}
					}
				}
			}
			if (local[9].Stride() == 4u) {
				for (const auto group : mask_groups) {
					snapshot(fmt::format("gx-world-gs-object-mask-{:04x}-before.bin", group),
					         local[9], group * 4u, 4u, 4u);
				}
			}
			if (palette.Stride() == 48u && palette_rows.size() <= 0x400u) {
				for (const auto row : palette_rows) {
					snapshot(fmt::format("gx-world-gs-pose-{:06x}-before.bin", row),
					         palette, row * 48u, 48u, 48u);
				}
			}
		}
	}
	const auto images = descriptor("gx-world-global-0010-vsharp.bin", global, 0x10u);
	if (const auto material_offset = draw.shader.Value(PsUser + 11u);
	    material_offset && draw.shader.Value(GsUser + 11u) == material_offset && images.Stride() == 32u) {
		std::array<uint32_t, 12> slots {};
		const auto active_slots = std::span(slots).first(extended_pixel ? 12u : atlas_pixel ? 7u : 6u);
		if (window("gx-world-material-index-before.bin", material_view, *material_offset, active_slots)) {
			for (uint32_t slot = 0; slot < active_slots.size(); ++slot) {
				const auto offset = slot * 4u;
				const auto role = fmt::format("gx-world-material-{:04x}", offset);
				const auto index = slots[offset / 4u];
				ShaderTextureResource view {};
				const auto array_offset = atlas_pixel ? 0x10u : 0xcu;
				if (index < images.NumRecords() &&
				    window(role + "-tsharp.bin", images, uint64_t {index} * 32u, std::span(view.fields)) &&
				    (extended_pixel || offset != array_offset || material_array || (atlas_pixel && !have_controls))) {
					texture_backing(role, view, true);
				}
			}
		}
	}
}

void CaptureWorldExternalResources(DrawCapture& capture, const NeoGraphics::FirstDraw& draw,
                                   std::span<const PriorWrite> earlier, TextureCaptureBudget& budget,
                                   std::span<const uint32_t> ordered_list, bool ps_c939) {
	constexpr size_t MaxStreamBytes = 0xc0000u;
	const auto read = [&](std::string_view role, uint64_t address, auto bytes) {
		return ReadFiveTargetInput(capture, role, address, std::as_writable_bytes(bytes), earlier);
	};
	const auto window = [&](std::string_view role, const ShaderBufferResource& view, uint64_t offset, auto bytes) {
		return ReadFiveTargetBuffer(capture, role, view, offset, std::as_writable_bytes(bytes), earlier);
	};
	const auto descriptor = [&](std::string_view role, uint64_t root, uint32_t offset) {
		ShaderBufferResource view {};
		read(role, AddOffset(root, offset), std::span(view.fields));
		return view;
	};
	const auto snapshot = [&](std::string_view role, const ShaderBufferResource& view, uint64_t offset, size_t bytes) {
		if (bytes != 0u && bytes <= MaxStreamBytes) {
			std::vector<std::byte> data(bytes);
			return ReadFiveTargetBuffer(capture, role, view, offset, data, earlier, MaxStreamBytes);
		}
		return false;
	};
	const auto texture = [&](const std::string& role, uint64_t address, bool material = false) {
		ShaderTextureResource view {};
		if (read(role + "-tsharp.bin", address, std::span(view.fields))) {
			CaptureFiveTargetTextureBacking(capture, role, view, earlier, budget, material);
		}
	};
	const auto pointer = [&](std::string_view role, uint64_t address) {
		std::array<uint32_t, 2> words {};
		return read(role, address, std::span(words)) ? NeoPm4::DecodeAddress(words[0], words[1]) : 0u;
	};
	const auto global = SharedPointUserPointer(draw, 0u);
	const auto scene = SharedPointUserPointer(draw, 2u);
	const auto frame = SharedPointUserPointer(draw, 4u);
	const auto draw_root = SharedPointUserPointer(draw, 6u);
	std::array<std::byte, 0x88> frame_words {};
	std::array<std::byte, 0x80> matrices {};
	std::array<std::byte, 0xeb0> scene_words {};
	read("gx-world-frame-before.prefix.bin", frame, std::span(frame_words).first(ps_c939 ? 0x88u : 0x80u));
	read("gx-world-scene-before.prefix.bin", scene, std::span(scene_words));
	const auto draw_constants = pointer("gx-world-draw-pointer.bin", draw_root);
	std::array<std::byte, 0xdcu> constants {};
	read("gx-world-draw-constants-before.bin", draw_constants, std::span(constants));
	const auto matrix_base = pointer("gx-world-frame-0070-pointer.bin", AddOffset(frame, 0x70u));
	read("gx-world-frame-matrix-0160-before.bin", AddOffset(matrix_base, 0x160u), std::span(matrices));
	const auto selector_base = pointer("gx-world-frame-0078-pointer.bin", AddOffset(frame, 0x78u));
	std::array<uint32_t, 2> selectors {};
	const auto have_selectors = read("gx-world-frame-0078-selectors-before.bin", selector_base, std::span(selectors));
	if (ps_c939) {
		const auto atlas_base = pointer("gx-world-frame-0080-pointer.bin", AddOffset(frame, 0x80u));
		std::array<uint32_t, 2> atlas {};
		read("gx-world-frame-0080-atlas-before.bin", atlas_base, std::span(atlas));
	}
	std::array<ShaderBufferResource, 5> local {};
	for (const auto [offset, limit] : std::array {std::pair {0x00u, 0x80u}, std::pair {0x10u, 0x80u},
	          std::pair {0x20u, 0x20000u}, std::pair {0x30u, 0x120u}, std::pair {0x40u, 0x80u}}) {
		const auto role = fmt::format("gx-world-frame-{:04x}", offset);
		auto& view = local[offset / 16u];
		view = descriptor(role + "-vsharp.bin", frame, offset);
		if (view.GetSize() <= limit) {
			snapshot(role + "-before.storage.bin", view, 0u, view.GetSize());
		}
	}
	constexpr auto GsUser = Pm4::SPI_SHADER_USER_DATA_GS_0;
	const auto low = draw.shader.Value(GsUser + 8u).value_or(0u);
	const auto high = draw.shader.Value(GsUser + 9u).value_or(0u);
	constexpr uint64_t MaxPackedBytes = 0x90000u;
	const auto packed_size = uint64_t {high >> 12u} << 4u;
	if (packed_size != 0u && packed_size <= MaxPackedBytes) {
		const auto base = (NeoPm4::DecodeAddress(low, high) << 4u) & ((uint64_t {1} << 48u) - 1u);
		std::vector<std::byte> packed(packed_size);
		ReadFiveTargetInput(capture, "gx-world-gs-packed-stream-before.storage.bin", base, packed, earlier,
		                    MaxPackedBytes);
	}
	if (!ps_c939) {
		const auto state = descriptor("gx-world-scene-0320-vsharp.bin", scene, 0x320u);
		snapshot("gx-world-state-before.prefix.bin", state, 0u, std::min<uint64_t>(0x500u, state.GetSize()));
	}
	const auto lighting = descriptor("gx-world-scene-0370-vsharp.bin", scene, 0x370u);
	snapshot("gx-world-lighting-before.prefix.bin", lighting, 0u, std::min<uint64_t>(0x800u, lighting.GetSize()));
	const auto samplers = descriptor("gx-world-global-0000-vsharp.bin", global, 0u);
	for (const auto slot : {0x4bu, 0x50u, 0x52u}) {
		if (!ps_c939 || slot != 0x50u) {
			snapshot(fmt::format("gx-world-sampler-{:04x}-before.bin", slot), samplers, slot * 16u, 16u);
		}
	}
	texture("gx-world-frame-0050", AddOffset(frame, 0x50u));
	if (!ps_c939) {
		for (const auto offset : {0xb30u, 0x950u, 0x7f0u}) {
			texture(fmt::format("gx-world-scene-{:04x}", offset), AddOffset(scene, offset));
		}
	}
	const auto images = descriptor("gx-world-global-0010-vsharp.bin", global, 0x10u);
	const auto capture_slot = [&](const std::string& role, uint32_t slot, bool allow_zero = false) {
		if ((allow_zero || slot != 0u) && slot < images.NumRecords() && images.Stride() == 32u) {
			texture(role, AddOffset(images.Base48(), uint64_t {slot} * 32u), true);
		}
	};
	const auto materials = descriptor("gx-world-scene-0560-vsharp.bin", scene, 0x560u);
	if (const auto material = draw.shader.Value(Pm4::SPI_SHADER_USER_DATA_PS_0 + 11u)) {
		std::array<uint32_t, 7> slots {};
		if (window("gx-world-ps-material-before.bin", materials, *material, std::span(slots))) {
			for (size_t index = 0; index < slots.size(); ++index) {
				capture_slot(fmt::format("gx-world-ps-material-{:04x}", index * 4u), slots[index], ps_c939);
			}
		}
	}
	if (ps_c939 && have_selectors) {
		const auto remap = descriptor("gx-world-scene-04b0-vsharp.bin", scene, 0x4b0u);
		const auto coefficients = descriptor("gx-world-scene-0110-vsharp.bin", scene, 0x110u);
		const auto layers = descriptor("gx-world-scene-04d0-vsharp.bin", scene, 0x4d0u);
		std::set<uint32_t> selected_layers;
		std::ranges::sort(selectors);
		const auto remap_indices = std::ranges::unique(selectors);
		for (const auto index : std::span(selectors.begin(), remap_indices.begin())) {
			if (index == 0x7ffu || remap.Stride() != 32u || index >= remap.NumRecords()) {
				continue;
			}
			std::array<uint32_t, 8> row {};
			if (window(fmt::format("gx-world-c939-remap-{:04x}-before.bin", index), remap,
			           uint64_t {index} * 32u, std::span(row)) && row[6] != UINT32_MAX) {
				selected_layers.insert(row[6]);
			}
		}
		for (const auto index : selected_layers) {
			if (coefficients.Stride() == 324u && index < coefficients.NumRecords()) {
				snapshot(fmt::format("gx-world-c939-coefficients-{:04x}-before.bin", index), coefficients,
				         uint64_t {index} * 324u, 324u);
			}
			if (layers.Stride() == 16u && index < layers.NumRecords()) {
				std::array<uint32_t, 4> row {};
				if (window(fmt::format("gx-world-c939-layer-{:04x}-before.bin", index), layers,
				           uint64_t {index} * 16u, std::span(row))) {
					capture_slot(fmt::format("gx-world-c939-layer-{:04x}-0000", index), row[0]);
					capture_slot(fmt::format("gx-world-c939-layer-{:04x}-0004", index), row[1]);
				}
			}
		}
	}
	std::array<uint32_t, 4> control {};
	if (!window("gx-world-object-controls-before.bin", local[0], 0x48u, std::span(control))) {
		return;
	}
	std::array<uint32_t, 1> entity {};
	const auto entities = descriptor("gx-world-scene-0590-vsharp.bin", scene, 0x590u);
	std::array<uint32_t, 12> entity_row {};
	const auto have_entity = window("gx-world-object-entity-before.bin", local[1], 0x14u, std::span(entity)) &&
	                         window("gx-world-entity-before.bin", entities, uint64_t {entity[0]} * 48u, std::span(entity_row));
	if (have_entity) {
		const auto rows = descriptor("gx-world-scene-0010-vsharp.bin", scene, 0x10u);
		snapshot("gx-world-entity-material-before.bin", rows, uint64_t {entity_row[7] >> 16u} * 416u, 416u);
	}
	if (!ps_c939 && have_entity) {
		const auto map = descriptor("gx-world-scene-0520-vsharp.bin", scene, 0x520u);
		const auto map_offset = uint64_t {entity_row[1] & 0xffffu} * 256u + 4u * uint64_t {control[0]};
		std::array<int32_t, 1> first {};
		if (window("gx-world-overlay-index-before.bin", map, map_offset, std::span(first)) && first[0] >= 0) {
			const auto overlays = descriptor("gx-world-scene-0180-vsharp.bin", scene, 0x180u);
			for (unsigned i = 0; i < 2u; ++i) {
				std::array<uint32_t, 25> row {};
				const auto role = fmt::format("gx-world-overlay-{}", i);
				if (window(role + "-before.bin", overlays, (uint64_t {static_cast<uint32_t>(first[0])} + i) * 100u,
				           std::span(row))) {
					if ((row[20] & (1u << 20u)) == 0u) capture_slot(role + "-color", row[0]);
					if ((row[20] & (1u << 22u)) == 0u) capture_slot(role + "-mask", row[2]);
				}
			}
		}
	}
	std::vector<uint32_t> clusters;
	for (const auto entry : ordered_list) clusters.push_back(entry & 0xffffu);
	const bool unordered_c939 = ps_c939 && clusters.empty();
	constexpr size_t MaxCandidateMeshBytes = 16u * 1024u;
	constexpr uint32_t MaxCandidateClusters = 4u;
	constexpr size_t MaxCandidateExternalBytes = 16u * 1024u;
	if (unordered_c939) {
		const auto& mesh = local[2];
		std::array<uint32_t, 1> header {};
		if (mesh.Stride() != 1u || mesh.fields[3] != 0x30005004u ||
		    mesh.GetSize() > MaxCandidateMeshBytes ||
		    !window("gx-world-c939-candidate-mesh-header-before.bin", mesh, 0u, std::span(header))) {
			return;
		}
		const auto count = header[0] & 0x1ffffu;
		if (count == 0u || count > MaxCandidateClusters) {
			capture.Manifest().Printf("C939 external snapshot exceeds the candidate mesh cluster limit\n");
			return;
		}
		for (uint32_t cluster = 0u; cluster < count; ++cluster) {
			clusters.push_back(cluster);
		}
		capture.Manifest().Printf("C939 external candidate union includes all %u mesh clusters without ordered selection.\n", count);
	}
	std::ranges::sort(clusters);
	clusters.erase(std::unique(clusters.begin(), clusters.end()), clusters.end());
	std::vector<uint16_t> vertices;
	if (!CaptureFiveTargetMesh(capture, draw, local[2], clusters, &vertices, window) || vertices.empty()) {
		return;
	}
	const auto [first_vertex, last_vertex] = std::ranges::minmax(vertices);
	const auto mode = control[3];
	const auto stream_slot = (mode & 0x03000000u) == 0u ? 0x210u : 0x540u;
	const auto stream = descriptor(fmt::format("gx-world-scene-{:04x}-vsharp.bin", stream_slot), scene, stream_slot);
	const auto offset = (mode << 4u) & 0x0ffffff0u;
	const uint64_t stride = (mode & 0x20000000u) != 0u ? 12u : (mode & 0x10000000u) != 0u ? 4u : 8u;
	const auto primary_bytes = stride * (last_vertex - first_vertex + 1u);
	const auto secondary_stride = (mode & 0x40000000u) != 0u ? stride + 4u : 0u;
	const auto secondary_bytes = secondary_stride * (last_vertex - first_vertex) + 4u + stride;
	if (unordered_c939 &&
	    (stream.Stride() != 1u || stream.fields[3] != 0x30005004u ||
	     primary_bytes + secondary_bytes > MaxCandidateExternalBytes)) {
		capture.Manifest().Printf("C939 external snapshot exceeds the checked candidate windows\n");
		return;
	}
	std::array<uint32_t, 1> header {};
	if (window("gx-world-external-header-before.bin", stream, offset, std::span(header))) {
		const auto primary = uint64_t {offset} + 32u + stride * first_vertex;
		snapshot("gx-world-external-primary-before.bin", stream, primary, primary_bytes);
		const auto secondary = uint64_t {offset} + 32u + stride * header[0] + secondary_stride * first_vertex;
		snapshot("gx-world-external-secondary-before.bin", stream, secondary, secondary_bytes);
	}
}

void CaptureWorldLayerTextureBacking(DrawCapture& capture, const std::string& role,
                                     const ShaderTextureResource& view, std::span<const PriorWrite> earlier,
                                     TextureCaptureBudget& budget, bool material) {
	if (view.Type() != Prospero::ImageType::kColor3D) {
		CaptureFiveTargetTextureBacking(capture, role, view, earlier, budget, material);
		return;
	}
	const auto width = uint32_t {view.Width5()} + 1u;
	const auto height = uint32_t {view.Height5()} + 1u;
	const auto depth = uint32_t {view.Depth()} + 1u;
	const auto levels = uint32_t {view.MaxMip()} + 1u;
	const auto tile = view.TileMode();
	TileTextureElementLayout elements {};
	if (width > 256u || height > 256u || depth > 256u || view.BaseLevel() > view.LastLevel() ||
	    view.LastLevel() >= levels || view.BaseArray5() != 0u || view.ArrayPitch() != 0u ||
	    view.BCSwizzle() != 0u || view.MsaaDepth() || view.MetaCompress() || view.WriteCompress() ||
	    view.MetaAddr() != 0u || !TileGetTextureElementLayout(view.Format(), elements) ||
	    elements.texel_width != 1u || elements.texel_height != 1u) {
		capture.Manifest().Printf("%s has no checked 3D texture backing layout\n", role.c_str());
		return;
	}
	uint64_t bytes = 0u;
	uint64_t pitch = uint64_t {TileGetTexturePitch(view.Format(), width, tile)} * elements.bytes;
	uint32_t alignment = 0u;
	if (tile == Prospero::TileMode::kLinear && levels == 1u) {
		bytes = ((pitch * height + 255u) & ~uint64_t {255u}) * depth;
		alignment = 256u;
	} else if (tile == Prospero::TileMode::kStandard256B || tile == Prospero::TileMode::kStandard4KB ||
	           tile == Prospero::TileMode::kStandard64KB) {
		const TileSurfaceDescription shape {
		    view.Format(), tile, TileSurfaceDimension::Dim3D, width, height, depth, levels, 1u};
		TileSurfaceLayout layout {};
		std::array<TileMipLayout, 16> mips {};
		if (TileGetTiledTextureLayout(shape, layout, mips.data())) {
			bytes = layout.total_size;
			pitch = uint64_t {mips[0].pitch} * elements.bytes;
			alignment = layout.texture.block.block_size;
		}
	}
	const auto base = view.Base40();
	constexpr uint64_t GuestLimit = uint64_t {1} << 48u;
	if (bytes == 0u || bytes > MaxFiveTargetTextureBytes || base == 0u || base >= GuestLimit ||
	    bytes > GuestLimit - base || alignment == 0u || base % alignment != 0u ||
	    std::ranges::any_of(earlier, [&](const auto& write) {
		    const auto prior = write.range.address;
		    return write.range.bytes != 0u &&
		           (base <= prior ? prior - base < bytes : base - prior < write.range.bytes);
	    })) {
		capture.Manifest().Printf("%s needs a bounded ordered 3D texture backing\n", role.c_str());
		return;
	}
	CaptureBoundedTextureBacking(capture, role.c_str(), {base, bytes, pitch, alignment}, earlier, budget,
	                             MaxFiveTargetTextureBytes);
}

// Called after exact stage authentication at the cull checkpoint.
void CaptureWorld53efGeometry(DrawCapture& capture, const NeoGraphics::FirstDraw& draw,
                              std::span<const PriorWrite> earlier, TextureCaptureBudget& textures) {
	constexpr auto GsUser = Pm4::SPI_SHADER_USER_DATA_GS_0;
	const auto read = [&](std::string_view name, uint64_t address, auto values) {
		return ReadFiveTargetInput(capture, name, address, std::as_writable_bytes(values), earlier);
	};
	const auto window = [&](std::string_view name, const ShaderBufferResource& view, uint64_t offset, auto values) {
		return ReadFiveTargetBuffer(capture, name, view, offset, std::as_writable_bytes(values), earlier);
	};
	const auto descriptor = [&](std::string_view name, uint64_t root, uint32_t offset) {
		ShaderBufferResource view {};
		return read(name, AddOffset(root, offset), std::span(view.fields)) ? view : ShaderBufferResource {};
	};
	const auto snapshot = [&](std::string_view name, const ShaderBufferResource& view, size_t cap) {
		const auto size = view.GetSize();
		if (IsPointBuffer(view) && size != 0u && size <= cap) {
			std::vector<std::byte> data(size);
			window(name, view, 0u, std::span(data));
		} else {
			capture.Manifest().Printf("%.*s has no bounded V# backing\n", static_cast<int>(name.size()), name.data());
		}
	};
	const auto pointer = [&](std::string_view name, uint64_t address) {
		std::array<uint32_t, 2> words {};
		return read(name, address, std::span(words)) && words[1] <= 0xffffu && (words[0] & 7u) == 0u
		           ? NeoPm4::DecodeAddress(words[0], words[1]) : uint64_t {0u};
	};
	const auto global = SharedPointUserPointer(draw, 0u);
	const auto scene = SharedPointUserPointer(draw, 2u);
	const auto frame = SharedPointUserPointer(draw, 4u);
	const auto draw_root = SharedPointUserPointer(draw, 6u);

	std::array<std::byte, 0x98> frame_data {};
	std::array<std::byte, 0xcb0> scene_data {};
	read("53ef-gs-frame-before.bin", frame, std::span(frame_data));
	read("53ef-gs-scene-before.bin", scene, std::span(scene_data));

	const auto child = pointer("53ef-gs-draw-pointer.bin", draw_root);
	std::array<std::byte, 0x30> controls {};
	read("53ef-gs-draw-0030-before.bin", AddOffset(child, 0x30u), std::span(controls));
	const auto camera = pointer("53ef-gs-camera-pointer.bin", AddOffset(frame, 0x90u));
	std::array<std::byte, 0x20> camera_values {};
	std::array<std::byte, 0x80> matrices {};
	read("53ef-gs-camera-00c0-before.bin", AddOffset(camera, 0xc0u), std::span(camera_values));
	read("53ef-gs-camera-0160-before.bin", AddOffset(camera, 0x160u), std::span(matrices));

	for (const auto& [name, frame_offset, cap]: {
	         std::tuple {"previous", 0x10u, 0x1000u}, std::tuple {"current", 0x30u, 0x1000u},
	         std::tuple {"mesh", 0x40u, 0x8000u}, std::tuple {"scales", 0x50u, 0x120u},
	         std::tuple {"remap", 0x60u, 0x8000u}, std::tuple {"mask", 0x70u, 0x400u}}) {
		const auto role = fmt::format("53ef-gs-{}", name);
		const auto view = descriptor(role + "-vsharp.bin", frame, frame_offset);
		snapshot(role + "-before.storage.bin", view, cap);
	}
	const auto packed_low = draw.shader.Value(GsUser + 8u).value_or(0u);
	const auto packed_high = draw.shader.Value(GsUser + 9u).value_or(0u);
	const auto packed_address = (uint64_t {packed_high & 0xfffu} << 36u) | (uint64_t {packed_low} << 4u);
	const auto packed_size = size_t {packed_high >> 12u} << 4u;
	if (packed_size >= 0x80u && packed_size <= 0x10000u) {
		std::vector<std::byte> packed(packed_size);
		read("53ef-gs-packed-before.storage.bin", packed_address, std::span(packed));
	}

	const auto wind = descriptor("53ef-gs-wind-vsharp.bin", scene, 0x1c0u);
	const auto lighting = descriptor("53ef-gs-lighting-vsharp.bin", scene, 0x370u);
	const auto decals = descriptor("53ef-gs-decals-vsharp.bin", scene, 0x530u);
	snapshot("53ef-gs-wind-before.storage.bin", wind, 0x4000u);
	snapshot("53ef-gs-lighting-before.storage.bin", lighting, 0x4000u);
	snapshot("53ef-gs-decals-before.storage.bin", decals, 0x2400u);
	const auto images = descriptor("53ef-gs-global-0010-vsharp.bin", global, 0x10u);
	const auto samplers = descriptor("53ef-gs-global-0000-vsharp.bin", global, 0u);
	snapshot("53ef-gs-samplers-before.storage.bin", samplers, 0x800u);
	const auto materials = descriptor("53ef-gs-material-vsharp.bin", scene, 0x560u);

	ShaderTextureResource shadow {};
	if (read("53ef-gs-shadow-tsharp.bin", AddOffset(scene, 0xc90u), std::span(shadow.fields))) {
		CaptureFiveTargetTextureBacking(capture, "53ef-gs-shadow", shadow, earlier, textures);
	}
	const auto texture_slot = [&](const std::string& role, uint32_t index, ShaderTextureResource& view) {
		return images.Stride() == 32u && images.NumRecords() == 0x20000u && images.fields[3] == 0x5204u &&
		       index < images.NumRecords() &&
		       window(role + "-tsharp.bin", images, uint64_t {index} * 32u, std::span(view.fields));
	};
	const auto material = draw.shader.Value(GsUser + 11u).value_or(UINT32_MAX);
	std::array<uint32_t, 1> atlas_slot {};
	ShaderTextureResource atlas {};
	if (window("53ef-gs-atlas-slot-before.bin", materials, uint64_t {material} + 8u, std::span(atlas_slot)) &&
	    texture_slot("53ef-gs-atlas", atlas_slot[0], atlas)) {
		const auto width = atlas.Width5() + 1u;
		TileTextureElementLayout elements {};
		TileSizeAlign storage {};
		if (atlas.Type() == Prospero::ImageType::kColor1D && atlas.TileMode() == Prospero::TileMode::kLinear &&
		    width <= 8192u && atlas.Height5() == 0u && atlas.BaseLevel() == 0u && atlas.LastLevel() == 0u &&
		    atlas.MaxMip() == 0u && atlas.fields[4] == 0u && atlas.ArrayPitch() == 0u &&
		    !atlas.MetaCompress() && !atlas.WriteCompress() && atlas.MetaAddr() == 0u &&
		    TileGetTextureElementLayout(atlas.Format(), elements) &&
		    elements.texel_width == 1u && elements.texel_height == 1u) {
			TileGetTextureSize(atlas.Format(), width, 1u, 1u, atlas.TileMode(), &storage, nullptr, nullptr);
			if (storage.size != 0u && storage.size <= MaxFileBytes && storage.align != 0u &&
			    atlas.Base40() % storage.align == 0u) {
				CaptureBoundedTextureBacking(capture, "53ef-gs-atlas",
				                             {atlas.Base40(), storage.size, uint64_t {width} * elements.bytes,
				                              storage.align}, earlier, textures, MaxFileBytes);
			}
		}
	}
	if (decals.Stride() == 0x90u && decals.NumRecords() <= 64u && decals.fields[3] == 0x5204u) {
		for (uint32_t row = 0u; row < decals.NumRecords(); ++row) {
			std::array<uint32_t, 1> index {};
			ShaderTextureResource view {};
			const auto role = fmt::format("53ef-gs-decal-{:02x}", row);
			if (window(role + "-slot-before.bin", decals, uint64_t {row} * 0x90u + 0x8cu, std::span(index)) &&
			    texture_slot(role, index[0], view)) {
				CaptureFiveTargetTextureBacking(capture, role, view, earlier, textures, true);
			}
		}
	}
}

constexpr uint32_t A209CompactMode = 0x18000000u;
constexpr uint32_t A209FoldedPairsMode = 0x38000000u;
constexpr uint32_t A209FoldedOctetsMode = 0x78000000u;
constexpr uint32_t A209ModeMask = 0xf8000000u;
constexpr std::array<uint32_t, 4> A209FoldedArguments {1u, 1u, 0u, 0u};
bool IsA209FoldedMode(uint32_t mode) {
	return mode == A209FoldedPairsMode || mode == A209FoldedOctetsMode;
}

bool IsA209FoldedCaptureState(const NeoGraphics::FirstDraw& draw) {
	const auto selector = draw.shader.Value(Pm4::SPI_SHADER_USER_DATA_GS_0 + 10u).value_or(0u);
	return IsA209FoldedMode(selector & A209ModeMask) &&
	       draw.gs.rsrc1 == 0x022c031eu && draw.gs.rsrc2 == 0x00090018u &&
	       draw.ps.rsrc1 == 0x022c028bu && draw.ps.rsrc2 == 0x18u &&
	       HasWorldDepthCaptureState(draw, false, false, 7u, 0xcu, true);
}

std::optional<uint32_t> A209CompactCaptureCount(uint32_t mode, uint32_t tag, uint32_t points) {
	if (mode == A209CompactMode && (tag & 0xffff8000u) == 0x80000000u) {
		return points;
	}
	const auto members = tag >> 15u;
	if (IsA209FoldedMode(mode) && points == A209FoldedArguments[0] &&
	    members > 0u && members <= (1u << (mode >> 29u)) && (tag & 0x7fffu) != 0x7fffu) {
		return members;
	}
	return std::nullopt;
}

void CaptureWorld175dGeometry(DrawCapture& capture, const NeoGraphics::FirstDraw& draw, uint32_t points,
                              std::span<const PriorWrite> earlier, TextureCaptureBudget& textures,
                              bool a209_indexed = false) {
	constexpr auto GsUser = Pm4::SPI_SHADER_USER_DATA_GS_0;
	const auto selector = draw.shader.Value(GsUser + 10u).value_or(UINT32_MAX);
	const auto mode = selector & A209ModeMask;
	const bool folded = IsA209FoldedMode(mode) && points == A209FoldedArguments[0];
	if (points == 0u || points > 128u ||
	    (a209_indexed ? mode != A209CompactMode && !folded : selector != 0u)) {
		return;
	}
	auto& manifest = capture.Manifest();
	const auto read = [&](std::string_view role, uint64_t address, auto data) {
		return ReadFiveTargetInput(capture, role, address, std::as_writable_bytes(data), earlier);
	};
	const auto window = [&](std::string_view role, const ShaderBufferResource& view, uint64_t offset, auto data) {
		return ReadFiveTargetBuffer(capture, role, view, offset, std::as_writable_bytes(data), earlier);
	};
	const auto snapshot = [&](const std::string& role, const ShaderBufferResource& view, size_t cap) {
		const auto bytes = view.GetSize();
		if (!IsPointBuffer(view) || bytes == 0u || bytes > cap) {
			manifest.Printf("%s has no bounded complete V# backing\n", role.c_str());
			return false;
		}
		std::vector<std::byte> data(bytes);
		return ReadFiveTargetBuffer(capture, role + "-before.storage.bin", view, 0u, data, earlier, cap);
	};
	const auto descriptor = [&](const std::string& role, uint64_t base, uint32_t offset) {
		ShaderBufferResource view {};
		return read(role + "-vsharp.bin", AddOffset(base, offset), std::span(view.fields)) ?
		           view : ShaderBufferResource {};
	};
	const auto pointer = [&](const char* role, uint64_t address) -> uint64_t {
		std::array<uint32_t, 2u> data {};
		return read(role, address, std::span(data)) && data[1] <= 0xffffu && (data[0] & 7u) == 0u
		           ? NeoPm4::DecodeAddress(data[0], data[1]) : 0u;
	};
	const auto global = SharedPointUserPointer(draw, 0u);
	const auto scene = SharedPointUserPointer(draw, 2u);
	const auto frame = SharedPointUserPointer(draw, 4u);
	const auto draw_root = SharedPointUserPointer(draw, 6u);
	std::array<std::byte, 0xe8u> local_data {};
	std::array<std::byte, 0x1150u> scene_data {};
	read("175d-gs-frame-before.bin", frame, std::span(local_data).first(a209_indexed ? 0xc8u : 0xe8u));
	read("175d-gs-scene-before.bin", scene, std::span(scene_data));
	const auto constants = pointer("175d-gs-draw-pointer.bin", draw_root);
	std::array<uint32_t, 1u> control {};
	read("175d-gs-draw-0048-before.bin", AddOffset(constants, 0x48u), std::span(control));
	const auto matrix_offset = a209_indexed ? 0xc0u : 0xe0u;
	const auto matrix = pointer(a209_indexed ? "a209-gs-frame-00c0-pointer.bin" :
	                                            "175d-gs-frame-00e0-pointer.bin",
	                            AddOffset(frame, matrix_offset));
	std::array<std::byte, 0x20u> camera {};
	read(a209_indexed ? "a209-gs-frame-00c0-camera-before.bin" : "175d-gs-frame-00e0-camera-before.bin",
	     AddOffset(matrix, 0xc0u), std::span(camera));
	std::array<std::byte, 0x80u> matrices {};
	read(a209_indexed ? "a209-gs-frame-00c0-matrices-before.bin" : "175d-gs-frame-00e0-matrices-before.bin",
	     AddOffset(matrix, 0x160u), std::span(matrices));

	std::array<ShaderBufferResource, 11u> local {};
	constexpr std::array<size_t, 11u> LocalLimits {
	    0x10000u, 0x80u, 0x10000u, 0x80u, 0x10000u, 0x10000u, 0x10000u, 0x120u, 0x10000u, 0x10000u, 0x10000u};
	const auto mesh_slot = a209_indexed ? 5u : 6u;
	const auto local_count = a209_indexed ? 9u : 11u;
	for (uint32_t i = 0u; i < local_count; ++i) {
		const auto role = fmt::format("175d-gs-frame-{:04x}", i * 16u);
		local[i] = descriptor(role, frame, i * 16u);
		if (i != mesh_slot || (local[i].Stride() == 1u && local[i].fields[3] == 0x30005004u)) {
			snapshot(role, local[i], LocalLimits[i]);
		}
	}
	const auto low = draw.shader.Value(GsUser + 8u).value_or(0u);
	const auto high = draw.shader.Value(GsUser + 9u).value_or(0u);
	const auto packed_size = uint64_t {high >> 12u} << 4u;
	const auto packed_address = (uint64_t {high & 0xfffu} << 36u) | uint64_t {low} << 4u;
	std::vector<std::byte> packed;
	constexpr size_t MaxPacked = 0x20000u;
	if (packed_size >= 0x80u && packed_size <= MaxPacked) {
		packed.resize(packed_size);
		if (!ReadFiveTargetInput(capture, "175d-gs-packed-before.storage.bin", packed_address, packed,
		                         earlier, MaxPacked)) {
			packed.clear();
		}
	}

	const auto images = descriptor("175d-gs-global-0010", global, 0x10u);
	const auto samplers = descriptor("175d-gs-global-0000", global, 0u);
	for (const auto offset : {0x400u, 0x410u, 0x430u}) {
		std::array<uint32_t, 4u> sampler {};
		if (samplers.Stride() == 16u) {
			window(fmt::format("175d-gs-sampler-{:04x}-before.bin", offset),
			       samplers, offset, std::span(sampler));
		}
	}
	const auto texture_backing = [&](const std::string& role, const ShaderTextureResource& view) {
		if (view.Type() != Prospero::ImageType::kColor1D) {
			CaptureWorldLayerTextureBacking(capture, role, view, earlier, textures, true);
			return;
		}
		const auto width = uint32_t {view.Width5()} + 1u;
		TileTextureElementLayout elements {};
		if (view.TileMode() != Prospero::TileMode::kLinear || width > 8192u || view.Height5() != 0u ||
		    view.BaseLevel() != 0u || view.LastLevel() != 0u || view.MaxMip() != 0u ||
		    view.fields[4] != 0u || view.ArrayPitch() != 0u || view.MetaCompress() || view.WriteCompress() ||
		    view.MetaAddr() != 0u || !TileGetTextureElementLayout(view.Format(), elements) ||
		    elements.texel_width != 1u || elements.texel_height != 1u) {
			manifest.Printf("%s has no checked linear 1D texture backing\n", role.c_str());
			return;
		}
		TileSizeAlign size {};
		TileGetTextureSize(view.Format(), width, 1u, 1u, view.TileMode(), &size, nullptr, nullptr);
		if (size.size != 0u && size.size <= MaxFileBytes && size.align != 0u &&
		    (view.Base40() & (size.align - 1u)) == 0u) {
			std::vector<std::byte> data(size.size);
			ReadFiveTargetInput(capture, role + "-before.storage.bin", view.Base40(), data, earlier);
		}
	};
	const auto texture_slot = [&](const std::string& role, uint32_t slot) {
		ShaderTextureResource view {};
		if (images.Stride() == 32u && slot < images.NumRecords() &&
		    window(role + "-tsharp.bin", images, uint64_t {slot} * 32u, std::span(view.fields))) {
			texture_backing(role, view);
		}
	};
	const auto material = descriptor("175d-gs-scene-0560", scene, 0x560u);
	if (const auto material_offset = draw.shader.Value(GsUser + 11u); material_offset && (*material_offset & 3u) == 0u) {
		std::array<uint32_t, 1u> atlas {};
		if (window("175d-gs-material-atlas-slot-before.bin", material, uint64_t {*material_offset} + 8u,
		           std::span(atlas))) {
			texture_slot("175d-gs-material-atlas", atlas[0]);
		}
	}
	for (const auto offset : {0x650u, 0x7b0u, 0x930u, 0x990u, 0x9d0u, 0xb10u, 0xc90u,
	                          0xd50u, 0xd90u, 0xef0u, 0x1030u, 0x10d0u, 0x1110u, 0x1130u}) {
		const auto role = fmt::format("175d-gs-scene-{:04x}", offset);
		ShaderTextureResource view {};
		if (read(role + "-tsharp.bin", AddOffset(scene, offset), std::span(view.fields))) {
			texture_backing(role, view);
		}
	}
	ShaderTextureResource inline_atlas {};
	const auto atlas_offset = a209_indexed ? 0xa0u : 0xc0u;
	const auto atlas_role = a209_indexed ? "a209-gs-frame-00a0" : "175d-gs-frame-00c0";
	if (read(fmt::format("{}-tsharp.bin", atlas_role), AddOffset(frame, atlas_offset),
	         std::span(inline_atlas.fields))) {
		texture_backing(atlas_role, inline_atlas);
	}

	const auto state = descriptor("175d-gs-scene-0320", scene, 0x320u);
	const auto lighting = descriptor("175d-gs-scene-0370", scene, 0x370u);
	const auto wind = descriptor("175d-gs-scene-01c0", scene, 0x1c0u);
	// The previous-pose shader reads the second wind record as well.
	const auto wind_bytes = wind.Stride() == 0x2a8u && wind.NumRecords() == 2u &&
	                            wind.fields[3] == 0x5204u
	                            ? 0x550u : 0x280u;
	for (const auto& [role, view, bytes] : {
	         std::tuple {"175d-gs-state-before.bin", state, 0x7f4u},
	         std::tuple {"175d-gs-lighting-before.bin", lighting, 0x610u},
	         std::tuple {"175d-gs-wind-before.bin", wind, wind_bytes},
	     }) {
		std::vector<std::byte> data(bytes);
		window(role, view, 0u, std::span(data));
	}
	const auto entities = descriptor("175d-gs-scene-0590", scene, 0x590u);
	const auto entity_style = descriptor("175d-gs-scene-0190", scene, 0x190u);
	std::array<uint32_t, 1u> entity {}, style {};
	if (window("175d-gs-entity-selector-before.bin", local[3], 0x14u, std::span(entity)) &&
	    entities.Stride() == 48u &&
	    window("175d-gs-entity-style-selector-before.bin", entities, uint64_t {entity[0]} * 48u + 0x24u,
	           std::span(style))) {
		std::array<std::byte, 0x4cu> values {};
		window("175d-gs-entity-style-before.bin", entity_style, uint64_t {style[0] & 0xffffu} * 0x4cu,
		       std::span(values));
	}
	const auto quadrants = descriptor("175d-gs-scene-04a0", scene, 0x4a0u);
	std::array<uint32_t, 6u> quadrant_data {};
	if (window("175d-gs-quadrant-slots-before.bin", quadrants, 0u, std::span(quadrant_data))) {
		for (uint32_t i = 0u; i < 4u; ++i) {
			texture_slot(fmt::format("175d-gs-quadrant-{:02x}", i), quadrant_data[i + 2u]);
		}
	}
	const auto decals = descriptor("175d-gs-scene-0530", scene, 0x530u);
	snapshot("175d-gs-scene-0530", decals, 0x20000u);
	for (const auto offset : {0x200u, 0x3e0u}) {
		const auto role = fmt::format("175d-gs-scene-{:04x}", offset);
		snapshot(role, descriptor(role, scene, offset), 0x20000u);
	}
	if (IsPointBuffer(decals) && decals.Stride() == 0x90u && decals.NumRecords() <= 64u) {
		for (uint32_t row = 0u; row < decals.NumRecords(); ++row) {
			std::array<uint32_t, 1u> slot {};
			const auto role = fmt::format("175d-gs-scene-0530-row-{:02x}", row);
			if (window(role + "-texture-slot-before.bin", decals, uint64_t {row} * 0x90u + 0x8cu,
			           std::span(slot))) {
				texture_slot(role, slot[0]);
			}
		}
	}

	if (a209_indexed) {
		// These bytes still require the matching released 5444/6D9F or 368F/6D9F receipt.
		const auto table = descriptor("a209-gs-global-0020", global, 0x20u);
		std::array<uint32_t, 1> tag {}, slot {};
		const auto tag_offset = (selector << 2u) & 0x1ffffffcu;
		if (material.Stride() != 1u || material.fields[3] != 0x30005004u ||
		    state.Stride() != 0x7fcu || state.NumRecords() != 1u || state.fields[3] != 0x5204u ||
		    table.Stride() != 16u || table.NumRecords() != 0x30000u || table.fields[3] != 0x5204u ||
		    !window("a209-gs-compact-tag.bin", material, tag_offset, std::span(tag)) ||
		    !window("a209-gs-compact-slot.bin", state, 0x7f8u, std::span(slot)) ||
		    slot[0] >= table.NumRecords()) {
			return;
		}
		const auto members = A209CompactCaptureCount(mode, tag[0], points);
		if (!members) {
			manifest.Printf("A209 tag has no measured compact list extent for this launch\n");
			return;
		}
		ShaderBufferResource list {};
		if (window("a209-gs-compact-list-vsharp.bin", table, uint64_t {slot[0]} * 16u,
		           std::span(list.fields)) &&
		    list.Stride() == 4u && list.NumRecords() == 0x40000u &&
		    (list.fields[3] == 0x5204u || list.fields[3] == 0x14204u)) {
			const auto first = uint64_t {tag[0] & 0x7fffu} * 16u * sizeof(uint32_t);
			std::vector<uint32_t> entries(*members);
			window("a209-gs-compact-list-before.bin", list, first, std::span(entries));
		}
		return;
	}

	const auto& mesh = local[6];
	std::array<uint32_t, 1u> header {};
	if (packed.empty() || mesh.Stride() != 1u || mesh.fields[3] != 0x30005004u ||
	    mesh.GetSize() > LocalLimits[6] ||
	    !window("175d-gs-mesh-count-before.bin", mesh, 0u, std::span(header))) {
		return;
	}
	const auto clusters = header[0] & 0x1ffffu;
	if (clusters == 0u) {
		return;
	}
	// Selector zero uses the point quotient as object-remap index and remainder as cluster index.
	std::vector<uint32_t> selected(std::min(clusters, points));
	std::iota(selected.begin(), selected.end(), 0u);
	std::vector<uint16_t> vertices;
	if (!CaptureFiveTargetMesh(capture, draw, mesh, selected, &vertices, window)) {
		return;
	}
	uint32_t joint_header = 0u;
	std::memcpy(&joint_header, packed.data() + 0x20u, sizeof(joint_header));
	const auto start = (joint_header >> 7u) & ~3u;
	const auto stride = (joint_header >> 3u) & 60u;
	const bool byte_joints = (joint_header & 15u) == 5u;
	const auto width = byte_joints ? 4u : 16u;
	std::set<uint32_t> joints;
	for (const auto vertex : vertices) {
		const auto offset = uint64_t {start} + uint64_t {vertex} * stride;
		if (offset > packed.size() || width > packed.size() - offset) {
			manifest.Printf("175d-gs vertex %u has no checked joint backing\n", vertex);
			continue;
		}
		for (uint32_t component = 0u; component < 4u; ++component) {
			uint32_t joint = 0u;
			if (byte_joints) {
				joint = std::to_integer<uint32_t>(packed[offset + component]);
			} else {
				std::memcpy(&joint, packed.data() + offset + 4u * component, sizeof(joint));
			}
			joints.insert(joint & 0xfffu);
		}
	}
	const auto palette = descriptor("175d-gs-scene-0050", scene, 0x50u);
	std::array<uint32_t, 2u> defaults {};
	if (palette.Stride() != 48u || local[9].Stride() != 4u ||
	    !window("175d-gs-pose-defaults-before.bin", local[1], 0x30u, std::span(defaults))) {
		return;
	}
	std::set<uint32_t> bases;
	for (uint32_t i = 0u; i <= (points - 1u) / clusters; ++i) {
		std::array<uint32_t, 1u> object {};
		if (!window(fmt::format("175d-gs-object-remap-{:02x}-before.bin", i), local[9], uint64_t {i} * 4u,
		            std::span(object))) {
			continue;
		}
		for (const auto [slot, fallback] : {std::pair {8u, defaults[0]}, std::pair {4u, defaults[1]}}) {
			std::array<uint32_t, 1u> pose {};
			if (local[slot].Stride() == 4u &&
			    window(fmt::format("175d-gs-pose-base-{:02x}-{:02x}-before.bin", i, slot), local[slot],
			           uint64_t {object[0] & 0xffffu} * 4u, std::span(pose))) {
				bases.insert(pose[0] == UINT32_MAX ? fallback : pose[0]);
			}
		}
	}
	// Capture a conservative union for both poses. Shader liveness and joint weights are
	// proved by native verification before any runtime admission.
	constexpr size_t MaxPaletteRows = 4096u;
	std::set<uint32_t> palette_rows;
	for (const auto base : bases) {
		for (const auto joint : joints) {
			if (base < palette.NumRecords() && joint < palette.NumRecords() - base) {
				palette_rows.insert(base + joint);
				if (palette_rows.size() > MaxPaletteRows) {
					manifest.Printf("175d-gs selected palette union exceeds %zu rows\n", MaxPaletteRows);
					return;
				}
			}
		}
	}
	for (const auto row : palette_rows) {
		std::array<std::byte, 48u> transforms {};
		window(fmt::format("175d-gs-palette-{:05x}-before.bin", row), palette,
		       uint64_t {row} * transforms.size(), std::span(transforms));
	}
}

void CaptureWorldEaf9Resources(DrawCapture& capture, const NeoGraphics::FirstDraw& draw,
                               std::span<const PriorWrite> earlier, TextureCaptureBudget& budget) {
	constexpr size_t MaxStreamBytes = 0x20000u;
	const auto read = [&](std::string_view role, uint64_t address, auto data) {
		return ReadFiveTargetInput(capture, role, address, std::as_writable_bytes(data), earlier);
	};
	const auto descriptor = [&](std::string_view role, uint64_t root, uint32_t offset) {
		ShaderBufferResource view {};
		read(role, AddOffset(root, offset), std::span(view.fields));
		return view;
	};
	const auto buffer = [&](std::string_view role, const ShaderBufferResource& view, uint64_t offset, size_t bytes) {
		if (!IsPointBuffer(view) || bytes == 0u || bytes > MaxStreamBytes || offset > view.GetSize() ||
		    bytes > view.GetSize() - offset) {
			return;
		}
		std::vector<std::byte> data(bytes);
		ReadFiveTargetBuffer(capture, role, view, offset, data, earlier, MaxStreamBytes);
	};
	const auto global = SharedPointUserPointer(draw, 0u);
	const auto scene = SharedPointUserPointer(draw, 2u);
	const auto local = SharedPointUserPointer(draw, 4u);
	const auto user6 = SharedPointUserPointer(draw, 6u);
	const auto packed_low = draw.shader.Value(Pm4::SPI_SHADER_USER_DATA_GS_0 + 8u).value_or(0u);
	const auto packed_high = draw.shader.Value(Pm4::SPI_SHADER_USER_DATA_GS_0 + 9u).value_or(0u);
	const auto packed_address = (uint64_t {packed_high & 0xfffu} << 36u) | (uint64_t {packed_low} << 4u);
	const auto packed_bytes = size_t {packed_high >> 12u} << 4u;
	if (packed_bytes != 0u && packed_bytes <= MaxStreamBytes) {
		std::vector<std::byte> data(packed_bytes);
		ReadFiveTargetInput(capture, "eaf9-packed-before.bin", packed_address, data, earlier, MaxStreamBytes);
	}
	const auto mesh = descriptor("eaf9-mesh-vsharp.bin", local, 0x20u);
	buffer("eaf9-mesh-before.bin", mesh, 0u, mesh.GetSize());
	const auto scales = descriptor("eaf9-scale-vsharp.bin", local, 0x30u);
	buffer("eaf9-scale-before.bin", scales, 0x44u, 8u);
	const auto model = descriptor("eaf9-model-vsharp.bin", local, 0x40u);
	buffer("eaf9-model-before.bin", model, 0u, 0x80u);

	std::array<uint32_t, 4> frame {};
	if (read("eaf9-frame-pointers.bin", AddOffset(local, 0x50u), std::span(frame))) {
		std::array<std::byte, 0x80> matrices {};
		const auto address = NeoPm4::DecodeAddress(frame[0], frame[1]);
		read("eaf9-frame-matrices-before.bin", AddOffset(address, 0x160u), std::span(matrices));
		read("c222-frame-before.bin", AddOffset(address, 0xc0u), std::span(matrices).first<8>());
		read("eaf9-previous-frame-before.bin", NeoPm4::DecodeAddress(frame[2], frame[3]),
		     std::span(matrices).first<16>());
	}
	std::array<uint32_t, 2> constants {};
	if (read("eaf9-user06-pointer.bin", user6, std::span(constants))) {
		std::array<std::byte, 0x30> values {};
		read("eaf9-user06-before.bin", NeoPm4::DecodeAddress(constants[0], constants[1]), std::span(values));
	}

	const auto controls = descriptor("eaf9-controls-vsharp.bin", local, 0x10u);
	std::array<uint32_t, 3> local_words {};
	if (IsPointBuffer(controls) && ReadFiveTargetBuffer(capture, "eaf9-controls-before.bin", controls, 0xcu,
	                           std::as_writable_bytes(std::span(local_words)), earlier)) {
		const auto entities = descriptor("eaf9-entity-vsharp.bin", scene, 0x590u);
		std::array<uint32_t, 1> entity {};
		if (IsPointBuffer(entities) && ReadFiveTargetBuffer(capture, "eaf9-entity-before.bin", entities,
		                           uint64_t {local_words[2]} * 48u, std::as_writable_bytes(std::span(entity)), earlier)) {
			const auto lighting = descriptor("eaf9-lighting-vsharp.bin", scene, 0x490u);
			buffer("eaf9-lighting-before.bin", lighting, uint64_t {entity[0] & 0xffffu} * 8u, 4u);
		}
	}
	for (const auto [offset, bytes]: {std::pair {0x320u, 0x360u}, std::pair {0x370u, 0x6c8u}}) {
		const auto role = fmt::format("c222-scene-{:04x}", offset);
		const auto view = descriptor(role + "-vsharp.bin", scene, offset);
		buffer(role + "-before.bin", view, 0u, bytes);
	}
	for (const auto offset: {0x670u, 0xa90u, 0xad0u}) {
		const auto role = fmt::format("c222-scene-{:04x}", offset);
		ShaderTextureResource texture {};
		if (read(role + "-tsharp.bin", AddOffset(scene, offset), std::span(texture.fields))) {
			CaptureFiveTargetTextureBacking(capture, role, texture, earlier, budget, true);
		}
	}
	const auto arena = descriptor("eaf9-material-arena-vsharp.bin", scene, 0x560u);
	const auto material = draw.shader.Value(Pm4::SPI_SHADER_USER_DATA_GS_0 + 11u);
	const auto textures = descriptor("eaf9-texture-table-vsharp.bin", global, 0x10u);
	std::array<uint32_t, 5> slots {};
	if (material && IsPointBuffer(arena) && IsPointBuffer(textures) && textures.Stride() == 32u &&
	    ReadFiveTargetBuffer(capture, "eaf9-material-before.bin", arena, *material,
	                         std::as_writable_bytes(std::span(slots)), earlier)) {
		std::set<uint32_t> unique(slots.begin(), slots.end());
		for (const auto slot: unique) {
			const auto role = fmt::format("eaf9-texture-{:05x}", slot);
			ShaderTextureResource texture {};
			if (!ReadFiveTargetBuffer(capture, role + "-tsharp.bin", textures, uint64_t {slot} * 32u,
			                          std::as_writable_bytes(std::span(texture.fields)), earlier)) {
				continue;
			}
			if (texture.Type() != Prospero::ImageType::kColor1D) {
				CaptureFiveTargetTextureBacking(capture, role, texture, earlier, budget, true);
				continue;
			}
			const auto width = uint32_t {texture.Width5()} + 1u;
			TileTextureElementLayout elements {};
			if (texture.TileMode() != Prospero::TileMode::kLinear || width > 4096u || texture.Height5() != 0u ||
			    texture.BaseLevel() != 0u || texture.LastLevel() != 0u || texture.MaxMip() != 0u ||
			    texture.fields[4] != 0u || texture.ArrayPitch() != 0u || texture.BCSwizzle() != 0u ||
			    texture.MetaCompress() || texture.WriteCompress() || texture.MetaAddr() != 0u ||
			    !TileGetTextureElementLayout(texture.Format(), elements) || elements.texel_width != 1u ||
			    elements.texel_height != 1u) {
				capture.Manifest().Printf("%s has no checked linear atlas layout\n", role.c_str());
				continue;
			}
			TileSizeAlign size {};
			TileGetTextureSize(texture.Format(), width, 1u, 1u, texture.TileMode(), &size, nullptr, nullptr);
			if (size.size != 0u && size.align != 0u && texture.Base40() % size.align == 0u) {
				const NeoDrawResources::IndexedTextureStorage storage {texture.Base40(), size.size,
				                                                       uint64_t {width} * elements.bytes, size.align};
				CaptureBoundedTextureBacking(capture, role.c_str(), storage, earlier, budget, 0x40000u);
			}
		}
	}
}

void CaptureWorldE075Resources(DrawCapture& capture, const NeoGraphics::FirstDraw& draw,
                               std::span<const PriorWrite> earlier, TextureCaptureBudget& budget,
                               std::span<const uint32_t> clusters) {
	const auto read = [&](std::string_view role, uint64_t address, auto words) {
		return ReadFiveTargetInput(capture, role, address, std::as_writable_bytes(words), earlier);
	};
	const auto descriptor = [&](std::string_view role, uint64_t base, uint32_t offset) {
		ShaderBufferResource view {};
		read(role, AddOffset(base, offset), std::span(view.fields));
		return view;
	};
	const auto window = [&](std::string_view role, const ShaderBufferResource& view, uint64_t offset, auto words) {
		return ReadFiveTargetBuffer(capture, role, view, offset, std::as_writable_bytes(words), earlier);
	};
	const auto global = SharedPointUserPointer(draw, 0u);
	const auto scene = SharedPointUserPointer(draw, 2u);
	const auto local = SharedPointUserPointer(draw, 4u);
	const auto user6 = SharedPointUserPointer(draw, 6u);
	std::array<uint32_t, 0xeb0 / 4u> scene_table {};
	read("e075-scene-before.bin", scene, std::span(scene_table));
	std::array<uint32_t, 2> pointers {};
	std::array<uint32_t, 0x13c / 4u> constants {};
	std::span<const uint32_t> draw_constants;
	if (read("e075-draw-pointer.bin", user6, std::span(pointers)) &&
	    read("e075-draw-before.bin", NeoPm4::DecodeAddress(pointers[0], pointers[1]), std::span(constants))) {
		draw_constants = constants;
	}
	if (read("e075-frame-pointer.bin", AddOffset(local, 0x50u), std::span(pointers))) {
		std::array<uint32_t, 4> frame {};
		read("1e5e-frame-00c0-before.bin", AddOffset(NeoPm4::DecodeAddress(pointers[0], pointers[1]), 0xc0u),
		     std::span(frame));
	}
	const auto coeff = descriptor("1e5e-frame-coeff-vsharp.bin", local, 0x30u);
	std::array<uint32_t, 0x54 / 4u> coeffs {};
	window("1e5e-frame-coeff-before.bin", coeff, 0u, std::span(coeffs));
	const auto samplers = descriptor("1e5e-sampler-table-vsharp.bin", global, 0u);
	for (const auto offset: {0x420u, 0x430u, 0x4b0u, 0x520u}) {
		std::array<uint32_t, 4> sampler {};
		window(fmt::format("1e5e-sampler-{:04x}.bin", offset), samplers, offset, std::span(sampler));
	}
	for (const auto [offset, bytes]: {std::pair {0x290u, 8u}, std::pair {0x320u, 0x228u},
	                                 std::pair {0x370u, 0x62cu}}) {
		const auto role = fmt::format("1e5e-scene-{:04x}", offset);
		const auto view = descriptor(role + "-vsharp.bin", scene, offset);
		std::vector<std::byte> values(bytes);
		ReadFiveTargetBuffer(capture, role + "-before.bin", view, 0u, values, earlier);
	}
	for (const auto offset: {0x670u, 0xdf0u, 0xe70u, 0xe90u}) {
		const auto role = fmt::format("1e5e-scene-{:04x}", offset);
		ShaderTextureResource texture {};
		if (read(role + "-tsharp.bin", AddOffset(scene, offset), std::span(texture.fields))) {
			CaptureFiveTargetTextureBacking(capture, role, texture, earlier, budget, true);
		}
	}
	std::set<uint32_t> slots;
	const auto materials = descriptor("e075-material-arena-vsharp.bin", scene, 0x560u);
	const auto material = draw.shader.Value(Pm4::SPI_SHADER_USER_DATA_PS_0 + 11u);
	std::array<uint32_t, 7> material_slots {};
	if (material && window("e075-material-row-before.bin", materials, *material, std::span(material_slots))) {
		slots.insert(material_slots.begin(), material_slots.end());
	}
	const auto entities = descriptor("1e5e-entity-vsharp.bin", scene, 0x590u);
	const auto controls = descriptor("1e5e-entity-control-vsharp.bin", local, 0x10u);
	std::array<uint32_t, 1> entity_control {};
	window("1e5e-entity-control-0000-before.bin", controls, 0u, std::span(entity_control));
	window("1e5e-entity-control-000c-before.bin", controls, 0xcu, std::span(entity_control));
	std::array<uint32_t, 1> entity {}, tint_index {};
	if (window("1e5e-entity-index-before.bin", controls, 0x14u, std::span(entity)) &&
	    window("1e5e-entity-tint-index-before.bin", entities, uint64_t {entity[0]} * 48u + 0x10u,
	           std::span(tint_index))) {
		const auto tints = descriptor("1e5e-tint-table-vsharp.bin", scene, 0x2c0u);
		std::array<uint32_t, 6> tint {};
		if (window("1e5e-tint-row-before.bin", tints, uint64_t {tint_index[0] >> 16u} * 24u, std::span(tint)) &&
		    (tint[3] & 0x80000000u) == 0u) {
			slots.insert(tint[4]);
			slots.insert(tint[5]);
		}
	}
	const auto textures = descriptor("1e5e-texture-table-vsharp.bin", global, 0x10u);
	for (const auto slot: slots) {
		const auto role = fmt::format("1e5e-texture-{:05x}", slot);
		ShaderTextureResource texture {};
		if (window(role + "-tsharp.bin", textures, uint64_t {slot} * 32u, std::span(texture.fields))) {
			CaptureFiveTargetTextureBacking(capture, role, texture, earlier, budget, true);
		}
	}
	constexpr auto GsUser = Pm4::SPI_SHADER_USER_DATA_GS_0;
	const auto low = draw.shader.Value(GsUser + 8u).value_or(0u);
	const auto high = draw.shader.Value(GsUser + 9u).value_or(0u);
	const auto address = (uint64_t {high & 0xfffu} << 36u) | (uint64_t {low} << 4u);
	const auto bytes = size_t {high >> 12u} << 4u;
	constexpr size_t MaxPacked = 0x20000u;
	std::vector<uint32_t> packed;
	if (bytes != 0u && bytes <= MaxPacked) {
		packed.resize(bytes / 4u);
		if (!ReadFiveTargetInput(capture, "e075-packed-before.bin", address,
		                         std::as_writable_bytes(std::span(packed)), earlier, MaxPacked)) {
			packed.clear();
		}
	}
	std::vector<uint32_t> mesh_clusters(clusters.begin(), clusters.end());
	for (auto& cluster: mesh_clusters) {
		cluster &= 0xffffu;
	}
	const FiveTargetProfiles profile {.indirect = true, .new_pixel = true, .six_targets = true};
	CaptureFiveTargetGeometryResources(capture, draw, earlier, profile, packed, mesh_clusters, draw_constants, budget);
}

void CaptureWorldE959Resources(DrawCapture& capture, const NeoGraphics::FirstDraw& draw,
                               std::span<const PriorWrite> earlier, TextureCaptureBudget& budget) {
	constexpr size_t MaxStreamBytes = 0x90000u;
	const auto read = [&](std::string_view role, uint64_t address, auto data) {
		return ReadFiveTargetInput(capture, role, address, std::as_writable_bytes(data), earlier);
	};
	const auto descriptor = [&](std::string_view role, uint64_t root, uint32_t offset) {
		ShaderBufferResource view {};
		read(role, AddOffset(root, offset), std::span(view.fields));
		return view;
	};
	const auto snapshot = [&](std::string_view role, const ShaderBufferResource& view, uint32_t offset, size_t bytes) {
		if (bytes == 0u || bytes > MaxStreamBytes || offset > view.GetSize() || bytes > view.GetSize() - offset) {
			capture.Manifest().Printf("%.*s lacks a bounded input span\n",
			                          static_cast<int>(role.size()), role.data());
			return;
		}
		std::vector<std::byte> data(bytes);
		ReadFiveTargetBuffer(capture, role, view, offset, data, earlier, MaxStreamBytes);
	};
	const auto pointer = [&](std::string_view role, uint64_t address) {
		std::array<uint32_t, 2> words {};
		return read(role, address, std::span(words)) ? NeoPm4::DecodeAddress(words[0], words[1]) : 0u;
	};
	const auto texture = [&](const std::string& role, const ShaderTextureResource& view) {
		CaptureWorldLayerTextureBacking(capture, role, view, earlier, budget, true);
	};

	const auto global = SharedPointUserPointer(draw, 0u);
	const auto scene = UserPointer(draw, Pm4::SPI_SHADER_USER_DATA_PS_0 + 2u);
	const auto frame = SharedPointUserPointer(draw, 4u);
	const auto mesh = descriptor("gx-world-frame-0020-vsharp.bin", frame, 0x20u);
	if (mesh.Stride() == 1u) {
		snapshot("gx-world-frame-0020-before.storage.bin", mesh, 0u, mesh.GetSize());
	} else {
		capture.Manifest().Printf("GS5DEE mesh does not have a raw V#\n");
	}
	const auto local = descriptor("gx-world-frame-0010-vsharp.bin", frame, 0x10u);
	const auto scalars = descriptor("gx-world-frame-0030-vsharp.bin", frame, 0x30u);
	const auto model = descriptor("gx-world-frame-0040-vsharp.bin", frame, 0x40u);
	snapshot("gx-world-frame-0010-000c-before.bin", local, 0xcu, 4u);
	snapshot("gx-world-frame-0030-0044-before.bin", scalars, 0x44u, 8u);
	snapshot("gx-world-frame-0040-before.storage.bin", model, 0u, 0x80u);
	const auto matrices = pointer("gx-world-frame-0050-pointer.bin", AddOffset(frame, 0x50u));
	const auto clip = pointer("gx-world-frame-0058-pointer.bin", AddOffset(frame, 0x58u));
	std::array<std::byte, 0x80> transform_words {};
	std::array<std::byte, 0x10> constants {};
	read("gx-world-frame-matrix-0160-before.bin", AddOffset(matrices, 0x160u), std::span(transform_words));
	read("gx-world-frame-0050-00c0-before.bin", AddOffset(matrices, 0xc0u), std::span(constants));
	read("gx-world-frame-0058-before.bin", clip, std::span(constants));
	const auto low = draw.shader.Value(Pm4::SPI_SHADER_USER_DATA_GS_0 + 8u).value_or(0u);
	const auto high = draw.shader.Value(Pm4::SPI_SHADER_USER_DATA_GS_0 + 9u).value_or(0u);
	const auto packed_size = uint64_t {high >> 12u} << 4u;
	if (packed_size >= 0x80u && packed_size <= MaxStreamBytes) {
		const auto packed = (NeoPm4::DecodeAddress(low, high) << 4u) & ((uint64_t {1} << 48u) - 1u);
		std::vector<std::byte> bytes(packed_size);
		ReadFiveTargetInput(capture, "gx-world-gs-packed-stream-before.storage.bin", packed, bytes, earlier,
		                    MaxStreamBytes);
	} else {
		capture.Manifest().Printf("GS5DEE packed vertex extent is outside the capture cap\n");
	}

	// The compiled E959 program constructs its sampler words in SGPRs.
	for (const auto offset : {0x670u, 0xa90u, 0xad0u, 0xb50u, 0xc90u}) {
		const auto role = fmt::format("gx-world-e959-scene-{:04x}", offset);
		ShaderTextureResource view {};
		if (read(role + "-tsharp.bin", AddOffset(scene, offset), std::span(view.fields))) {
			texture(role, view);
		}
	}
	const auto draw_scalars = descriptor("gx-world-scene-01c0-vsharp.bin", scene, 0x1c0u);
	snapshot("gx-world-e959-scene-01c0-00a0-before.bin", draw_scalars, 0xa0u, 0x18u);
	snapshot("gx-world-e959-scene-01c0-00e0-before.bin", draw_scalars, 0xe0u, 0x18u);
	snapshot("gx-world-e959-scene-01c0-0100-before.bin", draw_scalars, 0x100u, 0x1cu);
	const auto lighting = descriptor("gx-world-scene-0320-vsharp.bin", scene, 0x320u);
	snapshot("gx-world-e959-scene-0320-0160-before.bin", lighting, 0x160u, 0x200u);
	const auto surface = descriptor("gx-world-scene-0370-vsharp.bin", scene, 0x370u);
	snapshot("gx-world-e959-scene-0370-0130-before.bin", surface, 0x130u, 0x18u);
	snapshot("gx-world-e959-scene-0370-05f0-before.bin", surface, 0x5f0u, 0x1c0u);

	const auto table = descriptor("gx-world-global-0010-vsharp.bin", global, 0x10u);
	const auto capture_slot = [&](const std::string& role, uint32_t index) {
		ShaderTextureResource view {};
		if (table.Stride() == sizeof(view) && index < table.NumRecords() &&
		    ReadFiveTargetBuffer(capture, role + "-tsharp.bin", table, uint64_t {index} * sizeof(view),
		                         std::as_writable_bytes(std::span(view.fields)), earlier)) {
			texture(role, view);
		} else {
			capture.Manifest().Printf("%s has no checked T# slot %u\n", role.c_str(), index);
		}
	};
	const auto material = descriptor("gx-world-scene-0560-vsharp.bin", scene, 0x560u);
	if (const auto offset = draw.shader.Value(Pm4::SPI_SHADER_USER_DATA_PS_0 + 11u); offset) {
		std::array<uint32_t, 4> slots {};
		if (ReadFiveTargetBuffer(capture, "gx-world-e959-material-before.bin", material, *offset,
		                         std::as_writable_bytes(std::span(slots)), earlier)) {
			for (size_t i = 0; i < slots.size(); ++i) {
				capture_slot(fmt::format("gx-world-e959-material-{:04x}", i * 4u), slots[i]);
			}
		}
	}
	const auto layer_table = descriptor("gx-world-scene-0530-vsharp.bin", scene, 0x530u);
	uint32_t layer_count = 0;
	if (!ReadFiveTargetBuffer(capture, "gx-world-e959-layer-count-before.bin", draw_scalars, 0u,
	                           std::as_writable_bytes(std::span(&layer_count, 1)), earlier)) {
		return;
	}
	constexpr uint32_t LayerBytes = 0x90u;
	if (layer_count > 128u || uint64_t {layer_count} * LayerBytes > layer_table.GetSize()) {
		capture.Manifest().Printf("PSE959 layer count %u exceeds the bounded table snapshot\n", layer_count);
		return;
	}
	for (uint32_t row = 0u; row < layer_count; ++row) {
		std::array<uint32_t, LayerBytes / 4u> words {};
		const auto role = fmt::format("gx-world-e959-layer-{:02x}", row);
		if (ReadFiveTargetBuffer(capture, role + "-before.bin", layer_table, uint64_t {row} * LayerBytes,
		                         std::as_writable_bytes(std::span(words)), earlier)) {
			capture_slot(role, words[0x8cu / 4u]);
		}
	}
}

enum class WorldSparseArrayProfile { A93a, Ps112b };

// These views map the sampled mip tail of each layer separately.
bool CaptureWorldSparseArray(DrawCapture& capture, const std::string& role,
                             const ShaderTextureResource& view, std::span<const PriorWrite> earlier,
                             TextureCaptureBudget& budget, WorldSparseArrayProfile shader_profile) {
	struct Profile {
		WorldSparseArrayProfile shader_profile;
		std::array<uint32_t, 7> controls;
		uint64_t layer_stride;
	};
	constexpr uint64_t TailBytes = 0x10000u;
	constexpr std::array profiles {
	    Profile {WorldSparseArrayProfile::A93a,
	             {0xca900000u, 0x007fc07fu, 0xd0971facu, 1u, 0x00700070u, 0u, 0u}, 0x30000u},
	    Profile {WorldSparseArrayProfile::A93a,
	             {0xc3800000u, 0x003fc03fu, 0xd0962facu, 1u, 0x00700060u, 0u, 0u}, 0x60000u},
	    Profile {WorldSparseArrayProfile::A93a,
	             {0xcb100000u, 0x007fc07fu, 0xd097222cu, 2u, 0x00700070u, 0u, 0u}, 0x60000u},
	    Profile {WorldSparseArrayProfile::Ps112b,
	             {0xcb100000u, 0x007fc07fu, 0xd097222cu, 1u, 0x00700070u, 0u, 0u}, 0x60000u},
	};
	const std::array controls {view.fields[1] & 0xffffff00u, view.fields[2], view.fields[3], view.fields[4],
	                           view.fields[5], view.fields[6], view.fields[7]};
	const auto profile = std::ranges::find_if(profiles, [&](const auto& candidate) {
		return candidate.shader_profile == shader_profile && candidate.controls == controls;
	});
	if (profile == profiles.end()) {
		return false;
	}
	const auto storage = DescribeFiveTargetArrayStorage(view);
	const auto layers = uint32_t {view.Depth()} + 1u;
	const auto levels = uint32_t {view.MaxMip()} + 1u;
	const TileSurfaceDescription shape {
	    view.Format(), view.TileMode(), TileSurfaceDimension::Dim2D,
	    uint32_t {view.Width5()} + 1u, uint32_t {view.Height5()} + 1u, 1u, levels, layers};
	TileSurfaceLayout layout {};
	std::array<TileMipLayout, 16> mips {};
	if (!storage || !TileGetTiledTextureLayout(shape, layout, mips.data()) ||
	    layout.block_slice_size != profile->layer_stride || storage->bytes != layout.total_size ||
	    layout.total_size != profile->layer_stride * layers || storage->alignment != TailBytes ||
	    view.BaseLevel() != layout.first_tail_level || view.LastLevel() + 1u != levels ||
	    !std::ranges::all_of(std::span(mips).first(levels).subspan(view.BaseLevel()), [](const auto& mip) {
		    return mip.offset == 0u && mip.size == TailBytes;
	    }) ||
	    std::ranges::any_of(std::span(mips).first(view.BaseLevel()), [](const auto& mip) {
		    return mip.offset < TailBytes;
	    })) {
		capture.Manifest().Printf("%s has no checked sparse array mip tail\n", role.c_str());
		return true;
	}
	capture.Manifest().Printf("%s samples mips %u..%u of %u layers at guest layer stride 0x%" PRIx64 "\n",
	                          role.c_str(), view.BaseLevel(), view.LastLevel(), layers, profile->layer_stride);
	for (uint32_t layer = 0; layer < layers; ++layer) {
		const auto name = fmt::format("{}-layer-{:02x}", role, layer);
		const auto address = storage->address + layer * profile->layer_stride;
		if (std::ranges::any_of(earlier, [&](const auto& write) {
			    const auto prior = write.range.address;
			    return write.range.bytes != 0u &&
			           (address <= prior ? prior - address < TailBytes : address - prior < write.range.bytes);
		    })) {
			LogPriorWrites(capture.Manifest(), name, address, TailBytes, earlier);
			capture.Manifest().Printf("%s needs the ordered producer before mip tail capture\n", name.c_str());
			continue;
		}
		CaptureBoundedTextureBacking(capture, name.c_str(), {address, TailBytes, storage->pitch, storage->alignment},
		                             earlier, budget, TailBytes);
	}
	return true;
}

void CaptureWorld7aaeResources(DrawCapture& capture, const NeoGraphics::FirstDraw& draw,
                               std::span<const PriorWrite> earlier, TextureCaptureBudget& budget,
                               std::span<const uint32_t> ordered_list) {
	constexpr size_t MaxStreamBytes = 0xc0000u;
	const auto read = [&](std::string_view role, uint64_t address, auto bytes) {
		return ReadFiveTargetInput(capture, role, address, std::as_writable_bytes(bytes), earlier);
	};
	const auto window = [&](std::string_view role, const ShaderBufferResource& view, uint64_t offset, auto bytes) {
		return ReadFiveTargetBuffer(capture, role, view, offset, std::as_writable_bytes(bytes), earlier);
	};
	const auto descriptor = [&](std::string_view role, uint64_t root, uint32_t offset) {
		ShaderBufferResource view {};
		read(role, AddOffset(root, offset), std::span(view.fields));
		return view;
	};
	const auto snapshot = [&](std::string_view role, const ShaderBufferResource& view, uint64_t offset, uint64_t bytes) {
		if (bytes == 0u || bytes > MaxStreamBytes || offset > view.GetSize() || bytes > view.GetSize() - offset) {
			capture.Manifest().Printf("%.*s lacks a bounded input span\n", static_cast<int>(role.size()), role.data());
			return false;
		}
		std::vector<std::byte> data(bytes);
		return ReadFiveTargetBuffer(capture, role, view, offset, data, earlier, MaxStreamBytes);
	};
	const auto pointer = [&](std::string_view role, uint64_t address) {
		std::array<uint32_t, 2> words {};
		return read(role, address, std::span(words)) ? NeoPm4::DecodeAddress(words[0], words[1]) : 0u;
	};
	const auto texture = [&](const std::string& role, uint64_t address, bool material = false, bool d8_array = false) {
		ShaderTextureResource view {};
		if (!read(role + "-tsharp.bin", address, std::span(view.fields))) {
			return;
		}
		if (!d8_array || !CaptureWorldSparseArray(capture, role, view, earlier, budget,
		                                          WorldSparseArrayProfile::A93a)) {
			CaptureWorldLayerTextureBacking(capture, role, view, earlier, budget, material);
		}
	};

	const auto global = SharedPointUserPointer(draw, 0u);
	const auto scene = SharedPointUserPointer(draw, 2u);
	const auto frame = SharedPointUserPointer(draw, 4u);
	const auto draw_root = SharedPointUserPointer(draw, 6u);
	std::array<std::byte, 0xe0> frame_words {};
	std::array<std::byte, 0x11b8> scene_words {};
	read("gx-world-frame-before.prefix.bin", frame, std::span(frame_words));
	read("gx-world-scene-before.prefix.bin", scene, std::span(scene_words));
	const auto draw_constants = pointer("gx-world-draw-pointer.bin", draw_root);
	std::array<std::byte, 0xd0> constants {};
	read("gx-world-draw-constants-before.bin", draw_constants, std::span(constants));

	std::array<ShaderBufferResource, 8> local {};
	constexpr std::array<uint32_t, 8> LocalLimits {0x80u, 0x80u, 0x10000u, 0x4000u,
	                                              0x20000u, 0x4000u, 0x120u, 0x80u};
	for (uint32_t index = 0u; index < local.size(); ++index) {
		const auto offset = index * 16u;
		const auto role = fmt::format("gx-world-frame-{:04x}", offset);
		auto& view = local[index];
		view = descriptor(role + "-vsharp.bin", frame, offset);
		if (view.GetSize() <= LocalLimits[index]) {
			snapshot(role + "-before.storage.bin", view, 0u, view.GetSize());
		} else {
			capture.Manifest().Printf("%s exceeds the exact capture cap\n", role.c_str());
		}
	}
	const auto frame_c0 = pointer("gx-world-frame-00c0-pointer.bin", AddOffset(frame, 0xc0u));
	std::array<std::byte, 0x10> frame_c0_values {};
	std::array<std::byte, 0x80> matrices {};
	read("gx-world-frame-00c0-00a0-before.bin", AddOffset(frame_c0, 0xa0u), std::span(frame_c0_values));
	read("gx-world-frame-matrix-0160-before.bin", AddOffset(frame_c0, 0x160u), std::span(matrices));
	const auto frame_d0 = pointer("gx-world-frame-00d0-pointer.bin", AddOffset(frame, 0xd0u));
	std::array<uint32_t, 1> item_count {};
	const bool have_item_count = read("gx-world-frame-00d0-count-before.bin", frame_d0, std::span(item_count));
	std::array<uint32_t, 12> frame_c8_words {}, frame_d8_words {};
	const auto frame_c8 = pointer("gx-world-frame-00c8-pointer.bin", AddOffset(frame, 0xc8u));
	const auto frame_d8 = pointer("gx-world-frame-00d8-pointer.bin", AddOffset(frame, 0xd8u));
	const bool have_frame_c8 = read("gx-world-frame-00c8-before.bin", frame_c8, std::span(frame_c8_words));
	const bool have_frame_d8 = read("gx-world-frame-00d8-before.bin", frame_d8, std::span(frame_d8_words));
	const auto scene_child = pointer("gx-world-scene-11b0-pointer.bin", AddOffset(scene, 0x11b0u));
	std::array<std::byte, 0x80> scene_child_words {};
	read("gx-world-scene-11b0-before.bin", scene_child, std::span(scene_child_words));

	constexpr auto GsUser = Pm4::SPI_SHADER_USER_DATA_GS_0;
	const auto low = draw.shader.Value(GsUser + 8u).value_or(0u);
	const auto high = draw.shader.Value(GsUser + 9u).value_or(0u);
	constexpr uint64_t MaxPackedBytes = 0x90000u;
	const auto packed_size = uint64_t {high >> 12u} << 4u;
	if (packed_size != 0u && packed_size <= MaxPackedBytes) {
		const auto base = (NeoPm4::DecodeAddress(low, high) << 4u) & ((uint64_t {1} << 48u) - 1u);
		std::vector<std::byte> packed(packed_size);
		ReadFiveTargetInput(capture, "gx-world-gs-packed-stream-before.storage.bin", base, packed, earlier,
		                    MaxPackedBytes);
	}
	const auto state = descriptor("gx-world-scene-0320-vsharp.bin", scene, 0x320u);
	const auto lighting = descriptor("gx-world-scene-0370-vsharp.bin", scene, 0x370u);
	const auto scene_rows = descriptor("gx-world-scene-0020-vsharp.bin", scene, 0x20u);
	snapshot("gx-world-state-before.prefix.bin", state, 0u, std::min<uint64_t>(0x1000u, state.GetSize()));
	snapshot("gx-world-lighting-before.prefix.bin", lighting, 0u, std::min<uint64_t>(0x1000u, lighting.GetSize()));
	if (scene_rows.GetSize() <= 0x4000u) {
		snapshot("gx-world-scene-0020-before.storage.bin", scene_rows, 0u, scene_rows.GetSize());
	}
	const auto samplers = descriptor("gx-world-global-0000-vsharp.bin", global, 0u);
	if (samplers.Stride() == 16u) {
		for (const auto slot : {0x4bu, 0x50u, 0x52u}) {
			snapshot(fmt::format("gx-world-sampler-{:04x}-before.bin", slot), samplers, slot * 16u, 16u);
		}
	}
	for (const auto offset : {0x80u, 0xa0u}) {
		texture(fmt::format("gx-world-frame-{:04x}", offset), AddOffset(frame, offset));
	}
	for (const auto offset : {0x5d0u, 0x870u, 0x950u, 0xb30u, 0xcf0u}) {
		texture(fmt::format("gx-world-scene-{:04x}", offset), AddOffset(scene, offset));
	}
	const auto images = descriptor("gx-world-global-0010-vsharp.bin", global, 0x10u);
	const auto capture_slot = [&](const std::string& role, uint32_t slot, bool d8_array = false) {
		if (slot != 0u && slot < images.NumRecords() && images.Stride() == 32u && slot <= UINT32_MAX / 32u) {
			capture.Manifest().Printf("%s selects global T# slot 0x%x\n", role.c_str(), slot);
			texture(role, AddOffset(images.Base48(), slot * 32u), true, d8_array);
		}
	};
	const auto materials = descriptor("gx-world-scene-0560-vsharp.bin", scene, 0x560u);
	if (const auto material = draw.shader.Value(Pm4::SPI_SHADER_USER_DATA_PS_0 + 11u)) {
		std::array<uint32_t, 12> slots {};
		if (window("gx-world-ps-material-before.bin", materials, *material, std::span(slots))) {
			for (size_t index = 0; index < slots.size(); ++index) {
				capture_slot(fmt::format("gx-world-ps-material-{:04x}", index * 4u), slots[index]);
			}
		}
	}

	if (have_frame_c8) {
		for (const auto offset : {0u, 8u}) {
			capture_slot(fmt::format("gx-world-ps-frame-child-00c8-slot-{:02x}", offset), frame_c8_words[offset / 4u]);
		}
	}
	if (have_frame_d8) {
		for (const auto offset : {0x24u, 0x28u, 0x2cu}) {
			capture_slot(fmt::format("gx-world-ps-frame-child-00d8-slot-{:02x}", offset),
			             frame_d8_words[offset / 4u], true);
		}
	}

	// PSA93A visits the +0x20 records in count order, skipping rows without these three slots.
	if (have_item_count && item_count[0] <= 0x80u && local[2].Stride() == 128u) {
		for (uint32_t i = 0u; i < item_count[0]; ++i) {
			std::array<uint32_t, 32> row {};
			const auto role = fmt::format("gx-world-ps-frame-record-{:02d}", i);
			if (window(role + "-before.bin", local[2], i * 128u, std::span(row)) &&
			    row[0x0cu / 4u] != 0u && row[0x1cu / 4u] != 0u && row[0x20u / 4u] != 0u) {
				for (const auto offset : {0x0cu, 0x1cu, 0x20u, 0x60u, 0x64u, 0x7cu}) {
					capture_slot(fmt::format("{}-slot-{:02x}", role, offset), row[offset / 4u]);
				}
			}
		}
	}
	// Frame +0x50 layer headers encode a DWORD-aligned byte offset, byte stride, and 4-bit count.
	const auto capture_layer_list = [&](uint32_t header, uint32_t row_bytes, uint32_t count,
	                                    uint32_t start, uint32_t stride, std::initializer_list<uint32_t> slots) {
		for (uint32_t i = 0u; i < count; ++i) {
			std::array<uint32_t, 55> row {};
			const auto role = fmt::format("gx-world-ps-layer-{:02x}-{:02d}", header, i);
			const auto offset = uint64_t {start} + uint64_t {i} * stride;
			if (!window(role + "-before.bin", local[5], offset, std::span(row).first(row_bytes / 4u))) {
				continue;
			}
			for (const auto slot : slots) {
				capture_slot(fmt::format("{}-slot-{:02x}", role, slot), row[slot / 4u]);
			}
		}
	};
	std::array<uint32_t, 10> layer_headers {};
	if (window("gx-world-ps-layer-headers-before.bin", local[5], 0u, std::span(layer_headers))) {
		const auto flags = layer_headers[0x20u / 4u];
		capture.Manifest().Printf("PSA93A frame+0x50 layer flags 0x%08x\n", flags);
		const auto list = [&](uint32_t header, unsigned bit, uint32_t row_bytes, std::initializer_list<uint32_t> slots) {
			const auto value = layer_headers[header / 4u];
			if ((flags & (1u << bit)) != 0u) {
				const auto count = value >> 28u;
				const auto start = value & 0xffffu;
				const auto stride = (value >> 16u) & 0xfffu;
				capture.Manifest().Printf("PSA93A layer header +0x%x count %u start 0x%x stride 0x%x\n",
				                          header, count, start, stride);
				capture_layer_list(header, row_bytes, count, start, stride, slots);
			}
		};
		list(0x08u, 1u, 0x30u, {0u, 4u});
		list(0x0cu, 4u, 0x18u, {0u});
		list(0x10u, 5u, 0x5cu, {0x48u, 0x4cu, 0x50u, 0x54u});
		list(0x14u, 2u, 0x3cu, {0u, 4u, 8u});
		list(0x18u, 3u, 0x30u, {4u, 0x28u});
		list(0x1cu, 6u, 0xdcu, {0u, 4u, 8u, 0xcu});
		list(0x24u, 8u, 0x3cu, {0u, 4u, 8u, 0xcu});
		if ((flags & (1u << 7u)) != 0u) {
			capture_layer_list(0x20u, 0x30u, 1u, flags >> 16u, 0u, {0u, 4u, 8u});
		}
	}

	std::array<uint32_t, 4> control {};
	const bool have_control = window("gx-world-object-controls-before.bin", local[0], 0x48u, std::span(control));
	std::array<uint32_t, 1> entity {};
	const auto entities = descriptor("gx-world-scene-0590-vsharp.bin", scene, 0x590u);
	std::array<uint32_t, 12> entity_row {};
	if (window("gx-world-object-entity-before.bin", local[1], 0x14u, std::span(entity)) &&
	    window("gx-world-entity-before.bin", entities, uint64_t {entity[0]} * 48u, std::span(entity_row))) {
		const auto rows = descriptor("gx-world-scene-0010-vsharp.bin", scene, 0x10u);
		std::array<uint32_t, 104> material_row {};
		if (window("gx-world-entity-material-before.bin", rows, uint64_t {entity_row[7] >> 16u} * 416u,
		           std::span(material_row))) {
			const auto table = descriptor("gx-world-scene-0160-vsharp.bin", scene, 0x160u);
			snapshot("gx-world-entity-scene-coefficients-before.bin", table,
			         uint64_t {material_row[0x164u / 4u]} * 60u, 60u);
			const auto fixed_table_row = material_row[0x168u / 4u];
			if (fixed_table_row != 0u && scene_rows.Stride() == 48u) {
				std::array<uint32_t, 12> record {};
				const auto offset = uint64_t {fixed_table_row} * 48u;
				if (offset <= UINT32_MAX &&
				    window("gx-world-entity-scene-image-before.bin", scene_rows, offset, std::span(record))) {
					texture("gx-world-entity-scene-image", AddOffset(scene_rows.Base48(), static_cast<uint32_t>(offset)));
				}
			}
		}
		if (have_control) {
			const auto map = descriptor("gx-world-scene-0520-vsharp.bin", scene, 0x520u);
			const uint64_t group = uint64_t {entity_row[1] & 0xffffu} * 256u;
			std::array<int32_t, 1> first {};
			bool have_overlay = window("gx-world-overlay-index-before.bin", map, group + 4u * uint64_t {control[0]},
			                           std::span(first));
			const auto alternate = (frame_d8_words[2] >> 16u) & 0xffu;
			if (have_overlay && first[0] < 0 && have_frame_d8 && alternate != 0xffu) {
				have_overlay = window("gx-world-overlay-alternate-index-before.bin", map, group + 4u * alternate,
				                      std::span(first));
			}
			if (have_overlay && first[0] >= 0) {
				const auto overlays = descriptor("gx-world-scene-0180-vsharp.bin", scene, 0x180u);
				for (unsigned i = 0; i < 3u; ++i) {
					std::array<uint32_t, 25> row {};
					const auto role = fmt::format("gx-world-overlay-{}", i);
					if (window(role + "-before.bin", overlays, (uint64_t {static_cast<uint32_t>(first[0])} + i) * 100u,
					           std::span(row))) {
						capture_slot(role + "-color", row[0]);
						capture_slot(role + "-mask", row[2]);
						const auto offset = (uint64_t {static_cast<uint32_t>(first[0])} + i) * 100u + 0x34u;
						if (offset <= UINT32_MAX) {
							texture(role + "-inline", AddOffset(overlays.Base48(), static_cast<uint32_t>(offset)));
						}
					}
				}
			}
		}
	}
	if (ordered_list.empty() || ordered_list.size() > 0x1000u) {
		capture.Manifest().Printf("GS7AAE has no bounded ordered cluster list\n");
		return;
	}
	std::vector<uint32_t> clusters;
	clusters.reserve(ordered_list.size());
	for (const auto entry : ordered_list) clusters.push_back(entry & 0xffffu);
	std::ranges::sort(clusters);
	clusters.erase(std::unique(clusters.begin(), clusters.end()), clusters.end());
	std::vector<uint16_t> vertices;
	if (!CaptureFiveTargetMesh(capture, draw, local[4], clusters, &vertices, window) || vertices.empty() ||
	    !have_control) {
		return;
	}
	const auto [first_vertex, last_vertex] = std::ranges::minmax(vertices);
	const auto mode = control[3];
	const auto stream_slot = (mode & 0x03000000u) == 0u ? 0x210u : 0x540u;
	const auto stream = descriptor(fmt::format("gx-world-scene-{:04x}-vsharp.bin", stream_slot), scene, stream_slot);
	const auto offset = (mode << 4u) & 0x0ffffff0u;
	const uint64_t stride = (mode & 0x20000000u) != 0u ? 12u : (mode & 0x10000000u) != 0u ? 4u : 8u;
	std::array<uint32_t, 1> header {};
	if (window("gx-world-external-header-before.bin", stream, offset, std::span(header))) {
		const auto primary = uint64_t {offset} + 32u + stride * first_vertex;
		snapshot("gx-world-external-primary-before.bin", stream, primary, stride * (last_vertex - first_vertex + 1u));
		const auto secondary_stride = (mode & 0x40000000u) != 0u ? stride + 4u : 0u;
		const auto secondary = uint64_t {offset} + 32u + stride * header[0] + secondary_stride * first_vertex;
		snapshot("gx-world-external-secondary-before.bin", stream, secondary,
		         secondary_stride * (last_vertex - first_vertex) + 4u + stride);
	}
}

void CaptureWorld5a3dResources(DrawCapture& capture, const NeoGraphics::FirstDraw& draw,
                              std::span<const PriorWrite> earlier, TextureCaptureBudget& budget,
                              std::span<const uint32_t> ordered_list, bool ps112b) {
	const auto read = [&](std::string_view role, uint64_t address, auto bytes) {
		return ReadFiveTargetInput(capture, role, address, std::as_writable_bytes(bytes), earlier);
	};
	const auto window = [&](std::string_view role, const ShaderBufferResource& view, uint64_t offset, auto bytes) {
		return ReadFiveTargetBuffer(capture, role, view, offset, std::as_writable_bytes(bytes), earlier);
	};
	const auto descriptor = [&](std::string_view role, uint64_t root, uint32_t offset) {
		ShaderBufferResource view {};
		read(role, AddOffset(root, offset), std::span(view.fields));
		return view;
	};
	const auto snapshot = [&](std::string_view role, const ShaderBufferResource& view, uint64_t offset,
	                          uint64_t size, size_t cap) {
		if (size == 0u || size > cap || offset > view.GetSize() || size > view.GetSize() - offset) {
			capture.Manifest().Printf("%.*s has no bounded V# span\n", static_cast<int>(role.size()), role.data());
			return;
		}
		std::vector<std::byte> bytes(size);
		ReadFiveTargetBuffer(capture, role, view, offset, bytes, earlier, cap);
	};
	const auto pointer = [&](std::string_view role, uint64_t address) {
		std::array<uint32_t, 2> words {};
		return read(role, address, std::span(words)) ? NeoPm4::DecodeAddress(words[0], words[1]) : 0u;
	};
	const auto texture = [&](const std::string& role, uint64_t address, bool material = false,
	                         bool sparse = false) {
		ShaderTextureResource view {};
		if (read(role + "-tsharp.bin", address, std::span(view.fields)) &&
		    (!sparse || !CaptureWorldSparseArray(capture, role, view, earlier, budget,
		                                        WorldSparseArrayProfile::Ps112b))) {
			CaptureWorldLayerTextureBacking(capture, role, view, earlier, budget, material);
		}
	};
	const auto global = SharedPointUserPointer(draw, 0u);
	const auto scene = SharedPointUserPointer(draw, 2u);
	const auto frame = SharedPointUserPointer(draw, 4u);
	const auto draw_root = SharedPointUserPointer(draw, 6u);
	std::array<std::byte, 0x70> frame_words {};
	std::array<std::byte, 0x10d0> scene_words {};
	read("gx-world-frame-before.prefix.bin", frame, std::span(frame_words));
	read("gx-world-scene-before.prefix.bin", scene, std::span(scene_words));
	const auto constants = pointer("gx-world-draw-pointer.bin", draw_root);
	std::array<std::byte, 0x88> draw_words {};
	read("gx-world-draw-constants-before.bin", constants, std::span(draw_words));

	std::array<ShaderBufferResource, 6> local {};
	constexpr std::array<uint32_t, 6> LocalLimits {0x80u, 0x80u, 0x4000u, 0x20000u, 0x4000u, 0x80u};
	for (uint32_t index = 0u; index < local.size(); ++index) {
		const auto offset = index * 16u;
		const auto role = fmt::format("gx-world-frame-{:04x}", offset);
		local[index] = descriptor(role + "-vsharp.bin", frame, offset);
		snapshot(role + "-before.storage.bin", local[index], 0u, local[index].GetSize(), LocalLimits[index]);
	}
	const auto matrix = pointer("gx-world-frame-0060-pointer.bin", AddOffset(frame, 0x60u));
	std::array<std::byte, 0x80> matrix_words {};
	read("gx-world-frame-matrix-0160-before.bin", AddOffset(matrix, 0x160u), std::span(matrix_words));
	const auto variant = pointer("gx-world-frame-0068-pointer.bin", AddOffset(frame, 0x68u));
	std::array<uint32_t, 12> variant_words {};
	const bool have_variant = read("gx-world-frame-0068-before.bin", variant, std::span(variant_words));

	const auto state = descriptor("gx-world-scene-0320-vsharp.bin", scene, 0x320u);
	const auto lighting = descriptor("gx-world-scene-0370-vsharp.bin", scene, 0x370u);
	snapshot("gx-world-state-before.prefix.bin", state, 0u, std::min<uint64_t>(0x218u, state.GetSize()), 0x218u);
	snapshot("gx-world-lighting-before.prefix.bin", lighting, 0u, std::min<uint64_t>(0x718u, lighting.GetSize()), 0x718u);
	const auto images = descriptor("gx-world-global-0010-vsharp.bin", global, 0x10u);
	const auto samplers = descriptor("gx-world-global-0000-vsharp.bin", global, 0u);
	const auto texture_slot = [&](const std::string& role, uint32_t slot, bool sparse = false) {
		if (slot != 0u && images.Stride() == 32u && slot < images.NumRecords() && slot <= UINT32_MAX / 32u) {
			capture.Manifest().Printf("%s selects global T# slot 0x%x\n", role.c_str(), slot);
			texture(role, AddOffset(images.Base48(), slot * 32u), true, sparse);
		}
	};
	std::set<uint32_t> captured_samplers;
	const auto sampler_slot = [&](uint32_t slot) {
		if (samplers.Stride() == 16u && slot < samplers.NumRecords() && slot <= UINT32_MAX / 16u &&
		    captured_samplers.insert(slot).second) {
			snapshot(fmt::format("gx-world-sampler-{:04x}-before.bin", slot), samplers, slot * 16u, 16u, 16u);
		}
	};
	for (const auto slot : {0x4bu, 0x50u, 0x52u}) sampler_slot(slot);
	if (images.Stride() == 32u && images.NumRecords() != 0u) {
		texture("gx-world-global-texture-slot-0000", images.Base48(), true);
	}
	for (const auto offset : {0x770u, 0x7f0u, 0x950u, 0xb30u, 0xbd0u, 0xc10u, 0xe30u, 0xf50u, 0x10b0u}) {
		texture(fmt::format("gx-world-scene-{:04x}", offset), AddOffset(scene, offset));
	}
	const auto variant_table = descriptor("gx-world-scene-0140-vsharp.bin", scene, 0x140u);
	if (have_variant) {
		for (const auto offset : {0x20u, 0x24u, 0x28u, 0x2cu}) {
			texture_slot(fmt::format("gx-world-ps-frame-child-0068-slot-{:02x}", offset),
			             variant_words[offset / 4u], ps112b && offset == 0x2cu);
		}
		const auto base = variant_words[0x1cu / 4u];
		std::array<uint32_t, 0xf00 / 4> row {};
		if (window("gx-world-ps-scene-0140-row-before.bin", variant_table, base, std::span(row))) {
			capture.Manifest().Printf("PS3716 selected scene+0x140 row byte offset 0x%x, presence bits 0x%x\n",
			                          base, row[0xe10u / 4u]);
			for (const auto offset : {0u, 4u, 8u, 0xcu}) {
				texture_slot(fmt::format("gx-world-ps-scene-0140-slot-{:04x}", offset), row[offset / 4u]);
			}
			// Per-pixel selection clamps the column to [0,7] before these T# and S# lookups.
			for (uint32_t column = 0; column < 8u; ++column) {
				for (const auto field : {0u, 4u, 8u, 0xcu}) {
					const auto offset = 0x810u + 16u * column + field;
					texture_slot(fmt::format("gx-world-ps-scene-0140-slot-{:04x}", offset), row[offset / 4u]);
					if (field < 0xcu) {
						const auto detail_offset = 0x790u + 16u * column + field;
						texture_slot(fmt::format("gx-world-ps-scene-0140-slot-{:04x}", detail_offset), row[detail_offset / 4u]);
					}
					sampler_slot(row[(0x890u + 16u * column + field) / 4u]);
				}
			}
		}
	}

	const auto materials = descriptor("gx-world-scene-0560-vsharp.bin", scene, 0x560u);
	const auto material_offset = draw.shader.Value(Pm4::SPI_SHADER_USER_DATA_PS_0 + 11u).value_or(UINT32_MAX);
	std::array<uint32_t, 1> material {};
	if (window("gx-world-ps-material-slot-0008-before.bin", materials, uint64_t {material_offset} + 8u,
	           std::span(material))) {
		texture_slot("gx-world-material-0008", material[0]);
	}
	std::array<uint32_t, 4> object {};
	const bool have_object = window("gx-world-object-controls-before.bin", local[0], 0x48u, std::span(object));
	const auto entities = descriptor("gx-world-scene-0590-vsharp.bin", scene, 0x590u);
	const auto entity_rows = descriptor("gx-world-scene-0010-vsharp.bin", scene, 0x10u);
	const auto overlay_map = descriptor("gx-world-scene-0520-vsharp.bin", scene, 0x520u);
	const auto overlays = descriptor("gx-world-scene-0180-vsharp.bin", scene, 0x180u);
	std::array<uint32_t, 2> entity {};
	std::array<uint32_t, 12> entity_row {};
	if (window("gx-world-object-entity-before.bin", local[1], 0x14u, std::span(entity)) &&
	    window("gx-world-entity-before.bin", entities, uint64_t {entity[0]} * 48u, std::span(entity_row))) {
		snapshot("gx-world-entity-material-before.bin", entity_rows, uint64_t {entity_row[7] >> 16u} * 416u, 416u, 416u);
		std::array<int32_t, 1> first {};
		const uint64_t group = uint64_t {entity_row[1] & 0xffffu} * 256u;
		if (have_object && window("gx-world-overlay-index-before.bin", overlay_map,
		                          group + 4u * uint64_t {object[0]}, std::span(first)) && first[0] >= 0) {
			for (uint32_t index = 0; index < 2u; ++index) {
				std::array<uint32_t, 25> row {};
				const auto role = fmt::format("gx-world-overlay-{}", index);
				const auto offset = (uint64_t {static_cast<uint32_t>(first[0])} + index) * 100u;
				if (window(role + "-before.bin", overlays, offset, std::span(row))) {
					texture_slot(role + "-color", row[0]);
					texture_slot(role + "-normal", row[1]);
					texture_slot(role + "-mask", row[2]);
				}
			}
		}
	}

	constexpr auto GsUser = Pm4::SPI_SHADER_USER_DATA_GS_0;
	const auto low = draw.shader.Value(GsUser + 8u).value_or(0u);
	const auto high = draw.shader.Value(GsUser + 9u).value_or(0u);
	constexpr uint64_t MaxPackedBytes = 0x90000u;
	const auto packed_size = uint64_t {high >> 12u} << 4u;
	if (packed_size >= 128u && packed_size <= MaxPackedBytes) {
		const auto address = (NeoPm4::DecodeAddress(low, high) << 4u) & ((uint64_t {1} << 48u) - 1u);
		std::vector<std::byte> packed(packed_size);
		ReadFiveTargetInput(capture, "gx-world-gs-packed-stream-before.storage.bin", address, packed, earlier,
		                    MaxPackedBytes);
	}
	if (!have_object || ordered_list.empty() || ordered_list.size() > 128u) return;
	std::vector<uint32_t> clusters;
	clusters.reserve(ordered_list.size());
	for (const auto index : ordered_list) clusters.push_back(index & 0xffffu);
	std::vector<uint16_t> vertices;
	if (!CaptureFiveTargetMesh(capture, draw, local[3], clusters, &vertices, window) || vertices.empty()) return;
	const auto [first_vertex, last_vertex] = std::ranges::minmax(vertices);
	const auto mode = object[3];
	const auto stream_slot = (mode & 0x03000000u) == 0u ? 0x210u : 0x540u;
	const auto stream = descriptor(fmt::format("gx-world-scene-{:04x}-vsharp.bin", stream_slot), scene, stream_slot);
	const auto offset = uint64_t {(mode << 4u) & 0x0ffffff0u};
	const uint64_t stride = (mode & 0x20000000u) != 0u ? 12u : (mode & 0x10000000u) != 0u ? 4u : 8u;
	std::array<uint32_t, 1> header {};
	constexpr size_t MaxExternalBytes = 0xc0000u;
	if (window("gx-world-external-header-before.bin", stream, offset, std::span(header))) {
		const auto primary = offset + 32u + stride * first_vertex;
		snapshot("gx-world-external-primary-before.bin", stream, primary,
		         stride * (last_vertex - first_vertex + 1u), MaxExternalBytes);
		const auto secondary_stride = (mode & 0x40000000u) != 0u ? stride + 4u : 0u;
		const auto secondary = offset + 32u + stride * header[0] + secondary_stride * first_vertex;
		snapshot("gx-world-external-secondary-before.bin", stream, secondary,
		         secondary_stride * (last_vertex - first_vertex) + 4u + stride, MaxExternalBytes);
	}
}

void CaptureWorldBb19Resources(DrawCapture& capture, const NeoGraphics::FirstDraw& draw,
                               std::span<const PriorWrite> earlier, TextureCaptureBudget& budget,
                               std::span<const uint32_t> ordered_list) {
	const auto read = [&](std::string_view role, uint64_t va, auto bytes) {
		return ReadFiveTargetInput(capture, role, va, std::as_writable_bytes(bytes), earlier);
	};
	const auto window = [&](std::string_view role, const ShaderBufferResource& view, uint64_t offset, auto bytes) {
		return ReadFiveTargetBuffer(capture, role, view, offset, std::as_writable_bytes(bytes), earlier);
	};
	const auto view = [&](std::string_view role, uint64_t root, uint32_t offset) {
		ShaderBufferResource descriptor {};
		read(role, AddOffset(root, offset), std::span(descriptor.fields));
		return descriptor;
	};
	const auto snapshot = [&](std::string_view role, const ShaderBufferResource& descriptor,
	                          uint64_t offset, uint64_t bytes, size_t cap) {
		if (!IsPointBuffer(descriptor) || bytes == 0u || bytes > cap ||
		    offset > descriptor.GetSize() || bytes > descriptor.GetSize() - offset) {
			capture.Manifest().Printf("%.*s has no bounded BB19/FE36 V# span\n",
			                          static_cast<int>(role.size()), role.data());
			return;
		}
		std::vector<std::byte> values(bytes);
		ReadFiveTargetBuffer(capture, role, descriptor, offset, values, earlier, cap);
	};
	const auto pointer = [&](std::string_view role, uint64_t root, uint32_t offset) {
		std::array<uint32_t, 2> words {};
		return read(role, AddOffset(root, offset), std::span(words)) ?
		           NeoPm4::DecodeAddress(words[0], words[1]) : 0u;
	};
	const auto texture = [&](const std::string& role, uint64_t root, uint32_t offset) {
		ShaderTextureResource image {};
		if (read(role + "-tsharp.bin", AddOffset(root, offset), std::span(image.fields))) {
			CaptureWorldLayerTextureBacking(capture, role, image, earlier, budget, false);
		}
	};

	const auto global = SharedPointUserPointer(draw, 0u);
	const auto scene = SharedPointUserPointer(draw, 2u);
	const auto frame = SharedPointUserPointer(draw, 4u);
	const auto draw_root = SharedPointUserPointer(draw, 6u);
	std::array<std::byte, 0xb50> scene_bytes {};
	std::array<std::byte, 0xa8> frame_bytes {};
	read("bb19-scene-before.prefix.bin", scene, std::span(scene_bytes));
	read("bb19-frame-before.prefix.bin", frame, std::span(frame_bytes));
	const auto samplers = view("fe36-samplers-vsharp.bin", global, 0u);
	if (samplers.Stride() == 16u && samplers.NumRecords() == 128u && samplers.fields[3] == 0x5204u) {
		snapshot("fe36-samplers-before.storage.bin", samplers, 0u, 128u * 16u, 128u * 16u);
	}
	const auto images = view("fe36-images-vsharp.bin", global, 0x10u);
	std::set<uint32_t> captured_slots;
	const auto texture_slot = [&](const std::string& role, uint32_t slot) {
		ShaderTextureResource image {};
		if (images.Stride() == 32u && images.fields[3] == 0x5204u && slot < images.NumRecords() &&
		    captured_slots.insert(slot).second &&
		    window(role + "-tsharp.bin", images, uint64_t {slot} * 32u, std::span(image.fields))) {
			CaptureWorldLayerTextureBacking(capture, role, image, earlier, budget, true);
		}
	};
	const auto draw_pointer = pointer("fe36-draw-pointer.bin", draw_root, 0u);
	std::array<uint32_t, 0xfcu / 4u> draw_constants {};
	read("fe36-draw-constants-before.bin", draw_pointer, std::span(draw_constants));
	const auto frame_matrix = pointer("bb19-frame-matrices-pointer.bin", frame, 0x90u);
	std::array<uint32_t, 32> matrix {};
	read("fe36-frame-matrix-00a0-before.bin", AddOffset(frame_matrix, 0xa0u), std::span(matrix).first<4>());
	read("bb19-frame-matrix-0160-before.bin", AddOffset(frame_matrix, 0x160u), std::span(matrix));
	const auto state = view("fe36-state-vsharp.bin", scene, 0x320u);
	const auto lighting = view("bb19-lighting-vsharp.bin", scene, 0x370u);
	snapshot("fe36-state-before.prefix.bin", state, 0u, 0x1fcu, 0x1fcu);
	snapshot("bb19-lighting-before.prefix.bin", lighting, 0u, 0x6c8u, 0x6c8u);
	texture("fe36-frame-0070", frame, 0x70u);
	texture("fe36-scene-0950", scene, 0x950u);
	texture("fe36-scene-0b30", scene, 0xb30u);

	const auto material = view("fe36-material-vsharp.bin", scene, 0x560u);
	const auto offset = draw.shader.Value(Pm4::SPI_SHADER_USER_DATA_PS_0 + 11u);
	std::array<uint32_t, 9> material_row {};
	if (offset && window("fe36-material-before.bin", material, *offset, std::span(material_row))) {
		for (uint32_t i = 0u; i < material_row.size(); ++i) {
			texture_slot(fmt::format("fe36-material-{:04x}", 4u * i), material_row[i]);
		}
	}
	const auto table_pointer = pointer("fe36-frame-00a0-pointer.bin", frame, 0xa0u);
	std::array<uint32_t, 12> table_controls {};
	if (read("fe36-frame-00a0-child-before.bin", table_pointer, std::span(table_controls)) &&
	    std::bit_cast<int32_t>(table_controls[8]) >= 0 && (table_controls[2] & 0xff00u) != 0u) {
		for (const auto index : {9u, 10u, 11u}) {
			texture_slot(fmt::format("fe36-frame-00a0-child-slot-{:02x}", 4u * index), table_controls[index]);
		}
	}
	const auto array_parameters = view("fe36-frame-0030-vsharp.bin", frame, 0x30u);
	snapshot("fe36-frame-0030-before.storage.bin", array_parameters, 0u, array_parameters.GetSize(), 0x2000u);
	const auto layer_count = pointer("fe36-frame-0098-pointer.bin", frame, 0x98u);
	const auto layers = view("fe36-frame-0020-vsharp.bin", frame, 0x20u);
	std::array<uint32_t, 1> count {};
	if (read("fe36-layer-count-before.bin", layer_count, std::span(count))) {
		if (layers.Stride() == 128u && count[0] <= 16u && count[0] <= layers.NumRecords()) {
			for (uint32_t i = 0u; i < count[0]; ++i) {
				std::array<uint32_t, 32> layer {};
				const auto role = fmt::format("fe36-layer-{:02x}", i);
				if (window(role + "-before.bin", layers, uint64_t {i} * 128u, std::span(layer)) &&
				    layer[0xcu / 4u] != 0u && layer[0x1cu / 4u] != 0u && layer[0x20u / 4u] != 0u) {
					for (const auto field : {0xcu, 0x1cu, 0x20u, 0x60u, 0x7cu}) {
						texture_slot(fmt::format("{}-slot-{:02x}", role, field), layer[field / 4u]);
					}
				}
			}
		} else {
			capture.Manifest().Printf("FE36 layer table exceeds the 16-record diagnostic limit or has an unmeasured stride\n");
		}
	}

	const auto object = view("bb19-frame-0000-vsharp.bin", frame, 0u);
	const auto entity = view("bb19-frame-0010-vsharp.bin", frame, 0x10u);
	const auto mesh = view("bb19-frame-0040-mesh-vsharp.bin", frame, 0x40u);
	const auto scale = view("bb19-frame-0050-vsharp.bin", frame, 0x50u);
	const auto model = view("bb19-frame-0060-vsharp.bin", frame, 0x60u);
	const auto entity_table = view("bb19-entities-vsharp.bin", scene, 0x590u);
	const auto entity_rows = view("bb19-entity-rows-vsharp.bin", scene, 0x10u);
	const auto overlay_map = view("bb19-overlay-map-vsharp.bin", scene, 0x520u);
	const auto overlays = view("bb19-overlays-vsharp.bin", scene, 0x180u);
	snapshot("bb19-scale-before.prefix.bin", scale, 0u, 0x54u, 0x54u);
	snapshot("bb19-model-before.storage.bin", model, 0u, 0x80u, 0x80u);
	std::array<uint32_t, 4> controls {};
	const bool have_controls = window("bb19-object-controls-before.bin", object, 0x48u, std::span(controls));
	std::array<uint32_t, 1> entity_index {};
	std::array<uint32_t, 12> entity_record {};
	if (entity_table.Stride() == 48u &&
	    window("bb19-entity-index-before.bin", entity, 0x14u, std::span(entity_index)) &&
	    window("bb19-entity-before.bin", entity_table, uint64_t {entity_index[0]} * 48u, std::span(entity_record))) {
		snapshot("bb19-entity-fields-before.bin", entity_rows, uint64_t {entity_record[7] >> 16u} * 0x1a0u,
		         0x1a0u, 0x1a0u);
		std::array<int32_t, 1> first {};
		if (have_controls && window("bb19-overlay-index-before.bin", overlay_map,
		                            uint64_t {entity_record[1] & 0xffffu} * 256u + uint64_t {controls[0]} * 4u,
		                            std::span(first)) && first[0] >= 0 && overlays.Stride() == 100u) {
			for (uint32_t i = 0; i < 2u; ++i) {
				std::array<uint32_t, 25> row {};
				const auto role = fmt::format("bb19-overlay-{}", i);
				const auto row_offset = (uint64_t {static_cast<uint32_t>(first[0])} + i) * 100u;
				if (window(role + "-before.bin", overlays, row_offset, std::span(row)) &&
				    (row[0x50u / 4u] & 0x100000u) == 0u) {
					if (row[0] != 0u) texture_slot(role + "-color", row[0]);
					if (row[2] != 0u) texture_slot(role + "-mask", row[2]);
				}
			}
		}
	}

	constexpr auto GsUser = Pm4::SPI_SHADER_USER_DATA_GS_0;
	const auto low = draw.shader.Value(GsUser + 8u);
	const auto high = draw.shader.Value(GsUser + 9u);
	if (low && high) {
		constexpr size_t MaxPackedBytes = 256u * 1024u;
		const auto packed_bytes = uint64_t {*high >> 12u} << 4u;
		if (packed_bytes >= 0x80u && packed_bytes <= MaxPackedBytes) {
			const auto packed_base = (uint64_t {*high & 0xfffu} << 36u) | (uint64_t {*low} << 4u);
			std::vector<std::byte> packed(packed_bytes);
			ReadFiveTargetInput(capture, "bb19-packed-before.storage.bin", packed_base, packed, earlier, MaxPackedBytes);
		}
	}
	if (mesh.Stride() != 1u || mesh.fields[3] != 0x30005004u || mesh.GetSize() > 0x20000u) {
		return;
	}
	snapshot("bb19-mesh-before.storage.bin", mesh, 0u, mesh.GetSize(), 0x20000u);
	std::vector<uint32_t> clusters;
	for (const auto token : ordered_list) clusters.push_back(token & 0xffffu);
	std::ranges::sort(clusters);
	clusters.erase(std::ranges::unique(clusters).begin(), clusters.end());
	std::vector<uint16_t> vertices;
	if (!have_controls || clusters.empty() ||
	    !CaptureFiveTargetMesh(capture, draw, mesh, clusters, &vertices, window) || vertices.empty()) {
		return;
	}
	const auto [first, last] = std::ranges::minmax(vertices);
	const auto mode = controls[3];
	const auto stream_slot = (mode & 0x03000000u) == 0u ? 0x210u : 0x540u;
	const auto stream = view("bb19-external-vsharp.bin", scene, stream_slot);
	const auto base = uint64_t {(mode << 4u) & 0x0ffffff0u};
	const uint64_t stride = (mode & 0x20000000u) != 0u ? 12u : (mode & 0x10000000u) != 0u ? 4u : 8u;
	const auto secondary_stride = (mode & 0x40000000u) != 0u ? stride + 4u : 0u;
	std::array<uint32_t, 1> header {};
	if (window("bb19-external-header-before.bin", stream, base, std::span(header))) {
		constexpr size_t MaxExternalBytes = 0xc0000u;
		const uint64_t width = uint64_t {last} - first + 1u;
		snapshot("bb19-external-current-before.bin", stream, base + 32u + stride * first,
		         stride * width, MaxExternalBytes);
		snapshot("bb19-external-previous-before.bin", stream,
		         base + 32u + stride * header[0] + secondary_stride * first,
		         secondary_stride * (width - 1u) + 4u + stride, MaxExternalBytes);
	}
}

void CaptureFiveTargetDitherResources(DrawCapture& capture, const NeoGraphics::FirstDraw& draw,
                                      std::span<const PriorWrite> earlier, TextureCaptureBudget& budget) {
	CaptureMrtResources(capture, draw, earlier, false);
	CaptureStencilPointTargets(capture, draw, earlier, false);
	const auto read = [&](std::string_view name, uint64_t address, auto words) {
		return ReadFiveTargetInput(capture, name, address, std::as_writable_bytes(words), earlier);
	};
	const auto window = [&](std::string_view name, const ShaderBufferResource& view, uint64_t offset,
	                        auto words) {
		return ReadFiveTargetBuffer(capture, name, view, offset, std::as_writable_bytes(words), earlier);
	};
	const auto descriptor = [&](std::string_view name, uint64_t root, uint32_t offset) {
		ShaderBufferResource view {};
		if (!read(name, AddOffset(root, offset), std::span(view.fields))) {
			return ShaderBufferResource {};
		}
		return view;
	};
	const auto pointer = [&](std::string_view name, uint64_t root, uint32_t offset) {
		std::array<uint32_t, 2> words {};
		return read(name, AddOffset(root, offset), std::span(words)) ? NeoPm4::DecodeAddress(words[0], words[1]) : 0u;
	};
	constexpr auto Gs = Pm4::SPI_SHADER_USER_DATA_GS_0;
	constexpr auto Ps = Pm4::SPI_SHADER_USER_DATA_PS_0;
	const auto gs_local = UserPointer(draw, Gs + 4u);
	const auto gs_scene = UserPointer(draw, Gs + 2u);
	const auto ps_local = UserPointer(draw, Ps + 4u);
	const auto ps_scene = UserPointer(draw, Ps + 2u);
	const auto gs_entity = descriptor("gx-49e1-gs-local-0000-vsharp.bin", gs_local, 0u);
	const auto gs_mesh = descriptor("gx-49e1-gs-local-0010-vsharp.bin", gs_local, 0x10u);
	const auto gs_scale = descriptor("gx-49e1-gs-local-0020-vsharp.bin", gs_local, 0x20u);
	const auto gs_model = descriptor("gx-49e1-gs-local-0030-vsharp.bin", gs_local, 0x30u);
	const auto gs_entities = descriptor("gx-49e1-gs-scene-0590-vsharp.bin", gs_scene, 0x590u);
	const auto gs_material = descriptor("gx-49e1-gs-scene-01f0-vsharp.bin", gs_scene, 0x1f0u);
	const auto gs_options = descriptor("gx-49e1-gs-scene-0370-vsharp.bin", gs_scene, 0x370u);
	std::array<uint32_t, 1> selected {};
	std::array<uint32_t, 2> pair {};
	std::array<uint32_t, 32> scalars {};
	const auto words = std::span(scalars);
	window("gx-49e1-gs-local-0020-0044-before.bin", gs_scale, 0x44u, std::span(pair));
	window("gx-49e1-gs-local-0030-before.bin", gs_model, 0u, words);
	if (window("gx-49e1-gs-local-0000-0014-before.bin", gs_entity, 0x14u, std::span(selected)) &&
	    window("gx-49e1-gs-selected-entity-before.bin", gs_entities, uint64_t {selected[0]} * 48u,
	           std::span(selected))) {
		window("gx-49e1-gs-selected-material-before.bin", gs_material, uint64_t {selected[0] >> 16u} * 8u,
		       std::span(selected));
	}
	window("gx-49e1-gs-scene-0370-00cc-before.bin", gs_options, 0xccu, words.first<8>());
	window("gx-49e1-gs-scene-0370-011c-before.bin", gs_options, 0x11cu, words.first<4>());
	const auto frame = pointer("gx-49e1-gs-local-0040-pointer.bin", gs_local, 0x40u);
	read("gx-49e1-gs-frame-0054-before.bin", AddOffset(frame, 0x54u), words.first<1>());
	read("gx-49e1-gs-frame-00a0-before.bin", AddOffset(frame, 0xa0u), words.first<4>());
	read("gx-49e1-gs-frame-0134-before.bin", AddOffset(frame, 0x134u), words.first<1>());
	read("gx-49e1-gs-frame-0160-before.bin", AddOffset(frame, 0x160u), words);
	const auto local_scalar = pointer("gx-49e1-gs-local-0048-pointer.bin", gs_local, 0x48u);
	read("gx-49e1-gs-local-0048-before.bin", local_scalar, words.first<1>());
	const auto gs_draw = pointer("gx-49e1-gs-user-06-pointer.bin", UserPointer(draw, Gs + 6u), 0u);
	read("gx-49e1-gs-draw-before.bin", gs_draw, words.first<15>());
	if (gs_mesh.Stride() == 1u) {
		CaptureFiveTargetMesh(capture, draw, gs_mesh, {}, nullptr, window);
	}
	const auto lo = draw.shader.Value(Gs + 8u);
	const auto hi = draw.shader.Value(Gs + 9u);
	if (lo && hi) {
		constexpr uint64_t GuestAddressMask = (uint64_t {1} << 48u) - 1u;
		constexpr size_t MaxPackedBytes = 256u * 1024u;
		const auto base = (NeoPm4::DecodeAddress(*lo, *hi) << 4u) & GuestAddressMask;
		const auto bytes = uint64_t {*hi >> 12u} << 4u;
		if (bytes != 0u && bytes <= MaxPackedBytes) {
			std::vector<std::byte> packed(static_cast<size_t>(bytes));
			ReadFiveTargetInput(capture, "gx-49e1-gs-packed-stream-before.storage.bin", base, packed, earlier,
			                    MaxPackedBytes);
		} else {
			capture.Manifest().Printf("49E1 packed stream has no checked capture extent\n");
		}
	}

	const auto ps_options = descriptor("gx-86bc-ps-scene-0370-vsharp.bin", ps_scene, 0x370u);
	const auto ps_scale = descriptor("gx-86bc-ps-local-0020-vsharp.bin", ps_local, 0x20u);
	window("gx-86bc-ps-scene-0370-05f0-before.bin", ps_options, 0x5f0u, words.first<1>());
	window("gx-86bc-ps-scene-0370-0620-before.bin", ps_options, 0x620u, words.first<1>());
	window("gx-86bc-ps-scene-0370-06c0-before.bin", ps_options, 0x6c0u, words.first<2>());
	window("gx-86bc-ps-local-0020-0044-before.bin", ps_scale, 0x44u, words.first<2>());
	const auto materials = descriptor("gx-86bc-ps-scene-0560-vsharp.bin", ps_scene, 0x560u);
	const auto textures = descriptor("gx-86bc-ps-global-0010-vsharp.bin", UserPointer(draw, Ps), 0x10u);
	const auto material_offset = draw.shader.Value(Ps + 11u);
	if (material_offset && window("gx-86bc-ps-selected-material-before.bin", materials, *material_offset,
	                            std::span(pair))) {
		for (size_t index = 0; index < pair.size(); ++index) {
			ShaderTextureResource texture {};
			const auto role = fmt::format("gx-86bc-ps-material-{:04x}", index * sizeof(uint32_t));
			if (window(role + "-tsharp.bin", textures, uint64_t {pair[index]} * sizeof(texture.fields),
			           std::span(texture.fields)) && texture.Type() == Prospero::ImageType::kColor2D) {
				CaptureFiveTargetTextureBacking(capture, role, texture, earlier, budget, true);
			}
		}
	}
}

void CapturePointBuffer(DrawCapture& capture, const char* name, const ShaderBufferResource& buffer,
                        std::span<const PriorWrite> earlier, size_t max_bytes = 4096u) {
	capture.Manifest().Printf("%s V# %08x %08x %08x %08x\n", name, buffer.fields[0],
	                          buffer.fields[1], buffer.fields[2], buffer.fields[3]);
	if (IsPointBuffer(buffer)) {
		CaptureImageLoadBacking(capture, name, buffer.Base48(), buffer.GetSize(), earlier, max_bytes);
	}
}

void CaptureImageLoadTexture(DrawCapture& capture, const char* role,
                             const ShaderTextureResource& texture,
                             std::span<const PriorWrite> earlier, size_t max_color_bytes = 4096u);

void CapturePointPixelView(DrawCapture& capture, const ShaderBufferResource& table, uint32_t index,
                           std::span<const PriorWrite> earlier, size_t max_color_bytes = 4096u) {
	const uint64_t offset = uint64_t {index} * 32u;
	if (!IsPointBuffer(table) || table.Stride() != 32u || offset > UINT32_MAX ||
	    offset + 32u > table.GetSize()) {
		return;
	}
	std::array<uint32_t, 8> words {};
	const auto address = AddOffset(table.Base48(), static_cast<uint32_t>(offset));
	if (!LibKernel::Memory::TryCopyGuestMemory(address, words.data(), sizeof(words))) {
		return;
	}
	const auto name = fmt::format("point-ps-texture-slot-{:05d}", index);
	const auto texture = CaptureTextureDescriptor(capture, (name + "-tsharp.bin").c_str(),
	                                              table.Base48(), words,
	                                              static_cast<uint32_t>(offset));
	CaptureImageLoadTexture(capture, name.c_str(), texture, earlier, max_color_bytes);
	const auto storage = NeoDrawResources::DescribeMeshTexture(words);
	constexpr size_t MaxMeshAssetBytes = 2u * 1024u * 1024u;
	if (storage && storage->bytes <= MaxMeshAssetBytes &&
	    std::ranges::none_of(earlier, [&](const auto& writer) {
		    return storage->address < writer.range.address + writer.range.bytes &&
		           writer.range.address < storage->address + storage->bytes;
	    })) {
		capture.ReadRange(name + "-sampled.storage.bin", storage->address, storage->bytes,
		                  MaxMeshAssetBytes);
	}
}

void CaptureMrtShaderInputs(DrawCapture& capture, const NeoGraphics::FirstDraw& draw,
                            std::span<const PriorWrite> earlier) {
	const auto global_address = UserPointer(draw, Pm4::SPI_SHADER_USER_DATA_PS_0);
	const auto srt_address = UserPointer(draw, Pm4::SPI_SHADER_USER_DATA_PS_0 + 4u);
	std::array<ShaderBufferResource, 2> global {};
	std::array<uint32_t, 6> root {};
	if (!capture.Read("mrt-global-vsharp.bin", global_address,
	                  std::as_writable_bytes(std::span(global))) ||
	    !capture.Read("mrt-ps-srt.bin", srt_address, std::as_writable_bytes(std::span(root)))) {
		return;
	}
	ShaderBufferResource material {};
	std::memcpy(material.fields, root.data(), sizeof(material.fields));
	capture.Manifest().Printf("mrt-material V# %08x %08x %08x %08x\n", material.fields[0],
	                          material.fields[1], material.fields[2], material.fields[3]);
	if (IsPointBuffer(material)) {
		CaptureImageLoadBacking(capture, "mrt-material", material.Base48(), material.GetSize(), earlier,
		                        MaxFullscreenMaterialRecords * PointMaterialStride);
	}
	CapturePointBuffer(capture, "mrt-global-samplers", global[0], earlier);

	const auto frame_address = NeoPm4::DecodeAddress(root[4], root[5]);
	std::array<uint32_t, 0x90u / sizeof(uint32_t)> frame {};
	if (!capture.Read("mrt-frame.bin", frame_address, std::as_writable_bytes(std::span(frame)))) {
		return;
	}
	std::vector<uint32_t> textures {frame[0x20u / 4u], frame[0x30u / 4u], frame[0x40u / 4u],
	                                frame[0x60u / 4u]};
	const auto first = frame[0x78u / 4u];
	const auto end = frame[0x7cu / 4u];
	if (IsPointBuffer(material) && material.Stride() == PointMaterialStride &&
	    end >= first && end <= material.NumRecords() && end - first <= MaxFullscreenMaterialRecords) {
		// Only checked diagnostics use this conservative list. Execution must
		// validate the actual reachable descriptor slots.
		const auto last = end + unsigned(end < material.NumRecords());
		for (uint32_t row = first; row < last; ++row) {
			std::array<uint32_t, 17> entry {};
			const auto row_address = material.Base48() + uint64_t {row} * PointMaterialStride;
			if (!LibKernel::Memory::TryCopyGuestMemory(row_address, entry.data(), sizeof(entry))) {
				break;
			}
			for (const size_t index: {0u, 1u, 4u, 5u, 8u, 9u, 16u}) {
				textures.push_back(entry[index]);
			}
		}
	}
	std::ranges::sort(textures);
	const auto duplicates = std::ranges::unique(textures);
	textures.erase(duplicates.begin(), duplicates.end());
	if (textures.size() <= 24u) {
		const size_t max_color_bytes =
		    draw.context.Value(Pm4::CB_TARGET_MASK) == 0xf0fu ? 512u * 1024u : 4096u;
		for (const auto slot: textures) {
			CapturePointPixelView(capture, global[1], slot, earlier, max_color_bytes);
		}
	}
}

void CaptureDe3fAtlasInputs(DrawCapture& capture, const NeoGraphics::FirstDraw& draw,
                            std::span<const PriorWrite> earlier, TextureCaptureBudget& budget) {
	CaptureMrtResources(capture, draw, earlier, false);
	constexpr auto Ps = Pm4::SPI_SHADER_USER_DATA_PS_0;
	std::array<ShaderBufferResource, 2> global {};
	std::array<uint32_t, 6> root {};
	const auto read = [&](std::string_view name, uint64_t address, auto& values) {
		return ReadFiveTargetInput(capture, name, address, std::as_writable_bytes(std::span(values)), earlier);
	};
	const bool have_global = read("de3f-global-vsharp.bin", UserPointer(draw, Ps), global);
	if (!read("de3f-ps-srt.bin", UserPointer(draw, Ps + 4u), root) || root[5] > 0xffffu) {
		return;
	}
	std::array<uint32_t, 0x84u / 4u> frame {};
	if (!read("de3f-frame.bin", NeoPm4::DecodeAddress(root[4], root[5]), frame)) {
		return;
	}
	ShaderBufferResource materials {};
	std::copy_n(root.begin(), std::size(materials.fields), materials.fields);
	const auto first = frame[0x78u / 4u];
	const auto end = frame[0x7cu / 4u];
	const auto total = frame[0];
	const std::array initial {frame[0x20u / 4u], frame[0x30u / 4u],
	                         frame[0x40u / 4u], frame[0x60u / 4u]};
	auto& manifest = capture.Manifest();
	manifest.Printf("DE3F viewport %u, material interval [%u,%u) of %u, initial MRT slots %u %u %u %u\n",
	                frame[0x10u / 4u], first, end, total, initial[0], initial[1], initial[2], initial[3]);
	std::set<uint32_t> textures(initial.begin(), initial.end());
	std::set<uint32_t> samplers;
	constexpr uint32_t MaxSelectedRows = 32u;
	const auto selected = end >= first ? end - first : 0u;
	if (first > end || end > total || selected > MaxSelectedRows ||
	    (selected != 0u && (!IsPointBuffer(materials) || materials.Stride() != PointMaterialStride ||
	                        materials.fields[3] != 0x5204u || total > materials.NumRecords()))) {
		manifest.Printf("DE3F active material interval exceeds the checked diagnostic range\n");
	} else if (selected != 0u) {
		// Lookahead uses the total row count, including the row at end for a partial interval.
		const auto rows = selected + unsigned(end < total);
		std::vector<std::array<uint32_t, PointMaterialStride / 4u>> records(rows);
		if (ReadFiveTargetBuffer(capture, "de3f-selected-materials.bin", materials,
		                         uint64_t {first} * PointMaterialStride,
		                         std::as_writable_bytes(std::span(records)), earlier)) {
			const auto add = [&](const auto& row, uint32_t texture_offset, uint32_t sampler_offset) {
				textures.insert(row[texture_offset / 4u]);
				samplers.insert(row[sampler_offset / 4u]);
			};
			for (uint32_t index = 0; index < selected; ++index) {
				const auto& row = records[index];
				const auto flags = row[0x50u / 4u];
				if (!(flags & (1u << 20u)) && (!(flags & (1u << 25u)) || row[0] != 0u)) {
					add(row, 0u, 0x58u);
				}
				for (const auto& [bit, texture, sampler]: {std::tuple {21u, 0x10u, 0x5cu},
				                                          std::tuple {22u, 0x20u, 0x58u},
				                                          std::tuple {24u, 0x40u, 0x5cu}}) {
					if (!(flags & (1u << bit))) {
						add(row, texture, sampler);
					}
				}
				if (index + 1u < records.size() && (records[index + 1u][0x50u / 4u] & 4u) != 0u) {
					const auto& next = records[++index];
					if ((next[0xacu / 4u] & 0x7fffffffu) != 0u) {
						add(next, 0u, 0x58u);
					}
				}
			}
		}
	}
	if (!have_global) {
		return;
	}
	for (const auto slot: samplers) {
		std::array<uint32_t, 4> sampler {};
		if (global[0].Stride() == sizeof(sampler) && slot < global[0].NumRecords()) {
			ReadFiveTargetBuffer(capture, fmt::format("de3f-sampler-{:04x}.bin", slot), global[0],
			                     uint64_t {slot} * sizeof(sampler), std::as_writable_bytes(std::span(sampler)), earlier);
		} else {
			manifest.Printf("DE3F sampler slot %u exceeds the checked table\n", slot);
		}
	}
	for (const auto slot: textures) {
		ShaderTextureResource texture {};
		const auto role = fmt::format("de3f-texture-{:05x}", slot);
		if (global[1].Stride() != sizeof(texture.fields) || slot >= global[1].NumRecords()) {
			manifest.Printf("DE3F texture slot %u exceeds the checked table\n", slot);
			continue;
		}
		if (ReadFiveTargetBuffer(capture, role + "-tsharp.bin", global[1], uint64_t {slot} * sizeof(texture.fields),
		                         std::as_writable_bytes(std::span(texture.fields)), earlier) &&
		    texture.Type() == Prospero::ImageType::kColor2D) {
			CaptureFiveTargetTextureBacking(capture, role, texture, earlier, budget, true);
		}
	}
}

void CaptureFullscreenBlurInputs(DrawCapture& capture, const NeoGraphics::FirstDraw& draw,
                                 std::span<const PriorWrite> earlier) {
	const auto address = UserPointer(draw, Pm4::SPI_SHADER_USER_DATA_PS_0);
	std::array<uint32_t, 14> root {};
	if (!capture.Read("blur-ps-root.bin", address, std::as_writable_bytes(std::span(root)))) {
		return;
	}
	const auto frame = NeoPm4::DecodeAddress(root[12], root[13]);
	CaptureMrtPrefix(capture, "blur-frame", frame, 0x7cu, earlier);
	ShaderBufferResource weights {};
	std::memcpy(weights.fields, root.data(), sizeof(weights.fields));
	CapturePointBuffer(capture, "blur-weights", weights, earlier);
	std::array<uint32_t, 8> words {};
	std::copy_n(root.begin() + 4u, words.size(), words.begin());
	const auto texture = CaptureTextureDescriptor(capture, "blur-source-tsharp.bin", address, words, 16u);
	CaptureImageLoadTexture(capture, "blur-source", texture, earlier);
}

bool IsOffscreenColorCapture(const NeoGraphics::FirstDraw& draw, uint64_t gs, uint64_t ps) {
	const auto& color = draw.color0;
	return gs == OffscreenColorGeometry && ps == OffscreenColorPixel && !draw.indices &&
	       draw.location.header == 0xc0012d00u && draw.vertex_count == 3u && draw.instance_count == 1u &&
	       draw.primitive_type == 4u && draw.initiator == 2u && draw.shader_stages == 0x02002000u &&
	       draw.gs.rsrc1 == 0x622c0042u && draw.gs.rsrc2 == 0x00030000u &&
	       draw.ps.rsrc1 == 0x022c02c8u && draw.ps.rsrc2 == 0x00000008u &&
	       color.width == 128u && color.height == 128u && color.info == 0x00040730u && color.attrib == 0u &&
	       color.attrib2 == 0x601fc07fu && color.attrib3 == 0x4dc6c000u && color.dcc_control == 0x48u &&
	       color.write_mask == 7u && draw.context.Value(Pm4::CB_TARGET_MASK) == 7u &&
	       draw.context.Value(Pm4::CB_SHADER_MASK) == 0xfu && draw.context.Value(Pm4::CB_COLOR0_VIEW) == 0u &&
	       draw.context.Value(Pm4::SPI_PS_INPUT_ENA) == 0x302u && draw.context.Value(Pm4::SPI_PS_INPUT_ADDR) == 0x302u;
}

constexpr uint64_t Rg32StripGeometryHash = 0x2496e60c72d55b8full;
constexpr uint64_t Rg32StripPixelHash = 0x6edd91698d261f5aull;
constexpr size_t Rg32StripGeometryWords = 376u;
constexpr size_t Rg32StripPixelWords = 108u;

bool IsRg32InstancedStripCaptureState(const NeoGraphics::FirstDraw& draw) {
	using namespace Pm4;
	const auto& color = draw.color0;
	const auto& ctx = draw.context;
	return !draw.indices && draw.gs_back_program_guest_va == 0u && draw.location.header == 0xc0012d00u &&
	       draw.vertex_count >= 3u && draw.vertex_count <= 512u &&
	       draw.instance_count >= 1u && draw.instance_count <= 16384u &&
	       draw.primitive_type == 6u && draw.initiator == 2u && draw.shader_stages == 0x02002000u &&
	       draw.gs.rsrc1 == 0x622c01c4u && draw.gs.rsrc2 == 0x00030014u &&
	       draw.ps.rsrc1 == 0x022c0082u && draw.ps.rsrc2 == 0x00000014u &&
	       draw.uconfig.Value(GE_CNTL) == 0x8040u && draw.uconfig.Value(GE_USER_VGPR_EN) == 0u &&
	       color.width == 2560u && color.height == 1440u && color.info == 0x1005042cu &&
	       color.attrib == 0u && color.attrib2 == 0x027fc59fu && color.attrib3 == 0x4dc6c000u &&
	       color.dcc_control == 0x00180028u && color.write_mask == 0xfu &&
	       ctx.Value(CB_TARGET_MASK) == 0xfu && ctx.Value(CB_SHADER_MASK) == 3u &&
	       ctx.Value(CB_COLOR0_VIEW) == 0u && ctx.Value(CB_BLEND0_CONTROL) == 0x20010001u &&
	       ctx.Value(SPI_SHADER_COL_FORMAT) == 2u && ctx.Value(DB_SHADER_CONTROL) == 0x850u &&
	       ctx.Value(SPI_PS_INPUT_ENA) == 0x702u && ctx.Value(SPI_PS_INPUT_ADDR) == 0x702u &&
	       ctx.Value(SPI_PS_IN_CONTROL) == 2u && ctx.Value(SPI_PS_INPUT_CNTL_0) == 0u &&
	       ctx.Value(SPI_PS_INPUT_CNTL_0 + 1u) == 0x400u;
}

bool Rg32StripOverlaps(uint64_t address, uint64_t bytes, NeoLutResources::Range other) {
	return other.bytes != 0u && (address <= other.address ? other.address - address < bytes
	                                                     : address - other.address < other.bytes);
}

// An unexecuted graphics prefix can contain draws or dispatches whose output spans the
// generic rejection collector does not know. Only admit operations with a known write range.
std::optional<NeoLutResources::Range> Rg32StripPrefixWrite(const NeoQueue::OrderedOperation& operation,
                                                        std::span<const NeoLutResources::Range> writes) {
	using namespace NeoQueue;
	if (const auto* copy = std::get_if<DmaCopy>(&operation.value)) {
		return NeoLutResources::Range {copy->destination, copy->bytes};
	}
	if (const auto* compute = std::get_if<DirectCompute>(&operation.value)) {
		constexpr size_t ShaderBytes = NeoDccResources::ShaderDwords * sizeof(uint32_t);
		if (compute->program_guest_va && compute->launch.initiator == NeoDccResources::Initiator &&
		    compute->rsrc1 == 0x402c0041u && compute->rsrc2 == 0x90u && compute->rsrc3 == 0u &&
		    compute->thread_registers == std::array<std::optional<uint32_t>, 3> {64u, 1u, 1u} &&
		    std::ranges::none_of(compute->start, [](auto value) { return value.value_or(0u) != 0u; }) &&
		    std::ranges::none_of(writes, [&](const auto& write) {
			    return Rg32StripOverlaps(*compute->program_guest_va, ShaderBytes, write);
		    })) {
			const auto fill = NeoDccResources::Decode(*compute);
			const auto shader = ShaderCopyGuestProgram(*compute->program_guest_va, NeoDccResources::ShaderDwords);
			if (fill && shader && shader->hash == NeoDccResources::ShaderHash &&
			    shader->type == Prospero::ShaderBinaryType::kCs && shader->scratch_size_dwords == 0u &&
			    shader->words.size() == NeoDccResources::ShaderDwords) {
				return fill->destination;
			}
		}
		return std::nullopt;
	}
	if (const auto* release = std::get_if<Release>(&operation.value)) {
		if (release->barrier.control != RenderCacheReleaseControl && (release->barrier.control & (1u << 21u)) == 0u) {
			return NeoLutResources::Range {release->barrier.address, release->barrier.size};
		}
		return std::nullopt;
	}
	if (const auto* barrier = std::get_if<Barrier>(&operation.value)) {
		if (barrier->kind == BarrierKind::Event || barrier->kind == BarrierKind::PfpSync ||
		    (barrier->kind == BarrierKind::AcquireMemory && (barrier->actions & (1u << 15u)) == 0u &&
		     barrier->control != HdrColorAcquireControl)) {
			return NeoLutResources::Range {};
		}
	}
	if (std::holds_alternative<Wait>(operation.value)) {
		return NeoLutResources::Range {};
	}
	return std::nullopt;
}

void CaptureRg32InstancedStripAttachments(DrawCapture& capture, const NeoGraphics::FirstDraw& draw,
                                        std::span<const NeoQueue::OrderedOperation> prefix) {
	using namespace Pm4;
	const auto& ctx = draw.context;
	const auto base = [&](uint32_t low, uint32_t high) {
		return NeoWorldMrt::Detail::Base(ctx, low, high);
	};
	const auto z = base(DB_Z_READ_BASE, DB_Z_READ_BASE_HI);
	const auto s = base(DB_STENCIL_READ_BASE, DB_STENCIL_READ_BASE_HI);
	const auto htile = base(DB_HTILE_DATA_BASE, DB_HTILE_DATA_BASE_HI);
	const auto pitch = TileGetRenderTargetPitch(draw.color0.width, 8u);
	TileSizeAlign color {}, dcc {}, depth {}, stencil {}, metadata {};
	auto& manifest = capture.Manifest();
	if (ctx.Value(DB_DEPTH_SIZE_XY) != 0x059f09ffu || ctx.Value(DB_DEPTH_VIEW) != 0u ||
	    ctx.Value(DB_Z_INFO) != 0x22900983u || ctx.Value(DB_STENCIL_INFO) != 0x20000181u ||
	    ctx.Value(DB_RENDER_CONTROL).value_or(0u) != 0u || ctx.Value(DB_DEPTH_CONTROL) != 0x00700767u ||
	    ctx.Value(DB_STENCIL_CONTROL) != 0x00030030u || ctx.Value(DB_STENCILREFMASK) != 0x01ffff45u ||
	    ctx.Value(DB_STENCILREFMASK_BF) != 0x01000045u ||
	    z != base(DB_Z_WRITE_BASE, DB_Z_WRITE_BASE_HI) || s != base(DB_STENCIL_WRITE_BASE, DB_STENCIL_WRITE_BASE_HI) ||
	    !TileGetRenderTargetSize(draw.color0.width, draw.color0.height, pitch, 8u, color) ||
	    !TileGetDccSize(draw.color0.width, draw.color0.height, 1u, 8u, 1u, NeoWorldMrt::ColorTileMode, dcc) ||
	    !TileGetDepthSize(draw.color0.width, draw.color0.height, Prospero::DepthFormat::kZ32F,
	                      Prospero::StencilFormat::k8UInt, true, stencil, metadata, depth) ||
	    color.size != 0x1cc0000u || dcc.size != 0x1e000u || depth.size != 0xf00000u ||
	    stencil.size != 0x3c0000u || metadata.size != 0x48000u) {
		manifest.Printf("RG32 strip has no checked color and DB backing layout\n");
		return;
	}
	const std::array planes {
	    std::tuple {"rg32-strip-cb0-before.storage.bin", draw.color0.base_guest_va, color},
	    std::tuple {"rg32-strip-dcc-before.storage.bin", base(CB_COLOR0_DCC_BASE, CB_COLOR0_DCC_BASE_EXT), dcc},
	    std::tuple {"rg32-strip-d32-before.storage.bin", z, depth},
	    std::tuple {"rg32-strip-s8-before.storage.bin", s, stencil},
	    std::tuple {"rg32-strip-htile-before.storage.bin", htile, metadata},
	};
	for (auto plane = planes.begin(); plane != planes.end(); ++plane) {
		constexpr uint64_t Limit = uint64_t {1} << 48u;
		const auto [role, address, layout] = *plane;
		if (address == 0u || address >= Limit || layout.size > Limit - address || layout.align == 0u ||
		    address % layout.align != 0u || !LibKernel::Memory::CheckGuestMemoryRange(address, layout.size, false) ||
		    std::any_of(planes.begin(), plane, [&](const auto& other) {
			    return Rg32StripOverlaps(address, layout.size, {std::get<1>(other), std::get<2>(other).size});
		    })) {
			manifest.Printf("%s has no checked disjoint guest backing at VA 0x%" PRIx64 "\n", role, address);
			return;
		}
	}
	std::vector<NeoLutResources::Range> writes;
	for (const auto& operation: prefix) {
		const auto write = Rg32StripPrefixWrite(operation, writes);
		if (!write || std::ranges::any_of(planes, [&](const auto& plane) {
			    return Rg32StripOverlaps(std::get<1>(plane), std::get<2>(plane).size, *write);
		    })) {
			manifest.Printf("RG32 strip attachment backing deferred until the writer at 0x%" PRIx64
			                "+DWORD 0x%zx retires (opcode 0x%02x)\n",
			                operation.location.buffer_guest_va, operation.location.dword_offset, operation.location.Opcode());
			return;
		}
		if (write->bytes != 0u) {
			writes.push_back(*write);
		}
	}
	size_t budget = 0x2fe6000u;
	bool complete = true;
	for (const auto& [role, address, layout]: planes) {
		complete = capture.ReadRange(role, address, layout.size, layout.size, &budget) && complete;
	}
	if (complete) {
		manifest.Printf("RG32 strip saved full physical attachment backing with no overlapping queued writes\n");
	}
}

void CaptureRg32InstancedStripInputs(DrawCapture& capture, const NeoGraphics::FirstDraw& draw,
                                    std::span<const PriorWrite> earlier) {
	constexpr size_t MaxVertexBytes = 64u * 1024u * 1024u;
	constexpr uint32_t RowBytes = 0x150u;
	using namespace Pm4;
	auto& manifest = capture.Manifest();
	manifest.Printf("2496/6EDD instanced strip inputs before submission. Recognized earlier writes may be incomplete.\n");
	CaptureStencilPointTargets(capture, draw, earlier, false);

	std::array<uint32_t, 10> users {};
	for (uint32_t slot = 0; slot < users.size(); ++slot) {
		const auto value = draw.shader.Value(SPI_SHADER_USER_DATA_GS_0 + slot);
		if (!value || value != draw.shader.Value(SPI_SHADER_USER_DATA_PS_0 + slot)) {
			manifest.Printf("RG32 strip user slot %u is absent or differs between stages\n", slot);
			return;
		}
		users[slot] = *value;
	}
	capture.Write("rg32-strip-user-data.bin", 0, std::as_bytes(std::span(users)));
	const auto scene = SharedPointUserPointer(draw, 2u);
	const auto local = SharedPointUserPointer(draw, 4u);
	const auto read = [&](std::string_view name, uint64_t address, auto words) {
		return ReadFiveTargetInput(capture, name, address, std::as_writable_bytes(words), earlier);
	};
	const auto descriptor = [&](std::string_view name, uint64_t base, uint32_t offset) {
		ShaderBufferResource result {};
		read(name, AddOffset(base, offset), std::span(result.fields));
		return result;
	};

	const auto pixel = descriptor("rg32-strip-scene-00d0-vsharp.bin", scene, 0xd0u);
	const auto vertices = descriptor("rg32-strip-scene-00f0-vsharp.bin", scene, 0xf0u);
	const auto objects = descriptor("rg32-strip-scene-0120-vsharp.bin", scene, 0x120u);
	const auto rows = descriptor("rg32-strip-scene-0150-vsharp.bin", scene, 0x150u);
	const auto state = descriptor("rg32-strip-local-0000-vsharp.bin", local, 0u);
	std::array<std::byte, 4> scalar {};
	ReadFiveTargetBuffer(capture, "rg32-strip-scene-00d0-05f0.bin", pixel, 0x5f0u, scalar, earlier);
	ReadFiveTargetBuffer(capture, "rg32-strip-local-0000-0048.bin", state, 0x48u, scalar, earlier);

	std::array<uint32_t, 2> child {};
	if (read("rg32-strip-local-0010-pointer.bin", AddOffset(local, 0x10u), std::span(child))) {
		const auto base = NeoPm4::DecodeAddress(child[0], child[1]);
		std::array<uint32_t, 4> origin {};
		std::array<uint32_t, 16> matrix {};
		read("rg32-strip-child-00a0.bin", AddOffset(base, 0xa0u), std::span(origin));
		read("rg32-strip-child-0160.bin", AddOffset(base, 0x160u), std::span(matrix));
	}
	ShaderTextureResource image {};
	if (read("rg32-strip-scene-01f0-tsharp.bin", AddOffset(scene, 0x1f0u), std::span(image.fields))) {
		TextureCaptureBudget texture_budget {MaxFiveTargetTextureBytes, {}};
		if (image.Type() == Prospero::ImageType::kColor2D && !image.MsaaDepth()) {
			CaptureFiveTargetTextureBacking(capture, "rg32-strip-scene-01f0", image, earlier, texture_budget);
		}
	}

	std::array<uint32_t, (0x110u - 0x50u) / 4u> row {};
	if (!ReadFiveTargetBuffer(capture, "rg32-strip-selected-row-0050-010f.bin", rows,
	                          uint64_t {users[9]} * RowBytes + 0x50u,
	                          std::as_writable_bytes(std::span(row)), earlier)) {
		return;
	}
	const auto field = [&](uint32_t offset) { return row[(offset - 0x50u) / 4u]; };
	const uint64_t object_offset = uint64_t {field(0x58u)} * 0xb0u;
	std::array<std::byte, 0x30> object_values {};
	ReadFiveTargetBuffer(capture, "rg32-strip-selected-object-0030-005f.bin", objects,
	                     object_offset + 0x30u, object_values, earlier);
	ReadFiveTargetBuffer(capture, "rg32-strip-selected-object-009c.bin", objects,
	                     object_offset + 0x9cu, scalar, earlier);

	// ISA +0x44..+0xc8 chooses a record count and byte base. Later vertex loads
	// clamp the neighboring record indices to that count. Capture each complete
	// 16-byte record for every submitted instance, including the last record.
	const auto selector = users[6];
	const auto records = (field(0x54u) >> (selector != 0u ? 24u : 16u)) & 0xffu;
	const uint64_t base = selector != 0u
	    ? uint64_t {field(0x7cu)} + uint64_t {field(0x80u)} * (selector - 1u)
	    : field(0x6cu);
	const uint64_t stride = 16u * records;
	const uint64_t bytes = stride * draw.instance_count;
	manifest.Printf("RG32 strip class %u selector 0x%08x constants 0x%08x/0x%08x "
	                "vertices %u instances %u packed offset 0x%" PRIx64 " stride %" PRIu64
	                " bytes %" PRIu64 "\n",
	                users[9], selector, users[7], users[8], draw.vertex_count, draw.instance_count,
	                base, stride, bytes);
	if (!IsPointBuffer(vertices) || bytes == 0u || bytes > MaxVertexBytes ||
	    base > UINT32_MAX || bytes > uint64_t {UINT32_MAX} + 1u - base ||
	    base > vertices.GetSize() || bytes > vertices.GetSize() - base) {
		manifest.Printf("RG32 strip has no bounded full packed instance window\n");
		return;
	}
	size_t vertex_budget = MaxVertexBytes;
	std::vector<std::byte> packed(bytes);
	ReadFiveTargetBuffer(capture, "rg32-strip-packed-instances-before.bin", vertices, base,
	                     packed, earlier, MaxVertexBytes, &vertex_budget);
}

bool IsC586DisplayCaptureState(const NeoGraphics::FirstDraw& draw) {
	using namespace Pm4;
	const auto& color = draw.color0;
	const auto& ctx = draw.context;
	return !draw.indices && draw.gs_back_program_guest_va == 0u && draw.location.header == 0xc0012d00u &&
	       draw.vertex_count == 3u && draw.instance_count == 1u && draw.primitive_type == 4u &&
	       draw.initiator == 2u && draw.shader_stages == 0x02002000u &&
	       draw.gs.rsrc1 == 0x622c0042u && draw.gs.rsrc2 == 0x00030000u &&
	       draw.ps.rsrc1 == 0x022c0106u && draw.ps.rsrc2 == 0x00000008u &&
	       color.width == 3840u && color.height == 2160u && color.info == 0x8028u && color.attrib == 0u &&
	       color.attrib2 == 0x03bfc86fu && color.attrib3 == 0x4dc6c000u && color.dcc_control == 0x48u &&
	       color.write_mask == 0xfu && ctx.Value(CB_TARGET_MASK) == 0xfu && ctx.Value(CB_SHADER_MASK) == 0xfu &&
	       ctx.Value(CB_COLOR0_VIEW) == 0u && ctx.Value(CB_BLEND0_CONTROL) == 0x20010001u &&
	       ctx.Value(SPI_SHADER_COL_FORMAT) == 4u && ctx.Value(SPI_PS_INPUT_ENA) == 0x302u &&
	       ctx.Value(SPI_PS_INPUT_ADDR) == 0x302u;
}

void CaptureDisplayNoise(DrawCapture& capture, const NeoGraphics::FirstDraw& draw,
                         std::span<const PriorWrite> earlier, TextureCaptureBudget& budget) {
	const auto global = UserPointer(draw, Pm4::SPI_SHADER_USER_DATA_PS_0);
	ShaderTextureResource noise {};
	if (ReadFiveTargetInput(capture, "c586-noise-tsharp.bin", AddOffset(global, 0x200u),
	                        std::as_writable_bytes(std::span(noise.fields)), earlier) &&
	    noise.Type() == Prospero::ImageType::kColor2DArray) {
		CaptureFiveTargetTextureBacking(capture, "c586-noise", noise, earlier, budget);
	}
}

void CaptureC586DisplayInputs(DrawCapture& capture, const NeoGraphics::FirstDraw& draw,
                              std::span<const PriorWrite> earlier, TextureCaptureBudget& budget) {
	capture.Manifest().Printf("C586 display inputs before submission. Recognized earlier writes may be incomplete.\n");
	CaptureDisplayNoise(capture, draw, earlier, budget);
	const auto pass = UserPointer(draw, Pm4::SPI_SHADER_USER_DATA_PS_0 + 2u);
	std::array<uint32_t, 10> root {};
	const bool have_pass = ReadFiveTargetInput(capture, "c586-pass-root.bin", pass,
	                                         std::as_writable_bytes(std::span(root)), earlier);
	std::optional<ShaderTextureResource> source;
	if (have_pass) {
		source = CaptureTextureDescriptor(capture, "c586-source-tsharp.bin", pass, std::span(root).first<8>(), 0u);
		const auto constants = NeoPm4::DecodeAddress(root[8], root[9]);
		std::array<std::byte, 0x20> scale {};
		std::array<std::byte, 0x10> controls {};
		ReadFiveTargetInput(capture, "c586-constants-0000.bin", constants, scale, earlier);
		ReadFiveTargetInput(capture, "c586-constants-00bc.bin", AddOffset(constants, 0xbcu), controls, earlier);
	}
	if (source && source->Type() == Prospero::ImageType::kColor2D) {
		CaptureFiveTargetTextureBacking(capture, "c586-source", *source, earlier, budget,
		                                false, MaxAlphaRectangleTextureBytes);
	}
}

bool IsTileListColorCaptureState(const NeoGraphics::FirstDraw& draw) {
	const auto& color = draw.color0;
	return !draw.indices && draw.location.header == 0xc0012d00u && draw.vertex_count == 3u &&
	       draw.instance_count == 1u && draw.primitive_type == 4u && draw.initiator == 2u &&
	       draw.shader_stages == 0x02002000u && draw.gs.rsrc1 == 0x622c0042u &&
	       draw.gs.rsrc2 == 0x00030008u && draw.ps.rsrc1 == 0x022c0081u &&
	       draw.ps.rsrc2 == 0x00000008u && color.width == 2560u && color.height == 1440u &&
	       color.info == 0x10040714u && color.attrib == 0u && color.attrib2 == 0x027fc59fu &&
	       color.attrib3 == 0x4dc6c000u && color.dcc_control == 0x00180028u && color.write_mask == 0xfu;
}

void CaptureTileListColorConstants(DrawCapture& capture, uint64_t local_address,
                                  std::span<const PriorWrite> earlier, bool gs_constants_used) {
	std::array<uint32_t, 6> local {};
	const auto* name = gs_constants_used ? "tile-list-color-shared-local.bin" : "tile-list-color-ps-local.bin";
	if (ReadFiveTargetInput(capture, name, local_address, std::as_writable_bytes(std::span(local)), earlier)) {
		ShaderBufferResource constants {};
		std::copy_n(local.begin(), std::size(constants.fields), constants.fields);
		if (gs_constants_used) {
			std::array<std::byte, 0x24> gs_constants {};
			ReadFiveTargetBuffer(capture, "tile-list-color-gs-constants-0010.bin", constants, 0x10u, gs_constants, earlier);
		}
		std::array<std::byte, 0x4> ps_scalar {};
		std::array<std::byte, 0x8> ps_pair {};
		std::array<std::byte, 0x40> ps_matrix {};
		ReadFiveTargetBuffer(capture, "tile-list-color-ps-constants-0038.bin", constants, 0x38u, ps_scalar, earlier);
		ReadFiveTargetBuffer(capture, "tile-list-color-ps-constants-0044.bin", constants, 0x44u, ps_pair, earlier);
		const auto matrix = NeoPm4::DecodeAddress(local[4], local[5]);
		ReadFiveTargetInput(capture, "tile-list-color-ps-matrix-01a0.bin", AddOffset(matrix, 0x1a0u), ps_matrix, earlier);
	}
}

void CaptureTileListColorInputs(DrawCapture& capture, const NeoGraphics::FirstDraw& draw,
                                std::span<const PriorWrite> earlier, TextureCaptureBudget& budget) {
	using namespace Pm4;
	auto& manifest = capture.Manifest();
	manifest.Printf("4E9F/7913 inputs and raw attachments before submission. Recognized earlier writes may be incomplete.\n");
	manifest.Printf("GS back program 0x%" PRIx64 "\n", draw.gs_back_program_guest_va);
	CaptureMrtResources(capture, draw, earlier, false);
	CaptureStencilPointTargets(capture, draw, earlier);
	CaptureTileListColorConstants(capture, SharedPointUserPointer(draw, 2u), earlier, true);

	const auto& color = draw.color0;
	const auto dcc_lo = draw.context.Value(CB_COLOR0_DCC_BASE);
	const auto dcc_hi = draw.context.Value(CB_COLOR0_DCC_BASE_EXT).value_or(0);
	if (!dcc_lo || dcc_hi > 0xffu || draw.context.Value(CB_COLOR0_VIEW) != 0u) {
		manifest.Printf("4E9F/7913 CB0 has no checked mip or DCC address\n");
		return;
	}
	const auto metadata = uint64_t {*dcc_lo} << 8u | uint64_t {dcc_hi} << 40u;
	TileSizeAlign color_size {}, dcc_size {};
	const auto pitch = TileGetRenderTargetPitch(color.width, 4u);
	if (!TileGetRenderTargetSize(color.width, color.height, pitch, 4u, color_size) ||
	    !TileGetDccSize(color.width, color.height, 1u, 4u, 1u, Prospero::TileMode::kRenderTarget, dcc_size) ||
	    metadata == 0u || (metadata & (dcc_size.align - 1u)) != 0u || color.base_guest_va == 0u ||
	    (color.base_guest_va & (color_size.align - 1u)) != 0u) {
		manifest.Printf("4E9F/7913 CB0 has no checked RG16 Float storage layout\n");
		return;
	}
	CaptureBoundedTextureBacking(capture, "tile-list-color-cb0-dcc", {metadata, dcc_size.size, 0u, dcc_size.align},
	                             earlier, budget, MaxFileBytes);
	CaptureBoundedTextureBacking(capture, "tile-list-color-cb0",
	                             {color.base_guest_va, color_size.size, pitch, color_size.align},
	                             earlier, budget, MaxTileListColorCaptureBytes);
}

bool IsTileListStencilCaptureState(const NeoGraphics::FirstDraw& draw) {
	using namespace Pm4;
	const auto& cx = draw.context;
	return !draw.indices && draw.location.header == 0xc0012d00u && draw.vertex_count == 3u &&
	       draw.instance_count == 1u && draw.primitive_type == 7u && draw.initiator == 2u &&
	       draw.shader_stages == 0x02002000u && draw.gs_back_program_guest_va == 0u &&
	       draw.gs.rsrc1 == 0x622c00c2u && draw.gs.rsrc2 == 0x00030008u &&
	       draw.ps.rsrc1 == 0x022c0081u && draw.ps.rsrc2 == 8u && draw.color0.write_mask == 0u &&
	       cx.Value(CB_TARGET_MASK) == 0u && cx.Value(CB_SHADER_MASK) == 0u &&
	       cx.Value(DB_DEPTH_CONTROL) == 0x00700711u && cx.Value(DB_SHADER_CONTROL) == 0u &&
	       cx.Value(DB_STENCIL_CONTROL) == 0x00030030u && cx.Value(DB_STENCILREFMASK) == 0x011000efu &&
	       cx.Value(DB_STENCILREFMASK_BF) == 0x010000efu && cx.Value(DB_DEPTH_VIEW) == 0u &&
	       cx.Value(DB_DEPTH_SIZE_XY) == 0x059f09ffu && cx.Value(DB_Z_INFO) == 0x22900983u &&
	       cx.Value(DB_STENCIL_INFO) == 0x20000181u;
}

void CaptureTileListStencilVertices(DrawCapture& capture, const NeoGraphics::FirstDraw& draw,
                                    std::span<const PriorWrite> earlier) {
	using namespace Pm4;
	const auto table = UserPointer(draw, SPI_SHADER_USER_DATA_GS_0);
	const auto metadata = UserPointer(draw, SPI_SHADER_USER_DATA_GS_0 + 2u);
	std::array<uint32_t, 3> attributes {};
	if ((table & 15u) != 0u || (metadata & 7u) != 0u ||
	    !ReadFiveTargetInput(capture, "tile-list-stencil-gs-attributes.bin", metadata,
	                         std::as_writable_bytes(std::span(attributes)), earlier)) {
		return;
	}
	for (size_t attribute = 0; attribute < attributes.size(); ++attribute) {
		const auto meta = attributes[attribute];
		const auto slot = meta & 31u;
		const auto role = fmt::format("tile-list-stencil-gs-attribute-{}", attribute);
		ShaderBufferResource vsharp {};
		if (!ReadFiveTargetInput(capture, role + "-vsharp.bin", AddOffset(table, 16u * slot),
		                         std::as_writable_bytes(std::span(vsharp.fields)), earlier)) {
			continue;
		}
		const auto format = (meta >> 7u) & 0x7fu;
		const auto element = Prospero::NumBytesPerElement(
		    format == 0u ? vsharp.Format() : static_cast<Prospero::BufferFormat>(format));
		const auto offset = (meta >> 14u) & 0xfffu;
		const uint32_t indices = (meta & (1u << 26u)) != 0u ? 1u : 3u;
		std::array<std::byte, 16> value {};
		if (element == 0u || element > value.size()) {
			capture.Manifest().Printf("%s has no checked typed vertex element\n", role.c_str());
			continue;
		}
		if (attribute == 0u && attributes == std::array {0x2540u, 0x31c60u, 0x42020u} &&
		    vsharp.Stride() >= 20u && vsharp.Stride() <= 64u && vsharp.NumRecords() >= 3u) {
			std::array<std::byte, 3u * 64u> vertices {};
			ReadFiveTargetBuffer(capture, "tile-list-stencil-gs-three-vertices.bin", vsharp, 0u,
			                     std::span(vertices).first(3u * vsharp.Stride()), earlier);
		}
		for (uint32_t index = 0; index < indices; ++index) {
			ReadFiveTargetBuffer(capture, fmt::format("{}-vertex-{}.bin", role, index),
			                     vsharp, offset + uint32_t {vsharp.Stride()} * index,
			                     std::span(value).first(element), earlier);
		}
	}
}

void CaptureTileListStencilInputs(DrawCapture& capture, const NeoGraphics::FirstDraw& draw,
                                  std::span<const PriorWrite> earlier, TextureCaptureBudget& budget) {
	using namespace Pm4;
	auto& manifest = capture.Manifest();
	manifest.Printf("5295/7913 inputs and DB attachments at rejection. Recognized earlier writes may be incomplete.\n");
	CaptureStencilPointTargets(capture, draw, earlier, false);
	CaptureTileListStencilVertices(capture, draw, earlier);
	CaptureTileListColorConstants(capture, UserPointer(draw, SPI_SHADER_USER_DATA_PS_0 + 2u), earlier, false);
	const auto base = [&](uint32_t low, uint32_t high) -> uint64_t {
		const auto lo = draw.context.Value(low);
		const auto hi = draw.context.Value(high);
		return lo && hi && *hi <= 0xffu ? uint64_t {*lo} << 8u | uint64_t {*hi} << 40u : 0u;
	};
	const auto z = base(DB_Z_READ_BASE, DB_Z_READ_BASE_HI);
	const auto s = base(DB_STENCIL_READ_BASE, DB_STENCIL_READ_BASE_HI);
	const auto h = base(DB_HTILE_DATA_BASE, DB_HTILE_DATA_BASE_HI);
	TileSizeAlign depth {}, stencil {}, metadata {};
	if (z != base(DB_Z_WRITE_BASE, DB_Z_WRITE_BASE_HI) || s != base(DB_STENCIL_WRITE_BASE, DB_STENCIL_WRITE_BASE_HI) ||
	    !TileGetDepthSize(2560u, 1440u, Prospero::DepthFormat::kZ32F, Prospero::StencilFormat::k8UInt,
	                      true, stencil, metadata, depth) ||
	    depth.size != 0xf00000u || stencil.size != 0x3c0000u || metadata.size != 0x48000u) {
		manifest.Printf("5295/7913 has no checked shared depth/stencil layout\n");
		return;
	}
	for (const auto& [role, address, storage]: {
	         std::tuple {"tile-list-stencil-z32", z, depth},
	         std::tuple {"tile-list-stencil-s8", s, stencil},
	         std::tuple {"tile-list-stencil-htile", h, metadata},
	     }) {
		constexpr uint64_t Limit = uint64_t {1} << 48u;
		const auto bytes = storage.size;
		if (address == 0u || address >= Limit || bytes > Limit - address ||
		    storage.align == 0u || address % storage.align != 0u) {
			manifest.Printf("%s has no checked guest backing\n", role);
			continue;
		}
		const auto overlap = std::ranges::any_of(earlier, [&](const PriorWrite& write) {
			const auto prior = write.range.address;
			return write.range.bytes != 0u &&
			       (address <= prior ? prior - address < bytes : address - prior < write.range.bytes);
		});
		if (overlap) {
			LogPriorWrites(manifest, role, address, bytes, earlier);
			manifest.Printf("%s needs an ordered snapshot after its producer\n", role);
			continue;
		}
		CaptureBoundedTextureBacking(capture, role, {address, bytes, 0u, storage.align}, earlier, budget, bytes);
	}
}

void CaptureOffscreenColorResources(DrawCapture& capture, const NeoGraphics::FirstDraw& draw,
                                    std::span<const PriorWrite> earlier) {
	constexpr uint64_t GuestAddressLimit = uint64_t {1} << 48u;
	constexpr size_t MaxTextureSnapshot = 256u * 1024u;
	auto& manifest = capture.Manifest();
	manifest.Printf("128x128 RGBA16F offscreen draw. Backing is pre-submission and recognized earlier writes may be incomplete.\n");
	constexpr uint32_t Side = 128u;
	constexpr uint32_t Levels = 7u;
	const TileSurfaceDescription target {Prospero::BufferFormat::k16_16_16_16Float,
	                                     Prospero::TileMode::kRenderTarget,
	                                     TileSurfaceDimension::Dim2D, Side, Side, 1u, Levels, 1u};
	TileSurfaceLayout layout {};
	std::array<TileMipLayout, Levels> mips {};
	if (TileGetTiledTextureLayout(target, layout, mips.data()) && layout.texture.block.block_size != 0 &&
	    (draw.color0.base_guest_va & (layout.texture.block.block_size - 1u)) == 0) {
		// The PS can export an empty mask, so retain the selected mip's old bytes.
		CaptureImageLoadBacking(capture, "offscreen-cb0-mip0", AddOffset(draw.color0.base_guest_va, mips[0].offset),
		                        mips[0].size, earlier, MaxTextureSnapshot);
	}
	const auto read_root = [&](const char* name, uint64_t address, std::span<std::byte> bytes) {
		if (address == 0 || (address & 7u) != 0 || address >= GuestAddressLimit ||
		    bytes.size() > GuestAddressLimit - address) {
			manifest.Printf("%s has no valid guest pointer\n", name);
			return false;
		}
		LogPriorWrites(manifest, name, address, bytes.size(), earlier);
		return capture.Read(fmt::format("{}-before.bin", name), address, bytes);
	};
	const auto capture_pointee = [&](std::span<const uint32_t> root, uint32_t offset, size_t bytes,
	                                const char* name) {
		const auto address = NeoPm4::DecodeAddress(root[offset / 4u], root[offset / 4u + 1u]);
		std::vector<std::byte> snapshot(bytes);
		read_root(name, address, snapshot);
	};
	const auto capture_buffer = [&](std::span<const uint32_t> root, uint32_t offset, uint32_t first, uint32_t end,
	                               const char* name) {
		ShaderBufferResource buffer {};
		std::copy_n(root.data() + offset / 4u, std::size(buffer.fields), buffer.fields);
		manifest.Printf("%s V# %08x %08x %08x %08x declared bytes %" PRIu64 "\n", name,
		                buffer.fields[0], buffer.fields[1], buffer.fields[2], buffer.fields[3],
		                buffer.GetSize());
		if (!IsPointBuffer(buffer) || end > buffer.GetSize()) {
			manifest.Printf("%s lacks a checked scalar window\n", name);
			return;
		}
		CaptureImageLoadBacking(capture, name, AddOffset(buffer.Base48(), first), end - first, earlier);
	};
	const auto capture_texture = [&](std::string_view root_name, uint64_t address, std::span<const uint32_t> root,
	                                uint32_t offset) {
		const auto role = fmt::format("offscreen-{}-texture-{:04x}", root_name, offset);
		const auto words = std::span<const uint32_t, 8>(root.data() + offset / 4u, 8u);
		const auto texture = CaptureTextureDescriptor(capture, (role + "-tsharp.bin").c_str(), address, words, offset);
		if (texture.Type() != Prospero::ImageType::kColor1D) {
			const bool bc1 = ((root_name == "global" && offset == 0x90u) ||
			                  (root_name == "local" && offset == 0x10u)) &&
			                 texture.Type() == Prospero::ImageType::kColor2D &&
			                 texture.Format() == Prospero::BufferFormat::kBc1UNorm &&
			                 texture.TileMode() == Prospero::TileMode::kStandard4KB &&
			                 texture.Width5() == 2047u && texture.Height5() == 2047u &&
			                 texture.BaseLevel() == 0u && texture.LastLevel() == 11u &&
			                 texture.MaxMip() == 11u && texture.fields[4] == 0u &&
			                 !texture.MetaCompress() && !texture.WriteCompress() && texture.MetaAddr() == 0u;
			constexpr size_t Bc1Bytes = 2797568u;
			CaptureImageLoadTexture(capture, role.c_str(), texture, earlier,
			                        bc1 ? Bc1Bytes : MaxTextureSnapshot);
			return;
		}
		const auto width = uint32_t {texture.Width5()} + 1u;
		const auto levels = uint32_t {texture.MaxMip()} + 1u;
		TileTextureElementLayout elements {};
		if (texture.TileMode() != Prospero::TileMode::kLinear || width > 4096u || texture.Height5() != 0 ||
		    texture.BaseLevel() > texture.LastLevel() || texture.LastLevel() >= levels || texture.fields[4] != 0 ||
		    texture.MetaCompress() || texture.WriteCompress() || texture.MetaAddr() != 0 ||
		    !TileGetTextureElementLayout(texture.Format(), elements) || elements.texel_height != 1u) {
			manifest.Printf("%s lacks a checked linear 1D storage layout\n", role.c_str());
			return;
		}
		TileSizeAlign size {};
		TileGetTextureSize(texture.Format(), width, 1u, levels, texture.TileMode(), &size, nullptr, nullptr);
		if (size.align != 0 && (texture.Base40() & (size.align - 1u)) == 0) {
			CaptureImageLoadBacking(capture, role.c_str(), texture.Base40(), size.size, earlier, MaxTextureSnapshot);
		}
	};
	std::array<uint32_t, 0x1a0u / 4u> global {};
	const auto global_va = UserPointer(draw, Pm4::SPI_SHADER_USER_DATA_PS_0);
	if (read_root("offscreen-ps-global", global_va, std::as_writable_bytes(std::span(global)))) {
		capture_pointee(global, 0x190u, 0xacu, "offscreen-global-0190");
		capture_pointee(global, 0x198u, 0x91cu, "offscreen-global-0198");
		capture_buffer(global, 0x20u, 0xcu, 0x10u, "offscreen-global-vsharp-0020");
		capture_buffer(global, 0x30u, 0x258u, 0x260u, "offscreen-global-vsharp-0030");
		capture_buffer(global, 0x40u, 0x4c8u, 0x4fcu, "offscreen-global-vsharp-0040");
		capture_buffer(global, 0x50u, 0xd8u, 0xe4u, "offscreen-global-vsharp-0050");
		for (const auto offset: {0x90u, 0x130u}) {
			capture_texture("global", global_va, global, offset);
		}
	}
	std::array<uint32_t, 0x100u / 4u> local {};
	const auto local_va = UserPointer(draw, Pm4::SPI_SHADER_USER_DATA_PS_0 + 2u);
	if (read_root("offscreen-ps-local", local_va, std::as_writable_bytes(std::span(local)))) {
		capture_pointee(local, 0xf0u, 0xd0u, "offscreen-local-00f0");
		capture_pointee(local, 0xf8u, 0x1a0u, "offscreen-local-00f8");
		capture_buffer(local, 0u, 0x4cu, 0x54u, "offscreen-local-vsharp-0000");
		for (const auto offset: {0x10u, 0x50u, 0x90u, 0xb0u, 0xd0u}) {
			capture_texture("local", local_va, local, offset);
		}
	}
}

void CaptureStencilPointResources(DrawCapture& capture, const NeoGraphics::FirstDraw& draw,
                                  std::span<const PriorWrite> earlier) {
	CaptureStencilPointTargets(capture, draw, earlier);
	if (draw.indices || draw.instance_count != 1 || draw.primitive_type != 1u) {
		return;
	}
	if (draw.color0.write_mask == 0) {
		const auto full = NeoDrawResources::CopyStencilPoint(draw);
		if (full.error == nullptr) {
			for (const auto& range: full.ranges) {
				if (range.bytes.size() > 4096u) {
					capture.Write(range.name, range.address, std::as_bytes(std::span(range.bytes)),
					              1024u * 1024u);
				}
			}
		} else {
			capture.Manifest().Printf("full stencil input snapshot unavailable: %s\n", full.error);
		}
	}
	constexpr auto gs_user = Pm4::SPI_SHADER_USER_DATA_GS_0;
	const auto shared = [&](uint32_t reg) -> uint64_t {
		const auto address = SharedPointUserPointer(draw, reg);
		if (address == 0) {
			capture.Manifest().Printf("point shader roots at user+%u are absent, distinct or unaligned\n", reg);
		}
		return address;
	};
	std::array<ShaderBufferResource, 2> global {};
	if (capture.Read("point-global-vsharp.bin", shared(0), std::as_writable_bytes(std::span(global)))) {
		CapturePointBuffer(capture, "point-global-samplers", global[0], earlier);
		CapturePointBuffer(capture, "point-global-textures", global[1], earlier);
	}
	capture.ReadRange("point-slot2-prefix.bin", shared(2), 256);
	capture.ReadRange("point-slot6-prefix.bin", shared(6), 8);
	const auto packed = UserPointer(draw, gs_user + 8u);
	const auto packed_hi = draw.shader.Value(gs_user + 9u).value_or(0);
	CaptureImageLoadBacking(capture, "point-gs-packed-stream", (packed << 4u) & 0xffffffffffffull,
	                        uint64_t {packed_hi >> 12u} << 4u, earlier, 4096u);
	const auto srt = shared(4);
	std::array<uint32_t, 18> root {};
	if (!capture.Read("point-shared-srt.bin", srt, std::as_writable_bytes(std::span(root)))) {
		return;
	}
	ShaderBufferResource material {}, mesh {};
	std::memcpy(material.fields, root.data(), sizeof(material.fields));
	std::memcpy(mesh.fields, root.data() + 4, sizeof(mesh.fields));
	CapturePointBuffer(capture, "point-material", material, earlier,
	                   MaxPointMaterialRecords * PointMaterialStride);
	CapturePointBuffer(capture, "point-gs-mesh", mesh, earlier);
	std::array<uint32_t, 8> geometry_texture {};
	std::copy_n(root.begin() + 8, geometry_texture.size(), geometry_texture.begin());
	CaptureTextureDescriptor(capture, "point-gs-tsharp.bin", srt, geometry_texture, 0x20);
	const auto frame = NeoPm4::DecodeAddress(root[16], root[17]);
	std::array<uint32_t, 0x90 / 4> frame_words {};
	if (!capture.Read("point-frame.bin", frame, std::as_writable_bytes(std::span(frame_words)))) {
		return;
	}
	const auto texture_index = frame_words[0x20 / 4];
	const auto texture_offset = uint64_t {texture_index} * 32u;
	if (IsPointBuffer(global[1]) && texture_offset <= UINT32_MAX &&
	    texture_offset + 32u <= global[1].GetSize()) {
		capture.ReadRange("point-frame-global-tsharp.bin",
		                  AddOffset(global[1].Base48(), static_cast<uint32_t>(texture_offset)), 32u);
	}
	const auto first_material = frame_words[0x78 / 4];
	const auto end_material = frame_words[0x7c / 4];
	const auto offset = uint64_t {first_material} * 0x130u;
	std::vector<uint32_t> pixel_views {texture_index};
	capture.Manifest().Printf("point frame texture index %u material range [%u,%u) lookahead limit %u\n",
	                          texture_index, first_material, end_material, frame_words[0]);
	if (IsPointBuffer(material) && end_material > first_material && offset <= UINT32_MAX) {
		const auto last_material = uint64_t {end_material} + (end_material < frame_words[0] ? 1u : 0u);
		const auto bytes = (last_material - first_material) * 0x130u;
		if (offset + bytes <= material.GetSize()) {
			const auto first_address = AddOffset(material.Base48(), static_cast<uint32_t>(offset));
			CaptureImageLoadBacking(capture, "point-selected-materials",
			                        first_address, bytes, earlier, MaxPointMaterialRecords * PointMaterialStride);
			if (draw.color0.write_mask != 0 &&
			    last_material - first_material <= MaxPointMaterialRecords) {
				for (uint64_t i = 0; i < last_material - first_material; ++i) {
					uint32_t index = 0;
					if (LibKernel::Memory::TryCopyGuestMemory(first_address + i * 0x130u,
					                                          &index, sizeof(index))) {
						pixel_views.push_back(index);
					}
				}
			}
		}
	}
	if (draw.color0.write_mask != 0) {
		std::ranges::sort(pixel_views);
		const auto duplicates = std::ranges::unique(pixel_views);
		pixel_views.erase(duplicates.begin(), duplicates.end());
		for (const auto index: pixel_views) {
			CapturePointPixelView(capture, global[1], index, earlier);
		}
	}
}

constexpr size_t ShortStencilPointPackedBytes = 0x33e00u;

bool IsShortStencilPointCaptureState(const NeoGraphics::FirstDraw& draw) {
	using namespace Pm4;
	const auto& context = draw.context;
	const auto& color = draw.color0;
	const bool stencil = color.write_mask == 0u;
	return !draw.indices && draw.location.header == 0xc0012d00u && draw.vertex_count == 23u &&
	       draw.instance_count == 1u && draw.primitive_type == 1u && draw.initiator == 2u &&
	       draw.shader_stages == 0x82030u && draw.gs_back_program_guest_va == 0u &&
	       draw.gs.rsrc1 == 0x022c0103u && draw.gs.rsrc2 == 0x00090014u &&
	       draw.ps.rsrc1 == 0x022c0147u && draw.ps.rsrc2 == 0x00000014u &&
	       (stencil || color.write_mask == 0xfu) && context.Value(CB_TARGET_MASK) == color.write_mask &&
	       context.Value(CB_SHADER_MASK) == 0xfu && context.Value(CB_COLOR0_VIEW) == 0x0c000000u &&
	       color.width == 2048u && color.height == 2048u && color.info == 0x10008628u &&
	       color.attrib == 0u && color.attrib2 == 0xb1ffc7ffu && color.attrib3 == 0x4dc6c000u &&
	       color.dcc_control == 0x00180028u &&
	       context.Value(PA_SC_SCREEN_SCISSOR_BR) == 0x01000100u &&
	       context.Value(PA_SC_VPORT_SCISSOR_0_BR) == 0x01000100u &&
	       context.Value(DB_DEPTH_CONTROL) == (stencil ? 0x00700771u : 0x00700770u) &&
	       context.Value(DB_STENCIL_CONTROL) == (stencil ? 0x00030030u : 0u) &&
	       context.Value(DB_STENCILREFMASK) == (stencil ? 0x0102ffffu : 0x01ffffffu) &&
	       context.Value(DB_STENCILREFMASK_BF) == 0x010000ffu &&
	       context.Value(SPI_PS_INPUT_ENA) == 2u && context.Value(SPI_PS_INPUT_ADDR) == 2u &&
	       context.Value(SPI_PS_IN_CONTROL) == 2u && context.Value(SPI_VS_OUT_CONFIG) == 2u &&
	       draw.uconfig.Value(GE_CNTL) == 0x201u &&
	       (draw.shader.Value(SPI_SHADER_USER_DATA_GS_0 + 9u).value_or(0u) >> 12u) ==
	           ShortStencilPointPackedBytes / 16u;
}

void CaptureShortStencilPointInputs(DrawCapture& capture, const NeoGraphics::FirstDraw& draw,
                                    std::span<const PriorWrite> earlier) {
	using namespace Pm4;
	capture.Manifest().Printf("3049/4937 mesh input probe before submission. Recognized earlier writes may be incomplete.\n");
	const auto backing = [&](std::string_view name, uint64_t address, size_t bytes, size_t cap) {
		if (bytes != 0u && bytes <= cap) {
			std::vector<std::byte> data(bytes);
			ReadFiveTargetInput(capture, name, address, data, earlier, cap);
		}
	};
	const auto words = [&](std::string_view name, uint64_t address, auto& data) {
		return ReadFiveTargetInput(capture, name, address, std::as_writable_bytes(std::span(data)), earlier);
	};

	const bool stencil = draw.color0.write_mask == 0u;
	if (stencil) {
		CaptureStencilPointTargets(capture, draw, earlier);
	} else {
		const auto dcc_lo = draw.context.Value(CB_COLOR0_DCC_BASE).value_or(0u);
		const auto dcc_hi = draw.context.Value(CB_COLOR0_DCC_BASE_EXT).value_or(0u);
		const auto metadata = uint64_t {dcc_lo} << 8u | uint64_t {dcc_hi & 0xffu} << 40u;
		CaptureImageLoadBacking(capture, "short-point-cb0-mip3",
		                        AddOffset(draw.color0.base_guest_va, 0x20000u), 0x40000u, earlier, 0x40000u);
		if (metadata != 0u && dcc_hi <= 0xffu) {
			CaptureImageLoadBacking(capture, "short-point-cb0-dcc-mip3",
			                        AddOffset(metadata, 0x2000u), 0x1000u, earlier);
		}
	}

	const auto packed = UserPointer(draw, SPI_SHADER_USER_DATA_GS_0 + 8u);
	const auto packed_address = (packed << 4u) & 0xffffffffffffull;
	backing("point-gs-packed-stream.bin", packed_address, ShortStencilPointPackedBytes, ShortStencilPointPackedBytes);

	const auto srt = SharedPointUserPointer(draw, 4u);
	std::array<uint32_t, 18> root {};
	if (!words("point-shared-srt.bin", srt, root)) {
		return;
	}
	ShaderBufferResource material {}, mesh {};
	std::memcpy(material.fields, root.data(), sizeof(material.fields));
	std::memcpy(mesh.fields, root.data() + 4, sizeof(mesh.fields));
	capture.Manifest().Printf("point mesh V# %08x %08x %08x %08x; material V# %08x %08x %08x %08x\n",
	                          mesh.fields[0], mesh.fields[1], mesh.fields[2], mesh.fields[3],
	                          material.fields[0], material.fields[1], material.fields[2], material.fields[3]);
	const size_t mesh_bytes = mesh.NumRecords();
	if (IsPointBuffer(mesh) && mesh.Stride() == 1u && mesh.fields[3] == 0x30005004u) {
		backing("point-gs-mesh.bin", mesh.Base48(), mesh_bytes, MaxFileBytes);
	}

	std::array<uint32_t, 8u> geometry_texture {};
	std::copy_n(root.begin() + 8, geometry_texture.size(), geometry_texture.begin());
	const auto gs_view = CaptureTextureDescriptor(capture, "point-gs-tsharp.bin", srt, geometry_texture, 0x20u);
	const auto frame = NeoPm4::DecodeAddress(root[16], root[17]);
	std::array<uint32_t, 0x90u / 4u> frame_words {};
	const bool have_frame = (frame & 7u) == 0u && words("point-frame.bin", frame, frame_words);
	const auto records = material.NumRecords();
	if (!IsPointBuffer(material) || material.Stride() != PointMaterialStride ||
	    material.fields[3] != 0x00005204u || records == 0u || records > MaxPointMaterialRecords) {
		return;
	}
	std::vector<uint32_t> materials(records * PointMaterialStride / sizeof(uint32_t));
	if (!words("point-material.bin", material.Base48(), materials)) {
		return;
	}
	const auto material_word = [&](uint32_t row, uint32_t offset) {
		return materials[(row * PointMaterialStride + offset) / sizeof(uint32_t)];
	};
	for (uint32_t row = 0; row < records; ++row) {
		if ((material_word(row, 0x50u) & 2u) != 0u) {
			CaptureImageLoadTexture(capture, "point-gs-image", gs_view, earlier);
			break;
		}
	}
	if (stencil || !have_frame) {
		return;
	}

	std::array<ShaderBufferResource, 2> global {};
	if (!words("point-global-vsharp.bin", SharedPointUserPointer(draw, 0u), global)) {
		return;
	}
	const auto& [samplers, textures] = global;
	if (IsPointBuffer(samplers) && samplers.Stride() == 16u && samplers.NumRecords() == 128u) {
		backing("point-global-samplers.bin", samplers.Base48(), 128u * 16u, MaxFileBytes);
	}
	const auto first = frame_words[0x78u / 4u];
	const auto end = frame_words[0x7cu / 4u];
	if (frame_words[0] != records || first >= end || end > records ||
	    !IsPointBuffer(textures) || textures.Stride() != 32u || textures.NumRecords() != 131072u) {
		return;
	}
	std::vector<uint32_t> slots {frame_words[0x20u / 4u]};
	for (auto row = first; row < std::min(end + 1u, records); ++row) {
		slots.push_back(material_word(row, 0u));
	}
	std::ranges::sort(slots);
	const auto duplicates = std::ranges::unique(slots);
	slots.erase(duplicates.begin(), duplicates.end());
	for (const auto slot: slots) {
		if (slot >= textures.NumRecords()) {
			continue;
		}
		const auto role = fmt::format("point-ps-texture-slot-{:05d}", slot);
		std::array<uint32_t, 8u> view {};
		const auto address = AddOffset(textures.Base48(), slot * 32u);
		if (words(role + "-tsharp.bin", address, view)) {
			if (const auto storage = NeoDrawResources::DescribeMeshTexture(view)) {
				backing(role + "-sampled.storage.bin", storage->address, storage->bytes, 2u * 1024u * 1024u);
			}
		}
	}
}

std::optional<NeoDrawResources::IndexedImageLoadTextureStorage>
DescribeImageLoadStorage(const ShaderTextureResource& texture) {
	const auto storage = DescribeTextureStorage(texture, true);
	if (!storage) {
		return std::nullopt;
	}
	if (!texture.MetaCompress() && texture.MetaAddr() == 0) {
		return NeoDrawResources::IndexedImageLoadTextureStorage {*storage};
	}
	TileSizeAlign metadata {};
	TileTextureElementLayout elements {};
	const auto address = texture.MetaAddr() << 8u;
	constexpr uint64_t GuestAddressLimit = uint64_t {1} << 48u;
	if (!TileGetTextureElementLayout(texture.Format(), elements) || elements.texel_width != 1 ||
	    elements.texel_height != 1 ||
	    !TileGetDccSize(uint32_t {texture.Width5()} + 1u, uint32_t {texture.Height5()} + 1u, 1,
	                    elements.bytes, uint32_t {texture.MaxMip()} + 1u, texture.TileMode(), metadata) ||
	    address == 0 || address >= GuestAddressLimit || metadata.size > GuestAddressLimit - address ||
	    (address & (metadata.align - 1u)) != 0) {
		return std::nullopt;
	}
	return NeoDrawResources::IndexedImageLoadTextureStorage {*storage, address, metadata.size,
	                                                         metadata.align};
}

void CaptureImageLoadTexture(DrawCapture& capture, const char* role,
                             const ShaderTextureResource& texture,
                             std::span<const PriorWrite> earlier, size_t max_color_bytes) {
	const auto storage = DescribeImageLoadStorage(texture);
	if (!storage) {
		capture.Manifest().Printf("%s lacks a checked 2D storage or DCC layout\n", role);
		return;
	}
	const auto& color = storage->color;
	capture.Manifest().Printf("%s mip0 pitch %" PRIu64 " alignment %u\n", role, color.pitch,
	                          color.alignment);
	CaptureImageLoadBacking(capture, role, color.address, color.bytes, earlier, max_color_bytes);
	if (storage->dcc_bytes == 0) {
		return;
	}
	const auto metadata_role = fmt::format("{}-dcc", role);
	CaptureImageLoadBacking(capture, metadata_role.c_str(), storage->dcc_address,
	                        storage->dcc_bytes, earlier);
}

void CopyIndexedImageLoad(ResourceReader& reader, const NeoGraphics::FirstDraw& draw,
                          NeoDrawResources::Inputs& inputs) {
	const auto max_vertex = CopyIndexData(reader, draw, inputs);
	constexpr auto gs_user = Pm4::SPI_SHADER_USER_DATA_GS_0;
	constexpr auto ps_user = Pm4::SPI_SHADER_USER_DATA_PS_0;
	inputs.gs_root        = UserPointer(draw, gs_user + 2u);
	inputs.ps_root        = UserPointer(draw, ps_user + 2u);
	inputs.gs_descriptors = UserPointer(draw, gs_user + 4u);
	inputs.gs_metadata    = UserPointer(draw, gs_user + 6u);
	inputs.ps_global      = UserPointer(draw, ps_user);
	auto& image = inputs.image_load;
	std::array<uint32_t, 20> srt {};
	if (inputs.gs_root != inputs.ps_root || (inputs.gs_root & 7u) != 0) {
		reader.Fail("inconsistent GS and PS indexed image load resource roots");
	} else {
		image.srt_available = reader.Read("indexed-image-load-srt.bin", inputs.gs_root, srt.data(),
		                                  sizeof(srt));
	}
	if (image.srt_available) {
		image.scalar_address = NeoPm4::DecodeAddress(srt[0], srt[1]);
		image.transform_address = NeoPm4::DecodeAddress(srt[2], srt[3]);
		std::copy_n(srt.begin() + 12, 8, image.textures[0].begin());
		std::copy_n(srt.begin() + 4, 8, image.textures[1].begin());
		if ((image.scalar_address & 7u) != 0 || (image.transform_address & 7u) != 0) {
			reader.Fail("unaligned indexed image load constants");
		} else {
			image.scalars_available =
			    reader.Read("indexed-image-load-scalars.bin", image.scalar_address,
			                image.scalar_words.data(), sizeof(image.scalar_words));
			reader.Read("gs-transform-table.bin", image.transform_address, nullptr, 16u * 1024u);
		}
	}
	if (inputs.gs_descriptors != AddOffset(inputs.gs_root, sizeof(srt))) {
		reader.Fail("indexed image load V# table is not adjacent to the shared SRT");
	} else if (max_vertex) {
		CopyVertexTables(reader, inputs.gs_descriptors, inputs.gs_metadata, *max_vertex, 3, true, true);
	}
}

void CaptureIndexedImageLoad(DrawCapture& capture, const NeoGraphics::FirstDraw& draw,
                             std::span<const PriorWrite> earlier) {
	const auto inputs = NeoDrawResources::Copy(draw, NeoDrawResources::DrawKind::IndexedImageLoad);
	const auto& image = inputs.image_load;
	for (const auto& range: inputs.ranges) {
		capture.Write(range.name, range.address, std::as_bytes(std::span(range.bytes)));
	}
	auto& manifest = capture.Manifest();
	manifest.Printf("PS input enable 0x%08x address 0x%08x; shared GS/PS SRT %u; adjacent V# table %u\n",
	                draw.context.Value(Pm4::SPI_PS_INPUT_ENA).value_or(0),
	                draw.context.Value(Pm4::SPI_PS_INPUT_ADDR).value_or(0),
	                inputs.gs_root != 0 && inputs.gs_root == inputs.ps_root && (inputs.gs_root & 7u) == 0,
	                inputs.gs_descriptors != 0 && inputs.gs_descriptors == AddOffset(inputs.gs_root, 0x50u));
	if (inputs.error != nullptr) {
		manifest.Printf("indexed image load resource snapshot incomplete: %s\n", inputs.error);
	}
	if (!image.srt_available) {
		return;
	}
	if (image.scalars_available) {
		manifest.Printf("PS conditional red load follows mandatory Z/W key match; raw match key "
		                "0x%08x threshold 0x%08x weight 0x%08x\n",
		                image.scalar_words[2], image.scalar_words[0], image.scalar_words[1]);
	}
	const auto conditional = CaptureTextureDescriptor(
	    capture, "ps-conditional-tsharp-plus-0010.bin", inputs.ps_root, image.textures[1], 0x10u);
	const auto mandatory = CaptureTextureDescriptor(
	    capture, "ps-mandatory-tsharp-plus-0030.bin", inputs.ps_root, image.textures[0], 0x30u);
	CaptureImageLoadTexture(capture, "ps-mandatory", mandatory, earlier);
	CaptureImageLoadTexture(capture, "ps-conditional", conditional, earlier);
}

bool CopyIndexedTextured(ResourceReader& reader, const NeoGraphics::FirstDraw& draw,
                         NeoDrawResources::Inputs& inputs) {
	const auto ps_user = Pm4::SPI_SHADER_USER_DATA_PS_0;
	inputs.ps_global = UserPointer(draw, ps_user);
	inputs.ps_root = UserPointer(draw, ps_user + 2u);
	const auto sampler_index = draw.shader.Value(ps_user + 4u);
	constexpr uint32_t sampler_bytes = sizeof(ShaderSamplerResource::fields);
	std::array<uint32_t, 10> shared_srt {};
	if (!CopyIndexed(reader, draw, inputs, 64u, true)) {
		return false;
	}
	if (inputs.ps_root != inputs.gs_root || (inputs.ps_global & 7u) != 0 || !sampler_index ||
	    *sampler_index > UINT32_MAX / sampler_bytes) {
		return reader.Fail("unsupported indexed texture SRT or sampler selector");
	}
	if (!reader.Read("indexed-shared-srt.bin", inputs.ps_root, shared_srt.data(), sizeof(shared_srt)) ||
	    !reader.Read("ps-sampler-table-vsharp.bin", inputs.ps_global, inputs.sampler_table.data(),
	                 sizeof(inputs.sampler_table))) {
		return false;
	}
	std::copy_n(shared_srt.begin() + 2, inputs.texture.size(), inputs.texture.begin());
	inputs.sampler_index = *sampler_index;
	ShaderBufferResource sampler_table {};
	std::memcpy(sampler_table.fields, inputs.sampler_table.data(), sizeof(sampler_table.fields));
	const auto offset = inputs.sampler_index * sampler_bytes;
	const auto allocated = sampler_table.GetSize();
	if (sampler_table.Type() != 0 || sampler_table.SwizzleEnabled() || sampler_table.AddTid() ||
	    (sampler_table.Base48() & 15u) != 0 || offset > allocated ||
	    sampler_bytes > allocated - offset) {
		return reader.Fail("indexed texture sampler selector outside checked V# table");
	}
	return reader.Read("ps-sampler-ssharp.bin", AddOffset(sampler_table.Base48(), offset),
	                   inputs.sampler.data(), sampler_bytes);
}

void CaptureIndexedTextured(DrawCapture& capture, const NeoGraphics::FirstDraw& draw) {
	const auto inputs = NeoDrawResources::Copy(draw, NeoDrawResources::DrawKind::IndexedTextured);
	for (const auto& range: inputs.ranges) {
		capture.Write(range.name, range.address, std::as_bytes(std::span(range.bytes)));
	}
	if (inputs.error != nullptr) {
		capture.Manifest().Printf("indexed texture resource snapshot incomplete: %s\n", inputs.error);
		return;
	}
	ShaderBufferResource sampler_table {};
	std::memcpy(sampler_table.fields, inputs.sampler_table.data(), sizeof(sampler_table.fields));
	capture.Manifest().Printf("PS sampler table 0x%" PRIx64 " bytes %" PRIu64 " selector %u\n",
	                          sampler_table.Base48(), sampler_table.GetSize(), inputs.sampler_index);
	const auto texture = CaptureTextureDescriptor(
	    capture, "ps-tsharp-plus-0008.bin", inputs.ps_root, inputs.texture, sizeof(uint64_t));
	CaptureIndexedTextureBacking(capture, texture);
}

void CaptureBoundedTextureBacking(DrawCapture& capture, const char* role,
                                  const NeoDrawResources::IndexedTextureStorage& storage,
                                  std::span<const PriorWrite> earlier, TextureCaptureBudget& budget,
                                  size_t max_bytes) {
	const auto [address, bytes, pitch, alignment] = storage;
	const bool readable = LibKernel::Memory::CheckGuestMemoryRange(address, bytes, false);
	capture.Manifest().Printf("%s backing VA 0x%" PRIx64 " bytes %" PRIu64
	                          " mip0 pitch %" PRIu64 " alignment %u readable %u before submission\n",
	                          role, address, bytes, pitch, alignment, readable);
	LogPriorWrites(capture.Manifest(), role, address, bytes, earlier);
	if (!readable) {
		return;
	}
	const auto key = std::pair {address, bytes};
	const auto previous = budget.files.find(key);
	if (previous != budget.files.end()) {
		const auto relative = previous->second.lexically_relative(capture.Folder()).generic_string();
		capture.Manifest().Printf("%s backing VA 0x%" PRIx64 " bytes %" PRIu64
		                          " references %s\n", role, address, bytes, relative.c_str());
		return;
	}
	const auto name = fmt::format("{}-before.storage.bin", role);
	if (capture.ReadRange(name, address, bytes, max_bytes, &budget.remaining)) {
		budget.files.emplace(key, capture.Folder() / name);
	}
}

void CaptureVanityTexture(DrawCapture& capture, const char* role, uint64_t root,
                          const std::array<uint32_t, 8>& words, uint32_t offset,
                          std::span<const PriorWrite> earlier, TextureCaptureBudget& budget,
                          bool allow_layout_probe) {
	const auto descriptor_name = fmt::format("{}-tsharp.bin", role);
	const auto texture = CaptureTextureDescriptor(capture, descriptor_name.c_str(), root, words, offset);
	if (texture.Type() == Prospero::ImageType::kColor2DArray) {
		capture.Manifest().Printf("%s array base %u layers %u max mip %u array pitch %u\n", role,
		                          texture.BaseArray5(), uint32_t {texture.Depth()} + 1u,
		                          texture.MaxMip(), texture.ArrayPitch());
	}
	auto storage = NeoDrawResources::DescribeIndexedVanityTexture(words);
	if (!storage && allow_layout_probe) {
		storage = DescribeTextureStorage(texture);
		if (storage) {
			capture.Manifest().Printf("%s backing uses a diagnostic 2D layout calculation\n", role);
		}
	}
	if (!storage) {
		capture.Manifest().Printf("%s has no measured vanity texture backing layout\n", role);
		return;
	}
	CaptureBoundedTextureBacking(capture, role, *storage, earlier, budget, MaxVanityTextureBytes);
}

std::optional<NeoDrawResources::DrawKind> IndexedVanityKind(uint64_t gs, uint64_t ps) {
	using namespace NeoDrawResources;
	if (gs == IndexedVanityGeometry && ps == IndexedVanityPixel) {
		return DrawKind::IndexedVanity;
	}
	if (gs == IndexedVanitySampledGeometry && ps == IndexedVanitySampledPixel) {
		return DrawKind::IndexedVanitySampled;
	}
	if (gs == IndexedVanityModulatedGeometry && ps == IndexedVanityModulatedPixel) {
		return DrawKind::IndexedVanityModulated;
	}
	if (gs == IndexedVanityTexturedDitherGeometry && ps == IndexedVanityTexturedDitherPixel) {
		return DrawKind::IndexedVanityTexturedDither;
	}
	return std::nullopt;
}

bool VanityHasNoise(NeoDrawResources::DrawKind kind) {
	using NeoDrawResources::DrawKind;
	return kind == DrawKind::IndexedVanity || kind == DrawKind::IndexedVanityTexturedDither;
}

void CopyVanityIndexed(ResourceReader& reader, const NeoGraphics::FirstDraw& draw,
                       NeoDrawResources::DrawKind kind, NeoDrawResources::Inputs& inputs) {
	constexpr auto GsUser = Pm4::SPI_SHADER_USER_DATA_GS_0;
	constexpr auto PsUser = Pm4::SPI_SHADER_USER_DATA_PS_0;
	using NeoDrawResources::DrawKind;
	const bool noise = VanityHasNoise(kind);
	const bool modulated = kind == DrawKind::IndexedVanityModulated;
	const bool textured_dither = kind == DrawKind::IndexedVanityTexturedDither;
	const auto sampler_index = draw.shader.Value(PsUser + 4u);
	auto& vanity = inputs.vanity;
	inputs.gs_root = UserPointer(draw, GsUser + 2u);
	inputs.gs_descriptors = UserPointer(draw, GsUser + 4u);
	inputs.gs_metadata = UserPointer(draw, GsUser + 6u);
	inputs.ps_root = UserPointer(draw, PsUser + 2u);
	inputs.ps_global = UserPointer(draw, PsUser);
	inputs.sampler_index = sampler_index.value_or(UINT32_MAX);
	const bool alpha8_mask = noise && draw.color0.info == 0x9804u &&
	                         draw.color0.width == 3840u && draw.color0.height == 2160u;
	const auto measured_count = alpha8_mask ? 6u : 30u;
	if (!modulated && (!draw.indices || draw.vertex_count != measured_count ||
	                   draw.indices->capacity != measured_count)) {
		reader.Fail("vanity draw requires a measured U16 index span");
		return;
	}
	const auto max_vertex = CopyIndexData(reader, draw, inputs);
	std::array<uint32_t, 20> srt {};
	const uint32_t srt_bytes = noise ? 80u : 40u;
	if (inputs.gs_root != inputs.ps_root || (inputs.gs_root & 7u) != 0u ||
	    inputs.gs_descriptors != AddOffset(inputs.gs_root, srt_bytes)) {
		reader.Fail("vanity draw requires a shared GS/PS SRT and adjacent vertex descriptor table");
	} else {
		vanity.srt_available =
		    reader.Read("vanity-shared-srt.bin", inputs.gs_root, srt.data(), srt_bytes);
	}
	if (vanity.srt_available) {
		const auto matrix_word = kind == DrawKind::IndexedVanity ? 2u : 0u;
		vanity.transform_address = NeoPm4::DecodeAddress(srt[matrix_word], srt[matrix_word + 1u]);
		std::copy_n(srt.begin() + (noise ? 12u : 2u), 8, vanity.textures[1].begin());
		if (noise) {
			const auto phase_word = textured_dither ? 2u : 0u;
			vanity.phase_address = NeoPm4::DecodeAddress(srt[phase_word], srt[phase_word + 1u]);
			std::copy_n(srt.begin() + 4, 8, vanity.textures[0].begin());
			if ((vanity.phase_address & 3u) != 0u) {
				reader.Fail("unaligned vanity draw phase address");
			} else {
				vanity.phase_available = reader.Read("vanity-ps-phase.bin", vanity.phase_address,
				                                     &vanity.phase_word, sizeof(vanity.phase_word));
			}
		}
		if ((vanity.transform_address & 7u) != 0u) {
			reader.Fail("unaligned vanity draw matrix address");
		} else {
			const auto matrix_bytes = modulated || textured_dither ? 64u : 96u;
			reader.Read("gs-indexed-constants.bin", vanity.transform_address, nullptr, matrix_bytes);
		}
	}
	if (max_vertex) {
		CopyVertexTables(reader, inputs.gs_descriptors, inputs.gs_metadata, *max_vertex, modulated ? 3u : 2u);
	}
	if ((inputs.ps_global & 7u) != 0u) {
		reader.Fail("unaligned vanity draw global sampler table");
		return;
	}
	if (!reader.Read("ps-sampler-table-vsharp.bin", inputs.ps_global, inputs.sampler_table.data(),
	                 sizeof(inputs.sampler_table))) {
		return;
	}
	constexpr uint32_t Slot = 5u;
	constexpr uint32_t Size = sizeof(ShaderSamplerResource::fields);
	constexpr uint32_t Offset = Slot * Size;
	ShaderBufferResource samplers {};
	std::memcpy(samplers.fields, inputs.sampler_table.data(), sizeof(samplers.fields));
	if (sampler_index != Slot || !IsPointBuffer(samplers) || (samplers.Base48() & 15u) != 0u ||
	    Offset + Size > samplers.GetSize()) {
		reader.Fail("vanity draw sampler selector outside checked V# table");
		return;
	}
	reader.Read("ps-sampler-ssharp.bin", AddOffset(samplers.Base48(), Offset), inputs.sampler.data(), Size);
}

void CaptureVanityIndexed(DrawCapture& capture, const NeoGraphics::FirstDraw& draw,
                          NeoDrawResources::DrawKind kind, std::span<const PriorWrite> earlier,
                          TextureCaptureBudget& budget) {
	const auto inputs = NeoDrawResources::Copy(draw, kind);
	const auto& vanity = inputs.vanity;
	if (vanity.phase_available) {
		capture.Manifest().Printf("vanity PS phase raw 0x%08x\n", vanity.phase_word);
	}
	ShaderBufferResource samplers {};
	std::memcpy(samplers.fields, inputs.sampler_table.data(), sizeof(samplers.fields));
	if (samplers.Base48() != 0) {
		capture.Manifest().Printf("vanity PS S# selector %u table 0x%" PRIx64 " bytes %" PRIu64
		                          " fields %08x %08x %08x %08x\n",
		                          inputs.sampler_index, samplers.Base48(), samplers.GetSize(),
		                          samplers.fields[0], samplers.fields[1], samplers.fields[2], samplers.fields[3]);
	}
	capture.Manifest().Printf("Vanity resource bytes precede submission. Unresolved producers may be absent.\n");
	for (const auto& range: inputs.ranges) {
		LogPriorWrites(capture.Manifest(), range.name, range.address, range.bytes.size(), earlier);
		capture.Write(range.name, range.address, std::as_bytes(std::span(range.bytes)));
	}
	if (inputs.error != nullptr) {
		capture.Manifest().Printf("vanity resource snapshot incomplete: %s\n", inputs.error);
	}
	if (vanity.srt_available) {
		const bool noise = VanityHasNoise(kind);
		const bool layout_probe = kind == NeoDrawResources::DrawKind::IndexedVanityTexturedDither;
		if (noise) {
			CaptureVanityTexture(capture, "vanity-ps-noise", inputs.ps_root, vanity.textures[0], 0x10u,
			                     earlier, budget, layout_probe);
		}
		CaptureVanityTexture(capture, "vanity-ps-sampled", inputs.ps_root, vanity.textures[1],
		                     noise ? 0x30u : 0x08u, earlier, budget, layout_probe);
	}
}

void CaptureAlphaTextureRectangle(DrawCapture& capture, const NeoGraphics::FirstDraw& draw,
                                  std::span<const PriorWrite> earlier, TextureCaptureBudget& budget) {
	using namespace NeoDrawResources;
	const auto inputs = Copy(draw, DrawKind::AlphaTextureRectangle);
	capture.Manifest().Printf("Alpha rectangle resource bytes precede the rejected submission. "
	                          "Unresolved producers may be absent.\n");
	for (const auto& range: inputs.ranges) {
		LogPriorWrites(capture.Manifest(), range.name, range.address, range.bytes.size(), earlier);
		capture.Write(range.name, range.address, std::as_bytes(std::span(range.bytes)));
	}
	if (inputs.error != nullptr) {
		capture.Manifest().Printf("alpha rectangle resource snapshot incomplete: %s\n", inputs.error);
	}
	if (!inputs.alpha_rectangle_textures) {
		return;
	}
	for (size_t i = 0; i < inputs.alpha_rectangle_textures->size(); ++i) {
		const auto role = fmt::format("alpha-rectangle-ps-texture-{}", i);
		const auto texture = CaptureTextureDescriptor(capture, (role + "-tsharp.bin").c_str(),
		                                              inputs.ps_root, (*inputs.alpha_rectangle_textures)[i],
		                                              static_cast<uint32_t>(i) * 0x20u);
		const auto storage = DescribeImageLoadStorage(texture);
		if (!storage) {
			capture.Manifest().Printf("%s lacks a checked 2D storage or DCC layout\n", role.c_str());
			continue;
		}
		CaptureBoundedTextureBacking(capture, role.c_str(), storage->color, earlier, budget,
		                             MaxAlphaRectangleTextureBytes);
		if (storage->dcc_bytes != 0) {
			const IndexedTextureStorage metadata {storage->dcc_address, storage->dcc_bytes, 0,
			                                      storage->dcc_alignment};
			CaptureBoundedTextureBacking(capture, (role + "-dcc").c_str(), metadata, earlier, budget,
			                             MaxAlphaRectangleTextureBytes);
		}
	}
}

size_t NavigationTextureCount(uint64_t gs, uint64_t ps) {
	using namespace NeoDrawResources;
	if (gs == NavigationDualTextureGeometry && ps == NavigationDualTexturePixel) {
		return 2;
	}
	return gs == NavigationTransformTableGeometry && ps == NavigationTransformTablePixel ? 1 : 0;
}

void CopyNavigationIndexed(ResourceReader& reader, const NeoGraphics::FirstDraw& draw,
                           NeoDrawResources::Inputs& inputs, size_t texture_count) {
	constexpr uint32_t GsUser = Pm4::SPI_SHADER_USER_DATA_GS_0;
	constexpr uint32_t PsUser = Pm4::SPI_SHADER_USER_DATA_PS_0;
	constexpr uint32_t TextureBytes = sizeof(ShaderTextureResource);
	constexpr uint32_t SamplerBytes = sizeof(ShaderSamplerResource);
	inputs.gs_root = UserPointer(draw, GsUser + 2u);
	inputs.gs_descriptors = UserPointer(draw, GsUser + 4u);
	inputs.gs_metadata = UserPointer(draw, GsUser + 6u);
	inputs.ps_global = UserPointer(draw, PsUser);
	inputs.ps_root = UserPointer(draw, PsUser + 2u);
	inputs.sampler_index = draw.shader.Value(PsUser + 4u).value_or(UINT32_MAX);
	if (inputs.gs_root != inputs.ps_root || (inputs.gs_root & 7u) != 0u ||
	    (inputs.ps_global & 7u) != 0u || inputs.sampler_index != 5u) {
		reader.Fail("navigation draw requires a shared SRT and measured sampler selector");
		return;
	}
	const auto max_vertex = CopyIndexData(reader, draw, inputs);
	if (!max_vertex || !CopyVertexTables(reader, inputs.gs_descriptors, inputs.gs_metadata, *max_vertex,
	                                    3u, false, texture_count == 1u, MaxFileBytes)) {
		return;
	}
	std::array<uint32_t, (8u + 2u * TextureBytes) / sizeof(uint32_t)> srt {};
	if (!reader.Read("navigation-ps-srt.bin", inputs.ps_root, srt.data(), 8u + texture_count * TextureBytes)) {
		return;
	}
	auto& textures = inputs.navigation_textures.emplace();
	for (size_t slot = 0; slot < texture_count; ++slot) {
		std::copy_n(srt.begin() + 2u + slot * textures[slot].size(), textures[slot].size(), textures[slot].begin());
	}
	const auto constants = NeoPm4::DecodeAddress(srt[0], srt[1]);
	if ((constants & 7u) != 0u) {
		reader.Fail("unaligned navigation geometry constants");
		return;
	}
	const auto constant_bytes = texture_count == 2u ? 96u : 1536u * 16u;
	if (!reader.Read("navigation-gs-constants.bin", constants, nullptr, constant_bytes, MaxFileBytes) ||
	    !reader.Read("navigation-ps-sampler-table-vsharp.bin", inputs.ps_global, inputs.sampler_table.data(),
	                 sizeof(inputs.sampler_table))) {
		return;
	}
	ShaderBufferResource sampler_table {};
	std::memcpy(sampler_table.fields, inputs.sampler_table.data(), sizeof(sampler_table.fields));
	const auto offset = inputs.sampler_index * SamplerBytes;
	if (!IsPointBuffer(sampler_table) || (sampler_table.Base48() & (SamplerBytes - 1u)) != 0u ||
	    offset + SamplerBytes > sampler_table.GetSize()) {
		reader.Fail("navigation sampler selector outside checked V# table");
		return;
	}
	reader.Read("navigation-ps-sampler-ssharp.bin", AddOffset(sampler_table.Base48(), offset),
	            inputs.sampler.data(), SamplerBytes);
}

void CaptureNavigationIndexed(DrawCapture& capture, const NeoGraphics::FirstDraw& draw,
                              size_t texture_count, std::span<const PriorWrite> earlier,
                              TextureCaptureBudget& budget) {
	constexpr uint32_t TextureBytes = sizeof(ShaderTextureResource);
	using NeoDrawResources::DrawKind;
	const auto kind = texture_count == 2u ? DrawKind::NavigationDualTexture : DrawKind::NavigationTransformTable;
	const auto inputs = NeoDrawResources::Copy(draw, kind);
	auto& log = capture.Manifest();
	log.Printf("Navigation draw captures pre-submission inputs. Earlier A8 producers are unresolved.\n");
	if (texture_count == 1u) {
		log.Printf("The 1536-vector table window covers Z-derived indices for normalized 8-bit Z.\n");
	}
	for (const auto& range: inputs.ranges) {
		LogPriorWrites(log, range.name, range.address, range.bytes.size(), earlier);
		capture.Write(range.name, range.address, std::as_bytes(std::span(range.bytes)));
	}
	if (inputs.error != nullptr) {
		log.Printf("navigation draw resource snapshot incomplete: %s\n", inputs.error);
	}
	if (!inputs.navigation_textures) {
		return;
	}
	for (uint32_t slot = 0; slot < texture_count; ++slot) {
		const auto offset = 8u + slot * TextureBytes;
		const auto role = fmt::format("navigation-ps-texture-{}", slot);
		const auto texture = CaptureTextureDescriptor(capture, (role + "-tsharp.bin").c_str(),
		                                              inputs.ps_root, (*inputs.navigation_textures)[slot], offset);
		const auto storage = DescribeImageLoadStorage(texture);
		if (!storage) {
			log.Printf("%s lacks a checked 2D storage or DCC layout\n", role.c_str());
			continue;
		}
		CaptureBoundedTextureBacking(capture, role.c_str(), storage->color, earlier, budget,
		                             MaxNavigationTextureBytes);
		if (storage->dcc_bytes != 0) {
			const NeoDrawResources::IndexedTextureStorage metadata {
			    storage->dcc_address, storage->dcc_bytes, 0, storage->dcc_alignment};
			CaptureBoundedTextureBacking(capture, (role + "-dcc").c_str(), metadata, earlier, budget,
			                             MaxNavigationTextureBytes);
		}
	}
}

void CaptureStripTargetBacking(DrawCapture& capture, const NeoGraphics::FirstDraw& draw) {
	const auto& color = draw.color0;
	if (color.width != 3840 || color.height != 2160 || color.info != 0x10008028u ||
	    color.attrib3 != 0x4dc6c000u || color.dcc_control != 0x00180028u) {
		return;
	}
	const auto lo = draw.context.Value(Pm4::CB_COLOR0_DCC_BASE).value_or(0);
	const auto hi = draw.context.Value(Pm4::CB_COLOR0_DCC_BASE_EXT).value_or(0);
	const auto metadata = (uint64_t {lo} << 8u) | (uint64_t {hi & 0xffu} << 40u);
	TileSizeAlign pixels {};
	TileSizeAlign dcc {};
	const auto pitch = TileGetRenderTargetPitch(color.width, 4);
	if (metadata == 0 || hi > 0xffu ||
	    !TileGetRenderTargetSize(color.width, color.height, pitch, 4, pixels) ||
	    !TileGetDccSize(color.width, color.height, 1, 4, 1, Prospero::TileMode::kRenderTarget, dcc) ||
	    dcc.size != 163840u) {
		return;
	}
	auto& manifest = capture.Manifest();
	manifest.Printf(
	    "strip surface CB0 size %u readable %u writable %u; DCC size %u readable %u writable %u; "
	    "packed clear 0x%08x/%08x\n",
	    pixels.size,
	    LibKernel::Memory::CheckGuestMemoryRange(color.base_guest_va, pixels.size, false),
	    LibKernel::Memory::CheckGuestMemoryRange(color.base_guest_va, pixels.size, true), dcc.size,
	    LibKernel::Memory::CheckGuestMemoryRange(metadata, dcc.size, false),
	    LibKernel::Memory::CheckGuestMemoryRange(metadata, dcc.size, true),
	    draw.context.Value(Pm4::CB_COLOR0_CLEAR_WORD0).value_or(0),
	    draw.context.Value(Pm4::CB_COLOR0_CLEAR_WORD1).value_or(0));
	std::vector<uint8_t> keys(dcc.size);
	if (!LibKernel::Memory::TryCopyGuestMemory(metadata, keys.data(), keys.size())) {
		manifest.Printf("strip DCC backing unavailable before submission\n");
		return;
	}
	std::array<uint32_t, 256> counts {};
	for (auto key: keys) {
		++counts[key];
	}
	manifest.Printf("strip DCC backing before submission (rejected plan effects absent)");
	for (size_t i = 0; i < counts.size(); ++i) {
		if (counts[i] != 0) {
			manifest.Printf(" 0x%02x:%u", static_cast<unsigned>(i), counts[i]);
		}
	}
	manifest.Printf("\n");
}

void CopyStrip(ResourceReader& reader, const NeoGraphics::FirstDraw& draw,
               NeoDrawResources::Inputs& inputs, bool video) {
	if (draw.indices || draw.vertex_count != 4 || draw.instance_count != 1 || draw.initiator != 2 ||
	    draw.primitive_type != static_cast<uint32_t>(Prospero::PrimitiveType::kTriStrip)) {
		reader.Fail("unsupported vertex or instance count for native triangle strip");
		return;
	}
	const auto gs_user = Pm4::SPI_SHADER_USER_DATA_GS_0;
	inputs.gs_root        = UserPointer(draw, gs_user);
	inputs.ps_root        = UserPointer(draw, Pm4::SPI_SHADER_USER_DATA_PS_0);
	inputs.gs_descriptors = UserPointer(draw, gs_user + 2u);
	inputs.gs_metadata    = UserPointer(draw, gs_user + 4u);
	std::array<uint32_t, 40> root {};
	std::array<uint32_t, 8> video_controls {};
	if ((inputs.gs_root & 7u) != 0 || inputs.gs_root != inputs.ps_root) {
		reader.Fail("inconsistent GS and PS strip resource table roots");
		return;
	}
	if (!CopyVertexTables(reader, inputs.gs_descriptors, inputs.gs_metadata, 3) ||
	    !reader.Read("strip-srt-root.bin", inputs.gs_root, root.data(),
	                 video ? sizeof(root) : 0x38u) ||
	    !CopyGeometryConstants(reader, root, video ? 4u : 12u)) {
		return;
	}
	if (!video) {
		std::copy_n(root.begin() + CompositeTextureOffset / 4u, 8,
		            inputs.strip_textures[0].begin());
		return;
	}
	const auto common = NeoPm4::DecodeAddress(root[0x98 / 4], root[0x9c / 4]);
	if ((common & 7u) != 0) {
		reader.Fail("unaligned video strip constants");
		return;
	}
	if (!reader.Read("ps-video-conversion-constants.bin", common, nullptr, 64) ||
	    !reader.Read("gs-video-controls.bin", AddOffset(common, 0x60u), nullptr, 16) ||
	    !reader.Read("ps-video-controls.bin", AddOffset(common, 0x70u), video_controls.data(),
	                 sizeof(video_controls))) {
		return;
	}
	for (size_t i = 0; i < VideoTextureOffsets.size(); ++i) {
		std::copy_n(root.begin() + VideoTextureOffsets[i] / 4u, 8, inputs.strip_textures[i].begin());
	}
	inputs.video_lut_enable = video_controls[0];
}

void CaptureStripResources(DrawCapture& capture, const NeoGraphics::FirstDraw& draw, bool video) {
	using NeoDrawResources::DrawKind;
	CaptureStripTargetBacking(capture, draw);
	const auto inputs =
	    NeoDrawResources::Copy(draw, video ? DrawKind::VideoStrip : DrawKind::CompositeStrip);
	for (const auto& range: inputs.ranges) {
		capture.Write(range.name, range.address, std::as_bytes(std::span(range.bytes)));
	}
	if (inputs.error != nullptr) {
		capture.Manifest().Printf("strip resource snapshot incomplete: %s\n", inputs.error);
		return;
	}
	if (video) {
		constexpr std::array names {"ps-tsharp-plus-0018.bin", "ps-tsharp-plus-0038.bin",
		                            "ps-tsharp-plus-0058.bin", "ps-tsharp-plus-0078.bin"};
		for (size_t i = 0; i < names.size(); ++i) {
			CaptureTextureDescriptor(capture, names[i], inputs.ps_root, inputs.strip_textures[i],
			                         VideoTextureOffsets[i]);
		}
		capture.Manifest().Printf("strip PS 3D LUT enable 0x%08x\n", inputs.video_lut_enable);
	} else {
		CaptureTextureDescriptor(capture, "ps-tsharp-plus-0010.bin", inputs.ps_root,
		                         inputs.strip_textures[0], CompositeTextureOffset);
	}
}

void CaptureResources(DrawCapture& capture, const NeoGraphics::FirstDraw& draw, uint64_t gs,
                      uint64_t ps, std::span<const PriorWrite> earlier,
                      TextureCaptureBudget& vanity_budget, TextureCaptureBudget& alpha_rectangle_budget,
                      TextureCaptureBudget& navigation_budget) {
	using namespace NeoDrawResources;
	if (IsOffscreenColorCapture(draw, gs, ps)) {
		CaptureOffscreenColorResources(capture, draw, earlier);
		return;
	}
	if (gs == 0x12a47bd513e9932full && ps == 0x80cf58fdf73c4bcdull) {
		CaptureMrtResources(capture, draw, earlier);
		CaptureMrtShaderInputs(capture, draw, earlier);
		return;
	}
	if (IsMrtCaptureCandidate(draw)) {
		CaptureMrtResources(capture, draw, earlier);
		if (gs == 0x12a47bd513e9932full &&
		    (ps == 0xf2f1007c76e2654full || ps == 0xad33a0d94e8c3611ull || ps == 0xe9eca31c7d4b0b86ull)) {
			CaptureMrtShaderInputs(capture, draw, earlier);
		}
		return;
	}
	if (gs == 0x12a47bd513e9932full && ps == 0x986a47322255ea14ull) {
		CaptureMrtShaderInputs(capture, draw, earlier);
		return;
	}
	if (gs == 0x7a7b928520de2dc0ull &&
	    (ps == 0xcb4a3c58961dc865ull || ps == 0xa026d077a0bd29abull)) {
		CaptureFullscreenBlurInputs(capture, draw, earlier);
		return;
	}
	if (gs == 0x639ec6480a1e7755ull) {
		const auto root = UserPointer(draw, Pm4::SPI_SHADER_USER_DATA_GS_0 + 2u);
		ShaderBufferResource constants {};
		if ((root & 3u) == 0 && capture.Read("procedural-gs-vsharp.bin", root,
		                                        std::as_writable_bytes(std::span(constants.fields))) &&
		    IsPointBuffer(constants) && constants.GetSize() >= 0x34u) {
			CaptureImageLoadBacking(capture, "procedural-gs-constants",
			                        AddOffset(constants.Base48(), 0x10u), 0x24u, earlier);
		}
		return;
	}
	if (gs == BasicGeometry) {
		const auto packed = UserPointer(draw, Pm4::SPI_SHADER_USER_DATA_GS_0);
		const auto bytes  = (packed >> 44u) << 4u;
		if (bytes == 112u) {
			capture.ReadRange("gs-packed-vertices.bin", (packed << 4u) & 0xffffffffffffull, bytes);
		}
		return;
	}
	if (gs == VideoStripGeometry && ps == VideoStripPixel) {
		CaptureStripResources(capture, draw, true);
		return;
	}
	if (gs == CompositeGeometry && ps == CompositeStripPixel) {
		CaptureStripResources(capture, draw, false);
		return;
	}
	if (gs == IndexedTexturedGeometry && ps == IndexedTexturedPixel && draw.indices) {
		CaptureIndexedTextured(capture, draw);
		return;
	}
	if (gs == IndexedImageLoadGeometry && ps == IndexedImageLoadPixel && draw.indices) {
		CaptureIndexedImageLoad(capture, draw, earlier);
		return;
	}
	if (const auto vanity = IndexedVanityKind(gs, ps); draw.indices && vanity) {
		CaptureVanityIndexed(capture, draw, *vanity, earlier, vanity_budget);
		return;
	}
	if (gs == StencilPointGeometry && ps == StencilPointPixel) {
		CaptureStencilPointResources(capture, draw, earlier);
		return;
	}
	if (gs == RectangleGeometry && ps == AlphaTextureRectanglePixel) {
		CaptureAlphaTextureRectangle(capture, draw, earlier, alpha_rectangle_budget);
		return;
	}
	if (const auto textures = NavigationTextureCount(gs, ps); draw.indices && textures != 0) {
		CaptureNavigationIndexed(capture, draw, textures, earlier, navigation_budget);
		return;
	}
	const bool rectangle = gs == RectangleGeometry && ps == RectanglePixel;
	const bool composite = gs == CompositeGeometry && ps == CompositePixel;
	const auto indexed_constants = draw.indices ? IndexedConstantsBytes(gs, ps) : 0;
	if (draw.indices && indexed_constants == 0) {
		if (draw.indices->element_bytes == sizeof(uint16_t)) {
			capture.ReadRange("u16-indices.bin", draw.indices->guest_va,
			                  size_t {draw.indices->capacity} * sizeof(uint16_t));
		}
		return;
	}
	if (!rectangle && !composite && indexed_constants == 0) {
		return;
	}
	const auto kind = indexed_constants != 0 ? DrawKind::Indexed
	                                          : rectangle ? DrawKind::Rectangle : DrawKind::Composite;
	const auto inputs = Copy(draw, kind, indexed_constants);
	for (const auto& range: inputs.ranges) {
		capture.Write(range.name, range.address, std::as_bytes(std::span(range.bytes)));
	}
	if (inputs.error != nullptr) {
		capture.Manifest().Printf("resource snapshot incomplete: %s\n", inputs.error);
	}
	if (composite && inputs.error == nullptr) {
		ShaderTextureResource texture;
		std::memcpy(texture.fields, inputs.texture.data(), sizeof(texture.fields));
		capture.Manifest().Printf(
		    "PS T# base 0x%" PRIx64 " format %u tile %u extent %ux%u mips %u..%u\n",
		    texture.Base40(), static_cast<unsigned>(texture.Format()),
		    static_cast<unsigned>(texture.TileMode()), unsigned(texture.Width5()) + 1u,
		    unsigned(texture.Height5()) + 1u, texture.BaseLevel(), texture.LastLevel());
	}
}

struct PointMeshTables {
	std::array<uint32_t, 0x90 / sizeof(uint32_t)> frame {};
	std::array<uint32_t, MaxPointMaterialRecords * PointMaterialStride / sizeof(uint32_t)> materials {};
	uint32_t material_records = 0;
};

bool IsMeasuredPointMesh(const NeoGraphics::FirstDraw& draw) {
	return !draw.indices && (draw.vertex_count == 92u || draw.vertex_count == 52u ||
	                         draw.vertex_count == 23u || draw.vertex_count == 130u) &&
	       draw.instance_count == 1u &&
	       draw.primitive_type == 1u && draw.initiator == 2u && draw.shader_stages == 0x82030u;
}

bool CopyPointMeshGeometry(const NeoGraphics::FirstDraw& draw, NeoDrawResources::StencilPointInputs& inputs,
                           ResourceReader& reader, PointMeshTables* tables = nullptr) {
	struct Shape {
		uint32_t points;
		size_t mesh_bytes;
		size_t stream_bytes;
	};
	constexpr std::array shapes {
	    Shape {23u, 0x38c0u, 0x37080u},
	    Shape {52u, 0x8790u, 0x7e520u},
	    Shape {92u, 0xf340u, 0xd51e0u},
	    Shape {130u, 0x15990u, 0xff200u},
	};
	const auto shape = std::ranges::find(shapes, draw.vertex_count, &Shape::points);
	if (shape == shapes.end()) {
		return reader.Fail("unsupported point mesh shape");
	}
	const size_t mesh_bytes = shape->mesh_bytes;
	const size_t stream_bytes = shape->stream_bytes;
	inputs.srt_address = SharedPointUserPointer(draw, 4);
	constexpr auto gs_user = Pm4::SPI_SHADER_USER_DATA_GS_0;
	const auto packed = UserPointer(draw, gs_user + 8u);
	const auto packed_hi = draw.shader.Value(gs_user + 9u).value_or(0);
	inputs.stream_address = (packed << 4u) & 0x0000ffffffffffffull;
	inputs.stream_bytes = size_t {packed_hi >> 12u} << 4u;
	if (inputs.srt_address == 0 || inputs.stream_address == 0 ||
	    inputs.stream_bytes != stream_bytes) {
		return reader.Fail("unsupported point mesh root or packed GS stream");
	}

	std::array<uint32_t, 18> root {};
	if (!reader.Read("point-shared-srt.bin", inputs.srt_address, root.data(), sizeof(root))) {
		return false;
	}
	ShaderBufferResource material {}, mesh {};
	std::memcpy(material.fields, root.data(), sizeof(material.fields));
	std::memcpy(mesh.fields, root.data() + 4, sizeof(mesh.fields));
	const auto frame = NeoPm4::DecodeAddress(root[16], root[17]);
	const uint32_t material_records = material.NumRecords();
	if (!IsPointBuffer(material) || material.Stride() != PointMaterialStride ||
	    material_records == 0 || material_records > MaxPointMaterialRecords ||
	    material.fields[3] != 0x00005204u ||
	    !IsPointBuffer(mesh) || mesh.Stride() != 1u || mesh.NumRecords() != mesh_bytes ||
	    mesh.fields[3] != 0x30005004u || (frame & 7u) != 0u) {
		return reader.Fail("unsupported point mesh material, mesh, or frame layout");
	}
	if (tables != nullptr) {
		tables->material_records = material_records;
	}
	return reader.Read("point-frame.bin", frame, tables ? tables->frame.data() : nullptr, 0x90u) &&
	       reader.Read("point-material.bin", material.Base48(),
	                   tables ? tables->materials.data() : nullptr, material.GetSize()) &&
	       reader.Read("point-gs-mesh.bin", mesh.Base48(), nullptr, mesh_bytes, mesh_bytes) &&
	       reader.Read("point-gs-packed-stream.bin", inputs.stream_address, nullptr,
	                   stream_bytes, stream_bytes);
}

} // namespace

NeoDrawResources::StencilPointInputs NeoDrawResources::CopyStencilPoint(
    const NeoGraphics::FirstDraw& draw) {
	StencilPointInputs inputs;
	if (!IsMeasuredPointMesh(draw) || draw.color0.write_mask != 0u ||
	    draw.context.Value(Pm4::DB_DEPTH_CONTROL) != 0x00700771u) {
		inputs.error = "unsupported stencil point draw shape";
		return inputs;
	}
	ResourceReader reader(inputs.ranges, inputs.error);
	CopyPointMeshGeometry(draw, inputs, reader);
	return inputs;
}

NeoDrawResources::FullscreenMaterialInputs NeoDrawResources::CopyFullscreenMaterials(
    const NeoGraphics::FirstDraw& draw) {
	FullscreenMaterialInputs inputs;
	ResourceReader reader(inputs.ranges, inputs.error);
	inputs.ps_global = UserPointer(draw, Pm4::SPI_SHADER_USER_DATA_PS_0);
	inputs.ps_srt = UserPointer(draw, Pm4::SPI_SHADER_USER_DATA_PS_0 + 4u);
	std::array<ShaderBufferResource, 2> global {};
	std::array<uint32_t, 6> root {};
	if ((inputs.ps_global & 15u) != 0 || (inputs.ps_srt & 7u) != 0) {
		reader.Fail("unaligned fullscreen material roots");
		return inputs;
	}
	if (!reader.Read("mrt-global-vsharp.bin", inputs.ps_global, global.data(), sizeof(global)) ||
	    !reader.Read("mrt-ps-srt.bin", inputs.ps_srt, root.data(), sizeof(root))) {
		return inputs;
	}
	const auto frame_address = NeoPm4::DecodeAddress(root[4], root[5]);
	std::array<uint32_t, 0x84u / sizeof(uint32_t)> frame {};
	if (!reader.Read("mrt-frame.bin", frame_address, frame.data(), sizeof(frame))) {
		return inputs;
	}
	if (frame[0x78u / 4u] == frame[0x7cu / 4u]) {
		return inputs;
	}
	ShaderBufferResource material {};
	std::memcpy(material.fields, root.data(), sizeof(material.fields));
	const auto& samplers = global[0];
	if (!IsPointBuffer(material) || material.Stride() != PointMaterialStride ||
	    material.NumRecords() == 0 || material.NumRecords() > MaxFullscreenMaterialRecords ||
	    frame[0] != material.NumRecords() ||
	    !IsPointBuffer(samplers) || samplers.Stride() != 16u || samplers.NumRecords() != 128u) {
		reader.Fail("unsupported fullscreen material or sampler table layout");
		return inputs;
	}
	if (reader.Read("mrt-material.bin", material.Base48(), nullptr, material.GetSize())) {
		reader.Read("mrt-global-samplers.bin", samplers.Base48(), nullptr, samplers.GetSize());
	}
	return inputs;
}

NeoDrawResources::FullscreenMaterialInputs NeoDrawResources::CopyFullscreenBlur(
    const NeoGraphics::FirstDraw& draw) {
	FullscreenMaterialInputs inputs;
	ResourceReader reader(inputs.ranges, inputs.error);
	inputs.ps_srt = UserPointer(draw, Pm4::SPI_SHADER_USER_DATA_PS_0);
	std::array<uint32_t, 14> root {};
	if ((inputs.ps_srt & 7u) != 0) {
		reader.Fail("unaligned fullscreen blur root");
		return inputs;
	}
	if (!reader.Read("blur-ps-root.bin", inputs.ps_srt, root.data(), sizeof(root))) {
		return inputs;
	}
	const auto frame = NeoPm4::DecodeAddress(root[12], root[13]);
	std::array<uint32_t, 0x7cu / sizeof(uint32_t)> scalars {};
	if (!reader.Read("blur-frame.bin", frame, scalars.data(), sizeof(scalars))) {
		return inputs;
	}
	ShaderBufferResource weights {};
	std::memcpy(weights.fields, root.data(), sizeof(weights.fields));
	const uint32_t taps = scalars[2];
	constexpr uint32_t MaxBlurTaps = 97u;
	if (taps == 0 || taps > MaxBlurTaps || !IsPointBuffer(weights)) {
		reader.Fail("invalid fullscreen blur weight table or tap count");
		return inputs;
	}
	// This exact descriptor returns zero for the remaining scalar load pairs.
	const bool measured_oob = weights.Stride() == 8u && weights.fields[3] == 0x00005204u &&
	                          ((taps == 17u && weights.NumRecords() == 5u) ||
	                           (taps == 23u && weights.NumRecords() == 6u) ||
	                           (taps == 3u && weights.NumRecords() == 1u) ||
	                           (taps == 5u && weights.NumRecords() == 2u));
	const auto weight_bytes = measured_oob ? weights.NumRecords() * 8u : taps * 8u;
	if (weights.GetSize() < weight_bytes) {
		reader.Fail("fullscreen blur weight table has no complete checked range");
		return inputs;
	}
	reader.Read("blur-weights.bin", weights.Base48(), nullptr, weight_bytes, MaxBlurTaps * 8u);
	return inputs;
}

NeoDrawResources::MeshColorInputs NeoDrawResources::CopyMeshColor(const NeoGraphics::FirstDraw& draw) {
	MeshColorInputs inputs;
	if (!IsMeasuredPointMesh(draw) || draw.color0.write_mask != 0xfu ||
	    draw.context.Value(Pm4::DB_DEPTH_CONTROL) != 0x00700770u) {
		inputs.error = "unsupported color point mesh draw shape";
		return inputs;
	}
	ResourceReader reader(inputs.ranges, inputs.error);
	PointMeshTables tables;
	if (!CopyPointMeshGeometry(draw, inputs, reader, &tables)) {
		return inputs;
	}
	inputs.ps_global = SharedPointUserPointer(draw, 0);
	if ((inputs.ps_global & 15u) != 0) {
		inputs.error = "unaligned color point mesh PS global descriptors";
		return inputs;
	}
	std::array<ShaderBufferResource, 2> global {};
	if (!reader.Read("point-global-vsharp.bin", inputs.ps_global, global.data(), sizeof(global))) {
		return inputs;
	}
	const auto& [samplers, textures] = global;
	constexpr uint32_t SamplerRecords = 128u;
	constexpr uint32_t TextureRecords = 131072u;
	const auto matches_table = [](const ShaderBufferResource& table, uint32_t stride, uint32_t count) {
		constexpr uint64_t GuestAddressLimit = uint64_t {1} << 48u;
		const auto address = table.Base48();
		return table.fields[1] >> 16u == stride && table.NumRecords() == count &&
		       table.fields[3] == 0x00005204u && address >= 4096u && (address & 15u) == 0 &&
		       address + table.GetSize() <= GuestAddressLimit;
	};
	if (!matches_table(samplers, 16u, SamplerRecords) ||
	    !matches_table(textures, 32u, TextureRecords)) {
		inputs.error = "unsupported color point mesh global descriptor tables";
		return inputs;
	}
	const uint32_t first = tables.frame[0x78u / sizeof(uint32_t)];
	const uint32_t end = tables.frame[0x7cu / sizeof(uint32_t)];
	const uint32_t initial = tables.frame[0x20u / sizeof(uint32_t)];
	const uint32_t material_records = tables.material_records;
	if (tables.frame[0] != material_records || first >= end || end > material_records) {
		inputs.error = "unsupported color point mesh frame indices";
		return inputs;
	}
	const auto material_word = [&](uint32_t row, uint32_t byte_offset) {
		return tables.materials[(row * PointMaterialStride + byte_offset) / sizeof(uint32_t)];
	};
	for (uint32_t row = 0; row < material_records; ++row) {
		const auto flags = material_word(row, 0x50u);
		const auto sampler = material_word(row, 0x58u);
		const bool verified_sampler = ((flags & ~0x8c000054u) == 0 && sampler == 11u) ||
		                              (flags == 8u && sampler == 12u) ||
		                              (flags == 0x1cu && sampler == 0u);
		if (!verified_sampler) {
			inputs.error = "unsupported color point mesh material branch state";
			return inputs;
		}
	}
	std::vector<uint32_t> slots {initial};
	for (uint32_t row = first; row < end; ++row) {
		slots.push_back(material_word(row, 0));
		const uint32_t next = row + 1u;
		// The PS may sample a lookahead layer and advance past its row even when its weight is zero.
		if (next < material_records && (material_word(next, 0x50u) & 4u) != 0) {
			const auto weight = std::bit_cast<float>(material_word(next, 0xacu));
			if (!std::isfinite(weight)) {
				inputs.error = "invalid color point mesh alpha lookahead weight";
				return inputs;
			}
			if (weight != 0.0f) {
				slots.push_back(material_word(next, 0));
			}
			row = next;
		}
	}
	std::ranges::sort(slots);
	const auto duplicates = std::ranges::unique(slots);
	slots.erase(duplicates.begin(), duplicates.end());
	if (slots.back() >= TextureRecords) {
		inputs.error = "color point mesh texture index exceeds its descriptor table";
		return inputs;
	}
	if (!reader.Read("point-global-samplers.bin", samplers.Base48(), nullptr, samplers.GetSize())) {
		return inputs;
	}
	for (const auto slot: slots) {
		MeshTextureSlot descriptor {slot, {}};
		const auto name = fmt::format("point-ps-texture-slot-{:05d}-tsharp.bin", slot);
		if (!reader.Read(name.c_str(), AddOffset(textures.Base48(), slot * textures.Stride()),
		                 descriptor.words.data(), sizeof(descriptor.words))) {
			return inputs;
		}
		inputs.textures.push_back(descriptor);
	}
	return inputs;
}

std::optional<NeoDrawResources::IndexedTextureStorage>
NeoDrawResources::DescribeIndexedTexture(const std::array<uint32_t, 8>& words) {
	ShaderTextureResource texture {};
	std::memcpy(texture.fields, words.data(), sizeof(texture.fields));
	return DescribeTextureStorage(texture);
}

std::optional<NeoDrawResources::IndexedTextureStorage>
NeoDrawResources::DescribeIndexedVanityTexture(const std::array<uint32_t, 8>& words) {
	// Keep the BC1/BC3/BC7 single-level S4KB controls fixed. The base and split
	// width/height fields vary; the checked layout derives their physical footprint.
	const auto format_control = words[1] & 0x3fffff00u;
	if ((format_control == 0x0a900000u || format_control == 0x0ad00000u || format_control == 0x0b500000u) &&
	    (words[2] & 0xf0003000u) == 0 && words[3] == 0x90500facu && words[4] == 0 &&
	    words[5] == 0x00700000u && words[6] == 0 && words[7] == 0) {
		const auto storage = DescribeIndexedTexture(words);
		return storage && storage->alignment == 4096u ? storage : std::nullopt;
	}

	struct Shape {
		std::array<uint32_t, 7> controls;
		uint64_t bytes;
		uint64_t pitch;
		uint32_t alignment;
	};
	constexpr std::array shapes {
	    Shape {{0xc0700000, 0x000fc00f, 0xd0500204, 0x1f, 0x00700000, 0, 0}, 0x40000, 128, 4096},
	    Shape {{0xc4d00000, 0x0000003f, 0x90000fac, 0, 0x00700000, 0, 0}, 0x1000, 4096, 256},
	    Shape {{0xc0100000, 0x01ffc1ff, 0x90000800, 0, 0x00700000, 0, 0}, 0x400000, 2048, 256},
	};
	const std::array controls {words[1] & 0xffffff00u, words[2], words[3], words[4],
	                           words[5], words[6], words[7]};
	const auto shape = std::ranges::find(shapes, controls, &Shape::controls);
	if (shape == shapes.end()) {
		return std::nullopt;
	}
	const auto address = (uint64_t {words[0]} | (uint64_t {words[1] & 0xffu} << 32u)) << 8u;
	constexpr uint64_t Limit = uint64_t {1} << 48u;
	if (address == 0u || address > Limit - shape->bytes || (address & (shape->alignment - 1u)) != 0u) {
		return std::nullopt;
	}
	return IndexedTextureStorage {address, shape->bytes, shape->pitch, shape->alignment};
}

std::optional<NeoDrawResources::IndexedTextureStorage>
NeoDrawResources::DescribeMeshTexture(const std::array<uint32_t, 8>& words) {
	ShaderTextureResource texture {};
	std::memcpy(texture.fields, words.data(), sizeof(texture.fields));
	const auto format = static_cast<uint32_t>(texture.Format());
	auto storage = DescribeTextureStorage(texture);
	if (!storage) {
		return std::nullopt;
	}
	const auto tile = static_cast<uint32_t>(texture.TileMode());
	const auto level = texture.BaseLevel();
	const auto selectors = texture.DstSelXYZW();
	if (format == 169u && tile == 5u && level == 2u && selectors == 0xfacu &&
	    texture.Width5() == 1023u && texture.Height5() == 1023u &&
	    texture.LastLevel() == 8u && texture.MaxMip() == 8u && storage->bytes == 0xab000u) {
		storage->bytes = 0xb000u;
		return storage;
	}
	if (tile == 5u && texture.Width5() == 511u && texture.Height5() == 511u &&
	    texture.LastLevel() == 7u && texture.MaxMip() == 7u && storage->bytes == 0x56000u) {
		if (level == 3u && ((format == 177u && selectors == 0x22cu) ||
		                    ((format == 174u || format == 181u) && selectors == 0xfacu))) {
			storage->bytes = 0x2000u;
			return storage;
		}
		if (level == 2u && (format == 174u || format == 181u || format == 182u) && selectors == 0xfacu) {
			storage->bytes = 0x6000u;
			return storage;
		}
		constexpr std::array NarrowBc3Chain {0x007fc07fu, 0x90571facu, 0u, 0x00700070u, 0u, 0u};
		const bool captured_bc3 = format == 174u && (words[1] & ~0xffu) == 0xcae00000u &&
		    std::ranges::equal(std::span(words).subspan<2>(), NarrowBc3Chain);
		if (level == 1u && (captured_bc3 || format == 181u || format == 182u) && selectors == 0xfacu) {
			storage->bytes = 0x16000u;
			return storage;
		}
	}
	const bool measured_bc5 = format == 177u && (level == 2u || level == 3u) && selectors == 0x22cu;
	if ((format == 174u || format == 181u || format == 182u || measured_bc5) &&
	    tile == 9u && texture.Width5() == 1023u &&
	    texture.Height5() == 1023u && texture.LastLevel() == 8u && texture.MaxMip() == 8u &&
	    texture.BaseLevel() <= 3u && storage->bytes == 0x160000u) {
		// Standard 64 KiB tiling places the coarser streamed mips first.
		constexpr std::array<size_t, 4> prefixes {0x160000u, 0x60000u, 0x20000u, 0x10000u};
		storage->bytes = prefixes[texture.BaseLevel()];
		return storage;
	}
	if (format != 56u && format != 130u && format != 181u && format != 182u) {
		return std::nullopt;
	}
	return storage;
}

std::optional<NeoDrawResources::IndexedImageLoadTextureStorage>
NeoDrawResources::DescribeIndexedImageLoadTexture(const std::array<uint32_t, 8>& words) {
	ShaderTextureResource texture {};
	std::memcpy(texture.fields, words.data(), sizeof(texture.fields));
	return DescribeImageLoadStorage(texture);
}

NeoDrawResources::Inputs NeoDrawResources::Copy(const NeoGraphics::FirstDraw& draw, DrawKind kind,
                                               size_t indexed_constants_bytes) {
	const bool composite = kind == DrawKind::Composite;
	Inputs     inputs;
	ResourceReader reader(inputs);
	if (kind == DrawKind::Indexed) {
		CopyIndexed(reader, draw, inputs, indexed_constants_bytes);
		return inputs;
	}
	if (kind == DrawKind::IndexedTextured) {
		CopyIndexedTextured(reader, draw, inputs);
		return inputs;
	}
	if (kind == DrawKind::IndexedImageLoad) {
		CopyIndexedImageLoad(reader, draw, inputs);
		return inputs;
	}
	if (kind == DrawKind::IndexedVanity || kind == DrawKind::IndexedVanitySampled ||
	    kind == DrawKind::IndexedVanityModulated || kind == DrawKind::IndexedVanityTexturedDither) {
		CopyVanityIndexed(reader, draw, kind, inputs);
		return inputs;
	}
	if (kind == DrawKind::NavigationDualTexture || kind == DrawKind::NavigationTransformTable) {
		CopyNavigationIndexed(reader, draw, inputs, kind == DrawKind::NavigationDualTexture ? 2u : 1u);
		return inputs;
	}
	if (kind == DrawKind::VideoStrip || kind == DrawKind::CompositeStrip) {
		CopyStrip(reader, draw, inputs, kind == DrawKind::VideoStrip);
		return inputs;
	}
	const bool two_rectangles = kind == DrawKind::Rectangle && draw.primitive_type == 7u &&
	                            draw.vertex_count == 6u;
	if (draw.indices || (draw.vertex_count != 3 && !two_rectangles) || draw.instance_count != 1) {
		reader.Fail("unsupported vertex or instance count");
		return inputs;
	}
	inputs.gs_descriptors =
	    UserPointer(draw, Pm4::SPI_SHADER_USER_DATA_GS_0 + (composite ? 2u : 0u));
	inputs.gs_metadata = UserPointer(draw, Pm4::SPI_SHADER_USER_DATA_GS_0 + (composite ? 4u : 2u));
	inputs.gs_root     = composite ? UserPointer(draw, Pm4::SPI_SHADER_USER_DATA_GS_0) : 0;
	inputs.ps_root     = UserPointer(draw, Pm4::SPI_SHADER_USER_DATA_PS_0);
	if ((inputs.ps_root & 7u) != 0 || (inputs.gs_root & 7u) != 0) {
		reader.Fail("unaligned guest shader resource table");
		return inputs;
	}
	if (!CopyVertexTables(reader, inputs.gs_descriptors, inputs.gs_metadata, draw.vertex_count - 1u) &&
	    kind != DrawKind::AlphaTextureRectangle) {
		return inputs;
	}
	if (kind == DrawKind::AlphaTextureRectangle) {
		std::array<uint32_t, 18> root {};
		if (reader.Read("alpha-rectangle-ps-srt.bin", inputs.ps_root, root.data(), sizeof(root))) {
			auto& textures = inputs.alpha_rectangle_textures.emplace();
			std::copy_n(root.begin(), 8u, textures[0].begin());
			std::copy_n(root.begin() + 8u, 8u, textures[1].begin());
			const auto constants = AddOffset(NeoPm4::DecodeAddress(root[16], root[17]), 0x30u);
			if ((constants & 3u) != 0u) {
				reader.Fail("unaligned alpha rectangle pixel uniform address");
			} else {
				reader.Read("alpha-rectangle-ps-constants-plus-0030.bin", constants, nullptr, 16u);
			}
		}
		return inputs;
	}
	if (!composite) {
		std::array<uint32_t, 2> root {};
		if (reader.Read("ps-srt-root-qword.bin", inputs.ps_root, root.data(), sizeof(root))) {
			const auto constants = AddOffset(NeoPm4::DecodeAddress(root[0], root[1]), 0x20u);
			if ((constants & 3u) != 0u) {
				reader.Fail("unaligned guest pixel uniform address");
			} else {
				reader.Read("ps-alpha-constants-plus-0020.bin", constants, nullptr, 16);
			}
		}
		return inputs;
	}

	std::array<uint32_t, 14> root {};
	if (!reader.Read("gs-srt-root.bin", inputs.gs_root, root.data(), sizeof(root))) {
		return inputs;
	}
	if (!CopyGeometryConstants(reader, root, 12u) ||
	    !reader.Read("ps-srt-root.bin", inputs.ps_root, nullptr, 0x30u)) {
		return inputs;
	}
	reader.Read("ps-tsharp-plus-0010.bin", AddOffset(inputs.ps_root, 0x10u), inputs.texture.data(),
	            sizeof(inputs.texture));
	return inputs;
}

static void CaptureDrawRegisters(DrawCapture& capture, const NeoGraphics::FirstDraw& draw) {
	static_assert(sizeof(NeoGraphics::RegisterWrite) == 3 * sizeof(uint32_t));
	static_assert(sizeof(NeoGraphics::RegisterValue) == 2 * sizeof(uint32_t));
	const bool history = !draw.context.writes.empty() || !draw.shader.writes.empty() ||
	                     !draw.uconfig.writes.empty();
	capture.Manifest().Printf(history ? "Register history records are offset, encoded offset, value DWORD triples\n"
	                                  : "Register snapshot records are normalized offset, value DWORD pairs\n");
	for (const auto& [name, bank]: {
	         std::pair {"context", &draw.context},
	         std::pair {"shader", &draw.shader},
	         std::pair {"uconfig", &draw.uconfig}}) {
		if (history) {
			if (!bank->writes.empty()) {
				capture.Write(fmt::format("{}-registers.bin", name), 0,
				              std::as_bytes(std::span(bank->writes)));
			}
		} else {
			const auto values = bank->CompactValues();
			if (!values.empty()) {
				capture.Write(fmt::format("{}-register-values.bin", name), 0,
				              std::as_bytes(std::span(values)));
			}
		}
	}
}

enum class PostDepthAtlasDraw : size_t { HalfColor, DepthExport };

static std::optional<PostDepthAtlasDraw> GetPostDepthAtlasDraw(
    const NeoGraphics::FirstDraw& draw, uint64_t geometry, uint64_t pixel) {
	using namespace Pm4;
	const auto& context = draw.context;
	if (draw.indices || draw.gs_back_program_guest_va != 0u || draw.location.header != 0xc0012d00u ||
	    draw.vertex_count != 3u || draw.instance_count != 1u || draw.initiator != 2u ||
	    draw.primitive_type != 4u || draw.shader_stages != 0x02002000u || draw.ps.rsrc2 != 4u ||
	    context.Value(PA_SC_SCREEN_SCISSOR_BR) != 0x02d00500u ||
	    context.Value(PA_SC_VPORT_SCISSOR_0_BR) != 0x02d00500u ||
	    context.Value(SPI_PS_INPUT_ENA) != 2u || context.Value(SPI_PS_INPUT_ADDR) != 2u) {
		return std::nullopt;
	}
	const auto& color = draw.color0;
	if (geometry == BasicGeometry && pixel == 0x5f201cf27a155877ull &&
	    draw.shader.Value(SPI_SHADER_PACE_ID_GS) == 0x3a070aa0u &&
	    draw.shader.Value(SPI_SHADER_PACE_ID_PS) == 0x0ef431d9u &&
	    draw.gs.rsrc1 == 0x622c0042u && draw.gs.rsrc2 == 0x00030004u &&
	    draw.ps.rsrc1 == 0x022c0000u && color.width == 1280u && color.height == 720u &&
	    color.info == 0x00050404u && color.attrib == 0u && color.attrib2 == 0x013fc2cfu &&
	    color.attrib3 == 0x4dc6c000u && color.dcc_control == 0x48u && color.write_mask == 0xfu &&
	    NeoWorldMrt::Detail::Base(context, CB_COLOR0_DCC_BASE, CB_COLOR0_DCC_BASE_EXT) == 0u &&
	    context.Value(CB_TARGET_MASK) == 0xfu && context.Value(CB_SHADER_MASK) == 1u &&
	    context.Value(DB_DEPTH_CONTROL) == 0x00700770u &&
	    context.Value(DB_DEPTH_SIZE_XY) == 0u && context.Value(DB_SHADER_CONTROL) == 0x810u &&
	    context.Value(SPI_SHADER_Z_FORMAT) == 0u && context.Value(SPI_SHADER_COL_FORMAT) == 1u) {
		return PostDepthAtlasDraw::HalfColor;
	}
	if (geometry == NeoDrawResources::RectangleGeometry && pixel == 0xfe4a78c9224d0c8full &&
	    draw.shader.Value(SPI_SHADER_PACE_ID_GS) == 0x3a42e404u &&
	    draw.shader.Value(SPI_SHADER_PACE_ID_PS) == 0x24c9b659u &&
	    draw.gs.rsrc1 == 0x622c00c2u && draw.gs.rsrc2 == 0x00030008u && draw.ps.rsrc1 == 0x022c0040u && color.write_mask == 0u &&
	    context.Value(CB_TARGET_MASK) == 0u && context.Value(CB_SHADER_MASK) == 0u &&
	    context.Value(DB_DEPTH_SIZE_XY) == 0x02cf04ffu && context.Value(DB_DEPTH_VIEW) == 0u &&
	    context.Value(DB_Z_INFO) == 0x183u && context.Value(DB_STENCIL_INFO) == 0x20000181u &&
	    context.Value(DB_DEPTH_CONTROL) == 0x00700776u && context.Value(DB_SHADER_CONTROL) == 1u &&
	    NeoWorldMrt::Detail::Base(context, DB_HTILE_DATA_BASE, DB_HTILE_DATA_BASE_HI) == 0u &&
	    context.Value(SPI_SHADER_Z_FORMAT) == 1u && context.Value(SPI_SHADER_COL_FORMAT) == 0u) {
		return PostDepthAtlasDraw::DepthExport;
	}
	return std::nullopt;
}

static void CapturePostDepthAtlasDraw(DrawCapture& capture, const NeoGraphics::FirstDraw& draw,
                                      PostDepthAtlasDraw profile, std::span<const PriorWrite> earlier) {
	using namespace Pm4;
	capture.Manifest().Printf(
	    "Post-atlas raster candidate. Inputs are pre-submission snapshots. Verify atlas ownership from retirement.\n");
	if (profile == PostDepthAtlasDraw::HalfColor) {
		const auto packed = UserPointer(draw, SPI_SHADER_USER_DATA_GS_0);
		const auto high = draw.shader.Value(SPI_SHADER_USER_DATA_GS_0 + 1u).value_or(0u);
		std::array<std::byte, 112> vertices {};
		if (((high >> 12u) << 4u) == vertices.size()) {
			const auto address = (packed << 4u) & 0xffffffffffffull;
			ReadFiveTargetInput(capture, "post-atlas-gs-vertices-before.bin", address, vertices, earlier);
		}
		TileSizeAlign color {};
		if (TileGetRenderTargetSize(1280u, 720u, TileGetRenderTargetPitch(1280u, 1u), 1u, color)) {
			CaptureImageLoadBacking(capture, "post-atlas-cb0", draw.color0.base_guest_va,
			                        color.size, earlier, 0x100000u);
		}
		return;
	}

	const auto gs_table = UserPointer(draw, SPI_SHADER_USER_DATA_GS_0);
	const auto gs_metadata = UserPointer(draw, SPI_SHADER_USER_DATA_GS_0 + 2u);
	const auto ps_tsharp = UserPointer(draw, SPI_SHADER_USER_DATA_PS_0);
	capture.Manifest().Printf(
	    "Depth gather GS PACE 3a42e404: V# table at 0x%" PRIx64 " and three attribute words at 0x%" PRIx64
	    "; PS PACE 24c9b659 loads exactly one 32-byte T# at 0x%" PRIx64 "\n",
	    gs_table, gs_metadata, ps_tsharp);
	std::vector<NeoDrawResources::ReadRange> ranges;
	const char* gs_error = nullptr;
	ResourceReader reader(ranges, gs_error);
	CopyVertexTables(reader, gs_table, gs_metadata, 2u, 3u, false);
	for (const auto& range: ranges) {
		LogPriorWrites(capture.Manifest(), range.name, range.address, range.bytes.size(), earlier);
		capture.Write(range.name, range.address, std::as_bytes(std::span(range.bytes)));
	}
	if (gs_error != nullptr) {
		capture.Manifest().Printf("Depth gather GS nested reads need further validation: %s\n", gs_error);
	}

	ShaderTextureResource texture {};
	static_assert(sizeof(texture.fields) == 32u);
	if (ReadFiveTargetInput(capture, "post-atlas-depth-source-tsharp.bin", ps_tsharp,
	                        std::as_writable_bytes(std::span(texture.fields)), earlier)) {
		capture.Manifest().Printf(
		    "Depth gather source VA 0x%" PRIx64 " format %u type %u tile %u extent %ux%u mip %u..%u "
		    "metadata VA 0x%" PRIx64 " flags %u/%u\n",
		    texture.Base40(), unsigned(texture.Format()), unsigned(texture.Type()), unsigned(texture.TileMode()),
		    unsigned(texture.Width5()) + 1u, unsigned(texture.Height5()) + 1u,
		    texture.BaseLevel(), texture.LastLevel(), texture.MetaAddr() << 8u,
		    texture.MetaCompress(), texture.WriteCompress());
		if (const auto storage = DescribeImageLoadStorage(texture)) {
			CaptureImageLoadBacking(capture, "post-atlas-depth-source", storage->color.address,
			                        storage->color.bytes, earlier);
			if (storage->dcc_bytes != 0u) {
				CaptureImageLoadBacking(capture, "post-atlas-depth-source-dcc", storage->dcc_address,
				                        storage->dcc_bytes, earlier);
			}
		}
	}
	const auto z = NeoWorldMrt::Detail::Base(draw.context, DB_Z_WRITE_BASE, DB_Z_WRITE_BASE_HI);
	const auto read_z = NeoWorldMrt::Detail::Base(draw.context, DB_Z_READ_BASE, DB_Z_READ_BASE_HI);
	TileSizeAlign depth {}, stencil {}, htile {};
	if (z == read_z && TileGetDepthSize(1280u, 720u, Prospero::DepthFormat::kZ32F,
	                                 Prospero::StencilFormat::k8UInt, false, stencil, htile, depth)) {
		CaptureImageLoadBacking(capture, "post-atlas-d32", z, depth.size, earlier, 0x400000u);
	}
}

enum class QueuedWorldPair : size_t { A93a, Ps3716, C939, Ps112b, A209FoldedPairs, A209FoldedOctets, Count };

struct QueuedWorldShaders {
	size_t gs_words;
	size_t ps_words;
	uint64_t gs_hash;
	uint64_t ps_hash;
};

constexpr std::array QueuedWorldShaderPairs {
    QueuedWorldShaders {1464u, 8172u, 0x7aae8c46865d41ebull, 0xa93a01d40f2ecde0ull},
    QueuedWorldShaders {1528u, 5704u, 0x5a3d3359d34dd5beull, 0x3716055a6324671bull},
    QueuedWorldShaders {948u, 1420u, 0x3ff27af30f186e57ull, 0xc9396f8584b6a37cull},
    QueuedWorldShaders {1528u, 5340u, 0x5a3d3359d34dd5beull, 0x112b05da1d311ec0ull},
    QueuedWorldShaders {6464u, 1328u, 0xa20914d0686c38dcull, 0x99f7026a7df7abd0ull},
    QueuedWorldShaders {6464u, 1328u, 0xa20914d0686c38dcull, 0x99f7026a7df7abd0ull},
};

using QueuedWorldCaptureSet = std::array<bool, static_cast<size_t>(QueuedWorldPair::Count)>;

static QueuedWorldCaptureSet GetQueuedWorldCandidates(const NeoGraphics::FirstDraw& draw, bool focused,
                                                    const QueuedWorldCaptureSet& captured) {
	const auto [captured_a93a, captured_3716, captured_c939, captured_112b, captured_a209_pairs, captured_a209_octets] = captured;
	const bool a93a = !focused && !captured_a93a && draw.gs.rsrc1 == 0x022c02d0u &&
	                   draw.ps.rsrc1 == 0x022c0316u &&
	                   HasWorldDepthCaptureState(draw, false, true, 12u, 0x16u, false, false, false, true);
	const bool want_3716 = !focused && !captured_3716;
	const bool want_112b = !captured_112b;
	const bool gs5a3d = (want_3716 || want_112b) && draw.gs.rsrc1 == 0x022c02d1u &&
	                    draw.ps.rsrc1 == 0x022c0314u &&
	                    HasWorldDepthCaptureState(draw, false, true, 14u, 0x18u, false, false, false, false, true);
	const bool c939 = !captured_c939 && HasWorldC939CaptureState(draw);
	const auto mode = draw.shader.Value(Pm4::SPI_SHADER_USER_DATA_GS_0 + 10u).value_or(0u) & A209ModeMask;
	const bool a209_folded = IsA209FoldedCaptureState(draw);
	return {a93a, gs5a3d && want_3716, c939, gs5a3d && want_112b,
	        !captured_a209_pairs && a209_folded && mode == A209FoldedPairsMode,
	        !captured_a209_octets && a209_folded && mode == A209FoldedOctetsMode};
}

static void CaptureQueuedWorldResources(const NeoQueue::IndirectDraw& indirect,
                                        const NeoPm4::PacketLocation& location,
                                        uint64_t submission_guest_va, bool focused,
                                        std::span<const PriorWrite> earlier,
                                        QueuedWorldCaptureSet& captured) {
	const auto& draw = indirect.draw;
	const auto candidates = GetQueuedWorldCandidates(draw, focused, captured);
	size_t gs_limit = 0u;
	size_t ps_limit = 0u;
	for (size_t pair = 0; pair < candidates.size(); ++pair) {
		if (candidates[pair]) {
			gs_limit = std::max(gs_limit, QueuedWorldShaderPairs[pair].gs_words);
			ps_limit = std::max(ps_limit, QueuedWorldShaderPairs[pair].ps_words);
		}
	}
	if (gs_limit == 0u) {
		return;
	}
	const auto gs = ShaderCopyGuestProgram(draw.gs.program_guest_va, gs_limit);
	const auto ps = ShaderCopyGuestProgram(draw.ps.program_guest_va, ps_limit);
	if (!gs || !ps || gs->type != Prospero::ShaderBinaryType::kGs || ps->type != Prospero::ShaderBinaryType::kPs ||
	    gs->scratch_size_dwords != 0u || ps->scratch_size_dwords != 0u) {
		return;
	}
	const auto aliases_write = [&](uint64_t address, uint64_t bytes) {
		return std::ranges::any_of(earlier, [&](const auto& write) {
			const auto prior = write.range.address;
			return write.range.bytes != 0u &&
			       (address <= prior ? prior - address < bytes : address - prior < write.range.bytes);
		});
	};
	if (aliases_write(draw.gs.program_guest_va, gs->words.size() * sizeof(uint32_t)) ||
	    aliases_write(draw.ps.program_guest_va, ps->words.size() * sizeof(uint32_t))) {
		return;
	}
	for (size_t pair = 0; pair < candidates.size(); ++pair) {
		const auto& profile = QueuedWorldShaderPairs[pair];
		if (!candidates[pair] || gs->hash != profile.gs_hash || ps->hash != profile.ps_hash ||
		    gs->words.size() != profile.gs_words || ps->words.size() != profile.ps_words) {
			continue;
		}
		const bool a209_folded = pair == static_cast<size_t>(QueuedWorldPair::A209FoldedPairs) ||
		                         pair == static_cast<size_t>(QueuedWorldPair::A209FoldedOctets);
		std::array<uint32_t, 4> args {};
		if (a209_folded && (indirect.args_guest_va == 0u || (indirect.args_guest_va & 3u) != 0u ||
		                    indirect.args_guest_va > (uint64_t {1} << 48u) - sizeof(args) ||
		                    aliases_write(indirect.args_guest_va, sizeof(args)) ||
		                    !LibKernel::Memory::TryCopyGuestMemory(indirect.args_guest_va, args.data(), sizeof(args)) ||
		                    args != A209FoldedArguments)) {
			return;
		}
		size_t input_budget = 3u * 1024u * 1024u;
		TextureCaptureBudget texture_budget {64u * 1024u * 1024u, {}};
		DrawCapture inputs(Config::GetShaderLogFolder() / "neo-rejected-layered-inputs" /
		                       fmt::format("{:012x}", submission_guest_va) /
		                       fmt::format("draw-{:012x}-{:04x}", location.buffer_guest_va, location.dword_offset),
		                   input_budget);
		if (!inputs.IsOpen()) {
			return;
		}
		inputs.Manifest().Printf("Resource snapshot before the queued draw. No ordered list or raster preimage.\n");
		const auto save_shader = [&](const char* stage, const NeoGraphics::ShaderState& state,
		                             const GuestShaderProgram& program) {
			inputs.Manifest().Printf("%s program 0x%" PRIx64 " rsrc1 0x%08x rsrc2 0x%08x\n",
			                         stage, state.program_guest_va, state.rsrc1, state.rsrc2);
			inputs.Manifest().Printf("%s hash %016" PRIx64 " dwords %zu scratch 0\n",
			                         stage, program.hash, program.words.size());
			inputs.Write(fmt::format("{}_{:016x}.bin", stage, program.hash), state.program_guest_va,
			             std::as_bytes(std::span(program.words)));
		};
		save_shader("GS", draw.gs, *gs);
		save_shader("PS", draw.ps, *ps);
		CaptureDrawRegisters(inputs, draw);
		switch (static_cast<QueuedWorldPair>(pair)) {
			case QueuedWorldPair::A93a:
				CaptureWorld7aaeResources(inputs, draw, earlier, texture_budget, {});
				break;
			case QueuedWorldPair::C939:
				CaptureWorldExternalResources(inputs, draw, earlier, texture_budget, {}, true);
				break;
			case QueuedWorldPair::Ps3716:
			case QueuedWorldPair::Ps112b:
				CaptureWorld5a3dResources(inputs, draw, earlier, texture_budget, {},
				                          pair == static_cast<size_t>(QueuedWorldPair::Ps112b));
				break;
			case QueuedWorldPair::A209FoldedPairs:
			case QueuedWorldPair::A209FoldedOctets:
				inputs.Manifest().Printf("A209 Fold input snapshot. Match original argument, tag and list bytes to the released ACE writes.\n");
				inputs.Write("indirect-draw-arguments-before.bin", indirect.args_guest_va,
				             std::as_bytes(std::span(args)));
				CaptureWindWorldPixelInputs(inputs, draw, earlier, texture_budget, GsA209Pixel);
				CaptureWorld175dGeometry(inputs, draw, args[0], earlier, texture_budget, true);
				break;
			case QueuedWorldPair::Count: break;
		}
		captured[pair] = true;
		return;
	}
}

namespace {

constexpr size_t HdrRectGsWords = 172u;
constexpr size_t HdrRectPsWords = 4780u;

bool IsHdrRectCaptureState(const NeoGraphics::FirstDraw& draw) {
	using namespace Pm4;
	const auto& cx = draw.context;
	const auto z = NeoWorldMrt::Detail::Base(draw.context, DB_Z_READ_BASE, DB_Z_READ_BASE_HI);
	const auto pair = [&](uint32_t first, uint32_t stride, uint32_t a, uint32_t b) {
		return cx.Value(first) == a && cx.Value(first + stride) == b;
	};
	return !draw.indices && draw.location.header == 0xc0032400u && draw.primitive_type == 7u &&
	       draw.initiator == 2u && draw.shader_stages == 0x02002000u &&
	       draw.gs.rsrc1 == 0x622c0102u && draw.gs.rsrc2 == 0x00030010u &&
	       draw.ps.rsrc1 == 0x022c030au && draw.ps.rsrc2 == 0x0000040cu &&
	       draw.shader.Value(SPI_SHADER_USER_DATA_GS_0 + 6u) == 0u &&
	       draw.shader.Value(SPI_SHADER_USER_DATA_GS_0 + 7u) == 1u &&
	       cx.Value(CB_TARGET_MASK) == 0xffu && cx.Value(CB_SHADER_MASK) == 0x1fu &&
	       pair(CB_COLOR0_INFO, ColorRegisterStride, 0x00040730u, 0x00050410u) &&
	       pair(CB_COLOR0_ATTRIB, ColorRegisterStride, 0u, 0u) &&
	       pair(CB_COLOR0_ATTRIB2, 1u, 0x027fc59fu, 0x027fc59fu) &&
	       pair(CB_COLOR0_ATTRIB3, 1u, 0x4dc6c000u, 0x4dc6c000u) &&
	       pair(CB_COLOR0_VIEW, ColorRegisterStride, 0u, 0u) &&
	       pair(CB_COLOR0_DCC_CONTROL, ColorRegisterStride, 0x48u, 0x48u) &&
	       pair(CB_COLOR0_DCC_BASE, ColorRegisterStride, 0u, 0u) &&
	       pair(CB_COLOR0_DCC_BASE_EXT, 1u, 0u, 0u) &&
	       pair(CB_BLEND0_CONTROL, 1u, 0x20010001u, 0x20010001u) &&
	       cx.Value(SPI_PS_INPUT_ENA) == 0x302u && cx.Value(SPI_PS_INPUT_ADDR) == 0x302u &&
	       cx.Value(SPI_PS_IN_CONTROL) == 0x8000u && cx.Value(SPI_SHADER_COL_FORMAT) == 0x14u &&
	       cx.Value(DB_SHADER_CONTROL) == 0x1010u && cx.Value(DB_DEPTH_CONTROL) == 0x00700722u &&
	       cx.Value(DB_DEPTH_SIZE_XY) == 0x059f09ffu && cx.Value(DB_Z_INFO) == 0x00000181u &&
	       cx.Value(DB_STENCIL_INFO) == 0x20000181u && cx.Value(DB_DEPTH_VIEW) == 0u &&
	       cx.Value(DB_HTILE_DATA_BASE) == 0u && cx.Value(DB_HTILE_DATA_BASE_HI) == 0u &&
	       z != 0u && z == NeoWorldMrt::Detail::Base(draw.context, DB_Z_WRITE_BASE, DB_Z_WRITE_BASE_HI);
}

// A rejected queue can identify this draw before its producers have retired.
bool CaptureHdrRect(const NeoQueue::IndirectDraw& indirect, uint64_t submission_guest_va,
                    std::span<const PriorWrite> earlier) {
	using namespace Pm4;
	const auto& draw = indirect.draw;
	constexpr auto AddressLimit = uint64_t {1} << 48u;
	if (!IsHdrRectCaptureState(draw) || (indirect.args_guest_va & 15u) != 0u ||
	    indirect.args_guest_va == 0u || indirect.args_guest_va > AddressLimit - sizeof(std::array<uint32_t, 4>)) {
		return false;
	}
	const auto gs = ShaderCopyGuestProgram(draw.gs.program_guest_va, HdrRectGsWords);
	const auto ps = ShaderCopyGuestProgram(draw.ps.program_guest_va, HdrRectPsWords);
	if (!gs || !ps || gs->hash != 0x6f9e978243267b71ull || ps->hash != 0x35062359573ec117ull ||
	    gs->words.size() != HdrRectGsWords || ps->words.size() != HdrRectPsWords ||
	    gs->scratch_size_dwords != 0u || ps->scratch_size_dwords != 0u ||
	    ps->type != Prospero::ShaderBinaryType::kPs) {
		return false;
	}
	size_t remaining = MaxFileBytes;
	DrawCapture capture(Config::GetShaderLogFolder() / "neo-hdr-rect-first" /
	                        fmt::format("{:012x}", submission_guest_va) /
	                        fmt::format("draw-{:012x}-{:04x}-before", draw.location.buffer_guest_va,
	                                    draw.location.dword_offset),
	                    remaining);
	if (!capture.IsOpen()) {
		return true;
	}
	auto& log = capture.Manifest();
	log.Printf("HDR rect before submission. Earlier recorded writes are incomplete. "
	           "Arguments and bindings are provisional until their producers retire.\n");
	const auto read = [&](std::string_view name, uint64_t address, std::span<std::byte> bytes) {
		return ReadFiveTargetInput(capture, name, address, bytes, earlier);
	};
	std::array<uint32_t, 4> args {};
	const bool have_args = read("hdr-rect-arguments-before.bin", indirect.args_guest_va,
	                            std::as_writable_bytes(std::span(args)));
	log.Printf("HDR rect arguments VA 0x%" PRIx64 " available %u words %u %u %u %u\n",
	           indirect.args_guest_va, have_args, args[0], args[1], args[2], args[3]);
	if (!capture.Write("GS_6f9e978243267b71.bin", draw.gs.program_guest_va, std::as_bytes(std::span(gs->words))) ||
	    !capture.Write("PS_35062359573ec117.bin", draw.ps.program_guest_va, std::as_bytes(std::span(ps->words)))) {
		return true;
	}
	CaptureDrawRegisters(capture, draw);

	const auto range = [&](const std::string& role, uint64_t address, uint64_t bytes, bool output = false) {
		constexpr uint64_t Limit = uint64_t {1} << 48u;
		const bool valid = address != 0u && address < Limit && bytes != 0u && bytes <= Limit - address &&
		                   bytes <= 64u * 1024u * 1024u;
		const bool mapped = valid && LibKernel::Memory::CheckGuestMemoryRange(address, bytes, output);
		log.Printf("%s VA 0x%" PRIx64 " bytes %" PRIu64 " %s %u\n", role.c_str(),
		           address, bytes, output ? "writable" : "readable", mapped);
		if (valid) {
			LogPriorWrites(log, role, address, bytes, earlier);
		}
	};
	for (const auto& [slot, pixel_bytes, expected]: {
	         std::tuple {0u, 8u, 0x1cc0000u}, std::tuple {1u, 4u, 0xf00000u}}) {
		TileSizeAlign storage {};
		const auto pitch = TileGetRenderTargetPitch(2560u, pixel_bytes);
		const auto base = NeoWorldMrt::Detail::Base(draw.context, CB_COLOR0_BASE + slot * ColorRegisterStride,
		                                     CB_COLOR0_BASE_EXT + slot);
		if (TileGetRenderTargetSize(2560u, 1440u, pitch, pixel_bytes, storage) &&
		    storage.size == expected && storage.align != 0u && base % storage.align == 0u) {
			range(slot == 0u ? "HDR rect CB0 RGBA16F" : "HDR rect CB1 R32_UINT", base, storage.size, true);
		}
	}
	TileSizeAlign z {}, s {}, metadata {};
	const auto z_base = NeoWorldMrt::Detail::Base(draw.context, DB_Z_READ_BASE, DB_Z_READ_BASE_HI);
	if (TileGetDepthSize(2560u, 1440u, Prospero::DepthFormat::kZ16, Prospero::StencilFormat::kInvalid,
	                     false, s, metadata, z) && z.align != 0u && z_base % z.align == 0u) {
		range("HDR rect D16 Z-read (Z equal, no writes, no HTILE)", z_base, z.size);
	}

	const auto shared = SharedPointUserPointer(draw, 2u);
	const auto local = SharedPointUserPointer(draw, 4u);
	const auto ps_global = UserPointer(draw, SPI_SHADER_USER_DATA_PS_0);
	std::array<uint32_t, 0x12a0u / 4u> shared_words {};
	std::array<uint32_t, 0x130u / 4u> local_words {};
	const bool have_shared = read("hdr-rect-shared-u2.bin", shared, std::as_writable_bytes(std::span(shared_words)));
	const bool have_local = read("hdr-rect-local-u4.bin", local, std::as_writable_bytes(std::span(local_words)));
	ShaderBufferResource global {};
	read("hdr-rect-ps-u0-0010-vsharp.bin", AddOffset(ps_global, 0x10u),
	     std::as_writable_bytes(std::span(global.fields)));
	if (IsPointBuffer(global)) {
		range("HDR rect PS U0+0x10 V# backing", global.Base48(), global.GetSize());
	}
	const auto texture = [&](const char* prefix, std::span<const uint32_t> words, uint64_t base, uint32_t offset) {
		const auto name = fmt::format("hdr-rect-{}-{:04x}-tsharp.bin", prefix, offset);
		const auto view = CaptureTextureDescriptor(capture, name.c_str(), base,
		                                           std::span<const uint32_t, 8>(words.data() + offset / 4u, 8u), offset);
		if (const auto storage = DescribeTextureStorage(view)) {
			range(fmt::format("{} backing", name), storage->address, storage->bytes);
		}
	};
	const auto buffer = [&](const char* name, std::span<const uint32_t> words, uint64_t base, uint32_t offset) {
		ShaderBufferResource view {};
		const auto fields = words.subspan(offset / 4u, 4u);
		std::memcpy(view.fields, fields.data(), sizeof(view));
		capture.Write(name, AddOffset(base, offset), std::as_bytes(fields));
		if (IsPointBuffer(view)) {
			range(fmt::format("{} backing", name), view.Base48(), view.GetSize());
		}
		return view;
	};
	const auto pointer = [&](const char* label, std::span<const uint32_t> words, uint32_t offset) {
		const auto lo = words[offset / 4u];
		const auto hi = words[offset / 4u + 1u];
		const auto address = hi <= 0xffffu && (lo & 3u) == 0u ? NeoPm4::DecodeAddress(lo, hi) : 0u;
		log.Printf("HDR rect %s+0x%x child VA 0x%" PRIx64 "\n", label, offset, address);
		return address;
	};
	const auto window = [&](const char* name, const ShaderBufferResource& view, uint32_t offset, std::span<std::byte> data) {
		const auto size = view.GetSize();
		if (IsPointBuffer(view) && offset <= size && data.size() <= size - offset) {
			read(name, AddOffset(view.Base48(), offset), data);
		}
	};
	if (have_shared) {
		const auto words = std::span<const uint32_t>(shared_words);
		for (uint32_t offset: {0x3e0u, 0x4c0u, 0x640u, 0x8e0u, 0xca0u, 0xcc0u, 0xf60u}) {
			texture("shared", words, shared, offset);
		}
		const auto controls = buffer("hdr-rect-shared-0180-vsharp.bin", words, shared, 0x180u);
		std::array<std::byte, 8> projection {};
		std::array<std::byte, 4> mode {};
		window("hdr-rect-shared-control-0384.bin", controls, 0x384u, projection);
		window("hdr-rect-shared-control-070c.bin", controls, 0x70cu, mode);
		pointer("shared", words, 0x1280u);
		const auto frame = pointer("shared", words, 0x1288u);
		pointer("shared", words, 0x1298u);
		std::array<std::byte, 0x20> rectangle {};
		read("hdr-rect-frame-0000.bin", frame, rectangle);
		read("hdr-rect-frame-003c.bin", AddOffset(frame, 0x3cu), mode);
	}
	if (have_local) {
		const auto words = std::span<const uint32_t>(local_words);
		for (uint32_t offset: {0x60u, 0x80u, 0xc0u}) {
			texture("local", words, local, offset);
		}
		const auto controls = buffer("hdr-rect-local-0040-vsharp.bin", words, local, 0x40u);
		std::array<std::byte, 0x20> inputs {};
		std::array<std::byte, 4> mode {};
		std::array<std::byte, 0x10> params {};
		window("hdr-rect-local-control-0010.bin", controls, 0x10u, inputs);
		window("hdr-rect-local-control-0030.bin", controls, 0x30u, mode);
		window("hdr-rect-local-control-0044.bin", controls, 0x44u, params);
		pointer("local", words, 0x120u);
		pointer("local", words, 0x128u);
	}
	log.Printf("Shader-indexed descendants and all image backing are outside this first snapshot.\n");
	return true;
}

} // namespace

bool IsNeoRg32InstancedStripCapture(const NeoGraphics::FirstDraw& draw) {
	if (!IsRg32InstancedStripCaptureState(draw)) {
		return false;
	}
	const auto gs = ShaderCopyGuestProgram(draw.gs.program_guest_va, Rg32StripGeometryWords);
	const auto ps = ShaderCopyGuestProgram(draw.ps.program_guest_va, Rg32StripPixelWords);
	return gs && ps && gs->hash == Rg32StripGeometryHash && ps->hash == Rg32StripPixelHash &&
	       gs->words.size() == Rg32StripGeometryWords && ps->words.size() == Rg32StripPixelWords &&
	       gs->type == Prospero::ShaderBinaryType::kGs && ps->type == Prospero::ShaderBinaryType::kPs &&
	       gs->scratch_size_dwords == 0u && ps->scratch_size_dwords == 0u;
}

static void CaptureNeoDraws(const NeoQueue::Plan& plan, uint64_t submission_guest_va,
                            const NeoPm4::PacketLocation* rejected_draw,
                            const std::array<uint32_t, 4>* ordered_args, bool rg32_candidate = false) {
	if (!Config::GraphicsDebugDumpEnabled()) {
		return;
	}
	const auto folder = Config::GetShaderLogFolder() /
	                    (rg32_candidate ? "neo-rg32-strip-candidate" :
	                     ordered_args ? "neo-rejected-ordered-point" : "neo-rejected-queue") /
	                    fmt::format("{:012x}", submission_guest_va);
	size_t first = 0;
	if (rejected_draw != nullptr) {
		size_t ordinal = 0;
		for (const auto& operation: plan.operations) {
			if (!std::holds_alternative<NeoGraphics::FirstDraw>(operation.value) &&
			    !std::holds_alternative<NeoQueue::IndirectDraw>(operation.value)) {
				continue;
			}
			if (operation.location.buffer_guest_va == rejected_draw->buffer_guest_va &&
			    operation.location.dword_offset == rejected_draw->dword_offset) {
				first = ordinal;
				break;
			}
			++ordinal;
		}
	}
	size_t remaining = MaxQueueBytes;
	TextureCaptureBudget vanity_budget {MaxVanityTextureQueueBytes, {}};
	TextureCaptureBudget alpha_rectangle_budget {MaxAlphaRectangleTextureQueueBytes, {}};
	TextureCaptureBudget navigation_budget {MaxNavigationTextureQueueBytes, {}};
	TextureCaptureBudget five_target_budget {MaxFiveTargetTextureQueueBytes, {}};
	TextureCaptureBudget tile_list_color_budget {MaxTileListColorCaptureBytes, {}};
	TextureCaptureBudget tile_list_stencil_budget {MaxTileListStencilCaptureBytes, {}};
	size_t index     = 0;
	size_t captured  = 0;
	QueuedWorldCaptureSet captured_layered_inputs {};
	bool captured_hdr_rect = false;
	bool captured_rg32_strip = false;
	std::array<bool, 2> captured_post_depth_atlas {};
	std::array<bool, 2> captured_short_mesh {};
	bool captured_175d_world = false;
	bool captured_a209_world = false;
	std::vector<std::pair<NeoLutResources::Range, NeoPm4::PacketLocation>> dcc_writes;
	std::vector<PriorWrite> prior_writes;
	for (const auto& operation: plan.operations) {
		if (captured == MaxDraws &&
		    (ordered_args || std::ranges::all_of(captured_layered_inputs, [](bool found) { return found; }))) {
			break;
		}
		if (const auto* compute = std::get_if<NeoQueue::DirectCompute>(&operation.value);
		    compute != nullptr && compute->program_guest_va &&
		    compute->launch.initiator == NeoDccResources::Initiator) {
			if (const auto initialize = NeoDccResources::Decode(*compute)) {
				const auto program =
				    ShaderCopyGuestProgram(*compute->program_guest_va, NeoDccResources::ShaderDwords);
				if (program && program->hash == NeoDccResources::ShaderHash) {
					if (captured < MaxDraws) {
						dcc_writes.emplace_back(initialize->destination, operation.location);
					}
					prior_writes.push_back({initialize->destination, operation.location});
				}
			}
		}
		if (const auto* copy = std::get_if<NeoQueue::DmaCopy>(&operation.value)) {
			prior_writes.push_back({{copy->destination, copy->bytes}, operation.location});
		}
		const auto* indirect = std::get_if<NeoQueue::IndirectDraw>(&operation.value);
		const auto* draw = indirect ? &indirect->draw : std::get_if<NeoGraphics::FirstDraw>(&operation.value);
		if (draw == nullptr) {
			continue;
		}
		const auto prior_count = prior_writes.size();
		const bool rg32_strip_raster = !indirect && IsRg32InstancedStripCaptureState(*draw);
		const auto& color = draw->color0;
		const bool alpha_mask = color.info == 0x9804u && color.width == 3840u && color.height == 2160u;
		const bool rgb10_compressed = color.info == 0x10008024u && color.dcc_control == 0x00180028u;
		const bool rgb10_uncompressed = color.info == 0x8024u && color.dcc_control == 0x48u &&
		                               NeoWorldMrt::Detail::Base(draw->context, Pm4::CB_COLOR0_DCC_BASE,
		                                                        Pm4::CB_COLOR0_DCC_BASE_EXT) == 0u;
		const bool rgb10 = (rgb10_compressed || rgb10_uncompressed) && color.width == NeoWorldMrt::Width &&
		                   color.height == NeoWorldMrt::Height && color.attrib == 0u &&
		                   color.attrib2 == 0x027fc59fu &&
		                   draw->context.Value(Pm4::CB_COLOR0_VIEW) == 0u;
		const auto bytes_per_pixel = alpha_mask ? 1u : rg32_strip_raster ? 8u : 4u;
		TileSizeAlign color_size {};
		if (color.base_guest_va != 0 && color.write_mask != 0 && color.attrib3 == 0x4dc6c000u &&
		    (alpha_mask || rgb10 || rg32_strip_raster || color.info == 0x8028u || color.info == 0x10008028u) &&
		    TileGetRenderTargetSize(color.width, color.height,
		                            TileGetRenderTargetPitch(color.width, bytes_per_pixel),
		                            bytes_per_pixel, color_size)) {
			prior_writes.push_back({{color.base_guest_va, color_size.size}, operation.location, alpha_mask});
			if ((rgb10 && rgb10_compressed) || rg32_strip_raster) {
				const auto dcc = NeoWorldMrt::Detail::Base(draw->context, Pm4::CB_COLOR0_DCC_BASE,
				                                           Pm4::CB_COLOR0_DCC_BASE_EXT);
				TileSizeAlign metadata {};
				if (dcc != 0u && TileGetDccSize(color.width, color.height, 1u, bytes_per_pixel, 1u,
				                               NeoWorldMrt::ColorTileMode, metadata)) {
					prior_writes.push_back({{dcc, metadata.size}, operation.location});
				}
			}
		}
		const auto ordinal = index++;
		if (ordinal < first) {
			continue;
		}
		const bool focused = rejected_draw &&
		                     operation.location.buffer_guest_va == rejected_draw->buffer_guest_va &&
		                     operation.location.dword_offset == rejected_draw->dword_offset;
		if (rg32_candidate && !focused) {
			break;
		}
		const auto earlier = std::span(prior_writes).first(prior_count);
		if (indirect && !ordered_args && !captured_hdr_rect) {
			captured_hdr_rect = CaptureHdrRect(*indirect, submission_guest_va, earlier);
		}
		if (indirect && !ordered_args) {
			CaptureQueuedWorldResources(*indirect, operation.location, submission_guest_va, focused, earlier,
			                            captured_layered_inputs);
		}
		if (captured == MaxDraws) {
			continue;
		}
		++captured;
		DrawCapture capture(folder / fmt::format("draw-{:02d}-{:012x}-{:04x}", ordinal,
		                                         operation.location.buffer_guest_va,
		                                         operation.location.dword_offset),
		                    remaining);
		if (!capture.IsOpen()) {
			continue;
		}
		auto& manifest = capture.Manifest();
		manifest.Printf("submission 0x%" PRIx64 " buffer 0x%" PRIx64
		                " dword 0x%zx vertices %u instances %u "
		                "primitive 0x%x initiator 0x%x stages 0x%x\n"
		                "CB0 0x%" PRIx64 " %ux%u info 0x%08x attrib 0x%08x attrib2 0x%08x "
		                "attrib3 0x%08x dcc 0x%08x mask 0x%x\n",
		                submission_guest_va, operation.location.buffer_guest_va,
		                operation.location.dword_offset, draw->vertex_count, draw->instance_count,
		                draw->primitive_type, draw->initiator, draw->shader_stages,
		                draw->color0.base_guest_va, draw->color0.width, draw->color0.height,
		                draw->color0.info, draw->color0.attrib, draw->color0.attrib2,
		                draw->color0.attrib3, draw->color0.dcc_control, draw->color0.write_mask);
		std::vector<uint32_t> u32_indices;
		if (draw->indices) {
			const auto& indices = *draw->indices;
			manifest.Printf("U%u index data 0x%" PRIx64 " count %u capacity %u\n",
			                unsigned {indices.element_bytes} * 8u, indices.guest_va,
			                draw->vertex_count, indices.capacity);
			if (indices.element_bytes == sizeof(uint32_t) &&
			    draw->vertex_count <= MaxFileBytes / sizeof(uint32_t)) {
				u32_indices.resize(draw->vertex_count);
				if (!ReadFiveTargetInput(capture, "u32-indices.bin", indices.guest_va,
				                        std::as_writable_bytes(std::span(u32_indices)), earlier)) {
					u32_indices.clear();
				}
			}
		}
		std::optional<std::array<uint32_t, 4>> observed_args;
		if (indirect && ordered_args) {
			observed_args = *ordered_args;
			manifest.Printf("Ordered arguments vertices %u instances %u first_vertex %u first_instance %u\n",
			                (*ordered_args)[0], (*ordered_args)[1], (*ordered_args)[2], (*ordered_args)[3]);
			capture.Write("indirect-draw-arguments-ordered.bin", indirect->args_guest_va,
			              std::as_bytes(std::span(*ordered_args)));
		} else if (indirect) {
			std::array<uint32_t, 4> args {};
			manifest.Printf("Indirect draw arguments VA 0x%" PRIx64
			                ". Static vertex and instance counts above are placeholders.\n",
			                indirect->args_guest_va);
			LogPriorWrites(manifest, "indirect arguments", indirect->args_guest_va, sizeof(args),
			               earlier);
			if (capture.Read("indirect-draw-arguments-before.bin", indirect->args_guest_va,
			                 std::as_writable_bytes(std::span(args)))) {
				observed_args = args;
				manifest.Printf("Pre-submission arguments vertices %u instances %u first_vertex %u first_instance %u\n",
				                args[0], args[1], args[2], args[3]);
			}
			for (const auto& [stage, user_data]: {std::pair {"gs", Pm4::SPI_SHADER_USER_DATA_GS_0},
			                                       std::pair {"ps", Pm4::SPI_SHADER_USER_DATA_PS_0}}) {
				for (uint32_t slot = 0; slot < 8u; slot += 2u) {
					const auto root = UserPointer(*draw, user_data + slot);
					if (root != 0 && (root & 7u) == 0) {
						capture.ReadRange(fmt::format("indirect-{}-u{}-before.bin", stage, slot), root, 128u);
					}
				}
			}
			CaptureStencilPointTargets(capture, *draw, earlier);
		}
		const bool depth_rectangles = draw->primitive_type == 7u && draw->vertex_count == 6u &&
		                              draw->context.Value(Pm4::DB_DEPTH_SIZE_XY) == 0x059f09ffu;
		if (depth_rectangles) {
			CaptureStencilPointTargets(capture, *draw, earlier);
		}
		const bool dither_raster = !indirect && IsFiveTargetDitherCapture(*draw);
		const bool de3f_raster = !indirect && IsDe3fAtlasCaptureState(*draw);
		const bool gs8661_raster = indirect && observed_args == std::array {1u, 1u, 0u, 0u} &&
		                           IsGs8661WorldCaptureState(*draw);
		const bool gs175d_raster = indirect && observed_args &&
		    (*observed_args)[0] > 0u && (*observed_args)[0] <= 128u &&
		    *observed_args == std::array {(*observed_args)[0], 1u, 0u, 0u} &&
		    draw->gs.rsrc1 == 0x022c0320u && draw->gs.rsrc2 == 0x00090018u &&
		    draw->ps.rsrc1 == 0x022c028bu && draw->ps.rsrc2 == 0x18u &&
		    draw->shader.Value(Pm4::SPI_SHADER_USER_DATA_GS_0 + 10u) == 0u &&
		    HasWorldDepthCaptureState(*draw, false, false, 7u, 0xcu, true);
		const bool a209_folded_raster = indirect && ordered_args && *ordered_args == A209FoldedArguments &&
		                                IsA209FoldedCaptureState(*draw);
		const bool a209_raster = a209_folded_raster ||
		    (indirect && observed_args && (*observed_args)[0] > 0u && (*observed_args)[0] <= 32u &&
		    *observed_args == std::array {(*observed_args)[0], 1u, 0u, 0u} &&
		    draw->gs.rsrc1 == 0x022c031eu && draw->gs.rsrc2 == 0x00090018u &&
		    draw->ps.rsrc1 == 0x022c028bu && draw->ps.rsrc2 == 0x18u &&
		    (draw->shader.Value(Pm4::SPI_SHADER_USER_DATA_GS_0 + 10u).value_or(0u) & A209ModeMask) ==
		        A209CompactMode && HasWorldDepthCaptureState(*draw, false, false, 7u, 0xcu, true));
		const bool gs_a57e_raster = indirect && observed_args && (!ordered_args || focused) &&
		                            (*observed_args)[0] > 0u && (*observed_args)[0] <= 128u &&
		                            *observed_args == std::array {(*observed_args)[0], 1u, 0u, 0u} &&
		                            IsGsA57eWorldCaptureState(*draw);
		const bool c586_raster = !indirect && IsC586DisplayCaptureState(*draw);
		const bool display_noise_raster = !indirect && rgb10 && !draw->indices && draw->vertex_count == 3u &&
		    draw->instance_count == 1u && draw->shader_stages == 0x02002000u && draw->primitive_type == 6u &&
		    draw->location.header == 0xc0012d00u && draw->initiator == 2u &&
		    draw->gs.rsrc1 == 0x622c0082u && draw->gs.rsrc2 == 0x00030010u &&
		    draw->ps.rsrc1 == 0x022c02c5u && draw->ps.rsrc2 == 0x00000008u;
		const bool display_rgb10_raster = !indirect && rgb10 && !draw->indices && draw->vertex_count == 3u &&
		    draw->instance_count == 1u && draw->shader_stages == 0x02002000u && draw->primitive_type == 4u &&
		    draw->location.header == 0xc0012d00u && draw->initiator == 2u &&
		    draw->gs.rsrc1 == 0x622c0042u && draw->gs.rsrc2 == 0x00030000u &&
		    draw->ps.rsrc1 == 0x022c0080u && draw->ps.rsrc2 == 4u &&
		    draw->context.Value(Pm4::SPI_PS_INPUT_ENA) == 2u && draw->context.Value(Pm4::SPI_PS_INPUT_ADDR) == 2u &&
		    draw->context.Value(Pm4::CB_BLEND0_CONTROL) == 0x65040504u;
		const bool tile_list_color_raster = !indirect && IsTileListColorCaptureState(*draw);
		const bool tile_list_stencil_raster = !indirect && IsTileListStencilCaptureState(*draw);
		const bool short_mesh_raster = !indirect && IsShortStencilPointCaptureState(*draw);
		const auto palette_pair = !indirect ? GetDirectWorldPalettePair(*draw) : std::nullopt;
		const bool legacy_palette = palette_pair == DirectWorldPalettePair::Legacy;
		const bool ordinary_palette = palette_pair == DirectWorldPalettePair::Ordinary;
		const bool palette_color_raster = !indirect && NeoWorldMrt::PaletteColorDiagnosticRaster(*draw);
		const auto* skinned_atlas_profile = indirect ? nullptr : GetSkinnedDepthAtlasCapture(*draw);
		const bool extended_user_atlas_raster = !indirect && IsDepthAtlasExtendedUserCapture(*draw);
		constexpr size_t MaxShaderWords = MaxFileBytes / sizeof(uint32_t);
		const auto gs_words = skinned_atlas_profile ? skinned_atlas_profile->geometry_words :
		                      extended_user_atlas_raster ? 300u :
		                      rg32_strip_raster ? Rg32StripGeometryWords : c586_raster ? 32u : display_noise_raster ? 92u :
		                      display_rgb10_raster ? 44u : tile_list_color_raster ? 64u :
		                      tile_list_stencil_raster ? 148u :
		                      de3f_raster ? 60u : gs8661_raster ? 1076u : gs175d_raster ? 6848u :
		                      a209_raster ? 6464u : gs_a57e_raster ? 1028u :
		                      short_mesh_raster ? 396u : dither_raster ? 676u :
		                      palette_color_raster ? NeoWorldMrt::PaletteColorDiagnosticGsWords :
		                      legacy_palette ? 1056u : ordinary_palette ? 1020u : 0u;
		const auto ps_words = (skinned_atlas_profile || extended_user_atlas_raster) ? 12u : rg32_strip_raster ? Rg32StripPixelWords :
		                      c586_raster ? 176u : display_noise_raster ? 1304u :
		                      tile_list_color_raster || tile_list_stencil_raster ? 72u :
		                      de3f_raster ? 1032u : gs8661_raster ? 1648u :
		                      (gs175d_raster || a209_raster) ? 1328u : gs_a57e_raster ? 1360u : dither_raster ? 428u :
		                      palette_color_raster ? NeoWorldMrt::PaletteColorDiagnosticPsWords :
		                      short_mesh_raster ? 772u : legacy_palette ? 1304u : ordinary_palette ? 1084u : 0u;
		const bool exact_stage_types = rg32_strip_raster || c586_raster || display_noise_raster || display_rgb10_raster ||
		                               tile_list_color_raster || tile_list_stencil_raster ||
		                               de3f_raster || gs8661_raster || gs175d_raster || a209_raster ||
		                               gs_a57e_raster || short_mesh_raster || palette_color_raster;
		const auto gs = capture.Shader("GS", draw->gs, MaxShaderWords, gs_words,
		                               exact_stage_types ? std::optional {Prospero::ShaderBinaryType::kGs} : std::nullopt);
		const auto ps = capture.Shader("PS", draw->ps, MaxShaderWords, ps_words,
		                               exact_stage_types ? std::optional {Prospero::ShaderBinaryType::kPs} : std::nullopt);
		const auto post_depth_atlas = indirect ? std::nullopt : GetPostDepthAtlasDraw(*draw, gs, ps);
		const bool capture_post_depth_atlas =
		    post_depth_atlas && ps != 0u && !captured_post_depth_atlas[static_cast<size_t>(*post_depth_atlas)];
		const bool short_mesh = short_mesh_raster && gs == ShortStencilPointGeometry && ps == StencilPointPixel;
		const bool c586_display = c586_raster && gs == OffscreenColorGeometry && ps == DisplayColorPixel;
		const bool display_noise = display_noise_raster && gs == 0xf1949c1284eec58eull && ps == 0x1019e2df30b393bfull;
		const bool display_rgb10 = display_rgb10_raster && gs == 0x7a7b928520de2dc0ull && ps != 0u;
		const bool de3f_atlas = de3f_raster && gs == 0x12a47bd513e9932full && ps == 0xde3f3ad9629f68f7ull;
		const bool gs8661_world = gs8661_raster && gs == 0x86618a546f645475ull && ps == 0xcb5ace660c8d3551ull;
		const bool gs_a57e_world = gs_a57e_raster && gs == 0xa57e18cf8a3f7c71ull && ps == 0x92aefc443e2779dcull;
		const bool tile_list_color = tile_list_color_raster && gs == 0x4e9f8323600cad59ull && ps == TileListColorPixel;
		const bool tile_list_stencil = tile_list_stencil_raster && gs == NeoDrawResources::RectangleGeometry &&
		                              ps == TileListColorPixel;
		const bool skinned_atlas = skinned_atlas_profile && gs == skinned_atlas_profile->geometry_hash &&
		                           ps == DepthAtlasPixel;
		const bool ffr_indexed = IsFfrIndexedCapture(*draw, gs, ps);
		const bool five_target_dither = dither_raster && gs == 0x49e1b519f6ff887aull && ps == 0x86bc2dce584d519aull;
		const bool direct_palette = (legacy_palette && gs == 0xaf1ac0519108175aull && ps == 0x317a8fb83ac12c49ull) ||
		                            (ordinary_palette && gs == 0xd65a192156e8f454ull && ps == 0x8403aafa7d30950dull);
		const bool palette_raster = direct_palette && HasWorldDepthCaptureState(*draw);
		const bool palette_color = palette_color_raster && gs == NeoWorldMrt::PaletteColorDiagnosticGsHash &&
		                           ps == NeoWorldMrt::PaletteColorDiagnosticPsHash;
		const bool five_target_depth = (!indirect && IsFiveTargetDepthCapture(*draw)) || palette_raster || palette_color;
		const bool depth_atlas_extended_user = extended_user_atlas_raster &&
		                                       gs == DepthAtlasExtendedUserGeometry && ps == DepthAtlasPixel;
		const bool depth_atlas_points = depth_atlas_extended_user ||
		    (!indirect && !draw->indices && gs == DepthAtlasGeometry &&
		     ps == DepthAtlasPixel && draw->primitive_type == 1u && draw->color0.write_mask == 0u);
		const auto skin_pixel = gs == DirectSkinnedPointGeometry ? NeoDrawResources::GetDepthPointPixel(*draw)
		                                                       : std::nullopt;
		const bool direct_skin_count = (draw->vertex_count >= 1u && draw->vertex_count <= 4u) ||
		                               ((draw->vertex_count == 34u || draw->vertex_count == 68u) &&
		                                ps == NeoDrawResources::Procedural64Pixel);
		const bool direct_skinned_points =
		    !indirect && !draw->indices && gs == DirectSkinnedPointGeometry &&
		    skin_pixel && skin_pixel->hash == ps &&
		    ((ps == NeoDrawResources::RectanglePixel && draw->color0.width == 2560u && draw->color0.height == 1440u) ||
		     (ps == NeoDrawResources::Procedural64Pixel && draw->context.Value(Pm4::DB_DEPTH_SIZE_XY) == 0x059f09ffu)) &&
		    draw->primitive_type == 1u && draw->initiator == 2u &&
		    direct_skin_count && draw->instance_count == 1u &&
		    draw->shader_stages == 0x82030u &&
		    draw->gs.rsrc1 == 0x022c0188u && draw->gs.rsrc2 == 0x00090014u &&
		    draw->color0.write_mask == 0u;
		if (indirect) {
			CaptureIndirectPointResources(capture, *draw, gs, ps,
			                              earlier, ordered_args);
			if (gs8661_world) {
				manifest.Printf("8661 rigid grouped point snapshot. Raw tag and any compact bytes require separate ordered ACE proof.\n");
				CaptureStandaloneWorldResources(capture, *draw, earlier, five_target_budget, 1u,
				                                StandaloneWorldCaptureProfile::Gs8661);
			}
			if (!captured_175d_world && gs175d_raster && gs == 0x175d1d82bd71f700ull &&
			    ps == 0x3da56407cfe8f9edull) {
				captured_175d_world = true;
				TextureCaptureBudget textures {64u * 1024u * 1024u, {}};
				CaptureDrawRegisters(capture, *draw);
				CaptureMrtResources(capture, *draw, earlier, false);
				CaptureWindWorldPixelInputs(capture, *draw, earlier, textures, Gs175dPixel);
				CaptureWorld175dGeometry(capture, *draw, (*observed_args)[0], earlier, textures);
			}
			if (!captured_a209_world && a209_raster && gs == 0xa20914d0686c38dcull &&
			    ps == 0x99f7026a7df7abd0ull) {
				captured_a209_world = true;
				manifest.Printf("A209/99F7 indexed input snapshots. Match compact tag and words to the released ACE writers.\n");
				TextureCaptureBudget textures {64u * 1024u * 1024u, {}};
				CaptureDrawRegisters(capture, *draw);
				CaptureMrtResources(capture, *draw, earlier, false);
				CaptureWindWorldPixelInputs(capture, *draw, earlier, textures, GsA209Pixel);
				CaptureWorld175dGeometry(capture, *draw, (*observed_args)[0], earlier, textures, true);
			}
			if (gs_a57e_world) {
				manifest.Printf("A57E/92AE selector-zero inputs. The original shader bypasses the arena tag and compact list.\n");
				CaptureMrtResources(capture, *draw, earlier, false);
				CaptureStandaloneWorldResources(capture, *draw, earlier, five_target_budget, (*observed_args)[0],
				                                StandaloneWorldCaptureProfile::GsA57e);
			}
			if (observed_args == std::array {1u, 1u, 0u, 0u} &&
			    gs == NeoDrawResources::AceIndexedWorldGeometry && ps == NeoDrawResources::AceIndexedWorldPixel) {
				CaptureAceIndexedWorldResources(capture, *draw, earlier, five_target_budget);
			}
			if (observed_args && gs == 0x5aaf5cf5e16f6934ull && ps == 0x0d45b16f35449e9bull) {
				CaptureAceCompactWorldResources(capture, *draw, *observed_args, earlier, five_target_budget);
			}
			if (observed_args && gs == 0x9546ad488408e01cull && ps == 0x212022b8c78b0dc5ull &&
			    draw->gs.rsrc1 == 0x022c02cbu && draw->gs.rsrc2 == 0x00090018u &&
			    draw->ps.rsrc1 == 0x022c0145u && draw->ps.rsrc2 == 0x14u &&
			    draw->context.Value(Pm4::SPI_PS_INPUT_ENA) == 0x2b02u &&
			    draw->context.Value(Pm4::SPI_PS_INPUT_ADDR) == 0x2b02u) {
				CaptureAceCompactWorldResources(capture, *draw, *observed_args, earlier, five_target_budget, true);
			}
			if (observed_args && gs == 0x93f3a1fc288233c7ull && ps == 0xfdc835978ea01752ull) {
				CaptureAceAtlasWorldResources(capture, *draw, *observed_args, earlier, five_target_budget);
			}
			if (observed_args && ps == 0xc94d23590f617e78ull &&
			    (gs == 0xdd03ce254dd9c43aull || gs == 0x907ec100ee2e4543ull)) {
				CaptureAceGroupedWorldResources(capture, *draw, *observed_args, gs == 0xdd03ce254dd9c43aull,
				                                earlier, five_target_budget);
			}
		} else if (direct_skinned_points) {
			CaptureStencilPointTargets(capture, *draw, earlier);
			CaptureDirectSkinnedPointResources(capture, *draw, earlier);
		} else if (depth_atlas_points) {
			CaptureDepthAtlasPointResources(capture, *draw, depth_atlas_extended_user ? 8u : 6u, earlier);
		} else if (skinned_atlas) {
			CaptureSkinnedDepthAtlasResources(capture, *draw, *skinned_atlas_profile, earlier);
		}
		if (indirect || focused || ffr_indexed || depth_rectangles || direct_skinned_points || depth_atlas_points ||
		    skinned_atlas || alpha_mask || c586_display || display_noise || display_rgb10 || de3f_atlas ||
		    tile_list_color || tile_list_stencil ||
		    five_target_depth || five_target_dither || direct_palette || short_mesh ||
		    rg32_strip_raster || capture_post_depth_atlas || IsOffscreenColorCapture(*draw, gs, ps) ||
		    (draw->indices && (IndexedVanityKind(gs, ps) || NavigationTextureCount(gs, ps) != 0)) ||
		    (gs == NeoDrawResources::RectangleGeometry && ps == NeoDrawResources::AlphaTextureRectanglePixel)) {
			CaptureDrawRegisters(capture, *draw);
		}
		if (capture_post_depth_atlas) {
			captured_post_depth_atlas[static_cast<size_t>(*post_depth_atlas)] = true;
			CapturePostDepthAtlasDraw(capture, *draw, *post_depth_atlas, earlier);
		}
		const auto dcc_lo      = draw->context.Value(Pm4::CB_COLOR0_DCC_BASE).value_or(0);
		const auto dcc_hi      = draw->context.Value(Pm4::CB_COLOR0_DCC_BASE_EXT).value_or(0);
		const auto dcc_address = (uint64_t {dcc_lo} << 8u) | (uint64_t {dcc_hi & 0xffu} << 40u);
		const auto dcc_enabled = KYTY_PM4_GET(draw->color0.info, CB_COLOR0_INFO, DCC_ENABLE);
		if (dcc_enabled || dcc_address != 0) {
			manifest.Printf("CB0 DCC enabled %u base 0x%" PRIx64 " raw base 0x%08x/0x%08x\n",
			                dcc_enabled, dcc_address, dcc_lo, dcc_hi);
			for (const auto& [range, writer]: dcc_writes) {
				if (dcc_address >= range.address && dcc_address - range.address < range.bytes) {
					manifest.Printf("CB0 DCC metadata base is inside earlier planned DCC init "
					                "at 0x%" PRIx64 "+DWORD 0x%zx covering 0x%" PRIx64 "+%" PRIu64
					                ". Rejected plan did not execute this write.\n",
					                writer.buffer_guest_va, writer.dword_offset, range.address,
					                range.bytes);
				}
			}
		}
		for (const auto& [name, first]: {std::pair {"GS", Pm4::SPI_SHADER_USER_DATA_GS_0},
		                                 std::pair {"PS", Pm4::SPI_SHADER_USER_DATA_PS_0}}) {
			for (uint32_t user = 0; user < 16u; ++user) {
				if (const auto value = draw->shader.Value(first + user)) {
					manifest.Printf("%s user+%u 0x%08x\n", name, user, *value);
				}
			}
		}
		if (direct_palette && !palette_raster) {
			manifest.Printf("Direct world palette draw differs from the measured five-target raster state\n");
		}
		if (ffr_indexed) {
			CaptureFfrIndexedInputs(capture, *draw, u32_indices, earlier);
		} else if (rg32_strip_raster) {
			if (gs != Rg32StripGeometryHash || ps != Rg32StripPixelHash) {
				manifest.Printf("RG32 strip differs from the archived candidate pair; only programs and raster were captured\n");
			} else if (!captured_rg32_strip) {
				captured_rg32_strip = true;
				CaptureRg32InstancedStripInputs(capture, *draw, earlier);
				CaptureRg32InstancedStripAttachments(
				    capture, *draw, std::span(plan.operations).first(&operation - plan.operations.data()));
			}
		} else if (c586_display) {
			CaptureC586DisplayInputs(capture, *draw, earlier, alpha_rectangle_budget);
		} else if (display_noise) {
			CaptureDisplayNoise(capture, *draw, earlier, alpha_rectangle_budget);
		} else if (display_rgb10) {
			std::array<std::byte, 0x20> root {};
			ReadFiveTargetInput(capture, "display-rgb10-ps-root-before.bin",
			                    UserPointer(*draw, Pm4::SPI_SHADER_USER_DATA_PS_0), root, earlier);
		} else if (de3f_atlas) {
			CaptureDe3fAtlasInputs(capture, *draw, earlier, five_target_budget);
		} else if (tile_list_color) {
			CaptureTileListColorInputs(capture, *draw, earlier, tile_list_color_budget);
		} else if (tile_list_stencil) {
			CaptureTileListStencilInputs(capture, *draw, earlier, tile_list_stencil_budget);
		} else if (short_mesh) {
			auto& captured_pass = captured_short_mesh[draw->color0.write_mask != 0u];
			if (!captured_pass) {
				captured_pass = true;
				CaptureShortStencilPointInputs(capture, *draw, earlier);
			}
		} else if (five_target_depth) {
			CaptureFiveTargetDepthResources(capture, *draw, gs, ps, earlier, five_target_budget, {},
			                                palette_raster || palette_color);
		} else if (five_target_dither) {
			CaptureFiveTargetDitherResources(capture, *draw, earlier, five_target_budget);
		} else {
			CaptureResources(capture, *draw, gs, ps, earlier, vanity_budget, alpha_rectangle_budget, navigation_budget);
		}
	}
	if (Config::NeoVerboseEnabled()) {
		std::fprintf(stderr, "Neo guest inspected %zu queued draws (%zu bytes of debug snapshots)\n",
		             captured, MaxQueueBytes - remaining +
		                           MaxVanityTextureQueueBytes - vanity_budget.remaining +
		                           MaxAlphaRectangleTextureQueueBytes - alpha_rectangle_budget.remaining +
		                           MaxNavigationTextureQueueBytes - navigation_budget.remaining +
		                           MaxFiveTargetTextureQueueBytes - five_target_budget.remaining +
		                           MaxTileListColorCaptureBytes - tile_list_color_budget.remaining +
		                           MaxTileListStencilCaptureBytes - tile_list_stencil_budget.remaining);
	}
}

void CaptureNeoRg32InstancedStripCandidate(const NeoQueue::Plan& plan, uint64_t submission_guest_va,
                                          const NeoPm4::PacketLocation& location) {
	CaptureNeoDraws(plan, submission_guest_va, &location, nullptr, true);
}

void CaptureRejectedNeoDraws(const NeoQueue::Plan& plan, uint64_t submission_guest_va,
                             const NeoPm4::PacketLocation* rejected_draw) {
	CaptureNeoDraws(plan, submission_guest_va, rejected_draw, nullptr);
	if (plan.rejected_indexed_draw) {
		CaptureRejectedNeoIndexedDraw(*plan.rejected_indexed_draw, submission_guest_va);
	}
	if (rejected_draw) {
		for (const auto& operation : plan.operations) {
			if (operation.location.buffer_guest_va == rejected_draw->buffer_guest_va &&
			    operation.location.dword_offset == rejected_draw->dword_offset) {
				if (const auto* indexed = std::get_if<NeoQueue::IndexedIndirectDraw>(&operation.value)) {
					CaptureRejectedNeoIndexedDraw(*indexed, submission_guest_va);
				}
				break;
			}
		}
	}
}

void CaptureRejectedNeoIndexedDraw(const NeoQueue::IndexedIndirectDraw& indexed, uint64_t submission_guest_va,
                                   const Pm4::DrawIndexedIndirectCommand* ordered_args) {
	if (!Config::GraphicsDebugDumpEnabled()) {
		return;
	}
	const auto& draw = indexed.draw;
	const auto& location = draw.location;
	const auto folder = Config::GetShaderLogFolder() / "neo-rejected-queue" /
	                    fmt::format("{:012x}", submission_guest_va) /
	                    fmt::format("indexed-indirect-{:012x}-{:04x}", location.buffer_guest_va,
	                                location.dword_offset);
	size_t budget = MaxQueueBytes;
	DrawCapture capture(folder, budget);
	if (!capture.IsOpen()) {
		return;
	}
	auto& manifest = capture.Manifest();
	if (ordered_args) {
		manifest.Printf("Indexed indirect snapshot at ordered execution. Arguments are the checked consumer values.\n");
	} else {
		manifest.Printf("Indexed indirect snapshot before execution. Pending GPU work may change arguments or indices.\n");
	}
	manifest.Printf("submission 0x%" PRIx64 " buffer 0x%" PRIx64 " dword 0x%zx header 0x%08x\n",
	                submission_guest_va, location.buffer_guest_va, location.dword_offset, location.header);
	manifest.Printf("U16 index VA 0x%" PRIx64 " capacity %u args VA 0x%" PRIx64
	                " primitive 0x%x stages 0x%x CB target mask 0x%x\n",
	                indexed.index_guest_va, indexed.index_capacity, indexed.args_guest_va,
	                draw.primitive_type, draw.shader_stages, draw.context.Value(Pm4::CB_TARGET_MASK).value_or(0u));
	CaptureDrawRegisters(capture, draw);
	const auto gs_hash = capture.Shader("GS", draw.gs, MaxFileBytes / sizeof(uint32_t), 0,
	                                    Prospero::ShaderBinaryType::kGs);
	const auto ps_hash = capture.Shader("PS", draw.ps, MaxFileBytes / sizeof(uint32_t), 0,
	                                    Prospero::ShaderBinaryType::kPs);

	Pm4::DrawIndexedIndirectCommand arguments {};
	const bool have_arguments = ordered_args
	    ? capture.Write("indexed-indirect-arguments-ordered.bin", indexed.args_guest_va,
	                    std::as_bytes(std::span(ordered_args, 1)))
	    : capture.Read("indexed-indirect-arguments-before.bin", indexed.args_guest_va,
	                   std::as_writable_bytes(std::span(&arguments, 1)));
	if (have_arguments) {
		if (ordered_args) {
			arguments = *ordered_args;
		}
		const bool within_capacity = arguments.first_index <= indexed.index_capacity &&
		                             arguments.index_count <= indexed.index_capacity - arguments.first_index;
		if (within_capacity && gs_hash != 0u && ps_hash != 0u) {
			CaptureIndexedIndirectSrtInputs(capture, draw, gs_hash, ps_hash, arguments, ordered_args != nullptr, {});
		}
		manifest.Printf("%s args index_count %u instance_count %u first_index %u"
		                " vertex_offset %d first_instance %u within retained capacity %u\n",
		                ordered_args ? "Ordered" : "Pre-execution",
		                arguments.index_count, arguments.instance_count, arguments.first_index,
		                arguments.vertex_offset, arguments.first_instance, within_capacity);
	}
	capture.ReadRange(ordered_args ? "indexed-indirect-u16-storage-at-rejection.bin"
	                               : "indexed-indirect-u16-storage-before.bin",
	                  indexed.index_guest_va, indexed.index_capacity * sizeof(uint16_t));
}

void CaptureRejectedNeoOrderedPointDraw(const NeoQueue::IndirectDraw& draw, uint64_t submission_guest_va,
                                        const std::array<uint32_t, 4>& args) {
	if (Config::GraphicsDebugDumpEnabled()) {
		const NeoQueue::Plan plan {{NeoQueue::OrderedOperation {draw.draw.location, draw}}};
		CaptureNeoDraws(plan, submission_guest_va, &draw.draw.location, &args);
	}
}

std::optional<NeoDrawResources::DepthPointPixel> NeoDrawResources::GetDepthPointPixel(
    const NeoGraphics::FirstDraw& draw) {
	if (draw.ps.rsrc1 == 0x022c0001u && draw.ps.rsrc2 == 4u) {
		return DepthPointPixel {RectanglePixel, 28u, 2u, 1u, 4u, false};
	}
	if (draw.ps.rsrc1 == 0x022c0002u && draw.ps.rsrc2 == 0u) {
		return DepthPointPixel {Procedural64Pixel, 112u, 2u, 1u, 4u, true};
	}
	if (draw.ps.rsrc1 == 0x022c01c7u && draw.ps.rsrc2 == 0xcu) {
		const auto program = ShaderCopyGuestProgram(draw.ps.program_guest_va, 956u);
		if (program && program->type == Prospero::ShaderBinaryType::kPs && program->scratch_size_dwords == 0u) {
			if (program->hash == LayeredMaterialPixel && program->words.size() == 920u) {
				return DepthPointPixel {LayeredMaterialPixel, 920u, 0x302u, 1u, 0x444u, true};
			}
			if (program->hash == 0xf2f1007c76e2654full && program->words.size() == 956u) {
				return DepthPointPixel {0xf2f1007c76e2654full, 956u, 0x302u, 1u, 0x444u, true};
			}
		}
	}
	if (draw.ps.rsrc1 == 0x022c0147u && draw.ps.rsrc2 == 0x14u) {
		return DepthPointPixel {0x4937508ca7e6a749ull, 772u, 2u, 2u, 4u, true};
	}
	return std::nullopt;
}

bool CaptureNeoCullCheckpointPointDraw(const NeoQueue::IndirectDraw& indirect, uint64_t submission_guest_va,
                                       const std::array<uint32_t, 4>& args,
                                       const NeoPm4::PacketLocation& producer,
                                       NeoQueue::SnapshotRange completed_list,
                                       std::span<const NeoQueue::SnapshotRange> intervening_writes,
                                       size_t* remaining_queue_bytes) {
	const auto& draw = indirect.draw;
	const auto& [count, instances, first_vertex, first_instance] = args;
	const auto pixel = NeoDrawResources::GetDepthPointPixel(draw);
	if (!Config::GraphicsDebugDumpEnabled() || draw.indices || draw.primitive_type != 1u ||
	    draw.initiator != 2u || draw.shader_stages != 0x82030u ||
	    !pixel ||
	    draw.color0.write_mask != 0u || draw.context.Value(Pm4::CB_SHADER_MASK) != 0u ||
	    draw.context.Value(Pm4::DB_DEPTH_CONTROL) != 0x00700767u ||
	    draw.context.Value(Pm4::DB_DEPTH_SIZE_XY) != 0x059f09ffu ||
	    draw.context.Value(Pm4::DB_Z_INFO) != 0x22900983u ||
	    draw.context.Value(Pm4::DB_STENCIL_INFO) != 0x20000181u ||
	    count == 0 || count > 1024u || instances != 1u || first_vertex != 0u || first_instance != 0u ||
	    completed_list.address == 0 || completed_list.bytes == 0) {
		return false;
	}
	const auto budget = remaining_queue_bytes ? std::min(MaxCullCheckpointPointBytes, *remaining_queue_bytes)
	                                          : MaxCullCheckpointPointBytes;
	if (budget == 0) {
		return false;
	}
	const auto folder = Config::GetShaderLogFolder() / "neo-cull-checkpoint-point" /
	                    fmt::format("{:012x}", submission_guest_va);
	size_t remaining = budget;
	const auto finish = [&](bool complete) {
		if (remaining_queue_bytes) {
			*remaining_queue_bytes -= budget - remaining;
		}
		return complete;
	};
	DrawCapture capture(folder / fmt::format("draw-{:012x}-{:04x}", draw.location.buffer_guest_va,
	                                         draw.location.dword_offset), remaining);
	if (!capture.IsOpen()) {
		return false;
	}
	auto& manifest = capture.Manifest();
	manifest.Printf("Cull checkpoint producer 0x%" PRIx64 "+DWORD 0x%zx, published list 0x%" PRIx64
	                "+%" PRIu64 "\n", producer.buffer_guest_va, producer.dword_offset,
	                completed_list.address, completed_list.bytes);
	manifest.Printf("Point draw arguments %u %u %u %u, %zu checked intervening write ranges\n",
	                count, instances, first_vertex, first_instance, intervening_writes.size());
	constexpr size_t MaxGsDwords = 4096u;
	const size_t max_ps_dwords = pixel->dwords;
	std::array<uint32_t, 4> guest_args {};
	if (OverlapsInterveningWrite(intervening_writes, indirect.args_guest_va, sizeof(guest_args)) ||
	    OverlapsInterveningWrite(intervening_writes, draw.gs.program_guest_va, MaxGsDwords * sizeof(uint32_t)) ||
	    OverlapsInterveningWrite(intervening_writes, draw.ps.program_guest_va, max_ps_dwords * sizeof(uint32_t)) ||
	    !LibKernel::Memory::TryCopyGuestMemory(indirect.args_guest_va, guest_args.data(), sizeof(guest_args)) ||
	    guest_args != args) {
		manifest.Printf("Point arguments or programs are inconsistent with the cull checkpoint\n");
		return false;
	}
	if (!capture.Write("indirect-draw-arguments-ordered.bin", indirect.args_guest_va,
	                   std::as_bytes(std::span(guest_args)))) {
		return finish(false);
	}
	CaptureDrawRegisters(capture, draw);
	const auto ps = capture.Shader("PS", draw.ps, max_ps_dwords);
	if (ps != pixel->hash) {
		manifest.Printf("Point pixel shader does not match the captured depth profile\n");
		return finish(false);
	}
	const auto gs = capture.Shader("GS", draw.gs, MaxGsDwords);
	for (const auto& [name, base, length] : {
	         std::tuple {"GS", Pm4::SPI_SHADER_USER_DATA_GS_0, 11u},
	         std::tuple {"PS", Pm4::SPI_SHADER_USER_DATA_PS_0, 2u}}) {
		for (uint32_t slot = 0; slot < length; ++slot) {
			if (const auto value = draw.shader.Value(base + slot)) {
				manifest.Printf("%s user+%u 0x%08x\n", name, slot, *value);
			}
		}
	}
	if (!IsIndirectPointGeometry(gs)) {
		manifest.Printf("Raw point draw snapshot only. Geometry resource bindings are unaudited.\n");
		return finish(false);
	}
	const CullCheckpointPointSource checkpoint {completed_list, intervening_writes};
	const auto complete = CaptureIndirectPointResources(capture, draw, gs, ps, {}, &guest_args, &checkpoint);
	manifest.Printf("Point draw resource snapshot %s\n", complete ? "complete" : "incomplete");
	return finish(complete);
}

bool IsNeoIndirectDepthAtlasCapture(const NeoQueue::IndirectDraw& indirect) {
	const auto& draw = indirect.draw;
	const auto& cx = draw.context;
	const bool ordinary = draw.gs.rsrc1 == 0x022c01c3u && draw.gs.rsrc2 == 0x00090016u;
	const bool adjusted = draw.gs.rsrc1 == 0x022c0103u && draw.gs.rsrc2 == 0x00090012u;
	const auto selector = draw.shader.Value(Pm4::SPI_SHADER_USER_DATA_GS_0 + (adjusted ? 8u : 10u)).value_or(0u);
	return draw.location.header == 0xc0032400u && !draw.indices && draw.primitive_type == 1u &&
	       draw.initiator == 2u && draw.shader_stages == 0x82030u && (ordinary || adjusted) &&
	       draw.ps.rsrc1 == 0x022c0081u && draw.ps.rsrc2 == 8u && (selector & 0xf8000000u) == 0x10000000u &&
	       draw.color0.write_mask == 0u && cx.Value(Pm4::CB_TARGET_MASK) == 0u &&
	       cx.Value(Pm4::CB_SHADER_MASK) == 0u && cx.Value(Pm4::DB_DEPTH_CONTROL) == 0x00700716u &&
	       cx.Value(Pm4::DB_DEPTH_SIZE_XY) == 0x0fff03ffu && cx.Value(Pm4::DB_Z_INFO) == 0xa2900981u &&
	       cx.Value(Pm4::DB_STENCIL_INFO) == 0x20000180u && cx.Value(Pm4::DB_DEPTH_VIEW) == 0x02000000u;
}

bool CaptureNeoIndirectDepthAtlas(const NeoQueue::IndirectDraw& indirect, uint64_t submission_guest_va,
                                 const std::array<uint32_t, 4>& args, uint64_t cull_args_guest_va,
                                 NeoQueue::SnapshotRange completed_list,
                                 std::span<const NeoQueue::SnapshotRange> intervening_writes,
                                 bool capture_attachments) {
	constexpr size_t DepthBytes = 0x800000u;
	constexpr size_t HtileBytes = 0x40000u;
	constexpr auto GsUser = Pm4::SPI_SHADER_USER_DATA_GS_0;
	constexpr auto PsUser = Pm4::SPI_SHADER_USER_DATA_PS_0;
	const auto count = args[0];
	if (!Config::GraphicsDebugDumpEnabled() || !IsNeoIndirectDepthAtlasCapture(indirect) ||
	    count == 0u || count > 1024u || args != std::array {count, 1u, 0u, 0u}) {
		return false;
	}
	const auto& draw = indirect.draw;
	const auto base = [&](uint32_t low, uint32_t high) { return NeoWorldMrt::Detail::Base(draw.context, low, high); };
	const auto depth = base(Pm4::DB_Z_READ_BASE, Pm4::DB_Z_READ_BASE_HI);
	const auto htile = base(Pm4::DB_HTILE_DATA_BASE, Pm4::DB_HTILE_DATA_BASE_HI);
	if (depth == 0u || htile == 0u || depth != base(Pm4::DB_Z_WRITE_BASE, Pm4::DB_Z_WRITE_BASE_HI) ||
	    base(Pm4::DB_STENCIL_READ_BASE, Pm4::DB_STENCIL_READ_BASE_HI) != 0u ||
	    base(Pm4::DB_STENCIL_WRITE_BASE, Pm4::DB_STENCIL_WRITE_BASE_HI) != 0u ||
	    OverlapsInterveningWrite(std::array {NeoQueue::SnapshotRange {depth, DepthBytes}}, htile, HtileBytes)) {
		return false;
	}
	const std::array attachments {NeoQueue::SnapshotRange {depth, DepthBytes},
	                              NeoQueue::SnapshotRange {htile, HtileBytes}};
	const auto input_conflicts = [&](uint64_t address, size_t bytes) {
		return OverlapsInterveningWrite(intervening_writes, address, bytes) ||
		       OverlapsInterveningWrite(attachments, address, bytes);
	};
	const bool adjusted = draw.gs.rsrc1 == 0x022c0103u;
	const auto gs_words = adjusted ? 372u : 300u;
	constexpr size_t PsWords = 72u;
	std::array<uint32_t, 4> current {};
	if (input_conflicts(indirect.args_guest_va, sizeof(current)) ||
	    input_conflicts(draw.gs.program_guest_va, gs_words * sizeof(uint32_t)) ||
	    input_conflicts(draw.ps.program_guest_va, PsWords * sizeof(uint32_t)) ||
	    !LibKernel::Memory::TryCopyGuestMemory(indirect.args_guest_va, current.data(), sizeof(current)) ||
	    current != args) {
		return false;
	}
	const auto folder = Config::GetShaderLogFolder() / "neo-ordered-depth-atlas" /
	                    fmt::format("{:012x}", submission_guest_va) /
	                    fmt::format("draw-{:012x}-{:04x}", draw.location.buffer_guest_va, draw.location.dword_offset);
	size_t remaining = 16u * 1024u * 1024u;
	DrawCapture capture(folder, remaining);
	if (!capture.IsOpen()) {
		return false;
	}
	auto& manifest = capture.Manifest();
	manifest.Printf("Retired cull args VA 0x%" PRIx64 ", published list 0x%" PRIx64 "+%" PRIu64
	                ", draw args %u %u %u %u, %zu intervening ranges\n", cull_args_guest_va,
	                completed_list.address, completed_list.bytes, args[0], args[1], args[2], args[3],
	                intervening_writes.size());
	const auto gs = capture.Shader("GS", draw.gs, gs_words, gs_words, Prospero::ShaderBinaryType::kGs);
	const auto ps = capture.Shader("PS", draw.ps, PsWords, PsWords, Prospero::ShaderBinaryType::kPs);
	if (gs != (adjusted ? 0x21a7eee04a3392b9ull : DepthAtlasExtendedUserGeometry) || ps != TileListColorPixel) {
		return false;
	}
	CaptureDrawRegisters(capture, draw);
	capture.Write("indirect-draw-arguments-ordered.bin", indirect.args_guest_va, std::as_bytes(std::span(current)));
	const auto read = [&](const char* name, uint64_t address, auto& value) {
		auto bytes = std::as_writable_bytes(std::span(value));
		return !input_conflicts(address, bytes.size()) && capture.Read(name, address, bytes);
	};
	const auto read_range = [&](const char* name, uint64_t address, size_t bytes, size_t limit) {
		return !input_conflicts(address, bytes) && capture.ReadRange(name, address, bytes, limit);
	};
	const auto global = UserPointer(draw, GsUser);
	std::array<ShaderBufferResource, 3> global_views {};
	const auto selector = *draw.shader.Value(GsUser + (adjusted ? 8u : 10u));
	const auto slot = selector & 0x3ffu;
	const auto first = ((selector >> 10u) & 0x1ffffu) * 16u;
	std::array<ShaderBufferResource, 1> list {};
	if (read("gs-global.bin", global, global_views) && IsPointBuffer(global_views[2]) &&
	    global_views[2].Stride() == sizeof(list[0]) && slot < global_views[2].NumRecords() &&
	    read("gs-list-vsharp.bin", AddOffset(global_views[2].Base48(), slot * sizeof(list[0])), list)) {
		const auto offset = uint64_t {first} * sizeof(uint32_t);
		const auto bytes = static_cast<size_t>(count) * sizeof(uint32_t);
		if (IsPointBuffer(list[0]) && list[0].Stride() == sizeof(uint32_t) && list[0].fields[3] == 0x14204u &&
		    list[0].Base48() == completed_list.address && first < list[0].NumRecords() &&
		    count <= list[0].NumRecords() - first && offset <= completed_list.bytes && bytes <= completed_list.bytes - offset) {
			read_range("gs-ordered-list.bin", list[0].Base48() + offset, bytes, MaxFileBytes);
		} else {
			manifest.Printf("The selected list range does not match the retired cull allocation\n");
		}
	}
	const auto root = UserPointer(draw, GsUser + 4u);
	std::array<ShaderBufferResource, 3> local_views {};
	if (read("gs-srt-views.bin", root, local_views)) {
		const auto& mesh = local_views[1];
		if (IsPointBuffer(mesh) && mesh.Stride() == 1u && mesh.fields[3] == 0x30005004u) {
			read_range("gs-mesh.bin", mesh.Base48(), mesh.GetSize(), MaxOrderedPointGeometryBytes);
		}
		const auto& model = local_views[2];
		if (IsPointBuffer(model) && model.GetSize() >= 64u) {
			read_range("gs-model.bin", model.Base48(), 64u, MaxFileBytes);
		}
		const auto& adjustment = local_views[0];
		if (adjusted && IsPointBuffer(adjustment) && adjustment.GetSize() >= 0x120u) {
			read_range("gs-adjustment-0110.bin", AddOffset(adjustment.Base48(), 0x110u), 16u, MaxFileBytes);
		}
	}
	std::array<uint32_t, 2> frame {};
	if (read("gs-frame-pointer.bin", AddOffset(root, 0x30u), frame)) {
		read_range("gs-frame-matrix-0160.bin", AddOffset(NeoPm4::DecodeAddress(frame[0], frame[1]), 0x160u),
		           64u, MaxFileBytes);
	}
	const auto packed = UserPointer(draw, GsUser + (adjusted ? 6u : 8u));
	read_range("gs-packed.bin", (packed << 4u) & ((uint64_t {1} << 48u) - 1u), (packed >> 44u) << 4u,
	           MaxOrderedPointGeometryBytes);
	const auto ps_root = UserPointer(draw, PsUser + 2u);
	std::array<ShaderBufferResource, 1> constants {};
	if (read("ps-constants-vsharp.bin", ps_root, constants) && IsPointBuffer(constants[0]) &&
	    constants[0].GetSize() >= 0x4cu) {
		read_range("ps-constants-0038.bin", AddOffset(constants[0].Base48(), 0x38u), 0x14u, MaxFileBytes);
	}
	if (read("ps-frame-pointer.bin", AddOffset(ps_root, 0x10u), frame)) {
		read_range("ps-frame-01a0.bin", AddOffset(NeoPm4::DecodeAddress(frame[0], frame[1]), 0x1a0u),
		           64u, MaxFileBytes);
	}
	if (capture_attachments && !OverlapsInterveningWrite(intervening_writes, depth, DepthBytes) &&
		!OverlapsInterveningWrite(intervening_writes, htile, HtileBytes)) {
		capture.ReadRange("depth-preimage.bin", depth, DepthBytes, DepthBytes);
		capture.ReadRange("htile-preimage.bin", htile, HtileBytes, HtileBytes);
	} else {
		manifest.Printf("Attachment preimage deferred until the preceding atlas draw retires\n");
	}
	return true;
}

bool CaptureNeoWorldStandaloneDraw(const NeoQueue::IndirectDraw& indirect, uint64_t submission_guest_va,
                                   const std::array<uint32_t, 4>& args,
                                   std::span<const NeoQueue::SnapshotRange> writes) {
	const auto& draw = indirect.draw;
	const auto& [points, instances, first_vertex, first_instance] = args;
	constexpr auto GsUser = Pm4::SPI_SHADER_USER_DATA_GS_0;
	constexpr auto PsUser = Pm4::SPI_SHADER_USER_DATA_PS_0;
	const bool gs9302 = draw.gs.rsrc1 == 0x022c0192u;
	const bool gs7f03 = NeoWorldMrt::IsStandaloneGs7f03(draw);
	const bool gs8661 = points == 1u && NeoWorldMrt::IsStandaloneGs8661(draw);
	const bool gs_a57e = IsGsA57eWorldCaptureState(draw);
	const bool gs6dce = IsGs6dceWorldCaptureState(draw);
	const bool atlas_pair = gs_a57e || gs6dce;
	const bool thirteen_inputs = gs7f03 || gs8661;
	const bool gs9302_point_count = points == 1u || (points == 2u && draw.shader.Value(GsUser + 10u) == 0u);
	const bool f7ca = NeoWorldMrt::IsStandaloneDither(draw) ||
	                 (points <= 16u && NeoWorldMrt::IsStandaloneDitherZeroOnly(draw));
	if (!Config::GraphicsDebugDumpEnabled() || draw.location.header != 0xc0032400u ||
	    points == 0u || points > 128u || instances != 1u || first_vertex != 0u || first_instance != 0u ||
	    (!atlas_pair && !thirteen_inputs &&
	     (gs9302 ? (!NeoWorldMrt::IsStandaloneGs9302(draw) || !gs9302_point_count) : !f7ca)) ||
	    (!atlas_pair && !HasWorldDepthCaptureState(draw, false, false, thirteen_inputs ? 13u : 7u,
	                                           thirteen_inputs ? 0x18u : 0xcu, true)) ||
	    (gs9302 &&
	     (draw.context.Value(Pm4::DB_STENCILREFMASK) != 0x01ffff40u ||
	      draw.context.Value(Pm4::DB_STENCILREFMASK_BF) != 0x01000040u ||
	      draw.context.Value(Pm4::PA_SU_SC_MODE_CNTL) != 0x0100024au ||
	      draw.context.Value(Pm4::PA_SC_AA_MASK_X0Y0_X1Y0) != UINT32_MAX ||
	      draw.context.Value(Pm4::PA_SC_AA_MASK_X0Y1_X1Y1) != UINT32_MAX))) {
		return false;
	}
	for (uint32_t index = 0; index < 8u; ++index) {
		if (draw.shader.Value(GsUser + index) != draw.shader.Value(PsUser + index)) {
			return false;
		}
	}
	const size_t GsWords = gs7f03 ? 1332u : gs8661 ? 1076u : gs_a57e ? 1028u : gs6dce ? 1300u :
	                       gs9302 ? 1260u : 996u;
	const size_t PsWords = thirteen_inputs ? 1648u : atlas_pair ? 1360u : 1104u;
	const uint64_t GsHash = gs7f03 ? 0x7f03bd977b9268c1ull : gs8661 ? 0x86618a546f645475ull :
	                        gs_a57e ? 0xa57e18cf8a3f7c71ull : gs6dce ? 0x6dce6b92854b242aull :
	                        gs9302 ? 0x930299c8a7101c4aull : 0xf7ca9a683bc6de4full;
	const uint64_t PsHash = gs7f03 ? 0x8faf70861c3f042bull : gs8661 ? 0xcb5ace660c8d3551ull :
	                        gs_a57e ? 0x92aefc443e2779dcull : gs6dce ? 0xc9577e3df494cc9aull :
	                        gs9302 ? 0x0f54194581478266ull : 0xabc57a65e30df2ffull;
	constexpr std::array<uint32_t, 7> interpolation {0u, 1u, 2u, 3u, 4u, 0x03080005u, 0x406u};
	if (!thirteen_inputs && !atlas_pair) {
		for (uint32_t index = 0; index < interpolation.size(); ++index) {
			if (draw.context.Value(Pm4::SPI_PS_INPUT_CNTL_0 + index) != interpolation[index]) {
				return false;
			}
		}
	}
	if (OverlapsInterveningWrite(writes, indirect.args_guest_va, sizeof(args)) ||
	    OverlapsInterveningWrite(writes, draw.gs.program_guest_va, GsWords * sizeof(uint32_t)) ||
	    OverlapsInterveningWrite(writes, draw.ps.program_guest_va, PsWords * sizeof(uint32_t))) {
		return false;
	}
	const auto gs = ShaderCopyGuestProgram(draw.gs.program_guest_va, GsWords);
	const auto ps = ShaderCopyGuestProgram(draw.ps.program_guest_va, PsWords);
	if (!gs || !ps || gs->hash != GsHash || ps->hash != PsHash || gs->words.size() != GsWords ||
	    ps->words.size() != PsWords || gs->scratch_size_dwords != 0u || ps->scratch_size_dwords != 0u ||
	    gs->type != Prospero::ShaderBinaryType::kGs || ps->type != Prospero::ShaderBinaryType::kPs) {
		return false;
	}
	std::vector<PriorWrite> earlier;
	earlier.reserve(writes.size());
	for (const auto& write : writes) {
		earlier.push_back({{write.address, write.bytes}, {}});
	}
	size_t remaining = 3u * 1024u * 1024u;
	TextureCaptureBudget textures {(thirteen_inputs || atlas_pair ? 64u : 32u) * 1024u * 1024u, {}};
	DrawCapture capture(Config::GetShaderLogFolder() / "neo-standalone-world" /
	                        fmt::format("{:012x}", submission_guest_va) /
	                        fmt::format("draw-{:012x}-{:04x}", draw.location.buffer_guest_va,
	                                    draw.location.dword_offset), remaining);
	if (!capture.IsOpen()) {
		return false;
	}
	auto& manifest = capture.Manifest();
	manifest.Printf("World draw argument snapshot %u %u %u %u, %zu pending write ranges checked\n",
	                points, instances, first_vertex, first_instance, writes.size());
	manifest.Printf("Standalone argument producer is unaudited.\n");
	if (gs8661) {
		manifest.Printf("8661 raw tag and any compact bytes require separate ordered ACE proof.\n");
	}
	if (atlas_pair) {
		manifest.Printf("%s selector-zero inputs. The original shader bypasses the arena tag and compact list.\n",
		                gs6dce ? "6DCE/C957" : "A57E/92AE");
	}
	manifest.Printf("GS hash %016" PRIx64 " dwords %zu scratch 0\n", GsHash, GsWords);
	manifest.Printf("PS hash %016" PRIx64 " dwords %zu scratch 0\n", PsHash, PsWords);
	if (!capture.Write("indirect-draw-arguments-snapshot.bin", indirect.args_guest_va,
	                   std::as_bytes(std::span(args))) ||
	    !capture.Write(fmt::format("GS_{:016x}.bin", GsHash), draw.gs.program_guest_va,
	                   std::as_bytes(std::span(gs->words))) ||
	    !capture.Write(fmt::format("PS_{:016x}.bin", PsHash), draw.ps.program_guest_va,
	                   std::as_bytes(std::span(ps->words)))) {
		return false;
	}
	CaptureDrawRegisters(capture, draw);
	const auto profile = gs7f03 ? StandaloneWorldCaptureProfile::Gs7f03 :
	                     gs8661 ? StandaloneWorldCaptureProfile::Gs8661 :
	                     gs_a57e ? StandaloneWorldCaptureProfile::GsA57e :
	                     gs6dce ? StandaloneWorldCaptureProfile::Gs6dce :
	                     gs9302 ? StandaloneWorldCaptureProfile::Gs9302 : StandaloneWorldCaptureProfile::F7ca;
	CaptureStandaloneWorldResources(capture, draw, earlier, textures, points, profile);
	return true;
}

bool CaptureNeoWorldIndirectDraw(const NeoQueue::IndirectDraw& indirect, uint64_t submission_guest_va,
                                 const std::array<uint32_t, 4>& args, const NeoPm4::PacketLocation& producer,
                                 NeoQueue::SnapshotRange completed_list,
                                 std::span<const NeoQueue::SnapshotRange> intervening_writes,
                                 size_t* remaining_queue_bytes) {
	const auto& draw = indirect.draw;
	const auto& [count, instances, first_vertex, first_instance] = args;
	constexpr uint64_t AddressLimit = uint64_t {1} << 48u;
	const bool first_profile = draw.gs.rsrc1 == 0x022c02c8u && draw.ps.rsrc1 == 0x022c0209u;
	const bool second_profile = draw.gs.rsrc1 == 0x022c02c9u && draw.ps.rsrc1 == 0x022c0208u;
	const bool six_targets = draw.context.Value(Pm4::CB_TARGET_MASK) == 0x00f3ffffu;
	const bool ps81d2 = !six_targets && draw.gs.rsrc1 == 0x022c02c8u && draw.ps.rsrc1 == 0x022c0208u;
	const bool ps_e27b = !six_targets && draw.gs.rsrc1 == 0x022c02c8u && draw.ps.rsrc1 == 0x022c0289u;
	const bool gs3e75 = !six_targets && NeoWorldMrt::HasGs3e75Raster(draw) &&
	                    draw.gs_back_program_guest_va == 0u && HasWorldDepthCaptureState(draw, false, false, 6u, 0xau);
	const bool d851 = six_targets && draw.gs.rsrc1 == 0x022c02cau && draw.ps.rsrc1 == 0x022c02c6u;
	const bool ps129b = six_targets && draw.gs.rsrc1 == 0x022c02c9u && draw.ps.rsrc1 == 0x022c02cdu;
	const bool psffd6 = six_targets && draw.gs.rsrc1 == 0x022c02c9u && draw.ps.rsrc1 == 0x022c020au;
	const bool ps4a9b = !six_targets && draw.gs.rsrc1 == 0x022c0307u && draw.ps.rsrc1 == 0x022c0208u;
	const bool ps2d3f = !six_targets && draw.gs.rsrc1 == 0x022c02cdu && draw.ps.rsrc1 == 0x022c0311u;
	const bool ps3448 = !six_targets && draw.gs.rsrc1 == 0x022c02ccu && draw.ps.rsrc1 == 0x022c02c9u;
	const bool ps_a93a = six_targets && draw.gs.rsrc1 == 0x022c02d0u && draw.ps.rsrc1 == 0x022c0316u;
	const bool ps1c4c = six_targets && draw.gs.rsrc1 == 0x022c0311u && draw.ps.rsrc1 == 0x022c0314u;
	const bool ps5a3d = six_targets && draw.gs.rsrc1 == 0x022c02d1u && draw.ps.rsrc1 == 0x022c0314u;
	const bool ps_1e5e = six_targets && draw.gs.rsrc1 == 0x022c02cau && draw.ps.rsrc1 == 0x022c02cdu;
	const bool ps_c939 = HasWorldC939CaptureState(draw);
	const bool ps_e959 = HasWorldE959CaptureState(draw);
	const bool ps_fe36 = HasWorldBb19CaptureState(draw);
	const bool ps_c222 = !draw.indices && draw.primitive_type == 1u && draw.initiator == 2u &&
	                     draw.shader_stages == 0x82030u && draw.gs.rsrc1 == 0x022c02c7u &&
	                     draw.gs.rsrc2 == 0x00090018u && draw.ps.rsrc1 == 0x022c030au &&
	                     draw.ps.rsrc2 == 0x18u && draw.context.Value(Pm4::CB_TARGET_MASK) == 0x0003ffffu &&
	                     draw.context.Value(Pm4::CB_SHADER_MASK) == 0x0003ffffu &&
	                     draw.context.Value(Pm4::DB_DEPTH_CONTROL) == 0x00700767u &&
	                     draw.context.Value(Pm4::SPI_PS_INPUT_ENA) == 0xb02u;
	const bool gs53ef = !six_targets && NeoWorldMrt::HasGs53efRaster(draw) &&
	                    NeoWorldMrt::Decode(draw, false, false, false, NeoWorldMrt::CheckedRaster::Gs53ef).has_value();
	const size_t max_core_bytes = ((ps3448 || ps_a93a || ps5a3d || ps_1e5e || ps_c939 || ps_e959 || ps_fe36 || gs53ef || gs3e75) ? 3072u : ps2d3f ? 1024u : 512u) * 1024u;
	const size_t max_texture_bytes = (ps_a93a || ps5a3d || ps_1e5e || ps_c939 || ps_e959 || ps_fe36 || ps_e27b || gs53ef || gs3e75) ? 64u * 1024u * 1024u :
	                                 (ps2d3f || ps3448) ? 32u * 1024u * 1024u : MaxFiveTargetTextureBytes;
	const size_t max_capture_bytes = max_core_bytes + max_texture_bytes;
	const bool layered_12_inputs = ps_a93a || ps1c4c;
	const auto ps_in_control = ps5a3d ? 14u : layered_12_inputs ? 12u : d851 ? 0x8008u : ps2d3f ? 11u : ps3448 ? 8u : ps129b ? 7u : (ps4a9b || psffd6 || ps_1e5e) ? 6u : 5u;
	const auto vs_out_config = ps5a3d ? 0x18u : layered_12_inputs ? 0x16u : d851 ? 0x10u : ps2d3f ? 0x14u : (ps129b || ps3448) ? 0xeu : ps_1e5e ? 0xcu : (ps4a9b || psffd6) ? 0xau : 8u;
	if (!Config::GraphicsDebugDumpEnabled() || draw.location.header != 0xc0032400u ||
	    !(first_profile || (!six_targets && second_profile) || ps81d2 || d851 || ps129b || ps4a9b || psffd6 || ps2d3f || ps3448 || layered_12_inputs || ps5a3d || ps_1e5e || ps_c939 || ps_e959 || ps_fe36 || ps_c222 || ps_e27b || gs53ef || gs3e75) ||
	    (!ps_c939 && !ps_e959 && !ps_fe36 && !ps_c222 && !gs53ef && !gs3e75 && !HasWorldDepthCaptureState(draw, false, six_targets, ps_in_control, vs_out_config, ps4a9b, ps81d2, ps3448, layered_12_inputs, ps5a3d, false, false, ps_e27b)) ||
	    count == 0u || count > 128u || instances != 1u || first_vertex != 0u || first_instance != 0u ||
	    completed_list.address == 0u || completed_list.address >= AddressLimit || completed_list.bytes == 0u ||
	    completed_list.bytes > AddressLimit - completed_list.address) {
		return false;
	}
	const size_t gs_dwords = gs3e75 ? 744u : ps_c222 ? 548u : gs53ef ? 1900u : ps1c4c ? 1456u : ps_fe36 ? 1148u : ps_e959 ? 416u : ps_c939 ? 948u : ps5a3d ? 1528u : ps_a93a ? 1464u : ps3448 ? 1116u : d851 ? 920u : ps129b ? 896u : ps4a9b ? 852u : ps2d3f ? 828u : psffd6 ? 800u :
	                         (first_profile || ps81d2 || ps_e27b) ? 744u : 776u;
	const size_t ps_limit = gs3e75 ? NeoWorldMrt::PaletteColorDiagnosticPsWords : ps_1e5e ? 1548u : ps_c222 ? 796u : gs53ef ? 1328u : ps1c4c ? 8744u : ps_fe36 ? 3348u : ps_e959 ? 1236u : ps_c939 ? 1420u : ps5a3d ? 5704u : ps_a93a ? 8172u : ps3448 ? 2216u : d851 ? 1716u : ps129b ? 1652u : ps4a9b ? 1088u : ps81d2 ? 1048u :
	                         ps2d3f ? 1608u : psffd6 ? 1168u : ps_e27b ? 1224u : six_targets ? 1152u : first_profile ? 1084u : 1304u;
	const uint64_t gs_hash = gs3e75 ? IndirectPaletteColorGeometry : ps_1e5e ? 0xe07531e14f225d0eull : ps_c222 ? 0xeaf9c3901fcbf430ull : gs53ef ? 0x53ef21894c7c1274ull : ps1c4c ? 0xec56daa5d53ac66dull : ps_fe36 ? 0xbb19a0d0f7b394c5ull : ps_e959 ? 0x5dee8a0fab3d6184ull : ps_c939 ? 0x3ff27af30f186e57ull : ps5a3d ? 0x5a3d3359d34dd5beull : ps_a93a ? 0x7aae8c46865d41ebull : ps3448 ? 0x342b14614e0ee670ull : d851 ? 0xe27d1e5b8b4d45bcull : ps129b ? 0xbcf95e5aed849af5ull :
	                         ps4a9b ? 0x8166bde52e4c82edull :
	                         ps2d3f ? 0x578966a67feaa6c8ull :
	                         psffd6 ? 0x6bf1fe7c3a6f6c95ull :
	                         (first_profile || ps81d2 || ps_e27b) ? 0x85419e1f6c0ee832ull : 0xe09c2407bf11cb83ull;
	const auto overlaps_write = [&](uint64_t address, size_t bytes) {
		return OverlapsInterveningWrite(intervening_writes, address, bytes);
	};
	if (overlaps_write(indirect.args_guest_va, sizeof(args)) ||
	    overlaps_write(draw.gs.program_guest_va, gs_dwords * sizeof(uint32_t)) ||
	    overlaps_write(draw.ps.program_guest_va, ps_limit * sizeof(uint32_t))) {
		return false;
	}
	std::array<uint32_t, 4> current_args {};
	if (!LibKernel::Memory::TryCopyGuestMemory(indirect.args_guest_va, current_args.data(), sizeof(current_args)) ||
	    current_args != args) {
		return false;
	}
	const auto gs = ShaderCopyGuestProgram(draw.gs.program_guest_va, gs_dwords);
	const auto ps = ShaderCopyGuestProgram(draw.ps.program_guest_va, ps_limit);
	const bool ps112b = ps5a3d && ps && ps->hash == 0x112b05da1d311ec0ull;
	const auto ps_dwords = ps112b ? 5340u : ps_limit;
	const uint64_t ps_hash = gs3e75 ? NeoWorldMrt::PaletteColorDiagnosticPsHash : ps_1e5e ? 0x1e5e23667af7c393ull : ps_c222 ? 0xc22274826c6e23abull : gs53ef ? 0xb402b103a919a082ull : ps1c4c ? 0x1c4c15c7b1b44579ull : ps_fe36 ? 0xfe3680850f459948ull : ps_e959 ? 0xe959808e4ba55f2full : ps_c939 ? 0xc9396f8584b6a37cull : ps112b ? 0x112b05da1d311ec0ull : ps5a3d ? 0x3716055a6324671bull : ps_a93a ? 0xa93a01d40f2ecde0ull : ps3448 ? 0x3448f2849aa73ae4ull : d851 ? 0xd851fce49f15a875ull : ps129b ? 0x129b9a4d9a8fca03ull :
	                         ps4a9b ? 0x4a9b0805e69898b5ull : ps81d2 ? 0x81d2bc6af84295e6ull :
	                         ps2d3f ? 0x2d3f6d3f7dd75b0aull :
	                         psffd6 ? 0xffd6220c2f6cc3f8ull : ps_e27b ? 0xe27bcc1c18ec99acull :
	                         six_targets ? 0x3590e9cae3667829ull :
	                         first_profile ? 0x8403aafa7d30950dull : 0x317a8fb83ac12c49ull;
	if (!gs || !ps || gs->hash != gs_hash || ps->hash != ps_hash || gs->words.size() != gs_dwords ||
	    ps->words.size() != ps_dwords || gs->scratch_size_dwords != 0u || ps->scratch_size_dwords != 0u ||
	    gs->type != Prospero::ShaderBinaryType::kGs || ps->type != Prospero::ShaderBinaryType::kPs) {
		return false;
	}
	const auto budget = remaining_queue_bytes ? std::min(max_capture_bytes, *remaining_queue_bytes) : max_capture_bytes;
	if (budget == 0u) {
		return false;
	}
	size_t remaining = std::min(budget, max_core_bytes);
	TextureCaptureBudget textures {budget - remaining, {}};
	const auto finish = [&](bool result) {
		if (remaining_queue_bytes) {
			*remaining_queue_bytes -= budget - remaining - textures.remaining;
		}
		return result;
	};
	DrawCapture capture(Config::GetShaderLogFolder() / "neo-cull-checkpoint-world" /
	                        fmt::format("{:012x}", submission_guest_va) /
	                        fmt::format("draw-{:012x}-{:04x}", draw.location.buffer_guest_va,
	                                    draw.location.dword_offset), remaining);
	if (!capture.IsOpen()) {
		return false;
	}
	auto& manifest = capture.Manifest();
	manifest.Printf("Cull checkpoint producer 0x%" PRIx64 "+DWORD 0x%zx, published list 0x%" PRIx64
	                "+%" PRIu64 "\n", producer.buffer_guest_va, producer.dword_offset,
	                completed_list.address, completed_list.bytes);
	manifest.Printf("World draw ordered arguments %u %u %u %u, %zu checked intervening write ranges\n",
	                count, instances, first_vertex, first_instance, intervening_writes.size());
	manifest.Printf("GS program 0x%" PRIx64 " rsrc1 0x%08x rsrc2 0x%08x\n",
	                draw.gs.program_guest_va, draw.gs.rsrc1, draw.gs.rsrc2);
	manifest.Printf("GS hash %016" PRIx64 " dwords %zu scratch 0\n", gs_hash, gs_dwords);
	manifest.Printf("PS program 0x%" PRIx64 " rsrc1 0x%08x rsrc2 0x%08x\n",
	                draw.ps.program_guest_va, draw.ps.rsrc1, draw.ps.rsrc2);
	manifest.Printf("PS hash %016" PRIx64 " dwords %zu scratch 0\n", ps_hash, ps_dwords);
	if (!capture.Write("indirect-draw-arguments-ordered.bin", indirect.args_guest_va, std::as_bytes(std::span(args))) ||
	    !capture.Write(fmt::format("GS_{:016x}.bin", gs_hash), draw.gs.program_guest_va,
	                   std::as_bytes(std::span(gs->words))) ||
	    !capture.Write(fmt::format("PS_{:016x}.bin", ps_hash), draw.ps.program_guest_va,
	                   std::as_bytes(std::span(ps->words)))) {
		return finish(false);
	}
	CaptureDrawRegisters(capture, draw);

	std::vector<PriorWrite> earlier;
	earlier.reserve(intervening_writes.size());
	for (const auto& write : intervening_writes) {
		earlier.push_back({{write.address, write.bytes}, {}});
	}
	const auto read = [&](std::string_view name, uint64_t address, auto words) {
		return ReadFiveTargetInput(capture, name, address, std::as_writable_bytes(words), earlier);
	};
	constexpr auto GsUser = Pm4::SPI_SHADER_USER_DATA_GS_0;
	if (ps1c4c) {
		constexpr auto PsUser = Pm4::SPI_SHADER_USER_DATA_PS_0;
		ShaderBufferResource samplers {};
		const auto sampler_root = UserPointer(draw, PsUser);
		if (read("ec56-sampler-table-vsharp.bin", sampler_root, std::span(samplers.fields)) &&
		    IsPointBuffer(samplers) && samplers.Stride() == 16u && samplers.fields[3] == 0x5204u &&
		    samplers.NumRecords() == 128u) {
			std::array<uint32_t, 128u * 4u> sampler_data {};
			ReadFiveTargetBuffer(capture, "ec56-sampler-table-before.storage.bin", samplers, 0u,
			                     std::as_writable_bytes(std::span(sampler_data)), earlier);
		}
		std::array<std::byte, 0x2000> scene {};
		std::array<std::byte, 0x100> frame {}, draw_root {};
		read("ec56-scene-before.prefix.bin", SharedPointUserPointer(draw, 2u), std::span(scene));
		if (read("ec56-frame-before.prefix.bin", SharedPointUserPointer(draw, 4u), std::span(frame))) {
			ShaderBufferResource mesh {};
			std::memcpy(mesh.fields, frame.data() + 0x40u, sizeof(mesh));
			if (IsPointBuffer(mesh) && mesh.GetSize() != 0u && mesh.GetSize() <= 0x20000u) {
				std::vector<std::byte> mesh_data(mesh.GetSize());
				ReadFiveTargetBuffer(capture, "ec56-mesh-before.storage.bin", mesh, 0u, mesh_data, earlier, 0x20000u);
			}
		}
		read("ec56-draw-before.prefix.bin", SharedPointUserPointer(draw, 6u), std::span(draw_root));
		const auto low = draw.shader.Value(GsUser + 8u).value_or(0u);
		const auto high = draw.shader.Value(GsUser + 9u).value_or(0u);
		const auto packed = (uint64_t {high & 0xfffu} << 36u) | (uint64_t {low} << 4u);
		const auto packed_bytes = uint64_t {high >> 12u} << 4u;
		if (packed_bytes >= 0x7cu && packed_bytes <= 0x60000u) {
			std::vector<std::byte> packed_data(packed_bytes);
			ReadFiveTargetInput(capture, "ec56-packed-before.storage.bin", packed, packed_data, earlier, 0x60000u);
		}
	}
	const auto selector = draw.shader.Value(GsUser + 10u).value_or(0);
	const auto slot = selector & 0x3ffu;
	const auto first = ((selector >> 10u) & 0x1ffffu) * 16u;
	manifest.Printf("World GS selector 0x%08x, list V# slot %u, first element %u\n", selector, slot, first);
	ShaderBufferResource table {}, list {};
	if ((selector & 0xf8000000u) != 0x10000000u ||
	    !read("gx-five-target-gs-list-table-vsharp.bin", AddOffset(UserPointer(draw, GsUser), 0x20u),
	          std::span(table.fields)) || !IsPointBuffer(table) || table.Stride() != sizeof(list) ||
	    table.fields[3] != 0x5204u || table.NumRecords() != 196608u || slot >= table.NumRecords() ||
	    !read("gx-five-target-gs-list-vsharp.bin", AddOffset(table.Base48(), slot * sizeof(list)),
	          std::span(list.fields)) || !IsPointBuffer(list) || list.Stride() != sizeof(uint32_t) ||
	    list.fields[3] != 0x14204u || list.NumRecords() != 524288u ||
	    list.Format() != Prospero::BufferFormat::k32UInt || list.DstSelX() != 4u ||
	    first >= list.NumRecords() || count > list.NumRecords() - first || list.Base48() != completed_list.address) {
		manifest.Printf("World GS does not have the checked completed U32 list view\n");
		return finish(false);
	}
	const auto offset = first * sizeof(uint32_t);
	const auto bytes = count * sizeof(uint32_t);
	std::vector<uint32_t> clusters(count);
	if (offset > completed_list.bytes || bytes > completed_list.bytes - offset ||
	    !read("gx-five-target-gs-ordered-list.bin", AddOffset(list.Base48(), offset), std::span(clusters))) {
		manifest.Printf("World GS selected list span is not available at the completed checkpoint\n");
		return finish(false);
	}
	if (ps1c4c) {
		return finish(true);
	}
	if (ps_1e5e) {
		CaptureWorldE075Resources(capture, draw, earlier, textures, clusters);
		return finish(true);
	}
	if (gs53ef) {
		CaptureWorld53efGeometry(capture, draw, earlier, textures);
		CaptureWindWorldPixelInputs(capture, draw, earlier, textures, Gs53efPixel);
		return finish(true);
	}
	if (ps_fe36) {
		CaptureWorldBb19Resources(capture, draw, earlier, textures, clusters);
		return finish(true);
	}
	if (ps_e959) {
		CaptureWorldE959Resources(capture, draw, earlier, textures);
		return finish(true);
	}
	if (ps_c222) {
		CaptureWorldEaf9Resources(capture, draw, earlier, textures);
		return finish(true);
	}
	if (ps5a3d) {
		CaptureWorld5a3dResources(capture, draw, earlier, textures, clusters, ps112b);
		return finish(true);
	}
	if (ps_a93a) {
		CaptureWorld7aaeResources(capture, draw, earlier, textures, clusters);
		return finish(true);
	}
	if (ps3448 || ps_c939) {
		CaptureWorldExternalResources(capture, draw, earlier, textures, clusters, ps_c939);
		return finish(true);
	}
	if (d851 || ps129b || ps4a9b) {
		const auto profile = d851 ? ExtendedWorldProfile::D851 :
		                     ps129b ? ExtendedWorldProfile::Ps129b : ExtendedWorldProfile::Ps4a9b;
		CaptureExtendedWorldResources(capture, draw, earlier, textures, clusters, profile);
		return finish(true);
	}
	for (auto& value : clusters) {
		value &= 0xffffu;
	}
	std::ranges::sort(clusters);
	clusters.erase(std::ranges::unique(clusters).begin(), clusters.end());
	CaptureFiveTargetDepthResources(capture, draw, gs_hash, ps_hash, earlier, textures, clusters);
	return finish(true);
}

} // namespace Libs::Graphics
