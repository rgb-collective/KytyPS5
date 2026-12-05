#include "graphics/guest_gpu/neoComputeCapture.h"

#include "common/emulatorConfig.h"
#include "common/file.h"
#include "graphics/guest_gpu/neoQueue.h"
#include "graphics/guest_gpu/tile.h"
#include "graphics/shader/shader.h"
#include "graphics/shader/shaderBindings.h"
#include "kernel/memory.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fmt/format.h>
#include <map>
#include <set>
#include <span>
#include <string>
#include <vector>
#include <xxhash.h>

namespace Libs::Graphics {
namespace {

constexpr uint64_t GuestAddressLimit = uint64_t {1} << 48u;
constexpr size_t   MaxTextureBytes   = 16u * 1024u * 1024u;
constexpr size_t   MaxCaptureBytes   = 32u * 1024u * 1024u;
constexpr size_t   F3ffIndexImageBytes = 0x3980000u;
constexpr size_t   MaxDispatches     = 64u;

using MemoryRange = NeoLutResources::Range;

bool ValidRange(MemoryRange range) {
	return range.address != 0 && range.bytes != 0 && range.address < GuestAddressLimit &&
	       range.bytes <= GuestAddressLimit - range.address;
}

uint64_t AddOffset(uint64_t address, uint64_t offset) {
	return address != 0 && address < GuestAddressLimit && offset < GuestAddressLimit - address
	           ? address + offset
	           : 0;
}

struct PriorWrite {
	MemoryRange            range;
	NeoPm4::PacketLocation location;
};

bool HasPriorVolumeWrite(MemoryRange range, std::span<const PriorWrite> earlier);

struct CapturedWrites {
	// One data and one metadata allocation for each of at most four outputs.
	std::array<MemoryRange, 8> ranges {};
	size_t count = 0;
	bool fully_described = false;

	CapturedWrites() = default;
	CapturedWrites(MemoryRange range): ranges {range}, count(1), fully_described(true) {}
	CapturedWrites(std::optional<MemoryRange> range) {
		if (range) {
			*this = CapturedWrites(*range);
		}
	}

	void Append(MemoryRange range) {
		ranges[count++] = range;
	}
	[[nodiscard]] auto WrittenRanges() const { return std::span(ranges).first(count); }
};

struct ScalarWindow {
	uint32_t offset = 0;
	uint32_t bytes = 0;
};

struct ImagePipelineCapture {
	uint64_t hash;
	size_t shader_dwords;
	uint32_t root_slot;
	uint32_t texture_count;
	uint32_t output_mask;
	std::array<ScalarWindow, 2> scalars;
	uint32_t scalar_pointer_offset = 0;
	uint32_t texture_stride = sizeof(ShaderTextureResource);
	bool capture_sources = false;
};

constexpr std::array ImagePipelineCaptures {
	    ImagePipelineCapture {0x16fb2540e1b92776ull, 20, 0, 2, 0b00001, {}},
	    ImagePipelineCapture {0xfd9d1fd6aebd2d24ull, 192, 0, 5, 0b11110, {ScalarWindow {0, 16}}},
	    ImagePipelineCapture {0x5a17c866fda5cdd2ull, 140, 0, 4, 0b01110, {ScalarWindow {0, 16}}},
	    ImagePipelineCapture {0xa47953c871233a95ull, 80, 0, 3, 0b00110, {ScalarWindow {0, 16}}},
	    ImagePipelineCapture {0x518ff28dca96ef44ull, 1440, 2, 2, 0b00010,
	                          {ScalarWindow {0x10, 4}, ScalarWindow {0x74, 4}}},
	    ImagePipelineCapture {0xef21131753d5b2f4ull, 4704, 0, 2, 0b00010,
	                          {ScalarWindow {0, 4}, ScalarWindow {8, 4}}},
	    ImagePipelineCapture {0x0287b208c41374f8ull, 2304, 0, 2, 0b00010,
	                          {ScalarWindow {0, 4}, ScalarWindow {8, 4}}},
	    ImagePipelineCapture {0x21214b48a86d7fd2ull, 5728, 0, 2, 0b00010,
	                          {ScalarWindow {0, 4}, ScalarWindow {8, 4}}, 0x60u},
	    ImagePipelineCapture {0x0fad1e2a7edc5dc7ull, 48, 0, 2, 0b00001,
	                          {ScalarWindow {0, 0x30}}, 0x20u, 0x28u},
	    ImagePipelineCapture {0xc3879e53d01486f4ull, 40, 0, 2, 0b00001,
	                          {ScalarWindow {0, 0x18}}, 0x20u, 0x28u, true},
	    ImagePipelineCapture {0xe7ee346d44ed53c3ull, 20, 0, 2, 0b00001, {}, 0,
	                          sizeof(ShaderTextureResource), true},
};

constexpr ImagePipelineCapture SceneAtlasEncoder {0x8f40475fe51da5bdull, 2144, 0, 2, 0b00010,
                                                  {ScalarWindow {0, 4}, ScalarWindow {8, 4}}, 0x60u};
constexpr std::array<size_t, 3> SceneAtlasTailOffsets {0x2620u, 0x2634u, 0x2660u};

std::optional<size_t> SceneAtlasRelativeOffset(const std::optional<NeoPm4::PacketLocation>& encoder,
                                               const NeoPm4::PacketLocation& location) {
	if (!encoder || location.buffer_guest_va != encoder->buffer_guest_va ||
	    location.dword_offset <= encoder->dword_offset) {
		return std::nullopt;
	}
	return location.dword_offset - encoder->dword_offset;
}

using VolumeBackingFiles = std::map<std::pair<uint64_t, uint64_t>, std::filesystem::path>;

class Capture {
public:
	Capture(std::filesystem::path folder, size_t& remaining, VolumeBackingFiles& volume_backing)
	    : m_folder(std::move(folder)), m_remaining(remaining), m_volume_backing(volume_backing) {
		Common::File::CreateDirectories(m_folder);
		m_manifest.Create(m_folder / "manifest.txt");
	}

	[[nodiscard]] bool IsOpen() const { return !m_manifest.IsInvalid(); }
	[[nodiscard]] size_t Remaining() const { return m_remaining; }
	Common::File&      Manifest() { return m_manifest; }

	bool Save(const char* name, uint64_t address, std::span<const std::byte> data, size_t* budget = nullptr) {
		auto& remaining = budget ? *budget : m_remaining;
		uint32_t written = 0;
		if (data.size() <= remaining) {
			Common::File file;
			if (file.Create(m_folder / name)) {
				file.Write(data.data(), static_cast<uint32_t>(data.size()), &written);
			}
		}
		remaining -= written;
		m_manifest.Printf("%s VA 0x%" PRIx64 " size %zu written %u\n", name, address, data.size(),
		                  written);
		return written == data.size();
	}

	bool Read(const char* name, MemoryRange range, void* output = nullptr, size_t* budget = nullptr) {
		const auto remaining = budget ? *budget : m_remaining;
		if (!ValidRange(range) || range.bytes > MaxTextureBytes || range.bytes > remaining) {
			m_manifest.Printf("%s VA 0x%" PRIx64 " size %" PRIu64
			                  " outside checked capture bounds\n",
			                  name, range.address, range.bytes);
			return false;
		}
		std::vector<std::byte> data(static_cast<size_t>(range.bytes));
		if (!LibKernel::Memory::TryCopyGuestMemory(range.address, data.data(), data.size())) {
			m_manifest.Printf("%s VA 0x%" PRIx64 " size %zu unavailable\n", name, range.address,
			                  data.size());
			return false;
		}
		if (output != nullptr) {
			std::memcpy(output, data.data(), data.size());
		}
		return Save(name, range.address, data, budget);
	}

	void ReadVolumeBacking(const char* name, MemoryRange range) {
		const auto key = std::pair {range.address, range.bytes};
		if (const auto existing = m_volume_backing.find(key); existing != m_volume_backing.end()) {
			const auto relative = existing->second.lexically_relative(m_folder).generic_string();
			m_manifest.Printf("%s VA 0x%" PRIx64 " size %" PRIu64 " identical checked range stored in %s\n",
			                  name, range.address, range.bytes, relative.c_str());
		} else if (Read(name, range)) {
			m_volume_backing.emplace(key, m_folder / name);
		}
	}

private:
	std::filesystem::path m_folder;
	size_t&               m_remaining;
	VolumeBackingFiles&    m_volume_backing;
	Common::File          m_manifest;
};

std::optional<MemoryRange> TextureRange(const ShaderTextureResource& texture,
                                        Prospero::ImageType expected_type) {
	const bool volume = expected_type == Prospero::ImageType::kColor3D;
	const auto width  = uint32_t {texture.Width5()} + 1u;
	const auto height = uint32_t {texture.Height5()} + 1u;
	const auto depth  = volume ? uint32_t {texture.Depth()} + 1u : 1u;
	if (texture.Type() != expected_type || texture.BaseLevel() != 0 || texture.LastLevel() != 0 ||
	    texture.MaxMip() != 0 || texture.BaseArray5() != 0 || texture.MetaCompress() ||
	    texture.WriteCompress() || texture.MsaaDepth() || (!volume && texture.Depth() != 0) ||
	    texture.TileMode() == Prospero::TileMode::kDepth) {
		return std::nullopt;
	}
	TileTextureElementLayout elements {};
	if (!TileGetTextureElementLayout(texture.Format(), elements) || elements.texel_width != 1 ||
	    elements.texel_height != 1) {
		return std::nullopt;
	}
	uint64_t size;
	uint32_t alignment;
	if (texture.TileMode() == Prospero::TileMode::kLinear) {
		const uint64_t pitch = TileGetTexturePitch(texture.Format(), width, texture.TileMode());
		const uint64_t slice = pitch * height * elements.bytes;
		size                 = ((slice + 255u) & ~uint64_t {255u}) * depth;
		alignment            = 256u;
	} else {
		const TileSurfaceDescription desc {
		    texture.Format(),
		    texture.TileMode(),
		    volume ? TileSurfaceDimension::Dim3D : TileSurfaceDimension::Dim2D,
		    width,
		    height,
		    depth,
		    1,
		    1,
		};
		TileSurfaceLayout layout {};
		TileMipLayout     mip {};
		if (!TileGetTiledTextureLayout(desc, layout, &mip)) {
			return std::nullopt;
		}
		size      = layout.total_size;
		alignment = layout.texture.block.block_size;
	}
	const MemoryRange range {texture.Base40(), size};
	if (!ValidRange(range) || (range.address & (alignment - 1u)) != 0) {
		return std::nullopt;
	}
	return range;
}

void LogOptional(Common::File& log, const char* name, std::optional<uint32_t> value) {
	if (value) {
		log.Printf("%s 0x%08x\n", name, *value);
	} else {
		log.Printf("%s not programmed in this submission\n", name);
	}
}

void LogTexture(Common::File& log, const char* role, const ShaderTextureResource& texture,
                bool depth_or_layers) {
	log.Printf("%s T# base 0x%" PRIx64 " type %u format %u tile %u extent %ux%ux%u "
	           "mips %u..%u max %u swizzle 0x%03x array %u depth field %u write-compress %u "
	           "meta-compress %u\n",
	           role, texture.Base40(), static_cast<unsigned>(texture.Type()),
	           static_cast<unsigned>(texture.Format()), static_cast<unsigned>(texture.TileMode()),
	           uint32_t {texture.Width5()} + 1u, uint32_t {texture.Height5()} + 1u,
	           depth_or_layers ? uint32_t {texture.Depth()} + 1u : 1u, texture.BaseLevel(),
	           texture.LastLevel(), texture.MaxMip(), texture.DstSelXYZW(), texture.BaseArray5(),
	           texture.Depth(), texture.WriteCompress(), texture.MetaCompress());
}

void LogAllocation(Common::File& log, const char* name, MemoryRange range,
                   std::span<const PriorWrite> earlier, bool untracked_write, bool writable) {
	if (!ValidRange(range)) {
		log.Printf("%s allocation range unavailable\n", name);
		return;
	}
	log.Printf("%s range VA 0x%" PRIx64 " bytes %" PRIu64 " readable %u\n",
	           name, range.address, range.bytes,
	           LibKernel::Memory::CheckGuestMemoryRange(range.address, range.bytes, false));
	if (writable) {
		log.Printf("%s writable %u\n", name,
		           LibKernel::Memory::CheckGuestMemoryRange(range.address, range.bytes, true));
	}
	constexpr size_t MaxLoggedProducers = 8;
	size_t reported = 0;
	for (auto prior = earlier.rbegin(); prior != earlier.rend(); ++prior) {
		const auto& write = *prior;
		if (range.address < write.range.address + write.range.bytes &&
		    write.range.address < range.address + range.bytes) {
			if (reported++ == MaxLoggedProducers) {
				log.Printf("%s has additional earlier overlapping writes\n", name);
				break;
			}
			log.Printf("%s overlaps earlier planned opcode 0x%02x at 0x%" PRIx64 "+DWORD 0x%zx"
			           " range 0x%" PRIx64 "+%" PRIu64 "; rejected submission did not execute it\n",
			           name, write.location.Opcode(), write.location.buffer_guest_va,
			           write.location.dword_offset, write.range.address, write.range.bytes);
		}
	}
	if (untracked_write) {
		log.Printf("%s provenance is incomplete because earlier writes are unresolved\n", name);
	}
}

constexpr uint64_t MaxPipelineImageAllocationBytes = 64u * 1024u * 1024u;

std::optional<MemoryRange> TiledImageAllocation(const ShaderTextureResource& texture,
                                                TileSurfaceDimension dimension, uint32_t depth,
                                                uint32_t layers, uint64_t max_allocation_bytes) {
	const TileSurfaceDescription desc {
	    texture.Format(), texture.TileMode(), dimension, uint32_t {texture.Width5()} + 1u,
	    uint32_t {texture.Height5()} + 1u, depth, uint32_t {texture.MaxMip()} + 1u, layers,
	};
	TileSurfaceLayout layout {};
	std::array<TileMipLayout, 16> mips {};
	if (!TileGetTiledTextureLayout(desc, layout, mips.data())) {
		return std::nullopt;
	}
	const MemoryRange range {texture.Base40(), layout.total_size};
	if (!ValidRange(range) || range.bytes > max_allocation_bytes ||
	    (range.address & (layout.texture.block.block_size - 1u)) != 0) {
		return std::nullopt;
	}
	return range;
}

std::optional<MemoryRange> PipelineImageAllocation(
    const ShaderTextureResource& texture,
    uint64_t max_allocation_bytes = MaxPipelineImageAllocationBytes) {
	const auto type = texture.Type();
	const auto levels = uint32_t {texture.MaxMip()} + 1u;
	if ((type != Prospero::ImageType::kColor2D && type != Prospero::ImageType::kColor2DArray) ||
	    texture.Depth() != 0 || texture.BaseArray5() != 0 || texture.ArrayPitch() != 0 ||
	    texture.BCSwizzle() != 0 || texture.MsaaDepth() || texture.BaseLevel() > texture.LastLevel() ||
	    texture.LastLevel() >= levels) {
		return std::nullopt;
	}
	if (texture.TileMode() == Prospero::TileMode::kLinear) {
		const auto range = TextureRange(texture, type);
		return range && range->bytes <= max_allocation_bytes ? range : std::nullopt;
	}
	return TiledImageAllocation(texture, TileSurfaceDimension::Dim2D, 1, 1, max_allocation_bytes);
}

std::optional<MemoryRange> PipelineMetadataAllocation(const ShaderTextureResource& texture) {
	TileTextureElementLayout element {};
	TileSizeAlign size {};
	if (texture.MetaAddr() == 0 || !TileGetTextureElementLayout(texture.Format(), element) ||
	    element.texel_width != 1 || element.texel_height != 1 ||
	    !TileGetDccSize(uint32_t {texture.Width5()} + 1u, uint32_t {texture.Height5()} + 1u, 1,
	                    element.bytes, uint32_t {texture.MaxMip()} + 1u, texture.TileMode(), size)) {
		return std::nullopt;
	}
	const MemoryRange range {texture.MetaAddr() << 8u, size.size};
	return ValidRange(range) && (range.address & (size.align - 1u)) == 0 ? std::optional {range}
	                                                                  : std::nullopt;
}

bool CaptureTexture(Capture& capture, const char* name, std::optional<MemoryRange> range,
                    std::span<const PriorWrite> earlier, bool untracked_write, void* output,
                    size_t* budget);

enum class LateCopyCapture { None, Rectangle, Tiny };

LateCopyCapture GetLateCopyCapture(const ImagePipelineCapture& profile,
                                  const NeoQueue::DirectCompute& dispatch) {
	const auto extent = dispatch.launch.counts;
	const bool rectangle = profile.hash == 0xe7ee346d44ed53c3ull &&
	                       extent == std::array {2560u, 1440u, 1u};
	const bool tiny = profile.hash == 0x16fb2540e1b92776ull &&
	                  (extent == std::array {5u, 1u, 1u} || extent == std::array {1u, 1u, 1u});
	if ((!rectangle && !tiny) || dispatch.launch.initiator != 0x61u ||
	    dispatch.rsrc1 != 0x402c00c1u || dispatch.rsrc2 != 0x990u || dispatch.rsrc3 != 0u ||
	    dispatch.thread_registers != std::array<std::optional<uint32_t>, 3> {8u, 8u, 1u} ||
	    std::ranges::any_of(dispatch.start, [](auto value) { return value.value_or(0u) != 0u; }) ||
	    std::ranges::any_of(std::span(dispatch.user_sgprs).subspan(2u, 6u),
	                        [](auto word) { return word != 0u; })) {
		return LateCopyCapture::None;
	}
	return rectangle ? LateCopyCapture::Rectangle : LateCopyCapture::Tiny;
}

CapturedWrites CaptureImagePipeline(Capture& capture, const ImagePipelineCapture& profile,
                                    const NeoQueue::DirectCompute& dispatch,
                                    std::span<const PriorWrite> earlier, bool untracked_write) {
	constexpr size_t TextureBytes = sizeof(ShaderTextureResource);
	const auto lo = dispatch.user_sgprs[profile.root_slot];
	const auto hi = dispatch.user_sgprs[profile.root_slot + 1u];
	const auto srt = lo && hi ? NeoPm4::DecodeAddress(*lo, *hi) : 0;
	const bool has_scalars = profile.scalars[0].bytes != 0;
	const auto descriptor_bytes = (profile.texture_count - 1u) * profile.texture_stride + TextureBytes;
	const auto scalar_offset = profile.scalar_pointer_offset == 0u ? descriptor_bytes
	                                                               : profile.scalar_pointer_offset;
	const MemoryRange root {srt, has_scalars ? std::max(descriptor_bytes, scalar_offset + 8u)
	                                      : descriptor_bytes};
	auto& log = capture.Manifest();
	std::array<uint32_t, (5 * TextureBytes + 8) / sizeof(uint32_t)> contents {};
	if ((srt & 7u) != 0 || !capture.Read("cs-srt.bin", root, contents.data())) {
		return {};
	}
	LogAllocation(log, "SRT", root, earlier, untracked_write, false);
	if (has_scalars) {
		const auto word = scalar_offset / sizeof(uint32_t);
		const auto address = NeoPm4::DecodeAddress(contents[word], contents[word + 1u]);
		for (const auto& window: profile.scalars) {
			if (window.bytes == 0) {
				continue;
			}
			const auto name = fmt::format("cs-constant-{:04x}-{:04x}.bin", window.offset,
			                              window.offset + window.bytes);
			const MemoryRange range {AddOffset(address, window.offset), window.bytes};
			LogAllocation(log, name.c_str(), range, earlier, untracked_write, false);
			if ((range.address & 3u) == 0) {
				capture.Read(name.c_str(), range);
			}
		}
	}

	const auto late_copy = GetLateCopyCapture(profile, dispatch);
	CapturedWrites outputs;
	outputs.fully_described = true;
	for (size_t i = 0; i < profile.texture_count; ++i) {
		const size_t offset = i * profile.texture_stride;
		ShaderTextureResource texture {};
		std::memcpy(texture.fields, contents.data() + offset / sizeof(uint32_t),
		            TextureBytes);
		const bool output = (profile.output_mask & (1u << i)) != 0;
		const auto role = fmt::format("SRT+0x{:02x} {}", offset,
		                              output ? "write-capable" : "read-only");
		LogTexture(log, role.c_str(), texture, false);
		log.Printf("%s metadata VA 0x%" PRIx64 " pipe-aligned %u array pitch %u raw pitch/depth 0x%08x\n",
		           role.c_str(), texture.MetaAddr() << 8u, texture.MetaPipeAligned(),
		           texture.ArrayPitch(), texture.fields[4]);
		const auto image = PipelineImageAllocation(texture);
		LogAllocation(log, role.c_str(), image.value_or(MemoryRange {}), earlier, untracked_write, output);
		const bool late_view = late_copy != LateCopyCapture::None &&
		                       texture.Type() == Prospero::ImageType::kColor2D &&
		                       texture.Width5() + 1u >= dispatch.launch.counts[0] &&
		                       texture.Height5() + 1u >= dispatch.launch.counts[1] &&
		                       texture.BaseLevel() == 0u;
		const auto late_limit = late_copy == LateCopyCapture::Tiny ? 0x20000u : MaxTextureBytes;
		const bool save_late_image = late_view && (!output || late_copy == LateCopyCapture::Tiny);
		if (save_late_image && image && image->bytes > late_limit) {
			log.Printf("%s exceeds the late image copy backing limit (%zu bytes)\n",
			           role.c_str(), static_cast<size_t>(late_limit));
		}
		const bool linear_copy = profile.hash == 0x16fb2540e1b92776ull &&
		                         static_cast<uint32_t>(texture.Format()) == 60u &&
		                         static_cast<uint32_t>(texture.TileMode()) == 0u &&
		                         texture.Width5() == 63u;
		if (save_late_image && image && image->bytes <= late_limit) {
			const auto filename = output ? "cs-destination-00-before.storage.bin"
			                             : "cs-source-01-before.storage.bin";
			CaptureTexture(capture, filename, image, earlier, untracked_write, nullptr, nullptr);
		} else if (!output && image && profile.hash == 0x0fad1e2a7edc5dc7ull && image->bytes == 0x88000u) {
			const auto filename = fmt::format("cs-source-{:02d}-before.storage.bin", i);
			capture.ReadVolumeBacking(filename.c_str(), *image);
		} else if ((profile.capture_sources || linear_copy) && !output && image && image->bytes <= 0x40000u) {
			const auto filename = fmt::format("cs-source-{:02d}-before.storage.bin", i);
			capture.Read(filename.c_str(), *image);
		}
		if (output && image) {
			outputs.Append(*image);
		} else if (output) {
			outputs.fully_described = false;
		}
		if (texture.MetaAddr() != 0 || texture.MetaCompress() || texture.WriteCompress()) {
			const auto name = fmt::format("{} metadata", role);
			const auto metadata = image ? PipelineMetadataAllocation(texture) : std::nullopt;
			LogAllocation(log, name.c_str(), metadata.value_or(MemoryRange {}), earlier,
			              untracked_write, output);
			if (late_view && metadata && metadata->bytes <= 0x20000u) {
				const auto filename = output ? "cs-destination-00-before.dcc.bin"
				                             : "cs-source-01-before.dcc.bin";
				CaptureTexture(capture, filename, metadata, earlier, untracked_write, nullptr, nullptr);
			}
			if (output && metadata) {
				outputs.Append(*metadata);
			} else if (output) {
				outputs.fully_described = false;
			}
		}
	}
	return outputs;
}

bool CaptureTexture(Capture& capture, const char* name, std::optional<MemoryRange> range,
                    std::span<const PriorWrite> earlier, bool untracked_write, void* output = nullptr,
                    size_t* budget = nullptr) {
	auto& log = capture.Manifest();
	if (!range) {
		log.Printf("%s footprint unavailable for this descriptor shape\n", name);
		return false;
	}
	const auto writer = std::ranges::find_if(earlier, [&](const auto& write) {
		return range->address < write.range.address + write.range.bytes &&
		       write.range.address < range->address + range->bytes;
	});
	if (writer != earlier.end()) {
		log.Printf("%s overlaps prior unexecuted opcode 0x%02x at 0x%" PRIx64 "+DWORD 0x%zx. "
		           "Any captured bytes are pre-submission backing, not dispatch-time contents.\n",
		           name, writer->location.Opcode(), writer->location.buffer_guest_va,
		           writer->location.dword_offset);
	} else if (untracked_write) {
		log.Printf("%s pre-submission backing only. Earlier writes have unresolved provenance.\n",
		           name);
	} else {
		log.Printf("%s checked CPU-visible pre-submission backing. No preceding captured write "
		           "overlaps.\n",
		           name);
	}
	return capture.Read(name, *range, output, budget);
}

std::optional<MemoryRange> DepthReductionMetadata(const ShaderTextureResource& texture) {
	if (texture.TileMode() != Prospero::TileMode::kDepth) {
		return PipelineMetadataAllocation(texture);
	}
	TileSizeAlign z {}, s {}, htile {};
	if (texture.Format() != Prospero::BufferFormat::k32Float || texture.MaxMip() != 0 ||
	    !TileGetDepthSize(uint32_t {texture.Width5()} + 1u, uint32_t {texture.Height5()} + 1u,
	                      Prospero::DepthFormat::kZ32F, Prospero::StencilFormat::kInvalid,
	                      true, s, htile, z)) {
		return std::nullopt;
	}
	const MemoryRange range {texture.MetaAddr() << 8u, htile.size};
	return ValidRange(range) && (range.address & (htile.align - 1u)) == 0 ? std::optional {range}
	                                                                   : std::nullopt;
}

CapturedWrites CaptureDepthReduction(Capture& capture, const NeoQueue::DirectCompute& dispatch,
                                     std::span<const PriorWrite> earlier, bool untracked_write,
                                     bool capture_depth_backing = false) {
	const auto user_root = [&](size_t first) {
		const auto lo = dispatch.user_sgprs[first];
		const auto hi = dispatch.user_sgprs[first + 1u];
		const auto address = lo && hi ? NeoPm4::DecodeAddress(*lo, *hi) : 0;
		return (address & 7u) == 0 ? address : 0;
	};
	std::array<uint32_t, 0x30 / sizeof(uint32_t)> global {};
	std::array<uint32_t, 0xb0 / sizeof(uint32_t)> local {};
	const auto global_address = user_root(0);
	const auto local_address = user_root(2);
	const bool have_global = CaptureTexture(capture, "depth-reduce-global-srt.bin",
	                                       MemoryRange {global_address, sizeof(global)}, earlier,
	                                       untracked_write, global.data());
	const bool have_local = CaptureTexture(capture, "depth-reduce-local-srt.bin",
	                                      MemoryRange {local_address, sizeof(local)}, earlier,
	                                      untracked_write, local.data());
	auto& log = capture.Manifest();
	log.Printf("Depth reduction allocation overlaps are conservative; saved prefixes precede submission\n");
	const auto capture_scalars = [&](const char* name, std::span<const uint32_t> words, uint64_t bytes) {
		ShaderBufferResource view {};
		std::memcpy(view.fields, words.data(), sizeof(view.fields));
		const MemoryRange range {view.Base48(), bytes};
		const bool qualified = view.Type() == 0 && !view.SwizzleEnabled() && !view.AddTid() &&
		                       (range.address & 3u) == 0 && view.GetSize() >= bytes && ValidRange(range);
		CaptureTexture(capture, name, qualified ? std::optional {range} : std::nullopt,
		               earlier, untracked_write);
	};
	if (have_global) {
		capture_scalars("depth-reduce-global-scalars.bin", global, 20u);
	}
	if (have_local) {
		capture_scalars("depth-reduce-local-scalars.bin", local, 16u);
	}

	struct View {
		const char* name;
		uint32_t offset;
		bool global;
		bool writable;
	};
	constexpr std::array Views {
	    View {"depth-reduce-global-0010", 0x10u, true, false},
	    View {"depth-reduce-local-0010", 0x10u, false, false},
	    View {"depth-reduce-local-0030", 0x30u, false, true},
	    View {"depth-reduce-local-0050", 0x50u, false, true},
	    View {"depth-reduce-local-0070", 0x70u, false, true},
	    View {"depth-reduce-local-0090", 0x90u, false, true},
	};
	CapturedWrites outputs;
	outputs.fully_described = have_local;
	std::vector<std::pair<std::string, MemoryRange>> described;
	const auto backing = [&](const std::string& role, std::optional<MemoryRange> range, bool writable,
	                         uint64_t capture_limit = 4096u) {
		LogAllocation(log, role.c_str(), range.value_or(MemoryRange {}), earlier, untracked_write, writable);
		if (!range) {
			outputs.fully_described &= !writable;
			return;
		}
		for (const auto& [name, prior]: described) {
			if (range->address < prior.address + prior.bytes && prior.address < range->address + range->bytes) {
				log.Printf("%s allocation overlaps %s\n", role.c_str(), name.c_str());
			}
		}
		described.emplace_back(role, *range);
		const auto available = std::min<uint64_t>(MaxTextureBytes, capture.Remaining());
		const auto bytes = range->bytes <= capture_limit && range->bytes <= available
		                       ? range->bytes
		                       : std::min<uint64_t>({range->bytes, capture_limit, 4096u});
		const auto name = fmt::format("{}-before.{}.bin", role, bytes == range->bytes ? "storage" : "prefix");
		CaptureTexture(capture, name.c_str(), MemoryRange {range->address, bytes}, earlier, untracked_write);
		if (writable) {
			outputs.Append(*range);
		}
	};
	for (const auto& view: Views) {
		if (!(view.global ? have_global : have_local)) {
			continue;
		}
		const auto root = view.global ? global_address : local_address;
		const uint32_t* words = view.global ? global.data() : local.data();
		ShaderTextureResource texture {};
		std::memcpy(texture.fields, words + view.offset / sizeof(uint32_t), sizeof(texture.fields));
		const auto filename = fmt::format("{}-tsharp.bin", view.name);
		capture.Save(filename.c_str(), AddOffset(root, view.offset), std::as_bytes(std::span(texture.fields)));
		LogTexture(log, view.name, texture, texture.Type() == Prospero::ImageType::kColor3D);
		log.Printf("%s %s, metadata VA 0x%" PRIx64 " pipe-aligned %u MSAA depth flag %u\n",
		           view.name, view.writable ? "write-capable" : "read-only", texture.MetaAddr() << 8u,
		           texture.MetaPipeAligned(), texture.MsaaDepth());
		auto image = PipelineImageAllocation(texture);
		uint64_t capture_limit = 4096u;
		const bool depth_source = capture_depth_backing && !view.writable &&
		                          texture.Format() == Prospero::BufferFormat::k32Float &&
		                          texture.TileMode() == Prospero::TileMode::kDepth;
		if (depth_source) {
			capture_limit = MaxTextureBytes;
		}
		// Only the captured global source has this seven-level linear texture view.
		// The low eight bits of DWORD 1 are part of the relocated base address.
		constexpr std::array LinearControls {0x0011c01fu, 0x90060204u, 0u, 0x00700060u, 0u, 0u};
		if (view.global && (texture.fields[1] & 0xffffff00u) == 0xc1600000u &&
		    std::ranges::equal(LinearControls, std::span(texture.fields).subspan(2u))) {
			constexpr uint32_t Width = 128u;
			constexpr uint32_t Height = 72u;
			constexpr size_t Levels = 7u;
			TileSizeAlign size {};
			std::array<TileSizeOffset, Levels> mips {};
			std::array<TilePaddedSize, Levels> padded {};
			TileGetTextureSize(Prospero::BufferFormat::k32Float, Width, Height, Levels,
			                   Prospero::TileMode::kLinear, &size, mips.data(), padded.data());
			const MemoryRange chain {texture.Base40(), size.size};
			if (size.size == 0xd900u && size.align == 256u && ValidRange(chain) &&
			    (chain.address & (size.align - 1u)) == 0) {
				for (size_t mip = 0; mip < Levels; ++mip) {
					log.Printf("%s mip %zu offset 0x%04x bytes 0x%04x row bytes %u "
					           "physical rows %u logical %ux%u\n", view.name, mip, mips[mip].offset,
					           mips[mip].size, padded[mip].width * uint32_t {sizeof(float)}, padded[mip].height,
					           Width >> mip, Height >> mip);
				}
				image = chain;
				capture_limit = chain.bytes;
			}
		}
		backing(view.name, image, view.writable, capture_limit);
		if (texture.MetaAddr() != 0 || texture.MetaCompress() || texture.WriteCompress()) {
			const auto role = fmt::format("{}-metadata", view.name);
			backing(role, image ? DepthReductionMetadata(texture) : std::nullopt, view.writable,
			        depth_source ? MaxTextureBytes : 4096u);
		}
	}
	return outputs;
}

CapturedWrites CaptureDepthPyramid(Capture& capture, const NeoQueue::DirectCompute& dispatch,
                                  bool four_outputs, std::span<const PriorWrite> earlier,
                                  bool untracked_write) {
	const auto lo = dispatch.user_sgprs[2];
	const auto hi = dispatch.user_sgprs[3];
	const auto local_address = lo && hi ? NeoPm4::DecodeAddress(*lo, *hi) : 0;
	std::array<uint32_t, 0xb0u / sizeof(uint32_t)> local {};
	const MemoryRange root {local_address, sizeof(local)};
	if ((local_address & 7u) != 0 ||
	    !CaptureTexture(capture, "depth-pyramid-local-srt.bin", root, earlier,
	                    untracked_write, local.data())) {
		return {};
	}
	auto& log = capture.Manifest();
	log.Printf("Depth pyramid source at +0x10; inline sampler and coordinate scales use the captured CS and SGPRs.\n");
	constexpr std::array Offsets {0x10u, 0x50u, 0x90u, 0x30u, 0x70u};
	CapturedWrites outputs;
	outputs.fully_described = true;
	for (const auto offset: std::span(Offsets).first(four_outputs ? Offsets.size() : 3u)) {
		const bool writable = offset != Offsets[0];
		const auto role = fmt::format("depth-pyramid-local-{:04x}", offset);
		ShaderTextureResource texture {};
		std::memcpy(texture.fields, local.data() + offset / sizeof(uint32_t), sizeof(texture.fields));
		capture.Save((role + "-tsharp.bin").c_str(), AddOffset(local_address, offset),
		             std::as_bytes(std::span(texture.fields)));
		LogTexture(log, role.c_str(), texture, false);
		log.Printf("%s %s, metadata VA 0x%" PRIx64 " pipe-aligned %u raw pitch/depth 0x%08x\n",
		           role.c_str(), writable ? "write-capable" : "read-only", texture.MetaAddr() << 8u,
		           texture.MetaPipeAligned(), texture.fields[4]);
		const bool plain_float = texture.Type() == Prospero::ImageType::kColor2D &&
		                         texture.Format() == Prospero::BufferFormat::k32Float &&
		                         texture.TileMode() != Prospero::TileMode::kDepth &&
		                         !texture.MetaCompress() && !texture.WriteCompress() &&
		                         texture.MetaAddr() == 0;
		const auto allocation = plain_float ? PipelineImageAllocation(texture) : std::nullopt;
		LogAllocation(log, (role + "-allocation").c_str(), allocation.value_or(MemoryRange {}),
		              earlier, untracked_write, writable);
		if (!allocation) {
			outputs.fully_described &= !writable;
			continue;
		}
		auto range = *allocation;
		const auto level = texture.BaseLevel();
		if (level == texture.LastLevel() && texture.TileMode() != Prospero::TileMode::kLinear) {
			const TileSurfaceDescription desc {
			    texture.Format(), texture.TileMode(), TileSurfaceDimension::Dim2D,
			    uint32_t {texture.Width5()} + 1u, uint32_t {texture.Height5()} + 1u,
			    1u, uint32_t {texture.MaxMip()} + 1u, 1u,
			};
			TileSurfaceLayout layout {};
			std::array<TileMipLayout, 16> mips {};
			if (TileGetTiledTextureLayout(desc, layout, mips.data())) {
				const auto& mip = mips[level];
				range = {AddOffset(allocation->address, mip.offset), mip.size};
				log.Printf("%s level %u physical offset 0x%" PRIx64 " pitch %u padded rows %u "
				           "tail %u origin %u,%u\n", role.c_str(), level, mip.offset, mip.pitch,
				           mip.height, level >= layout.first_tail_level, mip.tail_x, mip.tail_y);
			}
		}
		LogAllocation(log, role.c_str(), range, earlier, untracked_write, writable);
		const auto bytes = range.bytes <= 0x20000u ? range.bytes : 0x1000u;
		const auto filename = fmt::format("{}-before.{}.bin", role, bytes == range.bytes ? "storage" : "prefix");
		CaptureTexture(capture, filename.c_str(), MemoryRange {range.address, bytes}, earlier, untracked_write);
		if (writable && ValidRange(range) &&
		    std::ranges::none_of(outputs.WrittenRanges(), [&](const auto& saved) {
			    return saved.address == range.address && saved.bytes == range.bytes;
		    })) {
			outputs.Append(range);
		} else if (writable && !ValidRange(range)) {
			outputs.fully_described = false;
		}
	}
	return outputs;
}

CapturedWrites CaptureScalarReciprocals(Capture& capture, const NeoQueue::DirectCompute& dispatch,
                                         std::span<const PriorWrite> earlier, bool untracked_write) {
	const auto lo = dispatch.user_sgprs[2];
	const auto hi = dispatch.user_sgprs[3];
	const auto address = lo && hi ? NeoPm4::DecodeAddress(*lo, *hi) : 0;
	std::array<uint32_t, 6> srt {};
	const MemoryRange root {address, sizeof(srt)};
	if ((address & 7u) != 0 ||
	    !CaptureTexture(capture, "scalar-reciprocals-srt.bin", root, earlier, untracked_write,
	                    srt.data())) {
		return {};
	}
	auto& log = capture.Manifest();
	const auto frame = NeoPm4::DecodeAddress(srt[4], srt[5]);
	constexpr std::array offsets {0x48u, 0x50u};
	for (const auto offset : offsets) {
		const auto input = AddOffset(frame, offset);
		if ((input & 3u) != 0 || input == 0) {
			log.Printf("scalar input at frame+0x%02x has an invalid guest address\n", offset);
			continue;
		}
		const auto name = fmt::format("scalar-reciprocals-frame-{:04x}.bin", offset);
		uint32_t value {};
		if (CaptureTexture(capture, name.c_str(), MemoryRange {input, sizeof(value)}, earlier,
		                   untracked_write, &value)) {
			log.Printf("scalar input at frame+0x%02x raw 0x%08x\n", offset, value);
		}
	}

	ShaderBufferResource view {};
	std::memcpy(view.fields, srt.data(), sizeof(view.fields));
	log.Printf("scalar reciprocals destination V# base 0x%" PRIx64 " stride %u records %u"
	           " fields %08x %08x %08x %08x\n",
	           view.Base48(), view.Stride(), view.NumRecords(), view.fields[0], view.fields[1],
	           view.fields[2], view.fields[3]);
	const MemoryRange output {view.Base48(), 4u * sizeof(uint32_t)};
	if (view.Type() != 0 || view.SwizzleEnabled() || view.AddTid() ||
	    view.GetSize() < output.bytes || (output.address & 3u) != 0 || !ValidRange(output)) {
		log.Printf("scalar reciprocals destination does not describe a contiguous 16-byte store\n");
		return {};
	}
	LogAllocation(log, "scalar reciprocals destination", output, earlier, untracked_write, true);
	capture.Read("scalar-reciprocals-output-before.storage.bin", output);
	const bool root_has_pending_writer = std::ranges::any_of(earlier, [&](const auto& write) {
		return root.address < write.range.address + write.range.bytes &&
		       write.range.address < root.address + root.bytes;
	});
	return untracked_write || root_has_pending_writer ? CapturedWrites {} : CapturedWrites {output};
}

CapturedWrites CaptureMultiMipClear(Capture& capture, const NeoQueue::DirectCompute& dispatch,
                                    std::span<const PriorWrite> earlier, bool untracked_write) {
	const auto lo = dispatch.user_sgprs[0];
	const auto hi = dispatch.user_sgprs[1];
	const auto address = lo && hi ? NeoPm4::DecodeAddress(*lo, *hi) : 0;
	std::array<uint32_t, 0x88u / sizeof(uint32_t)> srt {};
	if ((address & 7u) != 0 ||
	    !CaptureTexture(capture, "multi-mip-clear-srt.bin", MemoryRange {address, sizeof(srt)},
	                    earlier, untracked_write, srt.data())) {
		return {};
	}
	auto& log = capture.Manifest();
	const auto constants = NeoPm4::DecodeAddress(srt[0x80u / 4u], srt[0x84u / 4u]);
	const MemoryRange scalar_pair {AddOffset(constants, 0x18u), 8u};
	std::array<uint32_t, 2> values {};
	if ((scalar_pair.address & 7u) == 0 &&
	    CaptureTexture(capture, "multi-mip-clear-constants-plus-0018.bin", scalar_pair, earlier,
	                    untracked_write, values.data())) {
		log.Printf("Multi-mip clear raw constants 0x%08x 0x%08x\n", values[0], values[1]);
	}
	const uint32_t side = dispatch.launch.counts[0] * 8u;
	constexpr uint32_t TextureBytes = sizeof(ShaderTextureResource);
	const std::array writes_side {side * 2u, side / 4u, side / 2u, side};
	CapturedWrites outputs;
	outputs.fully_described = true;
	const auto append = [&](MemoryRange range) {
		if (std::ranges::none_of(outputs.WrittenRanges(), [&](const auto& written) {
			    return written.address == range.address && written.bytes == range.bytes;
		    })) {
			outputs.Append(range);
		}
	};
	for (size_t i = 0; i < writes_side.size(); ++i) {
		const auto offset = static_cast<uint32_t>(i) * TextureBytes;
		const auto role = fmt::format("multi-mip-clear-{:04x}", offset);
		ShaderTextureResource texture {};
		std::memcpy(texture.fields, srt.data() + offset / 4u, TextureBytes);
		capture.Save((role + "-tsharp.bin").c_str(), AddOffset(address, offset),
		             std::as_bytes(std::span(texture.fields)));
		LogTexture(log, role.c_str(), texture, false);
		log.Printf("%s store grid %ux%u dmask3, raw pitch/depth 0x%08x metadata VA 0x%" PRIx64
		           " pipe-aligned %u\n", role.c_str(), writes_side[i], writes_side[i], texture.fields[4],
		           texture.MetaAddr() << 8u, texture.MetaPipeAligned());
		const auto allocation = PipelineImageAllocation(texture, 128u * 1024u * 1024u);
		LogAllocation(log, (role + "-allocation").c_str(), allocation.value_or(MemoryRange {}),
		              earlier, untracked_write, true);
		if (!allocation) {
			outputs.fully_described = false;
			continue;
		}
		auto selected = *allocation;
		const auto level = texture.BaseLevel();
		if (level == texture.LastLevel() && texture.TileMode() != Prospero::TileMode::kLinear) {
			const TileSurfaceDescription desc {
			    texture.Format(), texture.TileMode(), TileSurfaceDimension::Dim2D,
			    uint32_t {texture.Width5()} + 1u, uint32_t {texture.Height5()} + 1u,
			    1u, uint32_t {texture.MaxMip()} + 1u, 1u,
			};
			TileSurfaceLayout layout {};
			std::array<TileMipLayout, 16> mips {};
			if (TileGetTiledTextureLayout(desc, layout, mips.data())) {
				const auto& mip = mips[level];
				selected = {AddOffset(allocation->address, mip.offset), mip.size};
				log.Printf("%s selected level %u offset 0x%" PRIx64 " pitch %u padded rows %u "
				           "tail %u origin %u,%u\n", role.c_str(), level, mip.offset, mip.pitch,
				           mip.height, level >= layout.first_tail_level, mip.tail_x, mip.tail_y);
			}
		}
		if (!ValidRange(selected)) {
			outputs.fully_described = false;
			continue;
		}
		for (const auto& prior: outputs.WrittenRanges()) {
			if (selected.address < prior.address + prior.bytes &&
			    prior.address < selected.address + selected.bytes) {
				log.Printf("%s selected storage overlaps another output or shared tail block\n", role.c_str());
			}
		}
		LogAllocation(log, role.c_str(), selected, earlier, untracked_write, true);
		const auto bytes = selected.bytes <= 0x20000u ? selected.bytes : 0x1000u;
		const auto filename = fmt::format("{}-before.{}.bin", role,
		                                  bytes == selected.bytes ? "storage" : "prefix");
		CaptureTexture(capture, filename.c_str(), MemoryRange {selected.address, bytes}, earlier,
		               untracked_write);
		append(selected);
		if (texture.MetaAddr() != 0 || texture.MetaCompress() || texture.WriteCompress()) {
			const auto metadata = PipelineMetadataAllocation(texture);
			LogAllocation(log, (role + "-metadata").c_str(), metadata.value_or(MemoryRange {}),
			              earlier, untracked_write, true);
			if (metadata) {
				CaptureTexture(capture, (role + "-metadata-before.prefix.bin").c_str(),
				               MemoryRange {metadata->address, std::min<uint64_t>(metadata->bytes, 4096u)},
				               earlier, untracked_write);
				append(*metadata);
			} else {
				outputs.fully_described = false;
			}
		}
	}
	return outputs;
}

struct BufferPipelineCapture {
	size_t descriptor_count;
	uint32_t output_mask;
	size_t scalar_bytes;
	std::optional<size_t> arguments_slot;
	size_t root_slot = 2;
	bool scalar_pointer_first = false;
};

CapturedWrites CaptureTileListArguments(Capture& capture, const NeoQueue::DirectCompute& dispatch,
                                        std::span<const PriorWrite> earlier, bool untracked_write) {
	if (!dispatch.user_sgprs[0] || !dispatch.user_sgprs[1]) {
		return {};
	}
	const auto address = NeoPm4::DecodeAddress(*dispatch.user_sgprs[0], *dispatch.user_sgprs[1]);
	std::array<ShaderBufferResource, 2> views {};
	const MemoryRange root {address, sizeof(views)};
	if ((address & 7u) != 0 ||
	    !CaptureTexture(capture, "tile-list-arguments-srt.bin", root, earlier, untracked_write,
	                    views.data()) ||
	    HasPriorVolumeWrite(root, earlier)) {
		return {};
	}
	CapturedWrites outputs;
	outputs.fully_described = true;
	for (size_t slot = 0; slot < views.size(); ++slot) {
		const auto& view = views[slot];
		capture.Manifest().Printf("argument V# %zu base 0x%" PRIx64 " stride %u records %u "
		                          "fields %08x %08x %08x %08x\n", slot, view.Base48(),
		                          view.Stride(), view.NumRecords(), view.fields[0], view.fields[1],
		                          view.fields[2], view.fields[3]);
		for (const auto offset: {0u, 0x20u}) {
			const MemoryRange range {AddOffset(view.Base48(), offset), 3u * sizeof(uint32_t)};
			if (view.Type() != 0 || view.SwizzleEnabled() || view.AddTid() ||
			    view.GetSize() < offset + range.bytes || (range.address & 3u) != 0 ||
			    !ValidRange(range)) {
				outputs.fully_described = false;
				continue;
			}
			const auto name = fmt::format("tile-list-arguments-{}-{:02x}-before.bin", slot, offset);
			CaptureTexture(capture, name.c_str(), range, earlier, untracked_write);
			outputs.Append(range);
		}
	}
	return outputs;
}

CapturedWrites CaptureBufferPipeline(Capture& capture, const BufferPipelineCapture& profile,
                                     const NeoQueue::ComputeRegisters& dispatch,
                                     std::span<const PriorWrite> earlier, bool untracked_write,
                                     std::span<const uint64_t> captured_prefix_bytes = {}) {
	const auto lo = dispatch.user_sgprs[profile.root_slot];
	const auto hi = dispatch.user_sgprs[profile.root_slot + 1u];
	const auto srt = lo && hi ? NeoPm4::DecodeAddress(*lo, *hi) : 0;
	constexpr size_t DescriptorWords = sizeof(ShaderBufferResource) / sizeof(uint32_t);
	std::array<uint32_t, 7 * DescriptorWords + 2> contents {};
	const size_t descriptors = profile.descriptor_count * DescriptorWords;
	const size_t scalar_words = profile.scalar_bytes == 0 ? 0u : 2u;
	const size_t scalar_word = profile.scalar_pointer_first ? 0u : descriptors;
	const size_t first_descriptor = profile.scalar_pointer_first ? scalar_words : 0u;
	const MemoryRange root {srt, (descriptors + scalar_words) * sizeof(uint32_t)};
	if ((srt & 7u) != 0 || !capture.Read("cs-srt.bin", root, contents.data())) {
		return {};
	}
	auto& log = capture.Manifest();
	LogAllocation(log, "SRT", root, earlier, untracked_write, false);
	if (profile.scalar_bytes != 0) {
		const MemoryRange scalars {
		    NeoPm4::DecodeAddress(contents[scalar_word], contents[scalar_word + 1]), profile.scalar_bytes,
		};
		LogAllocation(log, "scalars", scalars, earlier, untracked_write, false);
		capture.Read("cs-constants.bin", scalars);
	}

	CapturedWrites outputs;
	outputs.fully_described = true;
	for (size_t slot = 0; slot < profile.descriptor_count; ++slot) {
		ShaderBufferResource view;
		std::memcpy(view.fields, contents.data() + first_descriptor + slot * DescriptorWords, sizeof(view.fields));
		const bool output = (profile.output_mask & (1u << slot)) != 0;
		const auto name = fmt::format("buffer-{}-before.storage.bin", slot);
		const auto bytes = profile.arguments_slot == slot ? 12u : view.GetSize();
		const MemoryRange range {view.Base48(), bytes};
		log.Printf("V# %zu base 0x%" PRIx64 " stride %u records %u fields %08x %08x %08x %08x %s\n",
		           slot, view.Base48(), view.Stride(), view.NumRecords(), view.fields[0],
		           view.fields[1], view.fields[2], view.fields[3], output ? "write-capable" : "read-only");
		const bool described = view.Type() == 0 && !view.SwizzleEnabled() && !view.AddTid() &&
		                       view.GetSize() >= bytes && ValidRange(range);
		const auto prefix = slot < captured_prefix_bytes.size() ? captured_prefix_bytes[slot] : 0u;
		const auto captured = prefix == 0u ? range : MemoryRange {range.address, std::min(prefix, range.bytes)};
		CaptureTexture(capture, name.c_str(), described ? std::optional {captured} : std::nullopt,
		               earlier, untracked_write);
		if (output && described) {
			outputs.Append(range);
		} else if (output) {
			outputs.fully_described = false;
		}
	}
	return outputs;
}

std::optional<MemoryRange> CaptureTextureWriter(Capture&                       capture,
                                               const NeoCurveResources::Profile& profile,
                                               const NeoQueue::DirectCompute& dispatch,
                                               std::span<const PriorWrite>    earlier,
                                               bool                           untracked_write) {
	auto& log = capture.Manifest();
	if (!NeoCurveResources::MatchesLaunch(dispatch)) {
		log.Printf("1D texture writer has an unexpected launch or user SGPR state\n");
		return std::nullopt;
	}

	const auto srt_address = NeoPm4::DecodeAddress(*dispatch.user_sgprs[2], *dispatch.user_sgprs[3]);
	NeoCurveResources::Srt srt {};
	if ((srt_address & 7u) != 0 || !capture.Read("cs-srt.bin", {srt_address, sizeof(srt)}, srt.data())) {
		return std::nullopt;
	}
	ShaderBufferResource  coefficients;
	ShaderTextureResource output;
	std::memcpy(coefficients.fields, srt.data(), sizeof(coefficients.fields));
	std::memcpy(output.fields, srt.data() + 4, sizeof(output.fields));
	capture.Save("coefficients-vsharp.bin", srt_address,
	             std::as_bytes(std::span(coefficients.fields)));
	capture.Save("output-tsharp.bin", AddOffset(srt_address, 0x10),
	             std::as_bytes(std::span(output.fields)));
	LogTexture(log, "output", output, false);
	log.Printf("output T# metadata address 0x%" PRIx64 " array pitch %u raw pitch/depth 0x%08x\n",
	           output.MetaAddr() << 8u, output.ArrayPitch(), output.fields[4]);

	const MemoryRange coefficients_range {coefficients.Base48(), profile.coefficient_bytes};
	log.Printf("coefficients V# base 0x%" PRIx64 " accessed bytes %" PRIu64
	           " descriptor bytes %" PRIu64 " stride %u records %u format %u type %u swizzle %u\n",
	           coefficients_range.address, coefficients_range.bytes, coefficients.GetSize(),
	           coefficients.Stride(), coefficients.NumRecords(), coefficients.RawFormat(),
	           coefficients.Type(), coefficients.SwizzleEnabled());
	if (coefficients.GetSize() >= coefficients_range.bytes && coefficients.Type() == 0 &&
	    !coefficients.SwizzleEnabled() && !coefficients.AddTid() &&
	    (coefficients_range.address & 3u) == 0) {
		CaptureTexture(capture, "coefficients.bin", coefficients_range, earlier, untracked_write);
	} else {
		log.Printf("coefficient descriptor does not cover the contiguous scalar load window\n");
	}

	const auto constants_address = NeoPm4::DecodeAddress(srt[12], srt[13]);
	NeoCurveResources::Constants constants {};
	if ((constants_address & 7u) != 0) {
		log.Printf("1D texture writer has an unaligned scalar constants pointer\n");
	} else if (capture.Read("cs-constants-0000-0010.bin", {constants_address, sizeof(constants)},
	                        constants.data())) {
		const auto active =
		    std::min(constants[1], dispatch.launch.counts[0] * *dispatch.thread_registers[0]);
		log.Printf("active count %u, dispatched write lanes %u, output width %u\n", constants[1],
		           active, uint32_t {output.Width5()} + 1u);
	}

	// KyTy's 1D storage images have a one-row 2D backing with the same standard tile layout.
	const auto mode = output.TileMode();
	if (output.Height5() != 0 || output.fields[4] != 0 || output.ArrayPitch() != 0 ||
	    output.MetaAddr() != 0 ||
	    (mode != Prospero::TileMode::kLinear && mode != Prospero::TileMode::kStandard4KB &&
	     mode != Prospero::TileMode::kStandard64KB && mode != Prospero::TileMode::kRenderTarget)) {
		log.Printf("1D output storage footprint unavailable for this descriptor shape\n");
		return std::nullopt;
	}
	const auto range = TextureRange(output, Prospero::ImageType::kColor1D);
	if (!range || range->bytes > MaxTextureBytes) {
		log.Printf("1D output storage footprint is invalid or outside the capture limit\n");
		return std::nullopt;
	}
	const bool readable = LibKernel::Memory::CheckGuestMemoryRange(range->address, range->bytes, false);
	const bool writable = LibKernel::Memory::CheckGuestMemoryRange(range->address, range->bytes, true);
	log.Printf("1D output bounds 0x%" PRIx64 "..0x%" PRIx64 " (end exclusive), size %" PRIu64
	           " bytes, readable %u writable %u\n",
	           range->address, range->address + range->bytes, range->bytes, readable, writable);
	if (readable) {
		CaptureTexture(capture, "output-before.storage.bin", range, earlier, untracked_write);
	}
	return range;
}

void LogComputeRegisters(Common::File& log, const NeoQueue::ComputeRegisters& dispatch) {
	for (size_t i = 0; i < 3; ++i) {
		LogOptional(log, fmt::format("COMPUTE_NUM_THREAD_{}", "XYZ"[i]).c_str(),
		            dispatch.thread_registers[i]);
		LogOptional(log, fmt::format("COMPUTE_START_{}", "XYZ"[i]).c_str(), dispatch.start[i]);
	}
	LogOptional(log, "COMPUTE_PGM_RSRC1", dispatch.rsrc1);
	LogOptional(log, "COMPUTE_PGM_RSRC2", dispatch.rsrc2);
	LogOptional(log, "COMPUTE_PGM_RSRC3", dispatch.rsrc3);
	if (dispatch.rsrc2) {
		const auto value = *dispatch.rsrc2;
		log.Printf("user SGPR count %u TGID X/Y/Z %u/%u/%u TG_SIZE %u TIDIG_COMP_CNT %u "
		           "scratch %u LDS blocks %u\n",
		           KYTY_PM4_GET(value, COMPUTE_PGM_RSRC2, USER_SGPR),
		           KYTY_PM4_GET(value, COMPUTE_PGM_RSRC2, TGID_X_EN),
		           KYTY_PM4_GET(value, COMPUTE_PGM_RSRC2, TGID_Y_EN),
		           KYTY_PM4_GET(value, COMPUTE_PGM_RSRC2, TGID_Z_EN),
		           KYTY_PM4_GET(value, COMPUTE_PGM_RSRC2, TG_SIZE_EN),
		           KYTY_PM4_GET(value, COMPUTE_PGM_RSRC2, TIDIG_COMP_CNT),
		           KYTY_PM4_GET(value, COMPUTE_PGM_RSRC2, SCRATCH_EN),
		           KYTY_PM4_GET(value, COMPUTE_PGM_RSRC2, LDS_SIZE));
	}
	for (size_t i = 0; i < dispatch.user_sgprs.size(); ++i) {
		LogOptional(log, fmt::format("COMPUTE_USER_DATA_{}", i).c_str(), dispatch.user_sgprs[i]);
	}
}

std::optional<GuestShaderProgram> CaptureComputeProgram(Capture& capture,
                                                        const NeoQueue::ComputeRegisters& dispatch) {
	auto& log = capture.Manifest();
	LogComputeRegisters(log, dispatch);
	if (!dispatch.program_guest_va) {
		log.Printf("CS program address not established in this submission\n");
		return {};
	}
	auto program = ShaderCopyGuestProgram(*dispatch.program_guest_va, 16u * 1024u);
	if (!program || program->type != Prospero::ShaderBinaryType::kCs) {
		log.Printf("CS program 0x%" PRIx64 " has no verified code snapshot\n",
		           *dispatch.program_guest_va);
		return {};
	}
	log.Printf("CS program 0x%" PRIx64 " hash %016" PRIx64 " DWORDs %zu scratch DWORDs %u\n",
	           *dispatch.program_guest_va, program->hash, program->words.size(),
	           program->scratch_size_dwords);
	const auto name = fmt::format("CS_{:016x}.bin", program->hash);
	capture.Save(name.c_str(), *dispatch.program_guest_va,
	             std::as_bytes(std::span(program->words)));
	return program;
}

struct VisibilityCapture {
	uint64_t hash;
	size_t words;
	uint32_t rsrc1;
	uint32_t rsrc2;
	size_t root4_bytes;
	size_t scene_bytes;
	size_t render_bytes;
	uint32_t vertex_bytes;
	bool writes_list = true;
};

constexpr std::array VisibilityCaptures {
    VisibilityCapture {0x2a1be7bc6e4ece70ull, 5572, 0x402c024b, 0x808e, 0x58, 0x3cc, 0x8c, 64},
    VisibilityCapture {0xbfe7e10794ccfb00ull, 4844, 0x402c020a, 0x008e, 0x58, 0x3cc, 0x8c, 64},
    VisibilityCapture {0x292fe274938575f6ull, 2640, 0x402c024b, 0x808e, 0x58, 0x3cc, 0x8c, 64},
    VisibilityCapture {0x691bdbd97fda1db1ull, 3120, 0x402c0209, 0x008e, 0x58, 0x3cc, 0x84, 16, false},
    VisibilityCapture {0xd772dbac4e54011aull, 3136, 0x402c0209, 0x008e, 0x58, 0x3cc, 0x84, 16, false},
    VisibilityCapture {0x70f062bd9332f288ull, 3040, 0x402c02cb, 0x808e, 0x58, 0x3cc, 0x88, 16, false},
    VisibilityCapture {0x9647d08d47d5232eull, 2916, 0x402c0204, 0x008e, 0x40, 0x118, 0x8c, 64},
};

ShaderBufferResource VisibilityDescriptor(std::span<const uint32_t> root, size_t offset) {
	ShaderBufferResource result {};
	std::memcpy(result.fields, root.data() + offset / sizeof(uint32_t), sizeof(result.fields));
	return result;
}

MemoryRange VisibilityWindow(const ShaderBufferResource& buffer, uint64_t offset, uint64_t bytes) {
	const MemoryRange allocation {buffer.Base48(), buffer.GetSize()};
	if (!ValidRange(allocation) || offset > allocation.bytes || bytes > allocation.bytes - offset) {
		return {};
	}
	return {AddOffset(allocation.address, offset), bytes};
}

MemoryRange VisibilityRecords(const ShaderBufferResource& buffer, uint32_t index, uint32_t count,
                              uint32_t stride) {
	if (buffer.Stride() != stride || (buffer.fields[1] >> 30u) != 0 || buffer.AddTid() ||
	    index > buffer.NumRecords() || count > buffer.NumRecords() - index) {
		return {};
	}
	return VisibilityWindow(buffer, uint64_t {index} * stride, uint64_t {count} * stride);
}

std::optional<MemoryRange> VisibilityOcclusionAllocation(const ShaderTextureResource& texture) {
	if (texture.Type() != Prospero::ImageType::kColor2D || texture.Format() != Prospero::BufferFormat::k32Float ||
	    texture.BaseLevel() != 0u || texture.LastLevel() != texture.MaxMip() || texture.Depth() != 0u ||
	    texture.BaseArray5() != 0u || texture.ArrayPitch() != 0u || texture.BCSwizzle() != 0u ||
	    texture.MsaaDepth() || texture.WriteCompress() || texture.MetaCompress() || texture.MetaAddr() != 0u) {
		return std::nullopt;
	}
	const auto tile = texture.TileMode();
	if (tile == Prospero::TileMode::kStandard256B && texture.Width5() == 1023u &&
	    texture.Height5() == 511u && texture.MaxMip() == 9u) {
		return PipelineImageAllocation(texture, 0x300000u);
	}
	if (tile == Prospero::TileMode::kLinear && texture.Width5() == 127u &&
	    texture.Height5() == 71u && texture.MaxMip() == 6u) {
		TileSizeAlign size {};
		TileGetTextureSize(texture.Format(), 128u, 72u, 7u, tile, &size, nullptr, nullptr);
		const MemoryRange range {texture.Base40(), size.size};
		if (size.size == 0xd900u && size.align == 256u && ValidRange(range) &&
		    (range.address & (size.align - 1u)) == 0u) {
			return range;
		}
	}
	return std::nullopt;
}

class VisibilityWindows {
public:
	VisibilityWindows(Capture& capture, std::span<const PriorWrite> earlier, bool untracked_write,
	                  size_t max_bytes = 2u * 1024u * 1024u)
	    : m_capture(capture), m_earlier(earlier), m_untracked_write(untracked_write),
	      m_limit(std::min(max_bytes, capture.Remaining())) {}

	bool Read(uint32_t group, const char* role, MemoryRange range, void* output = nullptr) {
		const auto name = fmt::format("group {} {}", group, role);
		const auto key = std::pair {range.address, range.bytes};
		auto found = m_offsets.find(key);
		if (found == m_offsets.end()) {
			LogAllocation(m_capture.Manifest(), name.c_str(), range, m_earlier, m_untracked_write, false);
			if (!ValidRange(range) || range.bytes > m_limit - m_bytes.size()) {
				m_capture.Manifest().Printf("%s has no checked window within the visibility capture budget\n",
				                           name.c_str());
				return false;
			}
			const auto offset = m_bytes.size();
			m_bytes.resize(offset + static_cast<size_t>(range.bytes));
			if (!LibKernel::Memory::TryCopyGuestMemory(range.address, m_bytes.data() + offset, range.bytes)) {
				m_bytes.resize(offset);
				return false;
			}
			found = m_offsets.emplace(key, offset).first;
		}
		if (output != nullptr) {
			std::memcpy(output, m_bytes.data() + found->second, static_cast<size_t>(range.bytes));
		}
		m_capture.Manifest().Printf("%s pre-submission VA 0x%" PRIx64 " bytes %" PRIu64 " file offset %zu\n",
		                           name.c_str(), range.address, range.bytes, found->second);
		return true;
	}

	void Save(const char* name = "cs-visibility-windows-before.bin") {
		if (!m_bytes.empty()) {
			m_capture.Save(name, 0, m_bytes);
		}
	}

private:
	Capture& m_capture;
	std::span<const PriorWrite> m_earlier;
	bool m_untracked_write;
	size_t m_limit;
	std::vector<std::byte> m_bytes;
	std::map<std::pair<uint64_t, uint64_t>, size_t> m_offsets;
};

void CaptureVisibilityLanes(VisibilityWindows& windows, uint32_t group,
                            const VisibilityCapture& profile, uint32_t base_thread,
                            std::span<const uint32_t> record, const ShaderBufferResource& arena,
                            const ShaderBufferResource& views) {
	const auto lane_base = base_thread + group * 64u - record[0x3c / 4];
	const auto count = record[0x40 / 4];
	const auto front = lane_base < count ? lane_base : 0;
	const auto lanes = lane_base < count ? std::min(64u, count - lane_base)
	                                    : lane_base > UINT32_MAX - 63u
	                                          ? std::min(count, lane_base + 64u) : 0;
	if (lanes == 0 || (lane_base < count && lane_base > UINT32_MAX - 63u)) {
		return;
	}
	const auto view_slot = record[0x28 / 4];
	const auto inline_base = record[0x2c / 4];
	if (view_slot != 0) {
		ShaderBufferResource view {};
		if (windows.Read(group, "instance V#", VisibilityRecords(views, view_slot, 1, 16), view.fields)) {
			windows.Read(group, "instance records",
			             VisibilityRecords(view, front, lanes, profile.vertex_bytes));
		}
	} else if (inline_base != UINT32_MAX) {
		windows.Read(group, "inline instance records",
		             VisibilityWindow(arena, inline_base + uint64_t {front} * profile.vertex_bytes,
		                              uint64_t {lanes} * profile.vertex_bytes));
	}
}

CapturedWrites CaptureVisibility(Capture& capture, const VisibilityCapture& profile,
                                 const NeoQueue::DirectCompute& dispatch,
                                 std::span<const PriorWrite> earlier, bool untracked_write) {
	const auto& [groups, groups_y, groups_z] = dispatch.launch.counts;
	auto& log = capture.Manifest();
	const auto group_limit = profile.hash == 0xd772dbac4e54011aull ? 1331u :
	                         profile.hash == 0x70f062bd9332f288ull ? 4096u : 512u;
	if (dispatch.launch.initiator != 0x41u || groups_y != 1u || groups_z != 1u ||
	    groups == 0 || groups > group_limit || dispatch.rsrc1 != profile.rsrc1 ||
	    dispatch.rsrc2 != profile.rsrc2 || dispatch.rsrc3 != 0u ||
	    dispatch.thread_registers != std::array<std::optional<uint32_t>, 3> {64u, 1u, 1u} ||
	    std::ranges::any_of(dispatch.start, [](auto value) { return value.value_or(0) != 0; }) ||
	    !dispatch.user_sgprs[6]) {
		log.Printf("Visibility capture skipped, launch differs from the measured wave64 shape\n");
		return {};
	}
	log.Printf("Visibility windows are checked pre-submission bytes. In-arena writes are unresolved.\n");
	std::array<uint32_t, 0x30u / 4> root0 {};
	std::array<uint32_t, 0x1160u / 4> root2 {};
	std::array<uint32_t, 0x58u / 4> root4 {};
	const auto read = [&](const char* name, size_t slot, size_t size, void* data) {
		const auto low = dispatch.user_sgprs[slot];
		const auto high = dispatch.user_sgprs[slot + 1u];
		if (!low || !high || *high > 0xffffu || (*low & 7u) != 0) {
			return false;
		}
		const MemoryRange range {NeoPm4::DecodeAddress(*low, *high), size};
		LogAllocation(log, name, range, earlier, untracked_write, false);
		return capture.Read(name, range, data);
	};
	if (!read("cs-root-s0-before.bin", 0, sizeof(root0), root0.data()) ||
	    !read("cs-root-s2-before.bin", 2, sizeof(root2), root2.data()) ||
	    !read("cs-root-s4-before.bin", 4, profile.root4_bytes, root4.data())) {
		return {};
	}
	if (profile.root4_bytes == 0x58u) {
		const MemoryRange transform {NeoPm4::DecodeAddress(root4[0x50 / 4], root4[0x54 / 4]), 0x1a0u};
		LogAllocation(log, "visibility view transform", transform, earlier, untracked_write, false);
		capture.Read("cs-view-transform-before.bin", transform);
	}
	const auto capture_scalar = [&](const char* name, size_t offset, uint32_t bytes) {
		const auto buffer = VisibilityDescriptor(root2, offset);
		const auto range = VisibilityRecords(buffer, 0, 1, bytes);
		LogAllocation(log, name, range, earlier, untracked_write, false);
		capture.Read(name, range);
	};
	if (profile.root4_bytes == 0x58u) {
		capture_scalar("cs-s2-vsharp-0100-before.bin", 0x100u, 20);
	}
	if (profile.rsrc2 == 0x808eu) {
		capture_scalar("cs-s2-vsharp-0090-before.bin", 0x90u, 44);
	}
	if (profile.vertex_bytes == 16u) {
		capture_scalar("cs-s2-vsharp-04f0-before.bin", 0x4f0u, 248);
	}
	const auto arena = VisibilityDescriptor(root2, 0x560);
	const auto writer = VisibilityDescriptor(root2, 0x1150);
	const auto group_table = VisibilityDescriptor(root4, 0);
	if (arena.Stride() != 1u || arena.fields[3] != 0x30005004u ||
	    (arena.fields[1] >> 30u) != 0 || !std::ranges::equal(arena.fields, writer.fields) ||
	    group_table.NumRecords() != groups || group_table.fields[3] != 0x5204u) {
		log.Printf("Visibility capture skipped, scene arena or group table differs from the measured layout\n");
		return {};
	}
	log.Printf("Visibility arena V# aliases at s2+0x560/+0x1150, VA 0x%" PRIx64 " declared bytes %" PRIu64 "\n",
	           arena.Base48(), arena.GetSize());
	std::vector<uint32_t> group_offsets(groups);
	const auto group_range = VisibilityRecords(group_table, 0, groups, 4);
	LogAllocation(log, "visibility group table", group_range, earlier, untracked_write, false);
	if (!capture.Read("cs-group-offsets-before.bin", group_range, group_offsets.data())) {
		return {};
	}
	CapturedWrites writes;
	for (const auto offset: {0x10u, 0x20u, 0x30u, 0x40u}) {
		const bool feedback = profile.rsrc2 == 0x808eu;
		if ((offset == 0x40u && !feedback) || (offset != 0x40u && !profile.writes_list)) {
			continue;
		}
		const auto buffer = VisibilityDescriptor(root4, offset);
		const MemoryRange range {buffer.Base48(), buffer.GetSize()};
		const auto name = fmt::format("visibility output s4+0x{:02x}", offset);
		LogAllocation(log, name.c_str(), range, earlier, untracked_write, true);
		if (ValidRange(range)) {
			writes.Append(range);
			if (offset == 0x20u && buffer.Stride() == 16u && range.bytes == 0x80000u &&
			    buffer.fields[3] == 0x5204u &&
			    std::ranges::none_of(earlier, [&](const auto& write) {
				    return range.address < write.range.address + write.range.bytes &&
				           write.range.address < range.address + range.bytes;
			    })) {
				capture.ReadVolumeBacking("cs-visibility-append-list-before.storage.bin", range);
			}
		}
	}
	const auto views = VisibilityDescriptor(root0, 0x20);
	const auto textures = VisibilityDescriptor(root0, 0x10);
	const auto objects = VisibilityDescriptor(root2, 0x590);
	const auto feedback_table = VisibilityDescriptor(root2, 0x190);
	const auto append_list = VisibilityDescriptor(root4, 0x20u);
	const bool no_append_bfe7 = profile.hash == 0xbfe7e10794ccfb00ull &&
	                            append_list.Stride() == 16u && append_list.NumRecords() == 0u &&
	                            append_list.fields[3] == 0x5204u;
	const bool completion_feedback = profile.hash == 0x70f062bd9332f288ull;
	if (completion_feedback) {
		const auto capture_table = [&](const char* name, const ShaderBufferResource& view,
		                               uint32_t count, uint32_t stride, bool writable) {
			if (view.NumRecords() == count && view.fields[3] == 0x5204u) {
				const auto range = VisibilityRecords(view, 0u, count, stride);
				if (ValidRange(range)) {
					LogAllocation(log, name, range, earlier, untracked_write, writable);
					capture.ReadVolumeBacking(name, range);
				}
			}
		};
		capture_table("cs-visibility-feedback-objects-before.storage.bin", VisibilityDescriptor(root2, 0x0u),
		              1024u, 64u, false);
		capture_table("cs-visibility-feedback-before.storage.bin", VisibilityDescriptor(root4, 0x40u),
		              802u, 8u, true);
	}
	VisibilityWindows windows(capture, earlier, untracked_write, (groups > 512u ? 4u : 2u) * 1024u * 1024u);
	std::map<uint32_t, ShaderTextureResource> occlusion_views;
	for (uint32_t group = 0; group < groups; ++group) {
		std::array<uint32_t, 0x5cu / 4> record {};
		if (!windows.Read(group, "scene group record", VisibilityWindow(arena, group_offsets[group], sizeof(record)),
		                  record.data())) {
			continue;
		}
		std::array<uint32_t, 0x3ccu / 4> scene {};
		const bool scene_read = windows.Read(group, "nested scene record",
		                                    VisibilityWindow(arena, record[0], profile.scene_bytes), scene.data());
		std::array<uint32_t, 0x8cu / 4> render {};
		const bool have_render = windows.Read(group, "nested render record",
		                                      VisibilityWindow(arena, record[2], profile.render_bytes), render.data());
		const bool unsplit = scene_read && have_render && scene[0x114u / 4u] == 0x160u;
		const bool split_scene = no_append_bfe7 && scene_read && have_render &&
		                         scene[0x114u / 4u] == 0x1a3u && record[0] != record[1] &&
		                         render[0x7cu / 4u] == 0u;
		std::array<uint32_t, 0x3ccu / 4> alternate_scene {};
		const bool have_alternate = split_scene && windows.Read(
		    group, "secondary nested scene record", VisibilityWindow(arena, record[1], sizeof(alternate_scene)),
		    alternate_scene.data());
		const bool has_feedback_rows = profile.hash == 0x292fe274938575f6ull ||
		    (profile.hash == 0x2a1be7bc6e4ece70ull && record[3] == UINT32_MAX && record[4] == UINT32_MAX &&
		     record[5] == UINT32_MAX && record[6] == UINT32_MAX);
		const bool feedback_rows = has_feedback_rows && unsplit && record[0] == record[1] &&
		                           record[0x50u / 4u] == 1u && render[0x68u / 4u] == 1u &&
		                           render[0x78u / 4u] == 0u && render[0x7cu / 4u] == 2u;
		const bool visibility_rows = (unsplit || split_scene) &&
		    (profile.hash == 0xbfe7e10794ccfb00ull || profile.hash == 0x2a1be7bc6e4ece70ull ||
		     profile.hash == 0x9647d08d47d5232eull);
		const auto row_endpoints = std::span(render).subspan(0x6cu / 4u, 4u);
		const auto row_base = uint64_t {render[0x68u / 4u]};
		const bool weighted_rows = unsplit &&
		    (profile.hash == 0x691bdbd97fda1db1ull || profile.hash == 0xd772dbac4e54011aull) &&
		    std::ranges::is_sorted(row_endpoints) && row_base + row_endpoints.back() <= record[0x50u / 4u];
		if (visibility_rows || weighted_rows || (completion_feedback && unsplit)) {
			const auto count = uint64_t {record[0x40u / 4u]};
			const auto rows = uint64_t {record[0x50u / 4u]};
			constexpr uint64_t CategoryCount = 4u;
			const auto category_row_end = row_base + row_endpoints.back() +
			                              (CategoryCount - 1u) * render[0x80u / 4u];
			const auto writable_rows = split_scene && category_row_end <= 32u
			                               ? std::max(rows, category_row_end) : rows;
			if (visibility_rows && record[0x34u / 4u] != UINT32_MAX && count != 0u) {
				windows.Read(group, "instance visibility mask",
				             VisibilityWindow(arena, record[0x34u / 4u], ((count + 31u) / 32u) * 4u));
			}
			if (completion_feedback) {
				const auto completion_row = uint64_t {render[0x84u / 4u]};
				const auto row_count = std::max<uint64_t>(completion_row, *std::ranges::max_element(row_endpoints));
				const auto counter_base = uint64_t {record[0x24u / 4u]} + row_base * 24u;
				windows.Read(group, "arena completion counter preimage",
				             VisibilityWindow(arena, counter_base + completion_row * 24u, 8u));
				if (row_count != 0u) {
					windows.Read(group, "arena row counter preimage",
					             VisibilityWindow(arena, counter_base, row_count * 24u));
				}
				if (completion_row != 0u) {
					windows.Read(group, "arena row weights",
					             VisibilityWindow(arena, record[0x54u / 4u], completion_row * 4u));
					windows.Read(group, "arena row aggregate preimage",
					             VisibilityWindow(arena, uint64_t {record[0x58u / 4u]} + row_base * 16u, completion_row * 16u));
				}
			} else if (rows != 0u) {
				if (weighted_rows) {
					windows.Read(group, "arena row weights", VisibilityWindow(arena, record[0x54u / 4u], rows * 4u));
				} else {
					windows.Read(group, "arena row metadata",
					             VisibilityWindow(arena, record[0x4cu / 4u], rows * 12u));
				}
				windows.Read(group, "arena row counter preimage",
				             VisibilityWindow(arena, record[0x24u / 4u], writable_rows * 24u));
				windows.Read(group, "arena row aggregate preimage",
				             VisibilityWindow(arena, record[0x58u / 4u], writable_rows * 16u));
			}
			for (const auto offset: {0xcu, 0x10u, 0x14u, 0x18u}) {
				const auto base = record[offset / 4u];
				if (base != UINT32_MAX && count != 0u) {
					const auto name = fmt::format("arena group list +{:02x} preimage", offset);
					const auto entries = split_scene && offset == 0xcu ? CategoryCount * count : count;
					windows.Read(group, name.c_str(), VisibilityWindow(arena, base, entries * 4u));
				}
			}
		}
		if (feedback_rows) {
			for (const auto row: {1u, 2u}) {
				const auto counter = uint64_t {record[0x24u / 4u]} + row * 24u + 4u;
				windows.Read(group, "feedback row counter preimage", VisibilityWindow(arena, counter, 4u));
			}
			if (record[0x1cu / 4u] != UINT32_MAX && record[0x40u / 4u] != 0u) {
				windows.Read(group, "feedback group list preimage",
				             VisibilityWindow(arena, record[0x1cu / 4u], uint64_t {record[0x40u / 4u]} * 4u));
			}
		}
		const auto capture_occlusion = [&](std::span<const uint32_t> row) {
			for (const auto offset: {0x39cu, 0x3a0u}) {
				const auto slot = row[offset / 4];
				ShaderTextureResource texture {};
				if (windows.Read(group, "candidate occlusion T#", VisibilityRecords(textures, slot, 1, 32),
				                 texture.fields)) {
					occlusion_views.try_emplace(slot, texture);
				}
			}
		};
		if (scene_read && profile.scene_bytes == sizeof(scene)) {
			capture_occlusion(scene);
		}
		if (have_alternate) {
			capture_occlusion(alternate_scene);
		}
		if (profile.rsrc1 == 0x402c024bu || profile.vertex_bytes == 16) {
			std::array<uint32_t, 48u / 4> object {};
			const bool have_object = windows.Read(group, "object table record",
			    VisibilityRecords(objects, record[0x38 / 4], 1, sizeof(object)), object.data());
			if (have_object && profile.rsrc1 == 0x402c024bu) {
				std::array<uint32_t, 76u / 4u> feedback {};
				const bool have_feedback = windows.Read(group, "feedback table record",
				    VisibilityRecords(feedback_table, object[0x24u / 4u] & 0xffffu, 1u, 76u), feedback.data());
				if ((feedback_rows || visibility_rows) && have_feedback) {
					windows.Read(group, "ordered feedback record preimage",
					             VisibilityRecords(VisibilityDescriptor(root4, 0x40u),
					                               feedback[0x40u / 4u], 1u, 8u));
				}
			}
			const bool uses_set = profile.hash == 0x691bdbd97fda1db1ull || profile.hash == 0xd772dbac4e54011aull;
			if (have_object && (uses_set || completion_feedback)) {
				const auto camera_vsharp = VisibilityDescriptor(root2, 0x1d0u);
				windows.Read(group, "dynamic camera record",
				             VisibilityRecords(camera_vsharp, object[2] >> 16u, 1u, 64u));
			}
			if (have_object && uses_set) {
				const auto sets_vsharp = VisibilityDescriptor(root2, 0x3c0u);
				const auto selectors_vsharp = VisibilityDescriptor(root2, 0x170u);
				const auto set = VisibilityRecords(sets_vsharp, object[6] >> 16u, 1u, 0x390u);
				if (ValidRange(set) && profile.hash == 0xd772dbac4e54011aull) {
					windows.Read(group, "dynamic selector flags", {AddOffset(set.address, 0x7cu), 4u});
				}
				uint32_t count = 0u;
				if (ValidRange(set) &&
				    windows.Read(group, "dynamic selector count", {AddOffset(set.address, 0x50u), 4u}, &count) &&
				    count != 0u && count <= 0x33cu) {
					std::array<uint8_t, 0x33cu> values {};
					const auto padded = (count + 3u) & ~3u;
					if (windows.Read(group, "dynamic selectors", {AddOffset(set.address, 0x54u), padded},
					                 values.data())) {
						std::array<bool, 256> seen {};
						for (const auto index: std::span(values).first(count)) {
							if (!seen[index]) {
								seen[index] = true;
								windows.Read(group, "selected dynamic scalar record",
								             VisibilityRecords(selectors_vsharp, index, 1u, 16u));
							}
						}
					}
				}
			}
		}
		CaptureVisibilityLanes(windows, group, profile, *dispatch.user_sgprs[6], record, arena, views);
	}
	windows.Save();
	for (const auto& [slot, texture]: occlusion_views) {
		const auto name = fmt::format("cs-visibility-texture-{:05d}", slot);
		LogTexture(log, name.c_str(), texture, false);
		if (const auto range = VisibilityOcclusionAllocation(texture)) {
			LogAllocation(log, name.c_str(), *range, earlier, untracked_write, false);
			capture.ReadVolumeBacking((name + "-before.storage.bin").c_str(), *range);
		}
	}
	return writes;
}

void CaptureUnclassifiedRoots(Capture& capture, const NeoQueue::ComputeRegisters& dispatch) {
	const auto count = KYTY_PM4_GET(dispatch.rsrc2.value_or(0), COMPUTE_PGM_RSRC2, USER_SGPR);
	capture.Manifest().Printf("candidate user SGPR pointers; pre-submission backing with unverified layout\n");
	for (size_t i = 0; i < std::min<size_t>(count / 2u, 6u); ++i) {
		const auto slot = i * 2u;
		const auto low = dispatch.user_sgprs[slot];
		const auto high = dispatch.user_sgprs[slot + 1u];
		if (low && high && *high <= 0xffffu && (*low & 7u) == 0) {
			const auto path = fmt::format("cs-root-s{}-before.bin", slot);
			capture.Read(path.c_str(), {NeoPm4::DecodeAddress(*low, *high), 128u});
		}
	}
}

using IndirectCullJob = std::array<uint32_t, 6>;

bool IsB266SkinnedJob(const IndirectCullJob& job) {
	return job[0] >> 24u == 7u && job[1] >> 30u == 0u && job[4] >> 30u == 2u &&
	       (job[2] & 0xffffffu) != 0 && (job[5] & 0xffffffu) != 0;
}

bool CaptureB266SkinnedInputs(VisibilityWindows& windows, uint32_t group, const IndirectCullJob& job,
                             const ShaderBufferResource& mesh, uint32_t header, uint32_t first,
                             uint32_t lanes, const ShaderBufferResource& arena,
                             std::span<const PriorWrite> earlier) {
	const auto read = [&](const char* role, MemoryRange range, void* output = nullptr) {
		const bool stable = !HasPriorVolumeWrite(range, earlier);
		return windows.Read(group, role, range, stable ? output : nullptr) && stable;
	};
	const auto occupancy_base = uint64_t {job[5] & 0xffffffu} * 16u;
	const auto matrix_base = uint64_t {job[2] & 0xffffffu} * 16u;
	const auto selector_base = (job[2] >> 24u) | ((job[5] >> 24u) << 8u);
	const bool inline_selector = (header & 0x20000000u) != 0;
	std::array<int16_t, 66> selectors {};
	size_t selector_skip = 0;
	if (!inline_selector) {
		std::array<uint32_t, 2> mesh_offsets {};
		if (!read("b266 skinned mesh header +4", VisibilityWindow(mesh, 4u, sizeof(mesh_offsets)),
		          mesh_offsets.data())) {
			return false;
		}
		const auto selector = 12u + uint64_t {header & 0x1ffffu} * 16u + uint64_t {mesh_offsets[0]} * 4u +
		                      (uint64_t {mesh_offsets[1]} + first) * 2u;
		const auto begin = selector & ~uint64_t {3};
		const auto end = (selector + sizeof(int16_t) * lanes + 3u) & ~uint64_t {3};
		if (end > uint64_t {UINT32_MAX} + 1u ||
		    !read("b266 skinned mesh selectors", VisibilityWindow(mesh, begin, end - begin), selectors.data())) {
			return false;
		}
		selector_skip = (selector - begin) / sizeof(int16_t);
	}

	bool complete = true;
	std::set<uint32_t> selectors_to_remap;
	for (uint32_t lane = 0; lane < lanes; ++lane) {
		const auto selector = inline_selector ? static_cast<int32_t>((header >> 17u) & 0xfffu)
		                                      : int32_t {selectors[selector_skip + lane]};
		if (selector >= 0) {
			selectors_to_remap.insert(selector_base + static_cast<uint32_t>(selector));
		}
	}
	for (const auto selector: selectors_to_remap) {
		const auto bit = 1u << (selector & 0xfu);
		const auto index = (selector >> 4u) & 0xffu;
		uint32_t occupancy = 0;
		if (!read("b266 skinned occupancy", VisibilityWindow(arena, occupancy_base + 4u * index, 4u),
		          &occupancy)) {
			complete = false;
			continue;
		}
		// Inactive occupancy bits use the page's fallback matrix. The original ISA combines
		// occupied entries with OR, retaining the page bits when the rank is zero.
		const auto rank = (occupancy & bit) == 0 ? 0u
		                 : (occupancy >> 16u) + 1u + std::popcount(occupancy & (bit - 1u));
		const auto matrix = (selector & 0xfffff000u) | rank;
		complete &= read("b266 skinned matrix", VisibilityWindow(arena, matrix_base + 48u * matrix, 48u));
	}
	return complete;
}

void CaptureIndirectCullDynamicJobs(Capture& capture, std::span<const IndirectCullJob> jobs,
                                    uint32_t transform_base, const ShaderBufferResource& table,
                                    const ShaderBufferResource& arena,
                                    std::span<const PriorWrite> earlier, bool untracked_write,
	                                bool capture_packed_jobs, bool capture_skinned_jobs, bool plane_cull) {
	struct Mesh {
		ShaderBufferResource view;
		uint32_t header;
		bool stable;
	};
	constexpr uint32_t SlotMask = 0xffffffu;
	constexpr uint32_t MeshCountMask = 0x1ffffu;
	constexpr uint32_t LaneCount = 64u;
	constexpr uint32_t MeshLaneStride = 16u;
	constexpr uint32_t MeshLaneOffset = 12u;
	constexpr uint32_t TransformBytes = 48u;
	constexpr char Artifact[] = "cs-cull-dynamic-before.bin";
	auto& log = capture.Manifest();
	if ((transform_base & 3u) != 0u || table.Stride() != sizeof(ShaderBufferResource) ||
	    table.fields[3] != 0x00005204u) {
		log.Printf("b266 dynamic capture skipped for unrecognized transform or descriptor table\n");
		return;
	}

	log.Printf("b266 dynamic windows are in %s; their file offsets identify pre-submission bytes\n",
	           Artifact);
	VisibilityWindows windows(capture, earlier, untracked_write);
	std::map<uint32_t, std::optional<Mesh>> meshes;
	size_t covered = 0;
	for (uint32_t group = 0; group < jobs.size(); ++group) {
		const auto& job = jobs[group];
		const auto visibility = job[0] >> 24u;
		const bool static_transform = (job[1] >> 30u) == 0u;
		const bool measured_variant = capture_packed_jobs && job[2] == 0u && job[5] == 0u;
		const bool packed_transform = measured_variant && visibility == 7u && job[1] >> 24u == 0xe0u;
		const bool directional = plane_cull && visibility == 0xbu && job[1] >> 24u == 0u &&
		                         job[2] == 0u && job[5] == 0u;
		const bool static_visibility = visibility == 7u || (measured_variant && visibility == 6u) || directional;
		const bool skinned = capture_skinned_jobs && IsB266SkinnedJob(job);
		if (!skinned && (!(packed_transform || (static_visibility && static_transform)) ||
		                 (job[4] >> 30u) != 0u)) {
			log.Printf("b266 group %u skipped: unsupported visibility, transform or lane flags %08x/%08x/%08x\n",
			           group, job[0], job[1], job[4]);
			continue;
		}
		const auto slot = job[0] & SlotMask;
		auto [mesh, inserted] = meshes.try_emplace(slot);
		if (inserted) {
			const auto descriptor = VisibilityRecords(table, slot, 1, sizeof(ShaderBufferResource));
			const auto name = fmt::format("b266 global slot {:#x} V#", slot);
			ShaderBufferResource view {};
			if (windows.Read(group, name.c_str(), descriptor, view.fields)) {
				log.Printf("b266 global slot %#x fields %08x %08x %08x %08x\n", slot, view.fields[0],
				           view.fields[1], view.fields[2], view.fields[3]);
				const bool plain = view.Type() == 0u && (view.fields[1] >> 30u) == 0u &&
				                   !view.AddTid() && (view.Base48() & 3u) == 0u;
				uint32_t header = 0;
				const auto role = fmt::format("b266 mesh slot {:#x} DWORD0", slot);
				const auto range = VisibilityWindow(view, 0, sizeof(header));
				if (plain && windows.Read(group, role.c_str(), range, &header)) {
					const bool stable = !HasPriorVolumeWrite(descriptor, earlier) && !HasPriorVolumeWrite(range, earlier);
					mesh->second = Mesh {view, header, stable};
				} else {
					log.Printf("b266 global slot %#x has no checked contiguous mesh header\n", slot);
				}
			}
		}
		if (!mesh->second) {
			continue;
		}
		const auto& [view, header, stable] = *mesh->second;
		const auto count = header & MeshCountMask;
		const auto first = job[3] & 0xffffu;
		const auto lanes = first < count ? std::min(LaneCount, count - first) : 0;
		log.Printf("b266 group %u mesh slot %#x mesh count %u first %u active lanes %u\n",
		           group, slot, count, first, lanes);
		if (lanes == 0) {
			++covered;
			continue;
		}
		const auto lane_role = fmt::format("b266 mesh slot {:#x} lanes {}..{}", slot, first, first + lanes);
		const auto lane_range = VisibilityWindow(view, uint64_t {first} * MeshLaneStride + MeshLaneOffset,
		                                         uint64_t {lanes} * MeshLaneStride);
		const bool have_lanes = windows.Read(group, lane_role.c_str(), lane_range);
		const auto transform = job[1] & SlotMask;
		if (packed_transform) {
			// In the measured 0xe0 mode job[2] is zero, so the high half of job[3]
			// selects a 128-byte arena record directly. Bit 31 also reads the grid word.
			const auto offset = 16u * uint64_t {transform} + 128u * uint64_t {job[3] >> 16u};
			const auto transform_role = fmt::format("b266 packed transform {:#x}", offset);
			const bool have_transform = windows.Read(group, transform_role.c_str(),
			                                        VisibilityWindow(arena, offset, TransformBytes));
			const bool have_grid = windows.Read(group, (transform_role + " grid +0x64").c_str(),
			                                   VisibilityWindow(arena, offset + 0x64u, sizeof(uint32_t)));
			covered += have_lanes && have_transform && have_grid;
		} else {
			const auto offset = uint64_t {transform_base} + uint64_t {transform} * TransformBytes;
			const auto transform_role = fmt::format("b266 static transform {}", transform);
			const auto transform_range = offset <= UINT32_MAX ? VisibilityWindow(arena, offset, TransformBytes)
			                                                  : MemoryRange {};
			const bool have_transform = windows.Read(group, transform_role.c_str(), transform_range);
			const bool have_skin = !skinned || (stable && view.Stride() == 1u && view.fields[3] == 0x30005004u &&
			    CaptureB266SkinnedInputs(windows, group, job, view, header, first, lanes, arena, earlier));
			covered += have_lanes && have_transform && have_skin;
		}
	}
	windows.Save(Artifact);
	log.Printf("b266 dynamic capture examined %zu deduplicated slots and covered %zu/%zu pre-submission groups\n",
	           meshes.size(), covered, jobs.size());
}

bool CaptureC5B4ClusterInputs(VisibilityWindows& windows, uint32_t group, uint32_t cluster,
                              const IndirectCullJob& job, uint32_t transform_base,
                              const ShaderBufferResource& arena, const ShaderBufferResource& table,
                              std::span<const PriorWrite> earlier, std::vector<uint64_t>& positions) {
	// The measured jobs use a static transform and the 8-byte position stream from user SGPR 7.
	if (job[0] >> 24u != 7u || job[1] >> 24u != 0u || job[3] >> 24u != 0x41u) {
		return false;
	}
	const auto read = [&](const char* role, MemoryRange range, void* bytes = nullptr) {
		return !HasPriorVolumeWrite(range, earlier) && windows.Read(group, role, range, bytes);
	};
	constexpr uint32_t MeshSlotMask = 0xffffffu;
	const auto mesh_slot = job[0] & MeshSlotMask;
	ShaderBufferResource mesh {};
	std::array<uint32_t, 2> header {};
	if (!read("c5b4 mesh V#", VisibilityRecords(table, mesh_slot, 1u, sizeof(mesh)), mesh.fields) ||
	    mesh.Stride() != 1u || mesh.Type() != 0u || (mesh.fields[1] >> 30u) != 0u || mesh.AddTid() ||
	    mesh.fields[3] != 0x30005004u || (mesh.Base48() & 3u) != 0u ||
	    !read("c5b4 mesh header", VisibilityWindow(mesh, 0u, sizeof(header)), header.data())) {
		return false;
	}
	const auto cluster_count = header[0] & 0x1ffffu;
	const auto entry_offset = 12u + 16u * uint64_t {cluster};
	std::array<uint32_t, 2> entry {};
	if (cluster >= cluster_count ||
	    !read("c5b4 mesh cluster", VisibilityWindow(mesh, entry_offset, sizeof(entry)), entry.data())) {
		return false;
	}
	const auto [counts, offsets] = entry;
	const auto vertex_count = (counts & 0x7fu) + 1u;
	const auto triangle_count = ((counts >> 7u) & 0x7fu) + 1u;
	const auto first_vertex = (offsets & 0xffffu) | ((counts << 2u) & 0x10000u);
	const auto first_triangle = (offsets >> 16u) | ((counts << 1u) & 0x10000u);
	const auto payload = 12u + 16u * uint64_t {cluster_count};
	const auto vertex_offset = payload + 4u * uint64_t {header[1]} + 2u * uint64_t {first_vertex};
	const auto first_word = vertex_offset & ~uint64_t {3};
	const auto end_word = (vertex_offset + 2u * vertex_count + 3u) & ~uint64_t {3};
	std::array<uint16_t, 130> vertices {};
	const auto transform_offset = uint64_t {transform_base} + 48u * uint64_t {job[1]};
	if (first_triangle + triangle_count > header[1] || end_word > 0x80000000ull ||
	    !read("c5b4 mesh triangles", VisibilityWindow(mesh, payload + 4u * first_triangle, 4u * triangle_count)) ||
	    !read("c5b4 mesh vertex indices", VisibilityWindow(mesh, first_word, end_word - first_word), vertices.data()) ||
	    !read("c5b4 static transform", VisibilityWindow(arena, transform_offset, 48u))) {
		return false;
	}
	const auto position_base = 32u + 16u * uint64_t {job[3] & MeshSlotMask};
	for (const auto vertex: std::span(vertices).subspan((vertex_offset - first_word) / 2u, vertex_count)) {
		positions.push_back(position_base + 8u * vertex);
	}
	return true;
}

bool CaptureIndirectCullJobs(Capture& capture, std::array<uint32_t, 3> groups, bool clustered,
                             const ShaderBufferResource& parameters,
                             std::span<const uint32_t, 3> offsets,
                             const ShaderBufferResource& arena, const ShaderBufferResource& table,
                             std::span<const PriorWrite> earlier, bool untracked_write,
                             const std::optional<ShaderBufferResource>& packed_positions,
	                            bool stable_b266_inputs, bool plane_cull) {
	constexpr uint32_t MaxCapturedGroups = 1024;
	constexpr uint64_t JobBytes = sizeof(IndirectCullJob);
	auto& log = capture.Manifest();
	if (groups[0] == 0 || groups[0] > MaxCapturedGroups || groups[1] != 1u || groups[2] != 1u) {
		log.Printf("cull job snapshot skipped for pre-submission groups %u %u %u\n", groups[0],
		           groups[1], groups[2]);
		return false;
	}
	if (parameters.Stride() != 456u || parameters.NumRecords() != 1u ||
	    (parameters.fields[1] >> 30u) != 0 || parameters.fields[3] != 0x00005204u ||
	    arena.Stride() != 1u || (arena.fields[1] >> 30u) != 0 || arena.fields[3] != 0x30005004u) {
		log.Printf("cull job snapshot skipped for unrecognized parameter or arena descriptor\n");
		return false;
	}
	if ((offsets[0] & 3u) != 0 || (clustered && (offsets[2] & 3u) != 0)) {
		log.Printf("cull job snapshot skipped for unaligned arena offsets\n");
		return false;
	}
	if (!clustered) {
		const auto jobs = VisibilityWindow(arena, offsets[0], groups[0] * JobBytes);
		LogAllocation(log, "cull contiguous jobs selected by pre-submission arguments", jobs,
		              earlier, untracked_write, false);
		std::vector<IndirectCullJob> decoded(groups[0]);
		if (CaptureTexture(capture, "cs-cull-jobs-before.bin",
		                   ValidRange(jobs) ? std::optional {jobs} : std::nullopt, earlier,
		                   untracked_write, decoded.data())) {
			const bool capture_packed_jobs = groups[0] == 101u && !HasPriorVolumeWrite(jobs, earlier);
			const bool capture_skinned_jobs = stable_b266_inputs && !HasPriorVolumeWrite(jobs, earlier) &&
			                                 std::ranges::any_of(decoded, IsB266SkinnedJob);
			CaptureIndirectCullDynamicJobs(capture, decoded, offsets[1], table, arena, earlier,
			                               untracked_write, capture_packed_jobs, capture_skinned_jobs, plane_cull);
			return capture_skinned_jobs;
		}
		return false;
	}
	// The low 16 bits choose a 24-byte job, and the high 16 bits select a cluster inside it.
	std::vector<uint32_t> selectors(groups[0]);
	const auto indices = VisibilityWindow(arena, offsets[2], selectors.size() * sizeof(uint32_t));
	LogAllocation(log, "cull cluster selectors", indices, earlier, untracked_write, false);
	if (!CaptureTexture(capture, "cs-cull-cluster-selectors-before.bin",
	                    ValidRange(indices) ? std::optional {indices} : std::nullopt,
	                    earlier, untracked_write, selectors.data())) {
		return false;
	}
	VisibilityWindows windows(capture, earlier, untracked_write);
	VisibilityWindows geometry(capture, earlier, untracked_write);
	std::vector<uint64_t> position_offsets;
	size_t captured_clusters = 0;
	const bool capture_c5b4 = packed_positions && packed_positions->Stride() == 1u &&
	                         packed_positions->fields[3] == 0x30005004u &&
	                         !HasPriorVolumeWrite(indices, earlier);
	for (uint32_t group = 0; group < groups[0]; ++group) {
		const uint64_t job = selectors[group] & 0xffffu;
		const auto range = VisibilityWindow(arena, offsets[0] + job * JobBytes, JobBytes);
		IndirectCullJob decoded {};
		if (windows.Read(group, "cull selected job", range, decoded.data()) && capture_c5b4 &&
		    !HasPriorVolumeWrite(range, earlier)) {
			captured_clusters += CaptureC5B4ClusterInputs(geometry, group, selectors[group] >> 16u, decoded,
			                                              offsets[1], arena, table, earlier, position_offsets);
		}
	}
	windows.Save("cs-cull-cluster-jobs-before.bin");
	if (capture_c5b4) {
		constexpr uint64_t PositionBytes = 8u;
		std::ranges::sort(position_offsets);
		size_t captured_position_spans = 0;
		for (size_t first = 0; first < position_offsets.size();) {
			size_t next = first + 1u;
			while (next < position_offsets.size() && position_offsets[next] <= position_offsets[next - 1u] + PositionBytes) {
				++next;
			}
			const auto start = position_offsets[first];
			const auto bytes = position_offsets[next - 1u] + PositionBytes - start;
			const auto range = VisibilityWindow(*packed_positions, start, bytes);
			if (!HasPriorVolumeWrite(range, earlier)) {
				captured_position_spans += geometry.Read(0, "c5b4 packed positions", range);
			}
			first = next;
		}
		geometry.Save("cs-cull-c5b4-geometry-before.bin");
		log.Printf("c5b4 captured pre-submission mesh and transform windows for %zu/%u groups and %zu packed position spans\n",
		           captured_clusters, groups[0], captured_position_spans);
	}
	return false;
}

CapturedWrites CaptureIndirectCull(Capture& capture, const NeoQueue::IndirectCompute& dispatch,
                                   bool clustered, bool c5b4, bool plane_cull, std::span<const PriorWrite> earlier,
                                   bool untracked_write) {
	constexpr size_t MaxListCaptureBytes = 0x40000u;
	constexpr size_t MaxCountCaptureBytes = 0x8000u;
	constexpr size_t MaxImageCaptureBytes = 0x100000u;

	auto& log = capture.Manifest();
	std::array<uint32_t, 3> args {};
	const MemoryRange args_range {dispatch.args_guest_va, sizeof(args)};
	LogAllocation(log, "cull indirect arguments", args_range, earlier, untracked_write, false);
	const bool have_args = CaptureTexture(capture, "indirect-arguments-before.bin", args_range,
	                                      earlier, untracked_write, args.data());
	const std::array<std::optional<uint32_t>, 3> threads {clustered ? 128u : 64u, 1u, 1u};
	if (dispatch.initiator != 0x41u || dispatch.rsrc1 != (clustered ? 0x402c0204u : 0x402c0145u) ||
	    dispatch.rsrc2 != (clustered ? 0x00038090u : 0x0000008cu) || dispatch.rsrc3 != 0u ||
	    dispatch.thread_registers != threads || dispatch.user_sgprs[4] != (plane_cull ? 0x18000020u : 0x20u) ||
	    !dispatch.user_sgprs[5] || (clustered && (!dispatch.user_sgprs[6] || !dispatch.user_sgprs[7]))) {
		log.Printf("indirect cull capture skipped, launch differs from the measured wave64 shape\n");
		return {};
	}
	log.Printf("indirect cull snapshots precede the rejected submission; arguments, selected "
	           "records, and output counts may change before dispatch\n");
	const auto read_root = [&](const char* name, size_t slot, std::span<uint32_t> words) {
		const auto low = dispatch.user_sgprs[slot];
		const auto high = dispatch.user_sgprs[slot + 1u];
		if (!low || !high || *high > 0xffffu || (*low & 7u) != 0u) {
			log.Printf("%s has no aligned checked user SGPR pointer\n", name);
			return false;
		}
		const MemoryRange range {NeoPm4::DecodeAddress(*low, *high), words.size_bytes()};
		LogAllocation(log, name, range, earlier, untracked_write, false);
		return capture.Read(name, range, words.data());
	};
	std::array<uint32_t, 0x30u / 4> global {};
	std::array<uint32_t, 0x60u / 4> srt {};

	const bool have_global = read_root("cs-root-s0-before.bin", 0, global);
	if (!read_root("cs-root-s2-before.bin", 2, srt)) {
		return {};
	}

	const auto buffer_range = [&](const char* name, const ShaderBufferResource& view, bool output) {
		log.Printf("%s V# base 0x%" PRIx64 " stride %u records %u fields %08x %08x %08x %08x\n",
		           name, view.Base48(), view.Stride(), view.NumRecords(), view.fields[0],
		           view.fields[1], view.fields[2], view.fields[3]);
		const MemoryRange range {view.Base48(), view.GetSize()};
		const bool described = view.Type() == 0u && (view.fields[1] >> 30u) == 0u && !view.AddTid() &&
		                       ValidRange(range);
		LogAllocation(log, name, described ? range : MemoryRange {}, earlier, untracked_write, output);
		return described ? std::optional {range} : std::nullopt;
	};
	const auto scalar_view = VisibilityDescriptor(srt, 0x10u);
	std::array<uint32_t, 0x1c8u / sizeof(uint32_t)> parameters {};
	const size_t parameter_bytes = plane_cull ? 0x1c8u : clustered ? 0xccu : 0xf4u;
	bool have_parameters = false;
	if (buffer_range("cull parameters", scalar_view, false)) {
		const auto prefix = VisibilityWindow(scalar_view, 0u, parameter_bytes);
		have_parameters = CaptureTexture(capture, "cs-cull-parameters-before.bin",
		                                 ValidRange(prefix) ? std::optional {prefix} : std::nullopt,
		                                 earlier, untracked_write, parameters.data());
	}
	const auto screen_view = VisibilityDescriptor(srt, 0u);
	if (buffer_range("cull screen parameters", screen_view, false)) {
		const auto window = VisibilityWindow(screen_view, 0x44u, 8u);
		CaptureTexture(capture, "cs-cull-screen-0044-004c-before.bin",
		               ValidRange(window) ? std::optional {window} : std::nullopt, earlier,
		               untracked_write);
	}

	CapturedWrites writes;
	const auto capture_output = [&](const char* role, const char* name, size_t offset, uint64_t cap) {
		const auto range = buffer_range(role, VisibilityDescriptor(srt, offset), true);
		if (range) {
			log.Printf("%s is a possible writer allocation; lane-dependent write spans are unresolved\n",
			           role);
			writes.Append(*range);
			CaptureTexture(capture, name, MemoryRange {range->address, std::min(range->bytes, cap)},
			               earlier, untracked_write);
		}
		return range;
	};
	const auto list = capture_output("cull output list s2+0x40", "cs-cull-list-before.storage.bin", 0x40u,
	                                 MaxListCaptureBytes);
	capture_output("cull atomic counts s2+0x50", "cs-cull-counts-before.storage.bin", 0x50u,
	               MaxCountCaptureBytes);

	if (have_global) {
		const auto table = VisibilityDescriptor(global, 0x20u);
		if (buffer_range("cull global descriptor table s0+0x20", table, false)) {
			const auto capture_slot = [&](uint32_t slot) -> std::optional<ShaderBufferResource> {
				if (slot > UINT32_MAX / sizeof(ShaderBufferResource)) {
					log.Printf("cull global descriptor slot %u overflows the shader byte offset\n", slot);
					return std::nullopt;
				}
				const auto window =
				    VisibilityWindow(table, uint64_t {slot} * sizeof(ShaderBufferResource),
				                     sizeof(ShaderBufferResource));
				const auto name = fmt::format("cs-cull-global-{:04x}-vsharp.bin", slot);
				LogAllocation(log, name.c_str(), window, earlier, untracked_write, false);
				ShaderBufferResource view {};
				if (capture.Read(name.c_str(), window, view.fields)) {
					const auto role = fmt::format("cull global slot {:#x}", slot);
					if (buffer_range(role.c_str(), view, false)) {
						return view;
					}
				}
				return std::nullopt;
			};
			const auto arena = capture_slot(*dispatch.user_sgprs[5]);
			std::optional<ShaderBufferResource> packed_positions;
			if (clustered) {
				capture_slot(*dispatch.user_sgprs[6]);
				const auto positions = capture_slot(*dispatch.user_sgprs[7]);
				if (c5b4) {
					packed_positions = positions;
				}
			}
			if (have_args && have_parameters && arena) {
				const std::array roots {
				    args_range,
				    MemoryRange {NeoPm4::DecodeAddress(*dispatch.user_sgprs[0], *dispatch.user_sgprs[1]), sizeof(global)},
				    MemoryRange {NeoPm4::DecodeAddress(*dispatch.user_sgprs[2], *dispatch.user_sgprs[3]), sizeof(srt)},
			    VisibilityWindow(scalar_view, 0u, parameter_bytes),
				    VisibilityRecords(table, *dispatch.user_sgprs[5], 1u, sizeof(ShaderBufferResource)),
				};
				const bool stable_b266_inputs = !clustered && !untracked_write && dispatch.user_sgprs[5] == 1u &&
				    std::ranges::all_of(dispatch.start, [](auto value) { return value.value_or(0u) == 0u; }) &&
				    std::ranges::all_of(roots, [&](MemoryRange range) {
				        return ValidRange(range) && !HasPriorVolumeWrite(range, earlier);
				    });
				const bool skinned = CaptureIndirectCullJobs(capture, args, clustered, scalar_view,
				                                 std::span(parameters).first<3>(), *arena, table, earlier,
			                                 untracked_write, packed_positions, stable_b266_inputs, plane_cull);
				// Preserve the ordinary prefix artifact and capture the rest of the exact B266
				// list allocation so any skinned job's possible list range has a preimage.
				const auto list_view = VisibilityDescriptor(srt, 0x40u);
				if (skinned && list && list->bytes == 0x200000u && list_view.Stride() == 4u &&
				    list_view.fields[3] == 0x14204u) {
					const auto tail = VisibilityWindow(list_view, MaxListCaptureBytes, list->bytes - MaxListCaptureBytes);
					CaptureTexture(capture, "cs-cull-list-tail-before.storage.bin", tail, earlier, untracked_write);
				}
			}
		}
	}

	ShaderTextureResource occlusion {};
	std::memcpy(occlusion.fields, srt.data() + 0x20u / sizeof(uint32_t), sizeof(occlusion.fields));
	const auto root_address = NeoPm4::DecodeAddress(*dispatch.user_sgprs[2], *dispatch.user_sgprs[3]);
	capture.Save("cs-cull-occlusion-tsharp.bin", AddOffset(root_address, 0x20u),
	             std::as_bytes(std::span(occlusion.fields)));
	LogTexture(log, "cull optional occlusion s2+0x20", occlusion, false);
	const auto image = PipelineImageAllocation(occlusion);
	LogAllocation(log, "cull optional occlusion allocation", image.value_or(MemoryRange {}), earlier,
	              untracked_write, false);
	constexpr uint64_t MeasuredOcclusionBytes = 0x2aad00u;
	const auto& fields = occlusion.fields;
	const bool measured_occlusion =
	    (fields[1] & ~0xffu) == 0xc1600000u && fields[2] == 0x007fc0ffu &&
	    fields[3] == 0x90190204u && fields[4] == 0u && fields[5] == 0x00700090u &&
	    fields[6] == 0u && fields[7] == 0u;
	if (image && (image->bytes <= MaxImageCaptureBytes ||
	              (measured_occlusion && image->bytes == MeasuredOcclusionBytes))) {
		CaptureTexture(capture, "cs-cull-occlusion-before.storage.bin", image, earlier, untracked_write);
	}
	if (occlusion.MetaAddr() != 0 || occlusion.MetaCompress() || occlusion.WriteCompress()) {
		const auto metadata = image ? PipelineMetadataAllocation(occlusion) : std::nullopt;
		LogAllocation(log, "cull optional occlusion metadata", metadata.value_or(MemoryRange {}),
		              earlier, untracked_write, false);
		if (metadata && metadata->bytes <= MaxImageCaptureBytes) {
			CaptureTexture(capture, "cs-cull-occlusion-metadata-before.storage.bin", metadata, earlier,
			               untracked_write);
		}
	}
	// The full output allocations are conservative. Their access offsets still depend on ordered
	// arguments, mesh records and atomics that the rejected submission has not executed.
	return writes;
}

uint64_t VolumeCaptureRoot(const NeoQueue::ComputeRegisters& dispatch, size_t slot) {
	const auto lo = dispatch.user_sgprs[slot];
	const auto hi = dispatch.user_sgprs[slot + 1u];
	return lo && hi && (*lo & 7u) == 0 && *hi <= 0xffffu ? NeoPm4::DecodeAddress(*lo, *hi) : 0;
}

std::optional<MemoryRange> VolumeBufferWindow(const ShaderBufferResource& view, uint64_t offset,
                                               uint64_t bytes) {
	const auto range = VisibilityWindow(view, offset, bytes);
	return view.Type() == 0 && (view.fields[1] >> 30u) == 0 && !view.AddTid() &&
	               (range.address & 3u) == 0 && ValidRange(range)
	           ? std::optional {range}
	           : std::nullopt;
}

bool HasPriorVolumeWrite(MemoryRange range, std::span<const PriorWrite> earlier) {
	return std::ranges::any_of(earlier, [&](const auto& write) {
		return range.address < write.range.address + write.range.bytes &&
		       write.range.address < range.address + range.bytes;
	});
}

struct SkinStream {
	uint32_t stride;
	uint32_t first;
	uint32_t width;

	[[nodiscard]] uint64_t Offset(uint32_t vertex) const {
		return first + uint64_t {stride} * vertex;
	}
};

enum class SkinStreamProgram {
	PositionOnly, Base, BaseWithWeights, Morph, MorphWithWeights, PoseTables, Terrain, TerrainWithBlend,
	TerrainWithBlend8ca3, PoseTablesWithTerrain, PrimaryMorph, PositionDelta,
};

struct SkinMorphInputs {
	std::array<uint32_t, 8> descriptors {};
	std::array<uint32_t, 19> controls {};
};

std::optional<SkinMorphInputs> CaptureSkinMorphInputs(Capture& capture, uint64_t local,
                                                     std::span<const PriorWrite> earlier,
                                                     bool untracked_write) {
	SkinMorphInputs input;
	std::array<uint32_t, 2> pointer {};
	const MemoryRange views {AddOffset(local, 0x10u), sizeof(input.descriptors)};
	const MemoryRange control_pointer {AddOffset(local, 0x68u), sizeof(pointer)};
	const bool have_views = CaptureTexture(capture, "cs-skin-morph-vsharp-before.bin", views, earlier,
	                                      untracked_write, input.descriptors.data());
	if (!CaptureTexture(capture, "cs-skin-morph-pointer-before.bin", control_pointer, earlier,
	                    untracked_write, pointer.data())) {
		return std::nullopt;
	}
	const MemoryRange controls {NeoPm4::DecodeAddress(pointer[0], pointer[1]), sizeof(input.controls)};
	if ((controls.address & 3u) != 0u ||
	    !CaptureTexture(capture, "cs-skin-morph-controls-before.bin", controls, earlier,
	                    untracked_write, input.controls.data()) || !have_views) {
		return std::nullopt;
	}
	for (const auto slot: {0u, 1u}) {
		const auto view = VisibilityDescriptor(input.descriptors, slot * 0x10u);
		capture.Manifest().Printf("skin morph s4+0x%x V# %08x %08x %08x %08x\n",
		                          0x10u + slot * 0x10u, view.fields[0], view.fields[1],
		                          view.fields[2], view.fields[3]);
		LogAllocation(capture.Manifest(), slot == 0u ? "skin pose V#" : "skin pose and weight V#",
		              {view.Base48(), view.GetSize()}, earlier, untracked_write, false);
	}
	return input;
}

void CaptureSkinMorphWindows(VisibilityWindows& windows, const ShaderBufferResource& mesh,
                             const SkinMorphInputs& morph, uint32_t packed, uint32_t vertices,
                             SkinStreamProgram program, std::span<const PriorWrite> earlier) {
	const bool terrain_7585 = program == SkinStreamProgram::TerrainWithBlend;
	const bool terrain_8ca3 = program == SkinStreamProgram::TerrainWithBlend8ca3;
	const bool terrain = terrain_7585 || terrain_8ca3;
	const bool swap_first_modes = program == SkinStreamProgram::PrimaryMorph;
	// These shaders only reach the indexed loads for 16-byte primary joint records
	// carrying the 0xb2 tag and a live selector from the nested table.
	if ((packed & 0xffu) != 16u) {
		return;
	}
	const SkinStream joints {16u, packed >> 8u, 16u};
	std::vector<std::array<uint32_t, 4>> lanes(vertices);
	const auto range = VisibilityWindow(mesh, joints.first, uint64_t {vertices} * 16u);
	if ((terrain && HasPriorVolumeWrite(range, earlier)) ||
	    !windows.Read(0, "skin morph candidate joint records", range, lanes.data())) {
		return;
	}
	constexpr size_t MaxCandidates = 1024u;
	constexpr std::array SwappedSelectors {1u, 0u, 2u, 3u};
	std::array<std::set<uint32_t>, 3> records;
	for (const auto& lane: lanes) {
		const auto mode = (lane[3] >> 20u) & 0xfu;
		if ((lane[3] >> 24u) != 0xb2u || mode == 0u || mode > 4u) {
			continue;
		}
		const auto selector = swap_first_modes ? SwappedSelectors[mode - 1u] : mode - 1u;
		const auto base = uint64_t {morph.controls[selector]};
		if (base == UINT32_MAX) {
			continue;
		}
		for (const auto word: std::span(lane).first(3u)) {
			if ((word >> 20u) == 0u) {
				continue;
			}
			const auto pose = (word >> 20u) - 1u;
			const auto keep = [&](uint32_t slot, uint64_t index) {
				if (index <= UINT32_MAX && records[slot].size() < MaxCandidates) {
					records[slot].insert(static_cast<uint32_t>(index));
				}
			};
			// The weight can mask these later pose reads. Record every bounded candidate,
			// rather than deriving reachability from unchecked floating-point data.
			keep(0u, base + pose);
			keep(1u, base + pose);
			if (morph.controls[0x40u / 4u] == 0u) {
				keep(terrain ? 2u : 1u, base + morph.controls[0x20u / 4u + selector] + (pose >> 4u));
			}
		}
	}
	constexpr std::array Roles7585 {"skin 7585 local+0x10 pose record candidate",
	                                "skin 7585 local+0x20 pose record candidate",
	                                "skin 7585 local+0x20 weight record candidate"};
	constexpr std::array Roles8ca3 {"skin 8ca3 local+0x10 pose record candidate",
	                                "skin 8ca3 local+0x20 pose record candidate",
	                                "skin 8ca3 local+0x20 weight record candidate"};
	for (uint32_t slot = 0u; slot < records.size(); ++slot) {
		if (records[slot].empty()) {
			continue;
		}
		const auto view = VisibilityDescriptor(morph.descriptors, std::min(slot, 1u) * 0x10u);
		if (view.Type() != 0u || (view.fields[1] >> 30u) != 0u || view.AddTid() || view.Stride() < 16u ||
		    (terrain && (view.Stride() != 16u || view.fields[3] != 0x00005204u))) {
			continue;
		}
		const auto* role = terrain_7585 ? Roles7585[slot] : terrain_8ca3 ? Roles8ca3[slot] :
		                   slot == 0u ? "skin pose record candidate" : "skin pose or weight record candidate";
		for (const auto record: records[slot]) {
			if (record < view.NumRecords()) {
				const auto candidate = VisibilityWindow(view, uint64_t {record} * view.Stride(), 16u);
				if (!terrain_8ca3 || !HasPriorVolumeWrite(candidate, earlier)) {
					windows.Read(0, role, candidate);
				}
			}
		}
	}
}

void CaptureSkinMatrices(VisibilityWindows& windows, const ShaderBufferResource& mesh,
                         const ShaderBufferResource& remap, const ShaderBufferResource& matrices,
                         std::span<const uint32_t, 18> job, uint32_t vertices, bool primary_joints_only,
                         bool current_palette_only) {
	constexpr uint32_t JointMask = 0xfffu;
	constexpr uint32_t MatrixStride = 48u;
	const bool wide = (job[3] & 0xffu) == 16u;
	std::set<uint32_t> remapped_joints;
	const size_t streams = primary_joints_only ? 1u : 2u;
	constexpr std::array JointWords {3u, 5u};
	for (const auto word: std::span(JointWords).first(streams)) {
		const SkinStream stream {job[word] & 0xffu, job[word] >> 8u, wide ? 16u : 4u};
		const auto bytes = stream.Offset(vertices - 1u) - stream.first + stream.width;
		const auto range = VisibilityWindow(mesh, stream.first, bytes);
		std::vector<uint8_t> lanes(static_cast<size_t>(bytes));
		if (!windows.Read(0, word == 3u ? "skin primary joints" : "skin secondary joints", range,
		                  lanes.data())) {
			continue;
		}
		for (uint32_t vertex = 0; vertex < vertices; ++vertex) {
			const auto* lane = lanes.data() + uint64_t {vertex} * stream.stride;
			for (uint32_t i = 0; i < 4u; ++i) {
				uint32_t joint = lane[i];
				if (wide) {
					std::memcpy(&joint, lane + i * sizeof(joint), sizeof(joint));
					joint &= JointMask;
				}
				remapped_joints.insert(joint);
			}
		}
	}
	if (remap.fields[3] != 0x0000b204u || matrices.fields[3] != 0x00005204u) {
		return;
	}
	std::set<uint32_t> matrix_joints;
	for (const auto joint: remapped_joints) {
		if (joint > UINT32_MAX - job[12]) {
			continue;
		}
		uint16_t value = 0;
		const auto record = VisibilityRecords(remap, job[12] + joint, 1u, sizeof(value));
		if (windows.Read(0, "skin joint remap U16", record, &value)) {
			matrix_joints.insert(value & JointMask);
		}
	}
	const std::array palettes {job[10], job[11]};
	for (const auto palette: std::span(palettes).first(current_palette_only ? 1u : 2u)) {
		for (const auto joint: matrix_joints) {
			if (joint <= UINT32_MAX - palette) {
				windows.Read(0, "skin palette matrix",
				             VisibilityRecords(matrices, palette + joint, 1u, MatrixStride));
			}
		}
	}
}

struct SkinDisplacementInputs {
	std::array<ShaderBufferResource, 2> views {};
	uint32_t base;
	uint32_t normal_bias;
};

std::optional<SkinDisplacementInputs> CaptureSkinPoseTables(Capture& capture, uint64_t local,
                                                            std::span<const PriorWrite> earlier,
                                                            bool untracked_write, bool paired_profile) {
	std::array<uint32_t, 2> pointer {};
	std::array<uint32_t, 4> controls {};
	const MemoryRange pointer_range {AddOffset(local, 0x78u), sizeof(pointer)};
	bool have_controls = false;
	if (CaptureTexture(capture, "cs-skin-pose-pointer-before.bin", pointer_range, earlier,
	                   untracked_write, pointer.data()) && !HasPriorVolumeWrite(pointer_range, earlier)) {
		const MemoryRange range {NeoPm4::DecodeAddress(pointer[0], pointer[1]), sizeof(controls)};
		have_controls = (range.address & 3u) == 0u &&
		                CaptureTexture(capture, "cs-skin-pose-controls-before.bin", range, earlier,
		                               untracked_write, controls.data()) && !HasPriorVolumeWrite(range, earlier);
	}
	if (have_controls) {
		capture.Manifest().Printf("skin 2c06 pre-submission pose pair offsets 0x%x/0x%x enable 0x%x\n",
		                          controls[0], controls[1], controls[3]);
	}
	const bool paired = paired_profile && have_controls && controls[3] == 1u &&
	                    ((controls[0] | controls[1]) & 3u) == 0u;
	SkinDisplacementInputs displacement {{}, controls[0], controls[1]};
	for (const auto offset: {0x0u, 0x30u, 0x50u}) {
		ShaderBufferResource view {};
		const auto name = fmt::format("cs-skin-pose-{:04x}", offset);
		const MemoryRange descriptor {AddOffset(local, offset), sizeof(view)};
		if (!CaptureTexture(capture, (name + "-vsharp-before.bin").c_str(), descriptor,
		                    earlier, untracked_write, view.fields) || HasPriorVolumeWrite(descriptor, earlier)) {
			continue;
		}
		capture.Manifest().Printf("%s V# %08x %08x %08x %08x\n", name.c_str(), view.fields[0],
		                          view.fields[1], view.fields[2], view.fields[3]);
		const auto allocation = VolumeBufferWindow(view, 0u, view.GetSize());
		LogAllocation(capture.Manifest(), name.c_str(), allocation.value_or(MemoryRange {}), earlier,
		              untracked_write, false);
		if (!allocation) {
			continue;
		}
		if (paired) {
			if (offset == 0x50u) {
				capture.Manifest().Printf("This paired displacement mode bypasses the local+0x50 backing reads.\n");
			} else if (view.Stride() == 1u && view.fields[3] == 0x30005004u &&
			           !HasPriorVolumeWrite(*allocation, earlier)) {
				displacement.views[offset == 0u ? 0u : 1u] = view;
			}
			continue;
		}
		if (offset == 0x50u) {
			CaptureTexture(capture, (name + "-header-before.bin").c_str(), VolumeBufferWindow(view, 0u, 0x1cu),
			               earlier, untracked_write);
		} else if (have_controls && controls[3] != 0u) {
			for (size_t i = 0; i < 2u; ++i) {
				const auto window = fmt::format("{}-header-{}-before.bin", name, i);
				CaptureTexture(capture, window.c_str(), VolumeBufferWindow(view, controls[i], 0x1cu),
				               earlier, untracked_write);
			}
		}
		if (!HasPriorVolumeWrite(*allocation, earlier)) {
			constexpr uint64_t MaxPoseCaptureBytes = 0x40000u;
			const bool complete = allocation->bytes <= MaxPoseCaptureBytes;
			const auto file = fmt::format("{}-before.{}.bin", name, complete ? "storage" : "prefix");
			capture.ReadVolumeBacking(file.c_str(), {allocation->address,
			                          complete ? allocation->bytes : std::min(allocation->bytes, uint64_t {0x1000u})});
		}
	}
	if (paired && displacement.views[0].Base48() != 0u && displacement.views[1].Base48() != 0u) {
		const auto a = displacement.views[0].Base48();
		const auto b = displacement.views[1].Base48();
		const bool same_view = std::ranges::equal(displacement.views[0].fields, displacement.views[1].fields);
		const bool disjoint = a <= b ? b - a >= displacement.views[0].GetSize() :
		                               a - b >= displacement.views[1].GetSize();
		if (same_view || disjoint) {
			return displacement;
		}
	}
	if (paired) {
		capture.Manifest().Printf("Paired displacement snapshots require identical or disjoint checked views with no pending known producer.\n");
	}
	return std::nullopt;
}

void CaptureSkinDisplacementWindows(Capture& capture, VisibilityWindows& windows, const ShaderBufferResource& mesh,
                                    const SkinDisplacementInputs& displacement, uint32_t packed,
                                    uint32_t vertices, std::span<const PriorWrite> earlier) {
	const auto joints = VisibilityWindow(mesh, packed >> 8u, uint64_t {vertices} * 16u);
	std::vector<std::array<uint32_t, 4>> lanes(vertices);
	if (HasPriorVolumeWrite(joints, earlier) ||
	    !windows.Read(0, "skin 2c06 paired displacement joint selector records", joints, lanes.data())) {
		return;
	}
	using Interval = std::pair<uint64_t, uint64_t>;
	const uint64_t base = displacement.base;
	std::vector<Interval> positions {{base, base + 28u}};
	std::vector<Interval> normals;
	for (const auto& [first, second, third, tagged]: lanes) {
		uint32_t index = 0u;
		if ((tagged >> 24u) == 0xb6u && second != 0xffffu) {
			const auto one_based = second >> 16u;
			if (one_based == 0u) {
				capture.Manifest().Printf("Paired displacement snapshot omitted because a joint index would wrap.\n");
				return;
			}
			index = one_based - 1u;
			if (first < 0xffff0000u) {
				const auto offset = base + displacement.normal_bias + uint64_t {index} * 4u;
				normals.emplace_back(offset, offset + 4u);
			}
		} else if ((tagged >> 24u) == 0x54u) {
			index = ((third >> 28u) << 12u) | ((tagged >> 12u) & 0xfffu);
		} else {
			continue;
		}
		const auto offset = base + 28u + uint64_t {index} * 8u;
		positions.emplace_back(offset, offset + 8u);
	}
	const auto snapshot = [&](const char* role, const ShaderBufferResource& view, std::vector<Interval> intervals) {
		std::ranges::sort(intervals);
		std::vector<Interval> merged;
		for (const auto& [start, end]: intervals) {
			if (!merged.empty() && start <= merged.back().second) {
				merged.back().second = std::max(merged.back().second, end);
			} else {
				merged.emplace_back(start, end);
			}
		}
		constexpr size_t MaxWindows = 1024u;
		constexpr uint64_t MaxBytes = 64u * 1024u;
		std::vector<MemoryRange> ranges;
		uint64_t bytes = 0u;
		for (const auto& [start, end]: merged) {
			const auto range = VolumeBufferWindow(view, start, end - start);
			if (!range || ranges.size() == MaxWindows || range->bytes > MaxBytes - bytes) {
				capture.Manifest().Printf("%s exceeds its descriptor or sparse capture budget.\n", role);
				return;
			}
			bytes += range->bytes;
			ranges.push_back(*range);
		}
		capture.Manifest().Printf("%s selected %zu windows (%" PRIu64 " bytes) from checked pre-submission joints.\n",
		                          role, ranges.size(), bytes);
		for (const auto range: ranges) {
			windows.Read(0, role, range);
		}
	};
	snapshot("skin 2c06 paired D8 displacement", displacement.views[1], positions);
	positions.insert(positions.end(), normals.begin(), normals.end());
	snapshot("skin 2c06 paired D7 displacement", displacement.views[0], std::move(positions));
}

std::optional<MemoryRange> SceneImageAllocation(const ShaderTextureResource& texture);

constexpr size_t SmallSkinTerrainTextureBytes = 0x80000u;
constexpr size_t LargeSkinTerrainTextureBytes = 8u * 1024u * 1024u;
constexpr size_t LargeSkinTerrainCaptureBytes = 16u * 1024u * 1024u;

void CaptureSkinTerrainTexture(Capture& capture, const char* role, const ShaderTextureResource& texture,
                               std::span<const PriorWrite> earlier, bool untracked_write, size_t& budget,
                               bool large, uint32_t measured_format, uint64_t measured_bytes) {
	auto& log = capture.Manifest();
	log.Printf("%s T# [%08x %08x %08x %08x %08x %08x %08x %08x] fmt %u tile %u mips %u..%u max %u\n",
	           role, texture.fields[0], texture.fields[1], texture.fields[2], texture.fields[3],
	           texture.fields[4], texture.fields[5], texture.fields[6], texture.fields[7],
	           texture.Format(), static_cast<uint32_t>(texture.TileMode()), texture.BaseLevel(),
	           texture.LastLevel(), texture.MaxMip());
	const auto save = [&](const std::string& name, std::optional<MemoryRange> range, bool metadata) {
		LogAllocation(log, name.c_str(), range.value_or(MemoryRange {}), earlier, untracked_write, false);
		const auto maximum = large ? LargeSkinTerrainTextureBytes : SmallSkinTerrainTextureBytes;
		const char* omitted = nullptr;
		if (!range) {
			omitted = "layout unavailable";
		} else if (large &&
		           (metadata || range->bytes != measured_bytes || unsigned(texture.Format()) != measured_format ||
		            texture.TileMode() != Prospero::TileMode::kStandard4KB ||
		            texture.BaseLevel() != 0u || texture.LastLevel() != texture.MaxMip() ||
		            texture.MetaCompress() || texture.WriteCompress() || texture.MetaAddr() != 0u)) {
			omitted = "layout differs from the measured large terrain role";
		} else if (range->bytes > maximum || range->bytes > budget ||
		           (large && range->bytes > capture.Remaining())) {
			omitted = "bounded texture snapshot budget exhausted";
		} else if (HasPriorVolumeWrite(*range, earlier)) {
			omitted = "requires the earlier ordered writer";
		}
		if (omitted) {
			if (large) {
				log.Printf("%s backing omitted: %s\n", name.c_str(), omitted);
			}
			return;
		}
		const auto file = name + "-before.storage.bin";
		capture.ReadVolumeBacking(file.c_str(), *range);
		budget -= static_cast<size_t>(range->bytes);
	};
	save(role, SceneImageAllocation(texture), false);
	if (texture.MetaCompress()) {
		save(std::string(role) + "-metadata", PipelineMetadataAllocation(texture), true);
	}
}

std::optional<SkinMorphInputs> CaptureSkinBlendInputs(Capture& capture, VisibilityWindows& windows,
                                                     uint64_t local, std::span<const PriorWrite> earlier,
                                                     bool untracked_write) {
	SkinMorphInputs inputs;
	bool complete = false;
	std::array<uint32_t, 2> pointer {};
	const MemoryRange pointer_range {AddOffset(local, 0x68u), sizeof(pointer)};
	if (CaptureTexture(capture, "cs-skin-blend-local-0068-pointer.bin", pointer_range, earlier,
	                   untracked_write, pointer.data()) && !HasPriorVolumeWrite(pointer_range, earlier)) {
		const MemoryRange controls {NeoPm4::DecodeAddress(pointer[0], pointer[1]), sizeof(inputs.controls)};
		complete = CaptureTexture(capture, "cs-skin-blend-controls-before.bin", controls, earlier,
		                          untracked_write, inputs.controls.data()) &&
		           (controls.address & 3u) == 0u && !HasPriorVolumeWrite(controls, earlier);
	}
	for (const auto offset: {0x10u, 0x20u}) {
		ShaderBufferResource view {};
		const auto role = fmt::format("cs-skin-blend-local-{:04x}", offset);
		const MemoryRange descriptor {AddOffset(local, offset), sizeof(view)};
		if (!CaptureTexture(capture, (role + "-vsharp.bin").c_str(), descriptor, earlier,
		                    untracked_write, view.fields) || HasPriorVolumeWrite(descriptor, earlier)) {
			complete = false;
			continue;
		}
		std::copy(std::begin(view.fields), std::end(view.fields), inputs.descriptors.begin() + (offset - 0x10u) / 4u);
		const auto allocation = VolumeBufferWindow(view, 0, view.GetSize());
		LogAllocation(capture.Manifest(), role.c_str(), allocation.value_or(MemoryRange {}),
		              earlier, untracked_write, false);
		// Tagged lanes select records dynamically. Keep a complete small view when available.
		if (allocation && allocation->bytes <= 0x10000u && !HasPriorVolumeWrite(*allocation, earlier)) {
			windows.Read(0, role.c_str(), *allocation);
		}
	}
	return complete ? std::optional {inputs} : std::nullopt;
}

void CaptureSkinTerrainInputs(Capture& capture, VisibilityWindows& windows, uint64_t global,
                              uint64_t local, std::span<const uint32_t> pass,
                              std::span<const uint32_t, 24> job,
                              std::span<const PriorWrite> earlier, bool untracked_write, bool large_a6,
                              bool* wide_2d_used, const char* wide_2d_profile) {
	auto& log = capture.Manifest();
	log.Printf("skin terrain job+0x50 stream 0x%08x, +0x54 flags 0x%08x, +0x58 parameter bias 0x%08x\n",
	           job[20], job[21], job[22]);
	if (job[20] == 0u) {
		log.Printf("Pre-submission job has a zero terrain stream selector.\n");
		return;
	}
	const auto read_pass = [&](uint32_t slot, uint64_t offset, uint64_t bytes, const char* role, void* output = nullptr) {
		const auto range = VolumeBufferWindow(VisibilityDescriptor(pass, slot), offset, bytes);
		return windows.Read(0, role, range.value_or(MemoryRange {}), output);
	};
	constexpr uint32_t TerrainScalarStart = 0x51cu;
	constexpr uint32_t TerrainScalarBytes = 0x210u;
	const auto terrain_scalars = VolumeBufferWindow(VisibilityDescriptor(pass, 0x50u),
	                                              TerrainScalarStart, TerrainScalarBytes);
	std::array<uint32_t, TerrainScalarBytes / 4u> mode {};
	const bool have_mode = windows.Read(0, "skin terrain pass+0x50 scalar window",
	                                    terrain_scalars.value_or(MemoryRange {}), mode.data());
	const bool wide_2d = wide_2d_used && have_mode && terrain_scalars &&
	                        !HasPriorVolumeWrite(*terrain_scalars, earlier) && mode[0] == 0x3f800000u &&
	                        mode[(0x728u - TerrainScalarStart) / 4u] == 0u;
	if (wide_2d) {
		*wide_2d_used = true;
		log.Printf("Measured %s 2D terrain backing, bounded to one launch in this queue.\n", wide_2d_profile);
	}
	size_t texture_budget = large_a6 || wide_2d ? LargeSkinTerrainCaptureBytes : SmallSkinTerrainTextureBytes;
	const auto measured_layout = [](const ShaderTextureResource& texture, const std::array<uint32_t, 7>& words) {
		return (texture.fields[1] & ~0xffu) == words[0] &&
		       std::ranges::equal(std::span(texture.fields).subspan(2), std::span(words).subspan(1));
	};
	struct TerrainTextureSize {
		uint32_t offset;
		uint32_t format;
		uint64_t bytes;
	};
	constexpr std::array terrain_textures {
	    TerrainTextureSize {0xe0u, 71u, 2097152u},
	    TerrainTextureSize {0x140u, 7u, 5406720u},
	    TerrainTextureSize {0x160u, 169u, 12288u},
	    TerrainTextureSize {0x180u, 71u, 1048576u},
	    TerrainTextureSize {0x1a0u, 7u, 262144u},
	    TerrainTextureSize {0x1c0u, 56u, 4096u},
	    TerrainTextureSize {0x200u, 181u, 352256u},
	    TerrainTextureSize {0x220u, 181u, 8192u},
	};
	for (const auto& [offset, format, bytes]: terrain_textures) {
		ShaderTextureResource texture {};
		std::memcpy(texture.fields, pass.data() + offset / 4u, sizeof(texture));
		const auto role = fmt::format("cs-skin-terrain-pass-{:04x}", offset);
		const bool measured_2d_role = wide_2d && (offset == 0x140u || offset == 0x200u);
		if (measured_2d_role) {
			constexpr std::array Gather {0xc0700000u, 0x01b4c17fu, 0x90500204u, 0u, 0x00700000u, 0u, 0u};
			constexpr std::array Detail {0xcb500000u, 0x007fc07fu, 0x90590facu, 0u, 0x00700090u, 0u, 0u};
			if (!measured_layout(texture, offset == 0x140u ? Gather : Detail)) {
				log.Printf("%s backing omitted: descriptor differs from the measured 2D terrain role\n", role.c_str());
				continue;
			}
		}
		CaptureSkinTerrainTexture(capture, role.c_str(), texture, earlier, untracked_write, texture_budget,
		                          large_a6 || measured_2d_role, format, bytes);
	}
	std::array<uint32_t, 0x280u / 4u> controls {};
	const bool have_controls = read_pass(0x30u, 0u, sizeof(controls), "skin terrain pass+0x30 scalar window",
	                                    controls.data());
	if (job[22] != 0u) {
		read_pass(0x20u, uint64_t {job[22]} + 0xeccu, 4u, "skin terrain parameter +0xecc");
		read_pass(0x20u, uint64_t {job[22]} + 0xedcu, 4u, "skin terrain parameter +0xedc");
	}
	ShaderBufferResource view {};
	if (CaptureTexture(capture, "cs-skin-terrain-local-0040-vsharp.bin",
	                   MemoryRange {AddOffset(local, 0x40u), sizeof(view)}, earlier, untracked_write, view.fields)) {
		const auto range = VolumeBufferWindow(view, 0u, 0x80u);
		windows.Read(0, "skin terrain local+0x40 scalar window", range.value_or(MemoryRange {}));
	}
	std::array<uint32_t, 2> pointer {};
	if (CaptureTexture(capture, "cs-skin-terrain-local-0060-pointer.bin",
	                   MemoryRange {AddOffset(local, 0x60u), sizeof(pointer)}, earlier, untracked_write, pointer.data())) {
		const auto base = NeoPm4::DecodeAddress(pointer[0], pointer[1]);
		const MemoryRange range {AddOffset(base, 0xc0u), 0x10u};
		if ((range.address & 3u) == 0u) {
			windows.Read(0, "skin terrain local+0x60 pointee +0xc0", range);
		}
	}
	ShaderBufferResource texture_table {};
	const MemoryRange texture_table_range {AddOffset(global, 0x10u), sizeof(texture_table)};
	const bool have_texture_table = CaptureTexture(capture, "cs-skin-terrain-global-0010-vsharp.bin",
	                                               texture_table_range,
	                                               earlier, untracked_write, texture_table.fields);
	// Both loops use a uniform count from the captured pass+0x30 scalar backing.
	// Snapshot only rows which fit the original V# and the diagnostic byte budget.
	if (have_controls) {
		constexpr uint64_t TableBudget = 0x8000u;
		const auto fields = VisibilityDescriptor(pass, 0x40u);
		const auto field_count = controls[0x11cu / 4u];
		if (fields.Stride() == 60u && field_count <= fields.NumRecords() &&
		    uint64_t {field_count} * 60u <= TableBudget && field_count != 0u) {
			read_pass(0x40u, 0u, uint64_t {field_count} * 60u, "skin terrain field table");
		}
		const auto materials = VisibilityDescriptor(pass, 0x80u);
		const auto material_count = controls[0];
		constexpr uint32_t MaterialStride = 0x90u;
		if (materials.Stride() == MaterialStride && material_count <= materials.NumRecords() &&
		    uint64_t {material_count} * MaterialStride <= TableBudget && material_count != 0u) {
			std::vector<uint32_t> rows(static_cast<size_t>(material_count) * (MaterialStride / 4u));
			const auto material_range = VolumeBufferWindow(materials, 0u, rows.size() * sizeof(uint32_t));
			const auto control_range = VolumeBufferWindow(VisibilityDescriptor(pass, 0x30u), 0u, sizeof(controls));
			const bool ordered_material = !wide_2d || (material_range && control_range &&
			    !HasPriorVolumeWrite(*material_range, earlier) && !HasPriorVolumeWrite(*control_range, earlier) &&
			    !HasPriorVolumeWrite(texture_table_range, earlier));
			if (windows.Read(0, "skin terrain material table", material_range.value_or(MemoryRange {}), rows.data()) &&
			    ordered_material &&
			    have_texture_table) {
				std::set<uint32_t> captured_slots;
				for (uint32_t i = 0u; i < material_count; ++i) {
					const auto index = rows[i * (MaterialStride / 4u) + 0x8cu / 4u];
					if (index <= (UINT32_MAX >> 5u) && captured_slots.insert(index).second) {
						const auto range = VolumeBufferWindow(texture_table, uint64_t {index} * 32u, 32u);
						ShaderTextureResource texture {};
						if (windows.Read(i, "skin terrain material candidate T#", range.value_or(MemoryRange {}),
						                 texture.fields) && range && !HasPriorVolumeWrite(*range, earlier)) {
							const auto role = fmt::format("cs-skin-terrain-material-{:08x}", index);
							constexpr std::array Material {0xca900000u, 0x00ffc0ffu, 0x905a0facu, 0u, 0x007000a0u, 0u, 0u};
							if ((large_a6 || wide_2d) && material_count != 2u) {
								log.Printf("%s backing omitted: material table differs from the measured large terrain shape\n",
								           role.c_str());
							} else if (wide_2d && !measured_layout(texture, Material)) {
								log.Printf("%s backing omitted: descriptor differs from the measured 2D terrain role\n", role.c_str());
							} else {
								CaptureSkinTerrainTexture(capture, role.c_str(), texture, earlier, untracked_write,
								                          texture_budget, large_a6 || wide_2d, 169u, 700416u);
							}
						}
					}
				}
			}
		}
	}
	log.Printf("Terrain texture views are candidates selected by the original shader and lane masks. "
	           "Any saved bytes describe bounded pre-submission backing.\n");
}

CapturedWrites CaptureSkinningStreams(Capture& capture, const NeoQueue::DirectCompute& dispatch,
                                      SkinStreamProgram program,
                                      std::span<const PriorWrite> earlier, bool untracked_write,
                                      bool* large_terrain_used = nullptr) {
	auto& log = capture.Manifest();
	log.Printf("Skin stream windows are pre-submission bytes. The rejected submission did not execute them.\n");
	const auto global = VolumeCaptureRoot(dispatch, 0u);
	const bool position_only = program == SkinStreamProgram::PositionOnly;
	const bool primary_morph = program == SkinStreamProgram::PrimaryMorph;
	const bool primary_joints_only = position_only || primary_morph || program == SkinStreamProgram::PositionDelta;
	const MemoryRange table_range {AddOffset(global, 0x20u), 0x10u};
	const MemoryRange pass_range {VolumeCaptureRoot(dispatch, 2u), 0x280u};
	const auto local = VolumeCaptureRoot(dispatch, 4u);
	const MemoryRange job_pointer_range {AddOffset(local, position_only ? 0x18u : 0x70u), 8u};
	ShaderBufferResource table {};
	std::array<uint32_t, 0x280u / 4u> pass {};
	std::array<uint32_t, 2> job_pointer {};
	if (!CaptureTexture(capture, "cs-skin-global-vsharp.bin", table_range, earlier,
	                    untracked_write, table.fields) ||
	    !CaptureTexture(capture, "cs-skin-pass-before.bin", pass_range, earlier,
	                    untracked_write, pass.data()) ||
	    !CaptureTexture(capture, "cs-skin-local-pointer-before.bin", job_pointer_range, earlier,
	                    untracked_write, job_pointer.data())) {
		return {};
	}
	std::array<uint32_t, 24> job_words {};
	const bool pose_tables = program == SkinStreamProgram::PoseTables || program == SkinStreamProgram::PoseTablesWithTerrain;
	const bool terrain_7585 = program == SkinStreamProgram::TerrainWithBlend;
	const bool terrain_blend = terrain_7585 || program == SkinStreamProgram::TerrainWithBlend8ca3;
	const bool terrain = program == SkinStreamProgram::Terrain || terrain_blend ||
	                     program == SkinStreamProgram::PoseTablesWithTerrain;
	const auto job = std::span<const uint32_t, 24>(job_words).first<18>();
	const MemoryRange job_range {NeoPm4::DecodeAddress(job_pointer[0], job_pointer[1]),
	                             pose_tables ? sizeof(job_words) : terrain ? 0x5cu : job.size_bytes()};
	if ((job_range.address & 3u) != 0u ||
	    !CaptureTexture(capture, "cs-skin-job-before.bin", job_range, earlier, untracked_write, job_words.data())) {
		return {};
	}
	const auto vertices = job[14];
	const auto launched = dispatch.launch.counts[0] * 32u;
	const auto active = std::min(vertices, launched);
	const auto output = job[13];
	const uint32_t output_slot = (output & 0x03000000u) != 0u ? 0x270u : 0x260u;
	const uint64_t output_offset = uint64_t {output & 0x00ffffffu} << 4u;
	const uint32_t position_bytes = (output & 0x20000000u) != 0u ? 12u :
	                                (output & 0x10000000u) != 0u ? 4u : 8u;
	const bool secondary = (output & 0x40000000u) != 0u;
	const auto second_bytes = 4u + position_bytes;
	const auto destination = VisibilityDescriptor(pass, output_slot);
	const auto second_count = position_only ? 0u : secondary ? uint64_t {active} : uint64_t {active != 0};
	const uint64_t output_bytes = 32u + uint64_t {vertices} * position_bytes + second_count * second_bytes;
	log.Printf("skin job vertices %u launched %u output V# at s2+0x%x (%08x %08x %08x %08x) offset 0x%" PRIx64
	           " bytes %" PRIu64 " position width %u second interleaved %u\n",
	           vertices, launched, output_slot, destination.fields[0], destination.fields[1],
	           destination.fields[2], destination.fields[3], output_offset, output_bytes,
	           position_bytes, secondary);
	CapturedWrites writes;
	if (const auto range = VolumeBufferWindow(destination, output_offset, output_bytes);
	    range && (!position_only || output >> 24u == 1u) && destination.Stride() <= 1u &&
	    destination.fields[3] == 0x30005004u) {
		LogAllocation(log, "skin output chunk", *range, earlier, untracked_write, true);
		if (range->bytes <= 0x40000u) {
			capture.Read("cs-skin-output-before.bin", *range);
		}
		writes.Append(*range);
		writes.fully_described = !terrain && !untracked_write && !HasPriorVolumeWrite(pass_range, earlier) &&
		                        !HasPriorVolumeWrite(job_pointer_range, earlier) &&
		                        !HasPriorVolumeWrite(job_range, earlier);
	}
	if (active == 0u) {
		return writes;
	}
	const bool has_morph = primary_morph || program == SkinStreamProgram::Morph ||
	                       program == SkinStreamProgram::MorphWithWeights;
	auto morph = has_morph ? CaptureSkinMorphInputs(capture, local, earlier, untracked_write) : std::nullopt;
	std::optional<SkinDisplacementInputs> displacement;
	if (pose_tables) {
		log.Printf("skin 2c06 job+0x5c controls 0x%x\n", job_words[23]);
		const bool paired = program == SkinStreamProgram::PoseTables && job_words[23] == 0x73u &&
		                    (job[3] & 0xffu) == 16u && !HasPriorVolumeWrite(job_pointer_range, earlier) &&
		                    !HasPriorVolumeWrite(job_range, earlier) && !HasPriorVolumeWrite(table_range, earlier);
		displacement = CaptureSkinPoseTables(capture, local, earlier, untracked_write, paired);
	}
	VisibilityWindows windows(capture, earlier, untracked_write);
	ShaderBufferResource position_delta {};
	if (program == SkinStreamProgram::PositionDelta) {
		CaptureTexture(capture, "cs-skin-delta-local-0050-vsharp.bin", MemoryRange {AddOffset(local, 0x50u), 16u},
		               earlier, untracked_write, position_delta.fields);
	}
	if (terrain_blend) {
		auto blend = CaptureSkinBlendInputs(capture, windows, local, earlier, untracked_write);
		const bool measured_8ca3 = program == SkinStreamProgram::TerrainWithBlend8ca3 &&
		                           dispatch.launch.counts[0] == 70u && vertices == 2215u && output >> 24u == 0x41u &&
		                           job[8] == UINT32_MAX && job[9] == UINT32_MAX && blend && blend->controls[16] == 0u;
		if ((terrain_7585 || measured_8ca3) && !HasPriorVolumeWrite(job_pointer_range, earlier) &&
		    !HasPriorVolumeWrite(job_range, earlier) && !HasPriorVolumeWrite(table_range, earlier)) {
			morph = std::move(blend);
		}
	}
	if (terrain) {
		const bool capture_large = large_terrain_used && !*large_terrain_used && job_words[20] != 0u &&
		                           job_words[21] == 0x007f0026u && !HasPriorVolumeWrite(pass_range, earlier) &&
		                           !HasPriorVolumeWrite(job_pointer_range, earlier) &&
		                           !HasPriorVolumeWrite(job_range, earlier);
		const bool large_candidate = capture_large && output >> 24u == 0x41u;
		const auto groups = dispatch.launch.counts[0];
		const bool large_a6 = large_candidate && program == SkinStreamProgram::Terrain && groups == 31u && vertices == 988u;
		if (large_a6) {
			*large_terrain_used = true;
			log.Printf("Measured A6CE G31 terrain texture snapshot, bounded to one launch in this queue.\n");
		}
		const bool mixed_7585 = large_candidate && terrain_7585 && groups == 17u && vertices == 519u;
		const bool active_7585 = large_candidate && terrain_7585 && groups == 9u && vertices == 263u &&
		                         (job[3] & 0xffu) == 16u && (job[5] & 0xffu) == 16u &&
		                         job[7] == 0u && job[8] == UINT32_MAX && job[9] == UINT32_MAX && morph &&
		                         morph->controls[0] != UINT32_MAX && morph->controls[1] == UINT32_MAX &&
		                         morph->controls[2] == UINT32_MAX && morph->controls[3] == UINT32_MAX &&
		                         morph->controls[4] == 0x3f800000u && morph->controls[16] == 0u;
		const bool large_a6_g37 = large_candidate && program == SkinStreamProgram::Terrain && groups == 37u &&
		                          vertices == 1166u && job[7] == 0u && job[8] == UINT32_MAX && job[9] == UINT32_MAX;
		// The existing measured 8CA3 pose branch is the only path that supplies morph here for 8CA3.
		const bool active_8ca3 = large_candidate && program == SkinStreamProgram::TerrainWithBlend8ca3 && morph &&
		                         morph->controls[0] != UINT32_MAX && morph->controls[1] != UINT32_MAX &&
		                         morph->controls[2] == UINT32_MAX && morph->controls[3] == UINT32_MAX;
		const auto output_mode = output >> 24u;
		const bool compact_412d_g5 = groups == 5u && vertices == 146u &&
		    ((output_mode == 0x40u && job[9] == 1u) || (output_mode == 0x41u && job[9] == 3u));
		const bool compact_412d_by_vertex_count = ((output_mode == 0x40u && job[9] == 2u) ||
		                                           (output_mode == 0x41u && job[9] == 4u)) &&
		    vertices != 0u && (vertices - 1u) / 32u + 1u == groups;
		const bool compact_412d = capture_large && program == SkinStreamProgram::PoseTablesWithTerrain &&
		                          (compact_412d_g5 || compact_412d_by_vertex_count) &&
		                          (job[3] & 0xffu) == 4u && (job[5] & 0xffu) == 4u &&
		                          job[7] == 0u && job[8] == UINT32_MAX && job_words[23] == 0x79u;
		const char* wide_2d_profile = mixed_7585 ? "7585 G17" : active_7585 ? "7585 G9" : large_a6_g37 ? "A6CE G37" :
		                              active_8ca3 ? "8CA3 G70" : compact_412d ? "412D" : nullptr;
		CaptureSkinTerrainInputs(capture, windows, global, local, pass, job_words, earlier, untracked_write,
		                       large_a6, wide_2d_profile ? large_terrain_used : nullptr, wide_2d_profile);
	}
	if (table.fields[3] != 0x00005204u) {
		windows.Save("cs-skin-windows-before.bin");
		return writes;
	}
	ShaderBufferResource mesh {};
	ShaderBufferResource remap {};
	const auto mesh_descriptor = VisibilityRecords(table, job[16], 1u, 16u);
	const bool mesh_read = windows.Read(0, "skin mesh V#", mesh_descriptor, mesh.fields);
	windows.Read(0, "skin remap V#", VisibilityRecords(table, job[17], 1u, 16u), remap.fields);
	if (mesh_read && mesh.Type() == 0u && !mesh.SwizzleEnabled() && !mesh.AddTid() &&
	    mesh.Stride() <= 1u && mesh.fields[3] == 0x30005004u) {
		windows.Read(0, "skin mesh header", VisibilityWindow(mesh, 0x60u, 0x1cu));
		for (const auto [word, width]: {std::pair {0u, 8u}, {1u, 4u}, {2u, 4u}, {4u, 4u}, {6u, 4u}}) {
			if (position_only && word != 0u && word != 4u) {
				continue;
			}
			if (word != 2u || job[word] != 0u) {
				const SkinStream stream {job[word] & 0xffu, job[word] >> 8u, width};
				const auto role = fmt::format("skin mesh stream job+0x{:02x}", word * 4u);
				windows.Read(0, role.c_str(), VisibilityWindow(mesh, stream.first,
				             stream.Offset(active - 1u) - stream.first + stream.width));
			}
		}
		if (program == SkinStreamProgram::BaseWithWeights || program == SkinStreamProgram::MorphWithWeights ||
		    pose_tables || terrain) {
			// Each lane reads a DWORD, then formatted RGBA8 at +4, +8 and +12. The
			// final read extends past the last stride when these records overlap.
			const SkinStream weights {job[7] & 0xffu, job[7] >> 8u, 16u};
			const char* role = terrain ? "skin terrain auxiliary weights job+0x1c with TBUFFER halo" :
			                   pose_tables ? "skin 2c06 auxiliary weights job+0x1c with TBUFFER halo" :
			                   program == SkinStreamProgram::BaseWithWeights
			                       ? "skin 9ef8 auxiliary weights job+0x1c with TBUFFER halo"
			                       : "skin 3e63 auxiliary weights job+0x1c with TBUFFER halo";
			windows.Read(0, role,
			             VisibilityWindow(mesh, weights.first, weights.Offset(active - 1u) - weights.first + weights.width));
		}
		if (terrain && job_words[20] != 0u) {
			const auto packed = job_words[20];
			const SkinStream material {packed & 0xffu, packed >> 8u, 4u};
			windows.Read(0, "skin terrain formatted RGBA8 job+0x50 stream",
			             VisibilityWindow(mesh, material.first, material.Offset(active - 1u) - material.first + material.width));
		}
		CaptureSkinMatrices(windows, mesh, remap, VisibilityDescriptor(pass, 0x10u), job, active,
		                    primary_joints_only, position_only);
		if (program == SkinStreamProgram::PositionDelta && (job[3] & 0xffu) == 16u &&
		    position_delta.NumRecords() != 0u) {
			std::array<uint32_t, 8> header {};
			const auto controls = VolumeBufferWindow(position_delta, 0u, sizeof(header));
			std::vector<uint32_t> joints(size_t {active} * 4u);
			if (controls && windows.Read(0, "skin position delta header", *controls, header.data()) &&
			    windows.Read(0, "skin position delta joint selectors",
			                 VisibilityWindow(mesh, job[3] >> 8u, joints.size() * sizeof(uint32_t)),
			                 joints.data())) {
				const uint32_t stride = header[0] == 0u ? 12u : 8u;
				for (size_t i = 0; i < joints.size(); i += 4u) {
					const uint32_t index = joints[i + 2u] >> 16u;
					if (joints[i + 3u] >> 24u == 0xb6u && index != 0u) {
						const auto delta = VolumeBufferWindow(position_delta, 32u + uint64_t {index - 1u} * stride, stride);
						if (delta) {
							windows.Read(0, "skin selected position delta record", *delta);
						}
					}
				}
			}
		}
		if (morph && (!terrain_blend || !HasPriorVolumeWrite(mesh_descriptor, earlier))) {
			CaptureSkinMorphWindows(windows, mesh, *morph, job[3], active, program, earlier);
		}
		if (displacement && !HasPriorVolumeWrite(mesh_descriptor, earlier)) {
			CaptureSkinDisplacementWindows(capture, windows, mesh, *displacement, job[3], active, earlier);
		}
	}
	if (position_only) {
		windows.Save("cs-skin-windows-before.bin");
		return writes;
	}
	const auto metadata = VisibilityDescriptor(pass, 0x90u);
	const auto entities = VisibilityDescriptor(pass, 0x00u);
	uint32_t metadata_word = 0;
	uint32_t bitset_index = 0;
	const bool entity = metadata.Stride() == 48u && metadata.fields[3] == 0x00005204u &&
	                    windows.Read(0, "skin metadata selector", VisibilityWindow(metadata, uint64_t {job[15]} * 48u + 0x1cu, 4u),
	                                 &metadata_word) &&
	                    entities.Stride() == 0x1a0u && entities.fields[3] == 0x00005204u;
	if (entity && terrain && job_words[20] != 0u) {
		windows.Read(0, "skin terrain entity scalar window",
		             VisibilityWindow(entities, uint64_t {metadata_word >> 16u} * 0x1a0u + 0x78u, 0x24u));
	}
	if (entity &&
	    windows.Read(0, "skin entity control", VisibilityWindow(entities, uint64_t {metadata_word >> 16u} * 0x1a0u + 0xa0u, 4u),
	                 &bitset_index) &&
	    (bitset_index & 0x80000000u) == 0u && job[2] != 0u) {
		const auto bitsets = VisibilityDescriptor(pass, 0x60u);
		if (bitsets.Stride() == 1280u && bitsets.fields[3] == 0x00005204u) {
			for (const auto channel: {0u, 1u}) {
				const auto selector = job[8 + channel];
				if (selector <= 19u) {
					const auto offset = uint64_t {bitset_index} * 1280u + channel * 640u + selector * 32u;
					windows.Read(0, "skin visibility mask candidates", VisibilityWindow(bitsets, offset, 32u));
				}
			}
		}
	}
	windows.Save("cs-skin-windows-before.bin");
	return writes;
}

CapturedWrites CaptureEd26Skin(Capture& capture, const NeoQueue::DirectCompute& dispatch,
                              std::span<const PriorWrite> earlier, bool untracked_write) {
	auto& log = capture.Manifest();
	log.Printf("ED26 skinning windows are checked pre-submission snapshots; packed candidates may depend on the original shader's lane masks.\n");
	const MemoryRange global_range {AddOffset(VolumeCaptureRoot(dispatch, 0u), 0x20u), 16u};
	const auto pass = VolumeCaptureRoot(dispatch, 2u);
	const MemoryRange palette_range {AddOffset(pass, 0x10u), 16u};
	const MemoryRange output_views_range {AddOffset(pass, 0x260u), 32u};
	const MemoryRange local_range {VolumeCaptureRoot(dispatch, 4u), 32u};
	ShaderBufferResource table {};
	ShaderBufferResource palette {};
	std::array<uint32_t, 8> outputs {};
	std::array<uint32_t, 8> local {};
	const auto snapshot = [&](const char* name, MemoryRange range, auto* output) {
		return CaptureTexture(capture, name, range, earlier, untracked_write, output);
	};
	const bool have_global = snapshot("cs-ed26-global-vsharp.bin", global_range, table.fields);
	const bool have_palette = snapshot("cs-ed26-palette-vsharp.bin", palette_range, palette.fields);
	const bool have_outputs = snapshot("cs-ed26-pass-outputs-before.bin", output_views_range, outputs.data());
	if (!snapshot("cs-ed26-local-before.bin", local_range, local.data())) {
		return {};
	}

	const MemoryRange job_range {NeoPm4::DecodeAddress(local[6], local[7]), 0x48u};
	const MemoryRange aux_range {NeoPm4::DecodeAddress(local[4], local[5]), 0x4cu};
	std::array<uint32_t, 18> job {};
	std::array<uint32_t, 19> aux {};
	const bool have_job = snapshot("cs-ed26-job-before.bin", job_range, job.data());
	const bool have_aux = snapshot("cs-ed26-aux-before.bin", aux_range, aux.data());
	if (!have_job) {
		return {};
	}

	const uint32_t active = std::min(job[14], 32u * dispatch.launch.counts[0]);
	const uint32_t output_flags = job[13];
	const uint32_t output_slot = (output_flags & 0x03000000u) != 0u ? 0x270u : 0x260u;
	const uint32_t position_bytes = (output_flags & 0x20000000u) != 0u ? 12u :
	                                (output_flags & 0x10000000u) != 0u ? 4u : 8u;
	const uint64_t output_bias = uint64_t {output_flags & 0x00ffffffu} << 4u;
	const auto destination = VisibilityDescriptor(outputs, output_slot - 0x260u);
	log.Printf("ED26 vertices %u active %u output flags %08x pass V# +0x%x [%08x %08x %08x %08x] "
	           "bias 0x%" PRIx64 " position bytes %u; palette %u remap bias %u mesh/remap slots %u/%u\n",
	           job[14], active, output_flags, output_slot, destination.fields[0], destination.fields[1],
	           destination.fields[2], destination.fields[3], output_bias, position_bytes, job[10], job[12],
	           job[16], job[17]);

	CapturedWrites writes;
	if (have_outputs && destination.Stride() == 1u && !destination.SwizzleEnabled() &&
	    !destination.AddTid() && destination.fields[3] == 0x30005004u) {
		const auto range = VisibilityWindow(destination, output_bias, 32u + uint64_t {active} * position_bytes);
		if (ValidRange(range)) {
			LogAllocation(log, "ED26 position output", range, earlier, untracked_write, true);
			if (!HasPriorVolumeWrite(range, earlier)) {
				capture.Read("cs-ed26-output-before.bin", range);
			}
			writes.Append(range);
			writes.fully_described = !untracked_write && !HasPriorVolumeWrite(local_range, earlier) &&
			                        !HasPriorVolumeWrite(job_range, earlier) &&
			                        !HasPriorVolumeWrite(output_views_range, earlier);
		}
	}

	if (active == 0u || !have_global || table.fields[3] != 0x00005204u ||
	    job[16] > (UINT32_MAX >> 4u) || job[17] > (UINT32_MAX >> 4u)) {
		return writes;
	}

	VisibilityWindows windows(capture, earlier, untracked_write);
	ShaderBufferResource mesh {};
	ShaderBufferResource remap {};
	const bool have_mesh = windows.Read(0u, "ED26 mesh V#", VisibilityRecords(table, job[16], 1u, 16u),
	                                    mesh.fields);
	const bool have_remap = windows.Read(0u, "ED26 remap V#", VisibilityRecords(table, job[17], 1u, 16u),
	                                     remap.fields);
	if (!have_mesh || mesh.Type() != 0u || mesh.SwizzleEnabled() || mesh.AddTid() ||
	    mesh.Stride() != 1u || mesh.fields[3] != 0x30005004u) {
		windows.Save("cs-ed26-windows-before.bin");
		return writes;
	}

	windows.Read(0u, "ED26 mesh quantization header", VisibilityWindow(mesh, 0x60u, 0x1cu));
	const auto stream_range = [&](uint32_t packed, uint32_t width) {
		const SkinStream stream {packed & 0xffu, packed >> 8u, width};
		return VisibilityWindow(mesh, stream.first, stream.Offset(active - 1u) - stream.first + width);
	};
	windows.Read(0u, "ED26 mesh position", stream_range(job[0], 8u));
	const bool wide_joints = (job[3] & 0xffu) == 16u;
	const bool need_normals = have_aux && aux[0x44u / 4u] != 0u;
	if (need_normals) {
		windows.Read(0u, "ED26 packed normal candidates", stream_range(job[1], 4u));
	}

	const auto joint_range = stream_range(job[3], wide_joints ? 16u : 4u);
	const auto weight_range = stream_range(job[4], 4u);
	std::vector<uint8_t> joint_bytes(static_cast<size_t>(joint_range.bytes));
	std::vector<uint8_t> weight_bytes(static_cast<size_t>(weight_range.bytes));
	const bool have_joints = windows.Read(0u, "ED26 mesh joints", joint_range, joint_bytes.data());
	const bool have_weights = windows.Read(0u, "ED26 mesh weights", weight_range, weight_bytes.data());
	const auto pose = VisibilityDescriptor(local, 0u);
	const bool have_pose_view = pose.fields[3] == 0x00005204u && pose.Stride() == 16u;
	std::set<uint32_t> joint_ids;
	std::set<uint32_t> pose_candidates;
	std::set<uint32_t> packed_weight_candidates;
	size_t pose_lanes = 0;
	for (uint32_t vertex = 0; have_joints && vertex < active; ++vertex) {
		std::array<uint32_t, 4> lane {};
		const auto* joints = joint_bytes.data() + uint64_t {vertex} * (job[3] & 0xffu);
		if (wide_joints) {
			std::memcpy(lane.data(), joints, sizeof(lane));
		} else {
			for (uint32_t i = 0; i < 4u; ++i) {
				lane[i] = joints[i];
			}
		}
		const auto* weights = have_weights ? weight_bytes.data() + uint64_t {vertex} * (job[4] & 0xffu) : nullptr;
		const bool zero_weights = weights != nullptr &&
		                          std::all_of(weights, weights + 4u, [](uint8_t weight) { return weight == 0u; });
		for (uint32_t i = 0; i < 4u; ++i) {
			if (i == 0u || weights == nullptr || zero_weights || weights[i] != 0u) {
				joint_ids.insert(lane[i] & 0xfffu);
			}
		}

		const auto mode = (lane[3] >> 20u) & 0xfu;
		if (!wide_joints || !have_aux || lane[3] >> 24u != 0xb2u || mode == 0u || mode > 4u ||
		    aux[mode - 1u] == UINT32_MAX) {
			continue;
		}
		++pose_lanes;
		const uint32_t base = aux[mode - 1u];
		for (const auto joint: std::span(lane).first<3>()) {
			// Shader indices use wrapping u32 addition. Keep that arithmetic and
			// read only indices that land within the checked descriptor.
			const uint32_t relative = (joint >> 20u) - 1u;
			const uint32_t pose_index = base + relative;
			if (have_pose_view && pose_index < pose.NumRecords()) {
				pose_candidates.insert(pose_index);
			}
			if (have_pose_view && aux[0x40u / 4u] == 0u) {
				const uint32_t weight_index = base + aux[0x20u / 4u + mode - 1u] + (relative >> 4u);
				if (weight_index < pose.NumRecords()) {
					packed_weight_candidates.insert(weight_index);
				}
			}
		}
	}

	std::set<uint32_t> palette_indices;
	if (have_remap && have_palette && remap.fields[3] == 0x0000b204u && palette.fields[3] == 0x00005204u) {
		for (const auto joint: joint_ids) {
			if (joint > UINT32_MAX - job[12]) {
				continue;
			}
			uint16_t index = 0;
			if (windows.Read(0u, "ED26 joint remap U16", VisibilityRecords(remap, job[12] + joint, 1u, 2u),
			                 &index) && (index & 0xfffu) <= UINT32_MAX - job[10]) {
				palette_indices.insert(job[10] + (index & 0xfffu));
			}
		}
		for (const auto index: palette_indices) {
			windows.Read(0u, "ED26 current palette matrix", VisibilityRecords(palette, index, 1u, 48u));
		}
	}

	const auto capture_candidates = [&](const char* name, const std::set<uint32_t>& values) {
		constexpr size_t MaxCandidates = 2048u;
		size_t captured = 0;
		for (const auto index: values) {
			if (captured == MaxCandidates || !windows.Read(0u, name, VisibilityRecords(pose, index, 1u, 16u))) {
				break;
			}
			++captured;
		}
		return captured;
	};
	const auto poses_captured = capture_candidates("ED26 auxiliary pose candidate", pose_candidates);
	const auto weights_captured = capture_candidates("ED26 packed pose weight candidate", packed_weight_candidates);
	log.Printf("ED26 auxiliary tagged lanes %zu; pose candidates captured %zu/%zu, packed weights %zu/%zu; "
	           "pose candidates do not establish effective reachability\n",
	           pose_lanes, poses_captured, pose_candidates.size(), weights_captured, packed_weight_candidates.size());
	windows.Save("cs-ed26-windows-before.bin");
	return writes;
}

bool MatchesVolumeView(const ShaderTextureResource& view, const std::array<uint32_t, 7>& shape) {
	return (view.fields[1] & ~0xffu) == shape.front() &&
	       std::equal(shape.begin() + 1, shape.end(), view.fields + 2u);
}

bool IsVolumeSeedInput(const ShaderTextureResource& view, uint64_t allocation_bytes) {
	constexpr std::array Gather {
	    0xc0700000u, 0x01b4c17fu, 0x90500204u, 0u, 0x00700000u, 0u, 0u,
	};
	constexpr std::array Sample {
	    0xca900000u, 0x00ffc0ffu, 0x905a0facu, 0u, 0x007000a0u, 0u, 0u,
	};
	return (allocation_bytes == 5406720u && MatchesVolumeView(view, Gather)) ||
	       (allocation_bytes == 700416u && MatchesVolumeView(view, Sample));
}

bool IsVolumeFilterOutput(const ShaderTextureResource& view, uint64_t allocation_bytes) {
	constexpr std::array Shape {
	    0x41d00000u, 0x00104010u, 0xa050022cu, 0x00000041u, 0x00700000u, 0u, 0u,
	};
	return allocation_bytes == 1658880u && MatchesVolumeView(view, Shape);
}

enum class VolumeSnapshot { Prefix, SampledInput, FilterOutput, RecombineInput };

std::optional<MemoryRange> CaptureVolumeImage(Capture& capture, const std::string& name,
                                               const ShaderTextureResource& view, bool volume,
                                               bool writable, std::span<const PriorWrite> earlier,
                                               bool untracked_write,
                                               VolumeSnapshot snapshot = VolumeSnapshot::Prefix) {
	auto& log = capture.Manifest();
	LogTexture(log, name.c_str(), view, volume);
	log.Printf("%s metadata VA 0x%" PRIx64 "; captured storage is bounded pre-submission backing\n",
	           name.c_str(), view.MetaAddr() << 8u);
	const auto range = volume ? TextureRange(view, Prospero::ImageType::kColor3D)
	                          : PipelineImageAllocation(view);
	LogAllocation(log, name.c_str(), range.value_or(MemoryRange {}), earlier, untracked_write, writable);
	if (range) {
		if (HasPriorVolumeWrite(*range, earlier)) {
			log.Printf("%s backing omitted because it precedes its recorded queue producer\n", name.c_str());
			return range;
		}
		const bool complete = (snapshot == VolumeSnapshot::SampledInput && IsVolumeSeedInput(view, range->bytes)) ||
		                      (snapshot == VolumeSnapshot::FilterOutput && IsVolumeFilterOutput(view, range->bytes)) ||
		                      (snapshot == VolumeSnapshot::RecombineInput && range->bytes <= 8u * 1024u * 1024u &&
		                       view.MetaAddr() == 0 && !view.MetaCompress() && !view.WriteCompress());
		if (complete && !untracked_write) {
			const auto file = fmt::format("{}-before.storage.bin", name);
			capture.ReadVolumeBacking(file.c_str(), *range);
			return range;
		}
		constexpr uint64_t MaxPrefix = 4096;
		const auto bytes = std::min(range->bytes, MaxPrefix);
		const auto file = fmt::format("{}-before.{}.bin", name, bytes == range->bytes ? "storage" : "prefix");
		CaptureTexture(capture, file.c_str(), MemoryRange {range->address, bytes}, earlier, untracked_write);
	}
	return range;
}

CapturedWrites CaptureVolumeImages(Capture& capture, const char* name, MemoryRange root,
                                    std::span<const uint32_t> descriptors, uint32_t offset,
                                    uint32_t active, uint32_t writable,
                                    std::span<const PriorWrite> earlier, bool untracked_write,
                                    VolumeSnapshot output_snapshot = VolumeSnapshot::Prefix) {
	CapturedWrites writes;
	writes.fully_described = !untracked_write && !HasPriorVolumeWrite(root, earlier);
	constexpr uint32_t TextureBytes = sizeof(ShaderTextureResource);
	for (size_t i = 0; i < descriptors.size_bytes() / TextureBytes; ++i) {
		if ((active & (1u << i)) == 0) {
			continue;
		}
		ShaderTextureResource view {};
		std::memcpy(view.fields, descriptors.data() + i * TextureBytes / 4u, TextureBytes);
		const auto role = fmt::format("{}-{:04x}", name, offset + i * TextureBytes);
		const bool output = (writable & (1u << i)) != 0;
		const auto snapshot = output && writes.fully_described ? output_snapshot : VolumeSnapshot::Prefix;
		const auto range = CaptureVolumeImage(capture, role, view, true, output, earlier, untracked_write, snapshot);
		if (output && range) {
			writes.Append(*range);
		} else if (output) {
			writes.fully_described = false;
		}
	}
	return writes;
}

void CaptureVolumeSeedInputs(Capture& capture, const NeoQueue::DirectCompute& dispatch,
                             std::span<const PriorWrite> earlier, bool untracked_write) {
	const auto common = VolumeCaptureRoot(dispatch, 2);
	const auto global = VolumeCaptureRoot(dispatch, 0);
	ShaderBufferResource constants {}, records {}, textures {};
	ShaderTextureResource gather {};
	const MemoryRange gather_tsharp {AddOffset(common, 0x150u), sizeof(gather)};
	if (CaptureTexture(capture, "volume-seed-gather-tsharp.bin", gather_tsharp, earlier,
	                   untracked_write, gather.fields)) {
		CaptureVolumeImage(capture, "volume-seed-gather", gather, false, false, earlier, untracked_write,
		                   HasPriorVolumeWrite(gather_tsharp, earlier) ? VolumeSnapshot::Prefix
		                                                               : VolumeSnapshot::SampledInput);
	}
	std::array<uint32_t, 0x11cu / 4u> scalars {};
	const MemoryRange constants_vsharp {common, sizeof(constants)};
	const MemoryRange records_vsharp {AddOffset(common, 0x60u), sizeof(records)};
	const MemoryRange textures_vsharp {AddOffset(global, 0x10u), sizeof(textures)};
	if (!CaptureTexture(capture, "volume-seed-constants-vsharp.bin", constants_vsharp, earlier,
	                    untracked_write, constants.fields) ||
	    !CaptureTexture(capture, "volume-seed-records-vsharp.bin", records_vsharp, earlier,
	                    untracked_write, records.fields) ||
	    !CaptureTexture(capture, "volume-seed-global-table-vsharp.bin", textures_vsharp, earlier,
	                    untracked_write, textures.fields)) {
		return;
	}
	const auto constants_range = VolumeBufferWindow(constants, 0, sizeof(scalars));
	if (!CaptureTexture(capture, "volume-seed-constants-before.bin", constants_range, earlier,
	                    untracked_write, scalars.data())) {
		return;
	}
	// An otherwise readable texture is only a complete fixture when the selecting data is stable too.
	const bool stable_roots = std::ranges::none_of(
	    std::array {constants_vsharp, records_vsharp, textures_vsharp, *constants_range},
	    [&](MemoryRange range) { return HasPriorVolumeWrite(range, earlier); });

	constexpr uint32_t MaxRecords = 32;
	constexpr uint32_t RecordBytes = 0x90;
	const auto count = std::min(scalars[0], MaxRecords);
	capture.Manifest().Printf("Volume seed loop count %u, at most %u records inspected from pre-submission backing\n",
	                          scalars[0], count);
	std::set<uint32_t> seen;
	for (uint32_t i = 0; i < count; ++i) {
		std::array<uint32_t, RecordBytes / 4u> record {};
		const auto record_file = fmt::format("volume-seed-record-{:02x}.bin", i);
		const auto record_range = VolumeBufferWindow(records, i * RecordBytes, RecordBytes);
		if (!CaptureTexture(capture, record_file.c_str(), record_range,
		                    earlier, untracked_write, record.data())) {
			break;
		}
		const auto slot = record[0x8cu / 4u];
		capture.Manifest().Printf("Volume seed record %u candidate sampled T# slot %u\n", i, slot);
		if (slot > UINT32_MAX / sizeof(ShaderTextureResource) || !seen.insert(slot).second) {
			continue;
		}
		ShaderTextureResource sampled {};
		const auto role = fmt::format("volume-seed-sampled-{:08x}", slot);
		const auto descriptor = VolumeBufferWindow(textures, uint64_t {slot} * sizeof(sampled), sizeof(sampled));
		if (CaptureTexture(capture, (role + "-tsharp.bin").c_str(), descriptor, earlier, untracked_write,
		                   sampled.fields)) {
			const bool stable_selection = stable_roots && !HasPriorVolumeWrite(*record_range, earlier) &&
			                              !HasPriorVolumeWrite(*descriptor, earlier);
			CaptureVolumeImage(capture, role, sampled, false, false, earlier, untracked_write,
			                   i < 2u && stable_selection ? VolumeSnapshot::SampledInput
			                                              : VolumeSnapshot::Prefix);
		}
	}
}

CapturedWrites CaptureVolumeSeed(Capture& capture, const NeoQueue::DirectCompute& dispatch,
                                  std::span<const PriorWrite> earlier, bool untracked_write) {
	const auto flags = *dispatch.user_sgprs[7];
	const auto address = VolumeCaptureRoot(dispatch, 4);
	std::array<uint32_t, 0xb0u / 4u> srt {};
	const MemoryRange root {address, sizeof(srt)};
	if (!CaptureTexture(capture, "volume-seed-local-srt.bin", root, earlier, untracked_write, srt.data())) {
		return {};
	}
	auto& log = capture.Manifest();
	log.Printf("Volume seed flags SGPR7 0x%08x, local V# %08x %08x %08x %08x\n",
	           flags, srt[0], srt[1], srt[2], srt[3]);
	const auto local = VisibilityDescriptor(srt, 0);
	const auto local_offset = (flags & 1u) != 0 ? 0u : 0x38u;
	const auto local_bytes = (flags & 1u) != 0 ? 0x3cu : 4u;
	CaptureTexture(capture, "volume-seed-local-scalars-before.bin",
	               VolumeBufferWindow(local, local_offset, local_bytes), earlier, untracked_write);
	if ((flags & 1u) != 0) {
		CaptureVolumeSeedInputs(capture, dispatch, earlier, untracked_write);
	}
	// The base stores always run; bits 2, 1, and 3 enable the remaining views in SRT order.
	const auto active = 0x3u | (flags & 0x4u) | ((flags & 0x2u) << 2u) | ((flags & 0x8u) << 1u);
	return CaptureVolumeImages(capture, "volume-seed-output", root, std::span(srt).subspan(4u),
	                          0x10u, active, active, earlier, untracked_write);
}

CapturedWrites CaptureVolumeCopy(Capture& capture, const NeoQueue::DirectCompute& dispatch,
                                  std::span<const PriorWrite> earlier, bool untracked_write) {
	std::array<uint32_t, 0x80u / 4u> srt {};
	const MemoryRange root {VolumeCaptureRoot(dispatch, 2), sizeof(srt)};
	if (!CaptureTexture(capture, "volume-copy-local-srt.bin", root, earlier, untracked_write, srt.data())) {
		return {};
	}
	const auto zero_view = [&](size_t word) {
		return std::ranges::all_of(std::span(srt).subspan(word, 8u), [](uint32_t value) { return value == 0; });
	};
	const bool absent_second_pair = dispatch.launch.counts[2] == 8u && zero_view(8u) && zero_view(24u);
	if (absent_second_pair) {
		capture.Manifest().Printf("Volume copy second source and destination descriptors are all zero\n");
	}
	return CaptureVolumeImages(capture, "volume-copy-image", root, srt, 0u,
	                          absent_second_pair ? 0x5u : 0xfu, absent_second_pair ? 0x4u : 0xcu, earlier,
	                          untracked_write);
}

bool CaptureVolumePropagationNoise(Capture& capture, std::span<const uint32_t> srt, MemoryRange root,
                                   std::span<const PriorWrite> earlier, bool untracked_write,
                                   uint32_t offset = 0x90u) {
	ShaderTextureResource noise {};
	std::memcpy(noise.fields, srt.data() + offset / 4u, sizeof(noise.fields));
	constexpr std::array Shape {
	    0xc0100000u, 0x0007c007u, 0xa0550204u, 0x0000001fu, 0x00700050u, 0u, 0u,
	};
	if (!MatchesVolumeView(noise, Shape)) {
		return false;
	}
	constexpr TileSurfaceDescription Description {
	    Prospero::BufferFormat::k8UNorm, Prospero::TileMode::kStandard4KB, TileSurfaceDimension::Dim3D,
	    32, 32, 32, 6, 1,
	};
	TileSurfaceLayout layout {};
	std::array<TileMipLayout, 6> mips {};
	if (!TileGetTiledTextureLayout(Description, layout, mips.data()) || layout.total_size != 0xc000u ||
	    layout.block_slice_size != 0x6000u || mips[0].offset != 0x2000u || mips[0].size != 0x4000u) {
		return false;
	}
	const MemoryRange range {noise.Base40(), layout.total_size};
	if (!ValidRange(range) || (range.address & (layout.texture.block.block_size - 1u)) != 0) {
		return false;
	}
	auto& log = capture.Manifest();
	LogTexture(log, "volume-propagate-noise", noise, true);
	log.Printf("Volume noise mip tail starts at level %u, slice stride 0x%" PRIx64
	           ", mip0 offset 0x%" PRIx64 " size 0x%" PRIx64 " per slice\n",
	           layout.first_tail_level, layout.block_slice_size, mips[0].offset, mips[0].size);
	LogAllocation(log, "volume-propagate-noise", range, earlier, untracked_write, false);
	const MemoryRange descriptor {AddOffset(root.address, offset), sizeof(noise)};
	if (untracked_write || HasPriorVolumeWrite(descriptor, earlier) || HasPriorVolumeWrite(range, earlier)) {
		log.Printf("Volume noise complete backing omitted because its input provenance is unresolved\n");
	} else {
		capture.ReadVolumeBacking("volume-propagate-noise-before.storage.bin", range);
	}
	return true;
}

CapturedWrites CaptureVolumeAuxiliarySeed(Capture& capture, const NeoQueue::DirectCompute& dispatch,
                                         std::span<const PriorWrite> earlier, bool untracked_write) {
	std::array<uint32_t, 0x50u / 4u> srt {};
	const MemoryRange root {VolumeCaptureRoot(dispatch, 4), sizeof(srt)};
	if (!CaptureTexture(capture, "volume-auxiliary-seed-local-srt.bin", root, earlier,
	                    untracked_write, srt.data())) {
		return {};
	}
	const auto local = VisibilityDescriptor(srt, 0);
	CaptureTexture(capture, "volume-auxiliary-seed-local-scalars-before.bin",
	               VolumeBufferWindow(local, 0, 0x138u), earlier, untracked_write);
	CaptureVolumeSeedInputs(capture, dispatch, earlier, untracked_write);
	const bool noise = CaptureVolumePropagationNoise(capture, srt, root, earlier, untracked_write, 0x10u);
	return CaptureVolumeImages(capture, "volume-auxiliary-seed-image", root, std::span(srt).subspan(4u),
	                          0x10u, noise ? 2u : 3u, 2u, earlier, untracked_write);
}

CapturedWrites CaptureVolumePropagation(Capture& capture, const NeoQueue::DirectCompute& dispatch,
                                         std::span<const PriorWrite> earlier, bool untracked_write,
                                         bool alternate = false) {
	std::array<uint32_t, 0x110u / 4u> srt {};
	const MemoryRange root {VolumeCaptureRoot(dispatch, 4), sizeof(srt)};
	if (!CaptureTexture(capture, "volume-propagate-local-srt.bin", root, earlier, untracked_write,
	                    srt.data())) {
		return {};
	}
	auto& log = capture.Manifest();
	const auto local = VisibilityDescriptor(srt, 0);
	log.Printf("Volume propagation local V# base 0x%" PRIx64 " stride %u records %u"
	           " fields %08x %08x %08x %08x\n",
	           local.Base48(), local.Stride(), local.NumRecords(), srt[0], srt[1], srt[2], srt[3]);
	std::array<uint32_t, 0x138u / 4u> scalars {};
	const auto scalar_range = VolumeBufferWindow(local, 0, sizeof(scalars));
	const bool have_scalars = CaptureTexture(capture, "volume-propagate-local-scalars-before.bin",
	                                         scalar_range, earlier, untracked_write, scalars.data());
	const bool known_controls = have_scalars && !untracked_write &&
	                            !HasPriorVolumeWrite(root, earlier) &&
	                            !HasPriorVolumeWrite(*scalar_range, earlier);
	constexpr uint32_t OptionalBit = 1u << 30u;
	if (known_controls) {
		log.Printf("Volume propagation local controls +0004=0x%08x +00d4=0x%08x +0134=0x%08x; "
		           "sample dimensions %u/%u/%u and %u/%u/%u\n",
		           scalars[0x04u / 4u], scalars[0xd4u / 4u], scalars[0x134u / 4u],
		           scalars[0x90u / 4u], scalars[0x94u / 4u], scalars[0x98u / 4u],
		           scalars[0xf0u / 4u], scalars[0xf4u / 4u], scalars[0xf8u / 4u]);
	} else {
		log.Printf("Volume propagation controls unresolved; optional views are pre-submission candidates\n");
	}
	if (!known_controls || (scalars[0x04u / 4u] & 1u) == 0) {
		CaptureVolumeSeedInputs(capture, dispatch, earlier, !known_controls);
	} else {
		ShaderBufferResource constants {};
		const MemoryRange descriptor {VolumeCaptureRoot(dispatch, 2), sizeof(constants)};
		if (CaptureTexture(capture, "volume-propagate-common-vsharp.bin", descriptor, earlier,
		                   untracked_write, constants.fields)) {
			CaptureTexture(capture, "volume-propagate-common-scalars-before.bin",
			               VolumeBufferWindow(constants, 0, 0x11cu), earlier,
			               HasPriorVolumeWrite(descriptor, earlier));
		}
	}
	const bool optional_input = !known_controls || (scalars[0x134u / 4u] & OptionalBit) != 0;
	const bool optional_output = !known_controls || (scalars[0xd4u / 4u] & OptionalBit) != 0;
	// Views at +0x50/+0x70/+0x90 are inputs; +0xb0/+0xd0 write all launched coordinates.
	const uint32_t writable = 0x60u | (optional_output ? 0x80u : 0u);
	const bool noise_captured = CaptureVolumePropagationNoise(capture, srt, root, earlier, untracked_write);
	const uint32_t inputs = alternate ? 0x0fu : 0x0cu | (optional_input ? 0x02u : 0u);
	const uint32_t active = inputs | (noise_captured ? 0u : 0x10u) | writable;
	return CaptureVolumeImages(capture, "volume-propagate-image", root, std::span(srt).subspan(4u),
	                          0x10u, active, writable, earlier, !known_controls);
}

CapturedWrites CaptureVolumeFilter(Capture& capture, const NeoQueue::DirectCompute& dispatch,
                                   std::span<const PriorWrite> earlier, bool untracked_write,
                                   bool mixed = false) {
	std::array<uint32_t, 0xd0u / 4u> srt {};
	const MemoryRange root {VolumeCaptureRoot(dispatch, 4), sizeof(srt)};
	if (!CaptureTexture(capture, "volume-filter-local-srt.bin", root, earlier, untracked_write,
	                    srt.data())) {
		return {};
	}
	auto& log = capture.Manifest();
	const auto local = VisibilityDescriptor(srt, 0);
	log.Printf("Volume filter local V# base 0x%" PRIx64 " stride %u records %u"
	           " fields %08x %08x %08x %08x\n",
	           local.Base48(), local.Stride(), local.NumRecords(), srt[0], srt[1], srt[2], srt[3]);
	std::array<uint32_t, 0xd8u / 4u> scalars {};
	const auto scalar_range = VolumeBufferWindow(local, 0, sizeof(scalars));
	const bool have_scalars = CaptureTexture(capture, "volume-filter-local-scalars-before.bin",
	                                         scalar_range, earlier, untracked_write, scalars.data());
	const bool known_controls = have_scalars && !untracked_write &&
	                            !HasPriorVolumeWrite(root, earlier) &&
	                            !HasPriorVolumeWrite(*scalar_range, earlier);
	if (known_controls) {
		log.Printf("Volume filter local controls +0004=0x%08x +00d4=0x%08x; core dimensions %u/%u/%u\n",
		           scalars[0x04u / 4u], scalars[0xd4u / 4u],
		           scalars[0x90u / 4u], scalars[0x94u / 4u], scalars[0x98u / 4u]);
	} else {
		log.Printf("Volume filter controls unresolved; optional views are pre-submission candidates\n");
	}
	if (!mixed && (!known_controls || (scalars[0x04u / 4u] & 1u) == 0)) {
		CaptureVolumeSeedInputs(capture, dispatch, earlier, !known_controls);
	} else {
		ShaderBufferResource constants {};
		const MemoryRange descriptor {VolumeCaptureRoot(dispatch, 2), sizeof(constants)};
		if (CaptureTexture(capture, "volume-filter-common-vsharp.bin", descriptor, earlier,
		                   untracked_write, constants.fields)) {
			CaptureTexture(capture, "volume-filter-common-scalars-before.bin",
			               VolumeBufferWindow(constants, 0, 0x11cu), earlier,
			               untracked_write || HasPriorVolumeWrite(descriptor, earlier));
		}
	}
	const bool optional_input = !known_controls || (scalars[0xd4u / 4u] & (1u << 30u)) != 0;
	log.Printf("Volume filter writes core and six faces; complete writes to output allocation are unproven\n");
	// The mixed-depth filter also samples the 32-slice source at +0x10.
	constexpr uint32_t Writable = 0x30u;
	const uint32_t active = 0x04u | Writable | (optional_input ? 0x02u : 0u) | (mixed ? 0x01u : 0u);
	return CaptureVolumeImages(capture, "volume-filter-image", root, std::span(srt).subspan(4u),
	                          0x10u, active, Writable, earlier, !known_controls,
	                          VolumeSnapshot::FilterOutput);
}

CapturedWrites CaptureVolumeRelaxation(Capture& capture, const NeoQueue::DirectCompute& dispatch,
                                       std::span<const PriorWrite> earlier, bool untracked_write) {
	std::array<uint32_t, 0x50u / 4u> srt {};
	const MemoryRange root {VolumeCaptureRoot(dispatch, 4), sizeof(srt)};
	if (!CaptureTexture(capture, "volume-relaxation-local-srt.bin", root, earlier, untracked_write,
	                    srt.data())) {
		return {};
	}
	const bool unresolved = untracked_write || HasPriorVolumeWrite(root, earlier);
	const auto local = VisibilityDescriptor(srt, 0);
	auto& log = capture.Manifest();
	log.Printf("Volume relaxation local V# base 0x%" PRIx64 " stride %u records %u"
	           " fields %08x %08x %08x %08x\n",
	           local.Base48(), local.Stride(), local.NumRecords(), srt[0], srt[1], srt[2], srt[3]);
	uint32_t scale {};
	if (CaptureTexture(capture, "volume-relaxation-scalar-00a8-before.bin",
	                   VolumeBufferWindow(local, 0xa8u, sizeof(scale)), earlier, unresolved, &scale)) {
		log.Printf("Volume relaxation scalar +00a8 pre-submission raw 0x%08x\n", scale);
	}
	log.Printf("Volume relaxation reads and writes +0010, reads neighboring +0030 samples,"
	           " and only writes non-NaN interior centers\n");
	return CaptureVolumeImages(capture, "volume-relaxation-image", root, std::span(srt).subspan(4u),
	                          0x10u, 0x3u, 0x1u, earlier, unresolved, VolumeSnapshot::FilterOutput);
}

CapturedWrites CaptureVolumeCorrection(Capture& capture, const NeoQueue::DirectCompute& dispatch,
                                       std::span<const PriorWrite> earlier, bool untracked_write) {
	std::array<uint32_t, 0x70u / 4u> srt {};
	const MemoryRange root {VolumeCaptureRoot(dispatch, 4), sizeof(srt)};
	if (!CaptureTexture(capture, "volume-correction-local-srt.bin", root, earlier, untracked_write,
	                    srt.data())) {
		return {};
	}
	const auto local = VisibilityDescriptor(srt, 0);
	const bool unresolved = untracked_write || HasPriorVolumeWrite(root, earlier);
	auto& log = capture.Manifest();
	log.Printf("Volume correction local V# base 0x%" PRIx64 " stride %u records %u"
	           " fields %08x %08x %08x %08x\n",
	           local.Base48(), local.Stride(), local.NumRecords(), srt[0], srt[1], srt[2], srt[3]);
	for (const auto offset : {0xacu, 0xc4u}) {
		uint32_t value {};
		const auto name = fmt::format("volume-correction-scalar-{:04x}-before.bin", offset);
		if (CaptureTexture(capture, name.c_str(), VolumeBufferWindow(local, offset, sizeof(value)),
		                   earlier, unresolved, &value)) {
			log.Printf("Volume correction scalar +%04x pre-submission raw 0x%08x\n", offset, value);
		}
	}
	log.Printf("Volume correction reads and writes +0030 and reads the center and six neighbors from +0050\n");
	return CaptureVolumeImages(capture, "volume-correction-image", root, std::span(srt).subspan(4u),
	                          0x10u, 0x6u, 0x2u, earlier, unresolved);
}

CapturedWrites CaptureVolumeShapeForces(Capture& capture, const NeoQueue::DirectCompute& dispatch,
                                        std::span<const PriorWrite> earlier, bool untracked_write) {
	std::array<uint32_t, 0x40u / 4u> srt {};
	const MemoryRange root {VolumeCaptureRoot(dispatch, 4), sizeof(srt)};
	if (!CaptureTexture(capture, "volume-shape-forces-local-srt.bin", root, earlier, untracked_write,
	                    srt.data())) {
		return {};
	}
	const bool unresolved = untracked_write || HasPriorVolumeWrite(root, earlier);
	const auto local = VisibilityDescriptor(srt, 0);
	constexpr std::array ScalarWindows {ScalarWindow {0x78u, 12u}, ScalarWindow {0xa8u, 4u},
	                                    ScalarWindow {0xc4u, 4u}};
	for (const auto& window : ScalarWindows) {
		const auto name = fmt::format("volume-shape-forces-local-{:04x}-before.bin", window.offset);
		CaptureTexture(capture, name.c_str(), VolumeBufferWindow(local, window.offset, window.bytes),
		               earlier, unresolved);
	}

	const auto records = VisibilityDescriptor(srt, 0x10u);
	auto& log = capture.Manifest();
	const auto count = dispatch.user_sgprs[6].value_or(0);
	constexpr uint32_t MaxRecords = 32;
	log.Printf("Volume shape force records V# base 0x%" PRIx64 " stride %u records %u; "
	           "inspecting up to %u active 0x31c-byte rows\n",
	           records.Base48(), records.Stride(), records.NumRecords(), std::min(count, MaxRecords));
	constexpr uint32_t RecordBytes = 0x31cu;
	for (uint32_t i = 0; i < std::min(count, MaxRecords); ++i) {
		const auto name = fmt::format("volume-shape-forces-record-{}-before.bin", i);
		CaptureTexture(capture, name.c_str(), VolumeBufferWindow(records, i * RecordBytes, RecordBytes),
		               earlier, unresolved);
	}

	ShaderBufferResource common {};
	const MemoryRange common_descriptor {VolumeCaptureRoot(dispatch, 2), sizeof(common)};
	if (CaptureTexture(capture, "volume-shape-forces-common-vsharp.bin", common_descriptor, earlier,
	                   untracked_write, common.fields)) {
		CaptureTexture(capture, "volume-shape-forces-common-0090-before.bin",
		               VolumeBufferWindow(common, 0x90u, 4u), earlier,
		               untracked_write || HasPriorVolumeWrite(common_descriptor, earlier));
	}
	log.Printf("Volume shape forces read RGB and write RGBA at +0020 only where a shape contributes; "
	           "the destination is only partially overwritten\n");
	return CaptureVolumeImages(capture, "volume-shape-forces-image", root, std::span(srt).subspan(8u),
	                          0x20u, 1u, 1u, earlier, unresolved);
}

enum class VolumePreparation { BuildIndices, ApplyRecords, ApplyTerrain };

struct VolumePreparationCapture {
	uint64_t hash;
	size_t shader_dwords;
	uint32_t rsrc1;
	uint32_t rsrc2;
	VolumePreparation role;
	const char* name;
	size_t srt_bytes;
};

constexpr std::array VolumePreparationCaptures {
	    VolumePreparationCapture {0x364be913d6804deeull, 132, 0x402c0103u, 0x138au,
	                              VolumePreparation::BuildIndices, "volume-index", 0x30},
	    VolumePreparationCapture {0x1f28adb45e784233ull, 684, 0x402c00c7u, 0x1388u,
	                              VolumePreparation::ApplyRecords, "volume-record", 0x50},
	    VolumePreparationCapture {0x81f4897a53d56de9ull, 184, 0x402c0142u, 0x1388u,
	                              VolumePreparation::ApplyTerrain, "volume-terrain", 0xa0},
};

CapturedWrites CaptureVolumePreparation(Capture& capture, const NeoQueue::DirectCompute& dispatch,
                                         const VolumePreparationCapture& profile,
                                         std::span<const PriorWrite> earlier, bool untracked_write) {
	std::array<uint32_t, 0xa0u / 4u> srt {};
	const MemoryRange root {VolumeCaptureRoot(dispatch, 2), profile.srt_bytes};
	const auto filename = [&](const char* suffix) { return fmt::format("{}-{}.bin", profile.name, suffix); };
	if (!CaptureTexture(capture, filename("local-srt").c_str(), root, earlier, untracked_write, srt.data())) {
		return {};
	}
	const bool unresolved_root = untracked_write || HasPriorVolumeWrite(root, earlier);
	const auto local = VisibilityDescriptor(srt, 0);
	std::array<uint32_t, 0xacu / 4u> scalars {};
	const auto scalar_range = VolumeBufferWindow(local, 0, sizeof(scalars));
	const bool have_scalars = CaptureTexture(capture, filename("local-scalars-before").c_str(), scalar_range,
	                                         earlier, unresolved_root, scalars.data());
	const auto common = VolumeCaptureRoot(dispatch, 0);
	auto& log = capture.Manifest();
	if (profile.role == VolumePreparation::ApplyTerrain) {
		struct ScalarView {
			const char* name;
			uint32_t descriptor;
			uint32_t start;
			uint32_t bytes;
		};
		constexpr std::array Views {
		    ScalarView {"shared", 0u, 8u, 4u},
		    ScalarView {"terrain", 0x40u, 0x6d0u, 0x24u},
		};
		for (const auto& view : Views) {
			ShaderBufferResource resource {};
			const MemoryRange descriptor {AddOffset(common, view.descriptor), sizeof(resource)};
			const auto name = fmt::format("{}-{}", profile.name, view.name);
			if (CaptureTexture(capture, (name + "-vsharp.bin").c_str(), descriptor,
			                   earlier, untracked_write, resource.fields)) {
				CaptureTexture(capture, (name + "-scalars-before.bin").c_str(),
				               VolumeBufferWindow(resource, view.start, view.bytes), earlier,
				               untracked_write || HasPriorVolumeWrite(descriptor, earlier));
			}
		}
		ShaderTextureResource terrain {};
		const MemoryRange descriptor {AddOffset(common, 0x150u), sizeof(terrain)};
		if (CaptureTexture(capture, filename("height-tsharp").c_str(), descriptor, earlier,
		                   untracked_write, terrain.fields)) {
			CaptureVolumeImage(capture, "volume-terrain-height", terrain, false, false, earlier,
			                   untracked_write, HasPriorVolumeWrite(descriptor, earlier) ? VolumeSnapshot::Prefix
			                                                                            : VolumeSnapshot::SampledInput);
		}
		return CaptureVolumeImages(capture, "volume-terrain-image", root, std::span(srt).subspan(0x80u / 4u, 8u),
		                          0x80u, 1u, 1u, earlier, unresolved_root);
	}

	const auto records = VisibilityDescriptor(srt, 0x10u);
	constexpr uint32_t RecordStride = 0x64u;
	// The record consumer may inspect either of the first two rows.
	const auto record_range = records.Stride() == RecordStride
	                              ? VolumeBufferWindow(records, 0, 2u * RecordStride)
	                              : std::nullopt;
	CaptureTexture(capture, filename("first-two-records-before").c_str(), record_range, earlier,
	               unresolved_root);
	const auto indices = VisibilityDescriptor(srt, 0x20u);
	const bool exact_indices = have_scalars && scalars[0x90u / 4u] == 64u && scalars[0x94u / 4u] == 64u &&
	                           indices.Stride() == sizeof(uint32_t) && !HasPriorVolumeWrite(*scalar_range, earlier);
	constexpr uint64_t IndexBytes = 64u * 64u * 64u * sizeof(uint32_t);
	const auto index_range = exact_indices ? VolumeBufferWindow(indices, 0, IndexBytes) : std::nullopt;
	log.Printf("Volume index V# base 0x%" PRIx64 " stride %u records %u\n",
	           indices.Base48(), indices.Stride(), indices.NumRecords());
	const bool builds_indices = profile.role == VolumePreparation::BuildIndices;
	LogAllocation(log, "volume indices", index_range.value_or(MemoryRange {}), earlier, unresolved_root,
	              builds_indices);
	if (builds_indices) {
		return !unresolved_root && index_range ? CapturedWrites {*index_range} : CapturedWrites {};
	}
	const MemoryRange bitset_descriptor {AddOffset(common, 0x70u), sizeof(ShaderBufferResource)};
	CaptureTexture(capture, filename("global-bitset-vsharp").c_str(), bitset_descriptor, earlier,
	               untracked_write);
	if (index_range && !HasPriorVolumeWrite(*index_range, earlier)) {
		CaptureTexture(capture, filename("index-prefix-before").c_str(), MemoryRange {index_range->address, 4096u},
		               earlier, unresolved_root);
	}
	return CaptureVolumeImages(capture, "volume-record-image", root, std::span(srt).subspan(0x30u / 4u, 8u),
	                          0x30u, 1u, 1u, earlier, unresolved_root);
}

CapturedWrites CaptureVolumeReduction(Capture& capture, const NeoQueue::DirectCompute& dispatch,
                                       std::span<const PriorWrite> earlier, bool untracked_write) {
	std::array<uint32_t, 0x50u / 4u> srt {};
	const MemoryRange root {VolumeCaptureRoot(dispatch, 4), sizeof(srt)};
	if (!CaptureTexture(capture, "volume-reduction-local-srt.bin", root, earlier, untracked_write, srt.data())) {
		return {};
	}
	const bool unresolved_root = untracked_write || HasPriorVolumeWrite(root, earlier);
	const auto local = VisibilityDescriptor(srt, 0);
	CaptureTexture(capture, "volume-reduction-local-scalars-before.bin",
	               VolumeBufferWindow(local, 0, 0x138u), earlier, unresolved_root);
	return CaptureVolumeImages(capture, "volume-reduction-image", root, std::span(srt).subspan(4u),
	                          0x10u, 0x3u, 0x2u, earlier, unresolved_root);
}

CapturedWrites CaptureVolumeRecombine(Capture& capture, const NeoQueue::DirectCompute& dispatch,
                                       std::span<const PriorWrite> earlier, bool untracked_write) {
	std::array<uint32_t, 0xb0u / 4u> srt {};
	const MemoryRange root {VolumeCaptureRoot(dispatch, 4), sizeof(srt)};
	if (!CaptureTexture(capture, "volume-recombine-local-srt.bin", root, earlier, untracked_write, srt.data())) {
		return {};
	}
	const bool unresolved_root = untracked_write || HasPriorVolumeWrite(root, earlier);
	const auto local = VisibilityDescriptor(srt, 0);
	CaptureTexture(capture, "volume-recombine-local-scalars-before.bin",
	               VolumeBufferWindow(local, 0, 0x138u), earlier, unresolved_root);
	CaptureVolumeSeedInputs(capture, dispatch, earlier, untracked_write);
	const auto common = VolumeCaptureRoot(dispatch, 2);
	ShaderBufferResource constants {}, records {};
	const MemoryRange constants_descriptor {common, sizeof(constants)};
	const MemoryRange records_descriptor {AddOffset(common, 0x10u), sizeof(records)};
	std::array<uint32_t, (0x1c0u - 0x11cu) / 4u> scalars {};
	if (CaptureTexture(capture, "volume-recombine-common-vsharp.bin", constants_descriptor,
	                   earlier, untracked_write, constants.fields)) {
		const auto window = VolumeBufferWindow(constants, 0x11cu, sizeof(scalars));
		const bool unresolved_constants = untracked_write || HasPriorVolumeWrite(constants_descriptor, earlier);
		if (CaptureTexture(capture, "volume-recombine-common-tail-before.bin", window,
		                   earlier, unresolved_constants, scalars.data()) &&
		    CaptureTexture(capture, "volume-recombine-records-vsharp.bin", records_descriptor,
		                   earlier, untracked_write, records.fields) &&
		    !unresolved_constants && !HasPriorVolumeWrite(*window, earlier) &&
		    !HasPriorVolumeWrite(records_descriptor, earlier)) {
			constexpr uint32_t RecordBytes = 60u;
			const auto count = std::min(scalars[0], 16u);
			capture.Manifest().Printf("Volume recombine detail count %u, at most %u records inspected\n",
			                          scalars[0], count);
			if (count && records.Stride() == RecordBytes && records.NumRecords() >= count) {
				CaptureTexture(capture, "volume-recombine-records-before.bin",
				               VolumeBufferWindow(records, 0, count * RecordBytes), earlier, untracked_write);
			}
		}
	}
	for (const auto offset: {0xd0u, 0x170u, 0x190u, 0x1f0u, 0x210u}) {
		ShaderTextureResource texture {};
		const auto name = fmt::format("volume-recombine-shared-{:04x}", offset);
		const MemoryRange descriptor {AddOffset(common, offset), sizeof(texture)};
		if (CaptureTexture(capture, (name + "-tsharp.bin").c_str(), descriptor,
		                   earlier, untracked_write, texture.fields)) {
			const bool volume = texture.Type() == Prospero::ImageType::kColor3D;
			CaptureVolumeImage(capture, name, texture, volume, false, earlier, untracked_write,
			                   HasPriorVolumeWrite(descriptor, earlier) ? VolumeSnapshot::Prefix
			                                                            : VolumeSnapshot::RecombineInput);
		}
	}
	return CaptureVolumeImages(capture, "volume-recombine-image", root, std::span(srt).subspan(4u),
	                          0x10u, 0x1fu, 0x18u, earlier, unresolved_root);
}

CapturedWrites CaptureTileBinWorklist(Capture& capture, const NeoQueue::DirectCompute& dispatch,
                                     std::span<const PriorWrite> earlier, bool untracked_write,
                                     size_t& index_image_budget) {
	auto& log = capture.Manifest();
	std::array<uint32_t, 0x68u / sizeof(uint32_t)> local {};
	const MemoryRange local_root {VolumeCaptureRoot(dispatch, 2u), sizeof(local)};
	const auto shared = VolumeCaptureRoot(dispatch, 0u);
	if (!CaptureTexture(capture, "f3ff-local-srt-before.bin", local_root, earlier, untracked_write,
	                   local.data()) || HasPriorVolumeWrite(local_root, earlier)) {
		return {};
	}

	std::array<uint32_t, 6> controls {};
	const auto scalar_address = NeoPm4::DecodeAddress(local[0x60u / 4u], local[0x64u / 4u]);
	const MemoryRange scalar_range {scalar_address, sizeof(controls)};
	const bool have_controls =
	    CaptureTexture(capture, "f3ff-controls-before.bin", scalar_range, earlier, untracked_write,
	                   controls.data()) && !HasPriorVolumeWrite(scalar_range, earlier);
	if (have_controls) {
		log.Printf("F3FF pixel width/height %u/%u, list grid %u/%u, masks 0x%08x/0x%08x\n",
		           controls[0], controls[1], controls[2], controls[3], controls[4], controls[5]);
	}

	const auto log_buffer = [&](const char* role, const ShaderBufferResource& view) {
		log.Printf("%s V# %08x %08x %08x %08x\n", role, view.fields[0], view.fields[1],
		           view.fields[2], view.fields[3]);
	};
	const auto plain_buffer = [](const ShaderBufferResource& view) {
		return view.Type() == 0u && !view.SwizzleEnabled() && !view.AddTid();
	};
	const auto list = VisibilityDescriptor(local, 0x30u);
	log_buffer("F3FF tile list", list);
	constexpr uint64_t MaxListBytes = uint64_t {320u} * 180u * sizeof(uint32_t);
	const auto list_range =
	    plain_buffer(list) && list.Stride() == 4u
	        ? VolumeBufferWindow(list, 0u, std::min(list.GetSize(), MaxListBytes))
	        : std::nullopt;
	LogAllocation(log, "F3FF tile list", list_range.value_or(MemoryRange {}), earlier, untracked_write, true);
	const auto list_file = list.GetSize() <= MaxListBytes ? "f3ff-list-before.storage.bin"
	                                                     : "f3ff-list-before.prefix.bin";
	CaptureTexture(capture, list_file, list_range, earlier, untracked_write);

	CapturedWrites writes;
	if (list_range) {
		writes.Append(*list_range);
	}
	// Both atomics address only the X counts at +0x00 and +0x20. Capture the
	// surrounding argument words as a preimage, including holes.
	for (const auto offset: {0x40u, 0x50u}) {
		const auto counter = VisibilityDescriptor(local, offset);
		const auto role = fmt::format("f3ff-counter-{:04x}", offset);
		log_buffer(role.c_str(), counter);
		const auto range =
		    plain_buffer(counter) ? VolumeBufferWindow(counter, 0u, 0x2cu) : std::nullopt;
		LogAllocation(log, role.c_str(), range.value_or(MemoryRange {}), earlier, untracked_write, true);
		CaptureTexture(capture, (role + "-before.storage.bin").c_str(), range, earlier, untracked_write);
		if (range) {
			writes.Append({range->address, sizeof(uint32_t)});
			writes.Append({range->address + 0x20u, sizeof(uint32_t)});
		}
	}

	struct Table {
		uint32_t offset;
		uint32_t read_end;
		ShaderBufferResource view {};
		bool captured = false;
	};
	std::array tables {Table {0x2b0u, 0x22u}, Table {0xaa0u, 0xcu}, Table {0x1e0u, 4u}};
	for (auto& table: tables) {
		const auto role = fmt::format("f3ff-shared-{:04x}", table.offset);
		const MemoryRange descriptor {AddOffset(shared, table.offset), sizeof(table.view.fields)};
		table.captured = CaptureTexture(capture, (role + "-vsharp.bin").c_str(), descriptor, earlier,
		                                untracked_write, table.view.fields) &&
		                 !HasPriorVolumeWrite(descriptor, earlier);
		if (table.captured) {
			log_buffer(role.c_str(), table.view);
		}
	}

	ShaderTextureResource image {};
	std::memcpy(image.fields, local.data() + 0x10u / 4u, sizeof(image.fields));
	LogTexture(log, "F3FF indexed input", image, false);
	auto physical_image = image;
	if (physical_image.TileMode() == Prospero::TileMode::kRenderTarget) {
		physical_image.fields[0] &= ~0xffu;
	}
	const bool full_index_image = image.Format() == Prospero::BufferFormat::k32_32_32_32UInt &&
	    image.TileMode() == Prospero::TileMode::kRenderTarget && image.Width5() == 2559u && image.Height5() == 1439u &&
	    image.BaseLevel() == 0u && image.LastLevel() == 0u && image.Depth() == 0u;
	const auto image_range = image.Type() == Prospero::ImageType::kColor2D && image.MaxMip() == 0u
	                             ? PipelineImageAllocation(physical_image, full_index_image ? F3ffIndexImageBytes : MaxCaptureBytes)
	                             : std::nullopt;
	LogAllocation(log, "F3FF indexed input", image_range.value_or(MemoryRange {}), earlier, untracked_write, false);
	if (image.MetaAddr() != 0u || image.MetaCompress() || image.WriteCompress()) {
		const auto metadata = PipelineMetadataAllocation(image);
		LogAllocation(log, "F3FF indexed input metadata", metadata.value_or(MemoryRange {}), earlier,
		              untracked_write, false);
		if (metadata && metadata->bytes <= 0x80000u) {
			CaptureTexture(capture, "f3ff-image-metadata-before.storage.bin", metadata, earlier, untracked_write);
		}
	}
	if (image_range && image_range->bytes <= MaxTextureBytes) {
		CaptureTexture(capture, "f3ff-image-before.storage.bin", image_range, earlier, untracked_write);
	} else if (image_range) {
		size_t* budget = nullptr;
		if (full_index_image && image_range->bytes == F3ffIndexImageBytes) {
			budget = &index_image_budget;
		}
		// Preserve the original physical offsets across capture files.
		for (uint64_t offset = 0; offset < image_range->bytes; offset += MaxTextureBytes) {
			const auto bytes = std::min<uint64_t>(MaxTextureBytes, image_range->bytes - offset);
			const auto file = fmt::format("f3ff-image-part-{:08x}-before.bin", offset);
			if (!CaptureTexture(capture, file.c_str(), MemoryRange {image_range->address + offset, bytes},
			                    earlier, untracked_write, nullptr, budget)) {
				break;
			}
		}
	}

	// Every index originates in a 16-bit field of a pixel or a ushort load.
	// Capture bounded backing without evaluating the guest's indexed tables here.
	constexpr uint64_t MaxTableBytes = 4u * 1024u * 1024u;
	for (const auto& table: tables) {
		const auto& view = table.view;
		if (!table.captured || !plain_buffer(view) || view.NumRecords() == 0u) {
			continue;
		}
		const auto records = std::min(view.NumRecords(), 65536u);
		const auto envelope = std::min(view.GetSize(), uint64_t {records - 1u} * view.Stride() + table.read_end);
		const auto role = fmt::format("f3ff-shared-{:04x}", table.offset);
		LogAllocation(log, role.c_str(), {view.Base48(), envelope}, earlier, untracked_write, false);
		const auto bytes = std::min<uint64_t>({envelope, MaxTableBytes, capture.Remaining()});
		if (bytes != 0u) {
			const auto file = role + (bytes == envelope ? "-before.storage.bin" : "-before.prefix.bin");
			CaptureTexture(capture, file.c_str(), VolumeBufferWindow(view, 0u, bytes), earlier, untracked_write);
		}
	}
	// The list offsets depend on actual retired counter contents, so the
	// conservative diagnostic envelopes do not establish complete provenance.
	return writes;
}

CapturedWrites CaptureResonanceVolumeUpload(Capture& capture, const NeoQueue::DirectCompute& dispatch,
                                            std::span<const PriorWrite> earlier, bool untracked_write) {
	if (!std::ranges::all_of(dispatch.user_sgprs, [](auto word) { return word.has_value(); })) {
		return {};
	}
	ShaderTextureResource destination {};
	ShaderBufferResource source {}, controls {};
	for (size_t i = 0; i < 4u; ++i) {
		destination.fields[i] = *dispatch.user_sgprs[i];
		destination.fields[4u + i] = *dispatch.user_sgprs[4u + i];
		source.fields[i] = *dispatch.user_sgprs[8u + i];
		controls.fields[i] = *dispatch.user_sgprs[12u + i];
	}
	const auto& source_words = source.fields;
	const auto& control_words = controls.fields;
	capture.Manifest().Printf("Volume upload source V# %08x %08x %08x %08x, controls V# %08x %08x %08x %08x\n",
	                         source_words[0], source_words[1], source_words[2], source_words[3],
	                         control_words[0], control_words[1], control_words[2], control_words[3]);
	CaptureTexture(capture, "resonance-volume-controls-before.bin", VolumeBufferWindow(controls, 0, 0x38u),
	               earlier, untracked_write);
	if (source.GetSize() <= 0x4000u) {
		CaptureTexture(capture, "resonance-volume-source-before.bin", VolumeBufferWindow(source, 0, source.GetSize()),
		               earlier, untracked_write);
	}
	LogTexture(capture.Manifest(), "resonance-volume-output", destination, true);
	const auto range = TextureRange(destination, Prospero::ImageType::kColor3D);
	if (range) {
		LogAllocation(capture.Manifest(), "resonance-volume-output", *range, earlier, untracked_write, true);
	}
	return range;
}

CapturedWrites CaptureResonanceBufferFill(Capture& capture, const NeoQueue::DirectCompute& dispatch,
                                         std::span<const PriorWrite> earlier, bool untracked_write) {
	const auto user = std::span(dispatch.user_sgprs).first<8>();
	if (!std::ranges::all_of(user, [](auto word) { return word.has_value(); })) {
		return {};
	}
	std::array<uint32_t, 8> bindings {};
	std::ranges::transform(user, bindings.begin(), [](auto word) { return *word; });
	const auto destination = VisibilityDescriptor(bindings, 0u);
	const auto controls = VisibilityDescriptor(bindings, 0x10u);
	if (destination.fields[1] >> 16u != 4u || destination.NumRecords() != 1024u ||
	    destination.fields[3] != 0x14204u || controls.fields[1] >> 16u != 16u ||
	    controls.NumRecords() != 1u || controls.fields[3] != 0x4dfacu) {
		return {};
	}
	CaptureTexture(capture, "resonance-buffer-fill-word-before.bin", VolumeBufferWindow(controls, 0, 4u),
	               earlier, untracked_write);
	const auto range = VolumeBufferWindow(destination, 0, 4096u);
	CaptureTexture(capture, "resonance-buffer-fill-output-before.bin", range, earlier, untracked_write);
	return range;
}

struct PackedGridCapture {
	uint64_t hash;
	size_t words;
	uint32_t rsrc1;
	uint32_t rsrc2;
	uint32_t descriptor_offset;
	uint32_t descriptors;
	uint32_t scalar_offset;
	uint32_t scalar_bytes;
};

constexpr uint64_t PackedGridGatherHash = 0xbbe0db5138f3e3d3ull;
constexpr uint64_t PackedGridMultiplyHash = 0xbbfc0e95035befb8ull;
constexpr uint64_t PackedGridAccumulateHash = 0x676e95a3032725c3ull;
constexpr uint64_t PackedGridSmallProjectHash = 0x77bf540054bdc372ull;
constexpr uint64_t PackedGridScalarProjectHash = 0xa21469a4622c4af3ull;
constexpr uint64_t PackedGridCopyHash = 0x110bf39e0e882276ull;
constexpr uint64_t PackedGridScatterHash = 0x62999dbec0c235d0ull;
constexpr uint64_t PackedGridPermuteHash = 0x139a53239c71cc97ull;
constexpr uint64_t PackedGridRowCopyHash = 0x5a454b0d911927e7ull;
constexpr uint64_t PackedGridConcatenateHash = 0xf2ab48a8e26b6993ull;
constexpr uint64_t PackedGridTailAddHash = 0xd8e7e2eb4c5bb9ddull;
constexpr uint64_t PackedGridHalfDotHash = 0x3e13c38ccf5af7c5ull;
constexpr uint64_t PackedGridD16CopyHash = 0x53874440d24c1d96ull;
constexpr uint64_t PackedGridScalarCopyHash = 0xf6d95e7d226e6635ull;
constexpr uint64_t PackedGridScalarAddHash = 0x79dd8c909946f56aull;
constexpr uint32_t PackedGridScatterRows = 200u;
constexpr uint32_t PackedGridScatterColumns = 3u;
constexpr uint32_t PackedGridScatterMaxSourceRows = 32u;

constexpr std::array PackedGridCaptures {
    PackedGridCapture {0xce20f2fa9e769eb4ull, 20, 0x402c0040u, 0x88u, 0, 1, 0, 0},
    PackedGridCapture {0x10a2f8020467e56full, 368, 0x402c0083u, 0x20884u, 0, 3, 0x30u, 0x20u},
    PackedGridCapture {0x76599ca9ad288e0full, 368, 0x402c0083u, 0x20884u, 0, 3, 0x30u, 0x20u},
    PackedGridCapture {0x98b2f905d8b3355aull, 112, 0x402c0041u, 0x984u, 0, 4, 0x40u, 0x20u},
    PackedGridCapture {0x1e4c18a0292b8c94ull, 84, 0x402c0041u, 0x84u, 8, 2, 0, 0xcu},
    PackedGridCapture {0xedf7c97635f3c67aull, 496, 0x402c0109u, 0x100984u, 0, 3, 0x30u, 0x20u},
    PackedGridCapture {PackedGridGatherHash, 52, 0x402c0080u, 0x184u, 0, 3, 0x30u, 0x14u},
    PackedGridCapture {PackedGridMultiplyHash, 40, 0x402c0081u, 0x8cu, 0, 3, 0, 0},
    PackedGridCapture {PackedGridAccumulateHash, 40, 0x402c0081u, 0x8cu, 0, 3, 0, 0},
    PackedGridCapture {PackedGridSmallProjectHash, 1072, 0x402c00a5u, 0x40984u, 0, 3, 0x30u, 0x20u},
    PackedGridCapture {PackedGridScalarProjectHash, 1360, 0x402c00e5u, 0x40984u, 0, 3, 0x30u, 0x20u},
    PackedGridCapture {PackedGridCopyHash, 44, 0x402c00c0u, 0x184u, 0, 2, 0x20u, 0x20u},
    PackedGridCapture {PackedGridScatterHash, 80, 0x402c0080u, 0x184u, 0, 3, 0x30u, 0x18u},
    PackedGridCapture {PackedGridPermuteHash, 336, 0x402c00c1u, 0x184u, 0, 3, 0x30u, 0x1cu},
    PackedGridCapture {PackedGridRowCopyHash, 164, 0x402c00c1u, 0x184u, 0, 2, 0x20u, 0x20u},
    PackedGridCapture {PackedGridConcatenateHash, 512, 0x402c0101u, 0x184u, 0, 3, 0x30u, 0x24u},
    PackedGridCapture {0x7580a3e45b2dd367ull, 128, 0x402c00c0u, 0x184u, 0, 3, 0x30u, 0x24u},
    PackedGridCapture {PackedGridTailAddHash, 36, 0x402c0041u, 0x84u, 0, 2, 0x20u, 0xcu},
    PackedGridCapture {PackedGridHalfDotHash, 320, 0x402c00c2u, 0x84u, 0, 3, 0x30u, 0x20u},
    PackedGridCapture {PackedGridD16CopyHash, 32, 0x402c0040u, 0x84u, 0, 2, 0x20u, 0xcu},
    PackedGridCapture {PackedGridScalarCopyHash, 132, 0x402c0081u, 0x84u, 0, 2, 0x20u, 0xcu},
    PackedGridCapture {PackedGridScalarAddHash, 164, 0x402c0082u, 0x84u, 0, 2, 0x20u, 0xcu},
};

bool MatchesPackedGridRegisters(const PackedGridCapture& profile, const NeoQueue::DirectCompute& dispatch) {
	return dispatch.rsrc1 == profile.rsrc1 && dispatch.rsrc2 == profile.rsrc2;
}

uint32_t PackedGridRootBytes(const PackedGridCapture& profile) {
	return std::max(profile.descriptor_offset + 16u * profile.descriptors,
	                profile.scalar_bytes ? profile.scalar_offset + 8u : 0u);
}

bool LogPackedGridMetadata(Common::File& log, const char* name, uint64_t address,
                           std::span<uint32_t> words) {
	const MemoryRange range {address, words.size_bytes()};
	if (!ValidRange(range) || !LibKernel::Memory::TryCopyGuestMemory(range.address, words.data(), range.bytes)) {
		log.Printf("%s VA 0x%" PRIx64 " bytes %" PRIu64 " unavailable\n", name, range.address, range.bytes);
		return false;
	}
	log.Printf("%s VA 0x%" PRIx64 " bytes %" PRIu64 " words", name, range.address, range.bytes);
	for (const auto word: words) {
		log.Printf(" %08x", word);
	}
	log.Printf("\n");
	return true;
}

void LogPackedGridPreflightBindings(Common::File& log, const PackedGridCapture& profile,
                                    const NeoQueue::DirectCompute& dispatch) {
	std::array<uint32_t, 0x48u / 4u> srt {};
	const auto bytes = PackedGridRootBytes(profile);
	const auto root = VolumeCaptureRoot(dispatch, 0u);
	if (!LogPackedGridMetadata(log, "SRT", root, std::span(srt).first(bytes / 4u))) {
		return;
	}
	if (profile.scalar_bytes != 0u) {
		std::array<uint32_t, 9> scalars {};
		const auto offset = profile.scalar_offset / 4u;
		const auto address = NeoPm4::DecodeAddress(srt[offset], srt[offset + 1u]);
		LogPackedGridMetadata(log, "scalars", address,
		                      std::span(scalars).first(profile.scalar_bytes / 4u));
	}
}

std::optional<std::array<MemoryRange, 4>> PackedGridAdditionRanges(
    const NeoQueue::DirectCompute& dispatch, std::span<const uint32_t> srt,
    const std::array<uint32_t, 8>& scalars, MemoryRange root, MemoryRange scalar_range) {
	constexpr uint32_t R16Uint = 0x0000b204u;
	constexpr uint32_t Rgba16Uint = 0x00045facu;
	if (dispatch.launch.counts != std::array {1u, 2u, 1u} ||
	    dispatch.thread_registers != std::array<std::optional<uint32_t>, 3> {32u, 32u, 1u} ||
	    !std::ranges::all_of(dispatch.start, [](auto value) { return value.value_or(0u) == 0u; })) {
		return std::nullopt;
	}
	const auto [dst, start, broadcast, width, height, src_pitch, row_pitch, branch] = scalars;
	if (std::array {width, height, src_pitch, row_pitch, branch} != std::array {128u, 50u, 2u, 0u, 0u} ||
	    ((dst | start | broadcast) & 3u) != 0u) {
		return std::nullopt;
	}
	const auto narrow = VisibilityDescriptor(srt, 0x0u);
	const auto asset = VisibilityDescriptor(srt, 0x10u);
	const auto arena = VisibilityDescriptor(srt, 0x20u);
	const auto output = VisibilityDescriptor(srt, 0x30u);
	if (narrow.fields[1] >> 16u != 2u || narrow.fields[3] != R16Uint ||
	    asset.fields[1] >> 16u != 8u || asset.fields[3] != Rgba16Uint ||
	    (asset.NumRecords() != 0xe360u && asset.NumRecords() != 0xe358u) ||
	    narrow.NumRecords() != asset.NumRecords() * 4u || narrow.Base48() != asset.Base48() ||
	    arena.fields[1] >> 16u != 8u || arena.fields[3] != Rgba16Uint || arena.NumRecords() != 0x300000u ||
	    !std::ranges::equal(arena.fields, output.fields) || ((asset.Base48() | arena.Base48()) & 7u) != 0u) {
		return std::nullopt;
	}
	constexpr uint64_t MatrixBytes = 32u * 50u * 8u;
	constexpr uint64_t RowBytes = 32u * 8u;
	const auto matrix = VolumeBufferWindow(asset, uint64_t {start} * 2u, MatrixBytes);
	const auto row = VolumeBufferWindow(arena, uint64_t {broadcast} * 2u, RowBytes);
	const auto result = VolumeBufferWindow(output, uint64_t {dst} * 2u, MatrixBytes);
	if (!matrix || !row || !result ||
	    (row->address < result->address + result->bytes && result->address < row->address + row->bytes)) {
		return std::nullopt;
	}
	const std::array allocations {root, scalar_range, MemoryRange {asset.Base48(), asset.GetSize()},
	                              MemoryRange {arena.Base48(), arena.GetSize()}};
	for (size_t i = 0; i < allocations.size(); ++i) {
		const auto range = allocations[i];
		for (const auto other: std::span(allocations).first(i)) {
			if (range.address < other.address + other.bytes && other.address < range.address + range.bytes) {
				return std::nullopt;
			}
		}
	}
	return std::array {*matrix, *matrix, *row, *result};
}

std::optional<std::array<MemoryRange, 4>> PackedGridSuccessorRanges(
    uint64_t hash, const NeoQueue::DirectCompute& dispatch, std::span<const uint32_t> srt,
    const std::array<uint32_t, 8>& scalars) {
	constexpr uint32_t R16Uint = 0x0000b204u;
	constexpr uint32_t Rgba16Uint = 0x00045facu;
	const auto first = VisibilityDescriptor(srt, 0x0u);
	const auto second = VisibilityDescriptor(srt, 0x10u);
	const auto [x, y, z] = dispatch.launch.counts;
	if (z != 1u || !std::ranges::all_of(dispatch.start, [](auto value) { return value.value_or(0u) == 0u; })) {
		return std::nullopt;
	}
	const auto is_view = [](const ShaderBufferResource& view, uint32_t stride, uint32_t flags) {
		return view.Stride() == stride && view.fields[3] == flags;
	};
	if (hash == PackedGridHalfDotHash) {
		const auto [dst, vector_base, matrix_base, reserved, enable, inner, rows, tile] = scalars;
		const auto matrix = VisibilityDescriptor(srt, 0x20u);
		const auto overlaps = [](MemoryRange a, MemoryRange b) {
			return a.address < b.address + b.bytes && b.address < a.address + a.bytes;
		};
		const MemoryRange arena {first.Base48(), first.GetSize()};
		const MemoryRange asset {matrix.Base48(), matrix.GetSize()};
		const MemoryRange root {VolumeCaptureRoot(dispatch, 0), 0x38u};
		const MemoryRange constants {NeoPm4::DecodeAddress(srt[12], srt[13]), 0x20u};
		if (reserved != 0u || enable != 1u || tile != 0u || inner == 0u || inner > 128u || inner % 4u != 0u ||
		    rows == 0u || rows > 1938u || x != (rows + 15u) / 16u || y != 1u ||
		    dispatch.launch.initiator != 0x41u || dispatch.rsrc3 != 0u ||
		    dispatch.thread_registers != std::array<std::optional<uint32_t>, 3> {256u, 1u, 1u} ||
		    !is_view(first, 2u, R16Uint) || !is_view(second, 8u, Rgba16Uint) ||
		    !is_view(matrix, 8u, Rgba16Uint) || first.NumRecords() != 0xc00000u ||
		    second.NumRecords() != 0x300000u || matrix.NumRecords() != 0x90ceau ||
		    first.Base48() != second.Base48() || ((arena.address | asset.address) & 7u) != 0u ||
		    !ValidRange(arena) || !ValidRange(asset) || !ValidRange(root) || !ValidRange(constants) ||
		    overlaps(arena, asset) || overlaps(root, arena) || overlaps(root, asset) ||
		    overlaps(constants, root) || overlaps(constants, arena) || overlaps(constants, asset)) {
			return std::nullopt;
		}
		const auto destination = VolumeBufferWindow(first, uint64_t {dst} * 16u, uint64_t {rows} * 2u);
		const auto vector = VolumeBufferWindow(second, uint64_t {vector_base} * 16u, uint64_t {inner} * 2u);
		const auto weights =
		    VolumeBufferWindow(matrix, uint64_t {matrix_base} * 16u, uint64_t {rows} * inner * 2u);
		if (!destination || !vector || !weights || overlaps(*destination, *vector)) {
			return std::nullopt;
		}
		return std::array<MemoryRange, 4> {*destination, *vector, *weights};
	}
	if (hash == PackedGridScalarCopyHash || hash == PackedGridScalarAddHash) {
		const auto [dst_half, src_half, count, unused0, unused1, unused2, unused3, unused4] = scalars;
		if (x != 8u || y != 1u || count != 1938u || dispatch.launch.initiator != 0x41u || dispatch.rsrc3 != 0u ||
		    dispatch.thread_registers != std::array<std::optional<uint32_t>, 3> {64u, 1u, 1u} ||
		    !is_view(first, 2u, R16Uint) || first.NumRecords() != 0xc00000u ||
		    !std::ranges::equal(first.fields, second.fields) ||
		    uint64_t {src_half} + count > first.NumRecords() || uint64_t {dst_half} + count > second.NumRecords()) {
			return std::nullopt;
		}
		const auto source = VisibilityRecords(first, src_half, count, 2u);
		const auto destination = VisibilityRecords(second, dst_half, count, 2u);
		if (!ValidRange(source) || !ValidRange(destination) ||
		    ((source.address | destination.address) & 1u) != 0u ||
		    (source.address < destination.address + destination.bytes &&
		     destination.address < source.address + source.bytes)) {
			return std::nullopt;
		}
		// Both programs address individual halves, including exactly two in the
		// final thread. ScalarAdd reads the destination as well before its store.
		return std::array<MemoryRange, 4> {source, destination};
	}
	if (hash == PackedGridTailAddHash) {
		const auto [dst_half, src_half, active_halves, unused0, unused1, unused2, unused3, unused4] = scalars;
		if (x != 1u || y != 1u || active_halves == 0u || active_halves > 256u ||
		    dispatch.thread_registers != std::array<std::optional<uint32_t>, 3> {64u, 1u, 1u} ||
		    !is_view(first, 8u, Rgba16Uint) || !is_view(second, 8u, Rgba16Uint)) {
			return std::nullopt;
		}
		// The shader rounds the half index down to a record and accesses all four
		// halves per active thread, even when the final thread covers a partial tail.
		const auto records = (active_halves + 3u) / 4u;
		const auto last_lane = (records - 1u) * 4u;
		if (uint64_t {dst_half} + last_lane > UINT32_MAX || uint64_t {src_half} + last_lane > UINT32_MAX) {
			return std::nullopt;
		}
		const auto bytes = uint64_t {records} * 8u;
		const auto source = VolumeBufferWindow(first, uint64_t {src_half / 4u} * 8u, bytes);
		const auto destination = VolumeBufferWindow(second, uint64_t {dst_half / 4u} * 8u, bytes);
		if (!source || !destination) {
			return std::nullopt;
		}
		return std::array<MemoryRange, 4> {*source, *destination};
	}
	if (hash == PackedGridRowCopyHash) {
		const auto [dst, src, unused0, width, unused1, source_pitch, source_row, source_column] = scalars;
		if (x != 1u || y != 1u || width == 0u || width > 256u ||
		    dispatch.thread_registers != std::array<std::optional<uint32_t>, 3> {64u, 1u, 1u} ||
		    !is_view(first, 2u, R16Uint) || !is_view(second, 2u, R16Uint)) {
			return std::nullopt;
		}
		// Each thread copies at most four halves. The captured launch has only row zero.
		const auto row_base = uint64_t {source_pitch} * source_row;
		const auto dst_index = uint64_t {dst} * 8u;
		if (row_base > UINT32_MAX || dst_index + width - 1u > UINT32_MAX) {
			return std::nullopt;
		}
		const auto src_index = uint64_t {src} * 8u + row_base + source_column;
		if (src_index + width - 1u > UINT32_MAX) {
			return std::nullopt;
		}
		const auto source = VisibilityRecords(first, static_cast<uint32_t>(src_index), width, 2u);
		const auto destination = VisibilityRecords(second, static_cast<uint32_t>(dst_index), width, 2u);
		if (!ValidRange(source) || !ValidRange(destination) ||
		    ((source.address | destination.address) & 1u) != 0u) {
			return std::nullopt;
		}
		return std::array<MemoryRange, 4> {source, destination};
	}
	if (hash == PackedGridCopyHash) {
		const auto [dst, src, unused0, width, unused1, pitch, slice, extra] = scalars;
		if (x != 3u || y != 1u || width != 600u || pitch != width || slice != 0u || extra != 0u ||
		    dispatch.thread_registers != std::array<std::optional<uint32_t>, 3> {64u, 1u, 1u} ||
		    !is_view(first, 8u, Rgba16Uint) || !is_view(second, 8u, Rgba16Uint)) {
			return std::nullopt;
		}
		const auto a = VolumeBufferWindow(first, uint64_t {src} * 16u, uint64_t {width} * 2u);
		const auto b = VolumeBufferWindow(second, uint64_t {dst} * 16u, uint64_t {width} * 2u);
		if (!a || !b) {
			return std::nullopt;
		}
		return std::array<MemoryRange, 4> {*a, *b};
	}
	const auto output = VisibilityDescriptor(srt, 0x20u);
	const bool gather = hash == PackedGridGatherHash;
	const bool scatter = hash == PackedGridScatterHash;
	const bool scalar_project = hash == PackedGridScalarProjectHash;
	const uint32_t stride = scatter || scalar_project ? 2u : 8u;
	const uint32_t flags = stride == 2u ? R16Uint : Rgba16Uint;
	if (!is_view(first, gather ? 2u : stride, gather ? R16Uint : flags) ||
	    !is_view(second, stride, flags) || !is_view(output, stride, flags)) {
		return std::nullopt;
	}
	std::array<uint64_t, 3> offsets {};
	std::array<uint64_t, 3> lengths {};
	if (gather) {
		const auto [dst, src, table, rows, width, unused0, unused1, unused2] = scalars;
		if (x != 1u || y == 0u || y > 200u || rows == 0u || rows > 200u || width != 32u ||
		    dispatch.thread_registers != std::array<std::optional<uint32_t>, 3> {64u, 1u, 1u}) {
			return std::nullopt;
		}
		offsets = {uint64_t {table} * 16u, uint64_t {src} * 16u, uint64_t {dst} * 16u};
		lengths = {uint64_t {y} * 4u, uint64_t {rows} * width * 2u, uint64_t {y} * width * 2u};
	} else if (hash == PackedGridSmallProjectHash || scalar_project) {
		const auto [dst, src, weights, unused, rows, inner, cols, slice] = scalars;
		if (x != 1u || y != 1u || rows == 0u || rows > 32u || inner != 32u || slice != 0u ||
		    cols != (scalar_project ? 3u : 32u) ||
		    dispatch.thread_registers != std::array<std::optional<uint32_t>, 3> {8u, 8u, 1u}) {
			return std::nullopt;
		}
		offsets = {uint64_t {src} * 16u, uint64_t {weights} * 16u, uint64_t {dst} * 16u};
		// With three columns, the shader loads a fourth half from each weight row.
		const auto weight_bytes = (uint64_t {inner} * cols + (scalar_project ? 1u : 0u)) * 2u;
		lengths = {uint64_t {rows} * inner * 2u, weight_bytes, uint64_t {rows} * cols * 2u};
	} else if (scatter) {
		const auto [dst, src, lookup, pitch, width, mode, unused0, unused1] = scalars;
		if (x != 1u || y == 0u || y > PackedGridScatterMaxSourceRows || mode != 0u ||
		    pitch != PackedGridScatterColumns || width != PackedGridScatterColumns ||
		    dispatch.thread_registers != std::array<std::optional<uint32_t>, 3> {64u, 1u, 1u}) {
			return std::nullopt;
		}
		offsets = {uint64_t {src} * 16u, uint64_t {lookup} * 16u, uint64_t {dst} * 16u};
		lengths = {uint64_t {y} * width * 2u, uint64_t {y} * width * 4u,
		           uint64_t {PackedGridScatterRows} * pitch * 2u};
	} else {
		const auto records = dispatch.user_sgprs[5].value_or(0u);
		if (!dispatch.user_sgprs[2] || !dispatch.user_sgprs[3] || !dispatch.user_sgprs[4] ||
		    records == 0u || records > 1600u || x != (records + 63u) / 64u || y != 1u ||
		    dispatch.thread_registers != std::array<std::optional<uint32_t>, 3> {64u, 1u, 1u}) {
			return std::nullopt;
		}
		offsets = {uint64_t {*dispatch.user_sgprs[3]} * 16u, uint64_t {*dispatch.user_sgprs[4]} * 16u,
		           uint64_t {*dispatch.user_sgprs[2]} * 16u};
		lengths.fill(uint64_t {records} * 8u);
	}
	const auto a = VolumeBufferWindow(first, offsets[0], lengths[0]);
	const auto b = VolumeBufferWindow(second, offsets[1], lengths[1]);
	const auto c = VolumeBufferWindow(output, offsets[2], lengths[2]);
	if (!a || !b || !c) {
		return std::nullopt;
	}
	return std::array<MemoryRange, 4> {*a, *b, *c};
}

bool CapturePackedGridScatterSelectors(Capture& capture, MemoryRange selectors, std::span<const PriorWrite> earlier) {
	constexpr size_t MaxSelectors = PackedGridScatterMaxSourceRows * PackedGridScatterColumns;
	std::array<uint32_t, MaxSelectors> indices {};
	if (selectors.bytes == 0u || selectors.bytes > sizeof(indices) || selectors.bytes % sizeof(uint32_t) != 0u ||
	    HasPriorVolumeWrite(selectors, earlier) ||
	    !CaptureTexture(capture, "packed-grid-buffer-0010-before.storage.bin", selectors, earlier, false, indices.data())) {
		return false;
	}
	const auto values = std::span(indices).first(selectors.bytes / sizeof(uint32_t));
	if (!std::ranges::all_of(values, [](uint32_t row) { return row < PackedGridScatterRows; })) {
		capture.Manifest().Printf("Scatter selectors exceed the archived %u-row output extent.\n", PackedGridScatterRows);
		return false;
	}
	capture.Manifest().Printf("Checked scatter selectors fit the %u-row output extent. Only selected cells are written.\n",
	                         PackedGridScatterRows);
	return true;
}

std::optional<std::array<MemoryRange, 4>> PackedGridLateRanges(
    uint64_t hash, const NeoQueue::DirectCompute& dispatch, std::span<const uint32_t> srt,
    const std::array<uint32_t, 9>& scalars) {
	constexpr uint32_t R16Uint = 0x0000b204u;
	constexpr uint32_t ArenaRecords = 0xc00000u;
	const auto [dst, src, table, rows, width, out_rows, out_width, split, mode] = scalars;
	const bool permute = hash == PackedGridPermuteHash;
	const auto groups = dispatch.launch.counts;
	const bool inline_scalar_permute = permute && groups == std::array {7u, 1u, 1u} &&
	                                   table == 0u && rows == 1u && width == 437u &&
	                                   out_rows == 437u && out_width == 1u;
	const bool external_scalar_permute = permute && groups == std::array {242u, 1u, 1u} &&
	                                     dispatch.launch.initiator == 0x41u && dispatch.rsrc3 == 0u &&
	                                     std::array {dst, src, table, rows, width, out_rows, out_width} ==
	                                         std::array {0u, 0u, 0x6eu, 1u, 0x3c66u, 0x3c66u, 1u};
	const bool scalar_permute = inline_scalar_permute || external_scalar_permute;
	const bool short_gather = groups == std::array {19u, 1u, 1u} && rows == 200u && out_rows == 1160u;
	const bool long_gather = groups == std::array {21u, 1u, 1u} && rows == 1161u && out_rows == 1287u;
	if (dispatch.thread_registers != std::array<std::optional<uint32_t>, 3> {64u, 1u, 1u} ||
	    !std::ranges::all_of(dispatch.start, [](auto value) { return value.value_or(0u) == 0u; }) ||
	    (!scalar_permute &&
	     (width != 3u ||
	      (permute ? out_width != 0u || !(short_gather || long_gather)
	               : groups != std::array {15u, 1u, 1u} || rows != 1u || out_rows != 1160u ||
	                     out_width != 3u || split != 1u || mode != 0u)))) {
		return std::nullopt;
	}
	const auto first = VisibilityDescriptor(srt, 0u);
	const auto second = VisibilityDescriptor(srt, 0x10u);
	const auto output = VisibilityDescriptor(srt, 0x20u);
	const auto& arena = permute ? first : second;
	const auto& asset = permute ? second : first;
	const auto asset_records = asset.NumRecords();
	const bool asset_extent = external_scalar_permute ? asset_records == 0x2433a8u :
	                          inline_scalar_permute ? asset_records == 0x22aec0u || asset_records == 0x2433a8u :
	                                                 asset_records == 0x38d60u || asset_records == 0x38d80u;
	const bool external_output = long_gather || external_scalar_permute;
	if (std::ranges::any_of(std::array {first, second, output}, [&](const auto& view) {
		    return view.Stride() != 2u || view.fields[3] != R16Uint;
	    }) || arena.NumRecords() != ArenaRecords || !asset_extent ||
	    (external_output ? output.NumRecords() != 0x82000u : !std::ranges::equal(arena.fields, output.fields))) {
		return std::nullopt;
	}
	if (external_scalar_permute) {
		const std::array allocations {MemoryRange {arena.Base48(), arena.GetSize()},
		                              MemoryRange {asset.Base48(), asset.GetSize()},
		                              MemoryRange {output.Base48(), output.GetSize()}};
		for (size_t i = 0; i < allocations.size(); ++i) {
			const auto range = allocations[i];
			if (!ValidRange(range) || std::ranges::any_of(std::span(allocations).first(i), [&](auto other) {
				    return range.address < other.address + other.bytes &&
				           other.address < range.address + range.bytes;
			    })) {
				return std::nullopt;
			}
		}
	}
	const auto source_bytes = scalar_permute ? uint64_t {width} * 2u : permute ? uint64_t {rows} * 6u : 6u;
	const auto a = VolumeBufferWindow(first, uint64_t {src} * 16u, source_bytes);
	const auto b = VolumeBufferWindow(second, uint64_t {table} * 16u, uint64_t {out_rows} * (permute ? 4u : 6u));
	const auto output_bytes = uint64_t {out_rows + (permute ? 0u : 1u)} * (scalar_permute ? 2u : 6u);
	const auto c = VolumeBufferWindow(output, uint64_t {dst} * 16u, output_bytes);
	if (!a || !b || !c) {
		return std::nullopt;
	}
	const auto overlaps_output = [&](const MemoryRange& input) {
		return input.address < c->address + c->bytes && c->address < input.address + input.bytes;
	};
	return overlaps_output(*a) || overlaps_output(*b) ? std::nullopt
	                                                  : std::optional {std::array<MemoryRange, 4> {*a, *b, *c}};
}

CapturedWrites CapturePackedGrid(Capture& capture, const PackedGridCapture& profile,
                                  const NeoQueue::DirectCompute& dispatch,
                                  std::span<const PriorWrite> earlier, bool untracked_write) {
	std::array<uint32_t, 0x48u / 4u> srt {};
	const auto bytes = PackedGridRootBytes(profile);
	const MemoryRange root {VolumeCaptureRoot(dispatch, 0), bytes};
	if (!CaptureTexture(capture, "packed-grid-local-srt.bin", root, earlier, untracked_write, srt.data())) {
		return {};
	}
	const bool unresolved_root = untracked_write || HasPriorVolumeWrite(root, earlier);
	const bool scatter = profile.hash == PackedGridScatterHash;
	const bool permute = profile.hash == PackedGridPermuteHash;
	const bool late = permute || profile.hash == PackedGridConcatenateHash;
	const bool scoped_successor = profile.hash == PackedGridGatherHash || profile.hash == PackedGridMultiplyHash ||
	                              profile.hash == PackedGridAccumulateHash || profile.hash == PackedGridSmallProjectHash ||
	                              profile.hash == PackedGridScalarProjectHash || profile.hash == PackedGridCopyHash ||
	                              profile.hash == PackedGridRowCopyHash || profile.hash == PackedGridTailAddHash ||
	                              profile.hash == PackedGridHalfDotHash || profile.hash == PackedGridScalarCopyHash ||
	                              profile.hash == PackedGridScalarAddHash || scatter || late;
	std::optional<std::array<MemoryRange, 4>> scoped_ranges;
	std::array<uint32_t, 8> values {};
	std::array<uint32_t, 9> late_values {};
	bool scalar_provenance = true;
	if (profile.scalar_bytes) {
		const auto offset = profile.scalar_offset / 4u;
		const auto scalars = NeoPm4::DecodeAddress(srt[offset], srt[offset + 1u]);
		const MemoryRange scalar_range {scalars, profile.scalar_bytes};
		const bool addition = profile.hash == 0x98b2f905d8b3355aull;
		auto* scalar_destination = late ? late_values.data() : addition || scoped_successor ? values.data() : nullptr;
		scalar_provenance = CaptureTexture(capture, "packed-grid-scalars.bin", scalar_range, earlier, unresolved_root,
		                                   scalar_destination) &&
		                    !HasPriorVolumeWrite(root, earlier) && !HasPriorVolumeWrite(scalar_range, earlier);
		if (addition && scalar_provenance) {
			scoped_ranges = PackedGridAdditionRanges(dispatch, srt, values, root, scalar_range);
		}
	}
	if (scoped_successor && !unresolved_root && scalar_provenance) {
		scoped_ranges = late ? PackedGridLateRanges(profile.hash, dispatch, srt, late_values)
		                     : PackedGridSuccessorRanges(profile.hash, dispatch, srt, values);
		if (scoped_ranges && profile.hash == PackedGridGatherHash) {
			capture.Manifest().Printf("Gather source rows are a candidate range from the scalar row count. "
			                         "Each ordered uint32 selector must be checked before replay.\n");
		}
	}
	bool checked_permute = false;
	if (permute && scoped_ranges) {
		const auto selectors = (*scoped_ranges)[1];
		const auto rows = late_values[6] == 1u ? late_values[4] : late_values[3];
		std::vector<uint32_t> indices(selectors.bytes / sizeof(uint32_t));
		checked_permute = !HasPriorVolumeWrite(selectors, earlier) &&
		    CaptureTexture(capture, "packed-grid-buffer-0010-before.storage.bin", selectors, earlier, false, indices.data()) &&
		    std::ranges::all_of(indices, [&](uint32_t row) { return row < rows; });
		if (checked_permute) {
			capture.Manifest().Printf("Checked permutation selectors fit the %u-row ordered input.\n", rows);
		}
	}
	const bool checked_scatter = scatter && scoped_ranges &&
	                            CapturePackedGridScatterSelectors(capture, (*scoped_ranges)[1], earlier);
	CapturedWrites writes;
	writes.fully_described = !unresolved_root && (profile.words == 20u || scoped_ranges.has_value());
	for (uint32_t i = 0; i < profile.descriptors; ++i) {
		const auto offset = profile.descriptor_offset + i * 16u;
		const auto view = VisibilityDescriptor(srt, offset);
		const bool writable = profile.hash == PackedGridHalfDotHash ? i == 0u : i + 1 == profile.descriptors;
		auto range = scoped_successor ? std::nullopt : VolumeBufferWindow(view, 0, view.GetSize());
		if (scoped_ranges) {
			range = (*scoped_ranges)[i];
		} else if (profile.words == 20u) {
			const auto first = uint64_t {dispatch.user_sgprs[2].value_or(0)} * 2u;
			const auto count = dispatch.user_sgprs[3].value_or(0);
			range = view.Stride() == 8u && first + count <= view.NumRecords()
			          ? VolumeBufferWindow(view, first * 8u, uint64_t {count} * 8u)
			          : std::nullopt;
		}
		if (writable && ((scatter && !checked_scatter) || (permute && !checked_permute))) {
			range.reset();
		}
		const auto name = fmt::format("packed-grid-buffer-{:04x}", offset);
		capture.Manifest().Printf("%s V# %08x %08x %08x %08x\n", name.c_str(),
		                          view.fields[0], view.fields[1], view.fields[2], view.fields[3]);
		LogAllocation(capture.Manifest(), name.c_str(), range.value_or(MemoryRange {}), earlier, unresolved_root, writable);
		if (range && !((scatter || permute) && i == 1u) && !HasPriorVolumeWrite(*range, earlier)) {
			const uint64_t limit = profile.hash == PackedGridHalfDotHash ? 0x200000u : 0x80000u;
			const auto file = fmt::format("{}-before.{}.bin", name.c_str(), range->bytes <= limit ? "storage" : "prefix");
			capture.ReadVolumeBacking(file.c_str(), {range->address, std::min(range->bytes, limit)});
		}
		if (writable && range) {
			writes.Append(*range);
		} else if (writable) {
			writes.fully_described = false;
		}
	}
	return writes;
}

CapturedWrites CaptureWorldCluster(Capture& capture, const NeoQueue::DirectCompute& dispatch,
                                    std::span<const PriorWrite> earlier, bool untracked_write) {
	std::array<uint32_t, 0x38u / 4u> local {};
	const MemoryRange root {VolumeCaptureRoot(dispatch, 4), sizeof(local)};
	if (!CaptureTexture(capture, "world-cluster-srt.bin", root, earlier, untracked_write, local.data())) {
		return {};
	}
	const auto shared = VolumeCaptureRoot(dispatch, 2);
	const auto indexed = NeoPm4::DecodeAddress(local[0x30u / 4u], local[0x34u / 4u]);
	CaptureTexture(capture, "world-cluster-table-before.bin", MemoryRange {indexed, 0x1010u},
	               earlier, untracked_write || HasPriorVolumeWrite(root, earlier));
	const auto snapshot = [&](const std::string& name, const ShaderBufferResource& view, bool writable) {
		capture.Manifest().Printf("%s V# %08x %08x %08x %08x\n", name.c_str(),
		                          view.fields[0], view.fields[1], view.fields[2], view.fields[3]);
		const auto range = VolumeBufferWindow(view, 0, view.GetSize());
		LogAllocation(capture.Manifest(), name.c_str(), range.value_or(MemoryRange {}), earlier, untracked_write,
		              writable);
		if (range && !HasPriorVolumeWrite(*range, earlier)) {
			const auto bytes = std::min(range->bytes, uint64_t {0x100000u});
			const auto filename = fmt::format("{}-before.{}.bin", name, bytes == range->bytes ? "storage" : "prefix");
			CaptureTexture(capture, filename.c_str(), MemoryRange {range->address, bytes}, earlier, untracked_write);
		}
		return range;
	};
	for (const auto offset : {0x30u, 0x160u}) {
		ShaderBufferResource view {};
		const auto name = fmt::format("world-cluster-shared-{:04x}", offset);
		if (CaptureTexture(capture, (name + "-vsharp.bin").c_str(),
		                   MemoryRange {AddOffset(shared, offset), sizeof(view)}, earlier, untracked_write,
		                   view.fields)) {
			snapshot(name, view, false);
		}
	}
	for (const auto offset : {0x0u, 0x10u}) {
		snapshot(fmt::format("world-cluster-local-{:04x}", offset), VisibilityDescriptor(local, offset), false);
	}
	const auto output = snapshot("world-cluster-local-0020", VisibilityDescriptor(local, 0x20u), true);
	return output && !untracked_write && !HasPriorVolumeWrite(root, earlier) ? CapturedWrites {*output}
	                                                                         : CapturedWrites {};
}

enum class SceneBindingKind { None, Image, OutputImage, ImageDescriptor, Buffer, OutputBuffer, BufferWindow, Pointer };

struct SceneBinding {
	uint32_t offset = 0;
	SceneBindingKind kind = SceneBindingKind::None;
	uint32_t payload = 0;
	uint32_t payload_offset = 0;
};

struct SceneComputeCapture {
	uint64_t hash;
	size_t words;
	uint32_t rsrc1;
	uint32_t rsrc2;
	uint32_t initiator;
	std::array<SceneBinding, 12> local;
	std::array<SceneBinding, 14> shared;
};

using SceneKind = SceneBindingKind;
constexpr std::array SceneComputeCaptures {
    SceneComputeCapture {0xce10b3caaf33bb89ull, 192, 0x402c0143u, 0x98au, 0x41u,
        {{{0, SceneKind::Buffer}, {0x10, SceneKind::OutputImage}}},
        {{{0x130, SceneKind::Image}, {0x290, SceneKind::Image}, {0x7b0, SceneKind::Image},
          {0x9f0, SceneKind::Image}, {0xb60, SceneKind::Pointer, 0xab0}}}},
    SceneComputeCapture {0x163f179734f5f28bull, 272, 0x402c0206u, 0x98au, 0x41u,
        {{{0, SceneKind::Buffer}, {0x10, SceneKind::Image}, {0x30, SceneKind::Image},
          {0x50, SceneKind::Image}, {0x70, SceneKind::Image}, {0x90, SceneKind::Image},
          {0xb0, SceneKind::Image}, {0xd0, SceneKind::Image},
          {0xf0, SceneKind::OutputImage}, {0x110, SceneKind::OutputImage}}},
        {{{0xb60, SceneKind::Pointer, 0xd48}}}},
    SceneComputeCapture {0xff01876ad48dd586ull, 472, 0x402c01c4u, 0x1388u, 0x41u,
        {{{0, SceneKind::OutputImage}}},
        {{{0x650, SceneKind::Image}, {0x6b0, SceneKind::Image}, {0x770, SceneKind::Image},
          {0xb60, SceneKind::Pointer, 0xd18}}}},
    SceneComputeCapture {0x8592e2ecde36f47bull, 256, 0x402c0082u, 0x988u, 0x8041u,
        {{{0x40, SceneKind::OutputImage}}}, {{{0x190, SceneKind::Pointer, 0x90}}}},
    SceneComputeCapture {0xaffe9bfdc8678eccull, 732, 0x402c0145u, 0x19388u, 0x8041u,
        {{{0x20, SceneKind::Image}, {0x40, SceneKind::OutputImage}, {0x60, SceneKind::OutputImage}}},
        {{{0x190, SceneKind::Pointer, 0xd4}}}},
    SceneComputeCapture {0x9b3890dd745569ebull, 732, 0x402c0284u, 0x10988u, 0x8041u,
        {{{0, SceneKind::OutputImage}, {0x20, SceneKind::Pointer, 0x240}}},
        {{{0x80, SceneKind::Buffer, 0x260}, {0x90, SceneKind::Buffer, 0x6d4},
          {0x1f0, SceneKind::Image}, {0x230, SceneKind::Image}, {0x850, SceneKind::Image},
          {0xb60, SceneKind::Pointer, 0xd54}}}},
    SceneComputeCapture {0xed8f876a53be678full, 840, 0x402c0188u, 0x988u, 0x8041u,
        {{{0, SceneKind::Image}, {0x20, SceneKind::Image}, {0x40, SceneKind::OutputImage},
          {0x60, SceneKind::OutputImage}, {0x80, SceneKind::OutputImage}, {0xa0, SceneKind::OutputImage},
          {0xc0, SceneKind::Pointer, 0xd0}}},
        {{{0x190, SceneKind::Pointer, 0xd4}}}},
    SceneComputeCapture {0x484eca061398238bull, 512, 0x402c0183u, 0x1388u, 0x8041u,
        {{{0, SceneKind::Buffer, 0x34}, {0x10, SceneKind::OutputImage}, {0x30, SceneKind::OutputImage},
          {0x50, SceneKind::OutputImage}, {0x70, SceneKind::OutputImage}, {0x90, SceneKind::OutputImage},
          {0xb0, SceneKind::OutputImage}, {0xd0, SceneKind::OutputImage}, {0xf0, SceneKind::OutputImage},
          {0x110, SceneKind::OutputImage}, {0x130, SceneKind::OutputImage}, {0x150, SceneKind::Pointer, 0xd0}}},
        {{{0x70, SceneKind::Image}, {0xd0, SceneKind::Image}, {0x190, SceneKind::Pointer, 0xd4},
          {0x198, SceneKind::Pointer, 0x80c}}}},
    SceneComputeCapture {0xd26dce2b565d4ed7ull, 456, 0x402c0104u, 0x88u, 0x41u,
        {{{0, SceneKind::OutputImage}}},
        {{{0x30, SceneKind::Buffer, 0x260}, {0x110, SceneKind::Image}, {0x190, SceneKind::Pointer, 0xd8},
          {0x198, SceneKind::Pointer, 0x91c}}}},
    SceneComputeCapture {0xa80f63102ab21b25ull, 64, 0x402c0083u, 0x988u, 0x41u,
        {{{0, SceneKind::Image}, {0x20, SceneKind::OutputImage}}},
        {{{0xb60, SceneKind::Pointer, 0x444}}}},
    SceneComputeCapture {0x9446ffa66fc5d179ull, 620, 0x402c0186u, 0x898au, 0x41u,
        {{{0, SceneKind::Buffer}, {0x10, SceneKind::Image}, {0x30, SceneKind::OutputImage},
          {0x50, SceneKind::OutputImage}}},
        {{{0x90, SceneKind::Buffer, 0x614}, {0x1f0, SceneKind::Image}, {0x230, SceneKind::Image},
          {0x7b0, SceneKind::Image}, {0xb60, SceneKind::Pointer, 0xd40}}}},
    SceneComputeCapture {0x7d59a7c00fe733d5ull, 64, 0x402c0083u, 0x988u, 0x41u,
        {{{0, SceneKind::Image}, {0x20, SceneKind::OutputImage}}},
        {{{0xb60, SceneKind::Pointer, 0x444}}}},
    SceneComputeCapture {0x259ec2f88b9b1cdfull, 192, 0x402c00c5u, 0x10988u, 0x41u,
        {{{0, SceneKind::Image}, {0x20, SceneKind::OutputImage}, {0x40, SceneKind::OutputImage},
          {0x60, SceneKind::OutputImage}, {0x80, SceneKind::OutputImage}}},
        {{{0xb60, SceneKind::Pointer, 0x540}}}},
    SceneComputeCapture {0x7e6f7818cd1f7537ull, 184, 0x402c008au, 0x98cu, 0x41u,
        {{{0, SceneKind::Image}, {0x20, SceneKind::OutputImage}}}, {}},
    SceneComputeCapture {0xe19d06c7187dae52ull, 480, 0x402c010du, 0x1388u, 0x41u,
        {{{0, SceneKind::Buffer}, {0x10, SceneKind::OutputImage}}},
        {{{0xb58, SceneKind::Pointer, 0x7000}}}},
    SceneComputeCapture {0x31f91ee8c4ffa82cull, 204, 0x402c0044u, 0x8au, 0x8041u,
        {{{0, SceneKind::Buffer}, {0x10, SceneKind::Buffer}, {0x20, SceneKind::OutputBuffer}}},
        {{{0x70, SceneKind::Buffer}}}},
};

constexpr SceneComputeCapture Fp16ReductionResolve {
    0x69b16efdc98baaedull, 260, 0x402c0142u, 0x88u, 0x8041u,
    {{{0, SceneKind::OutputImage}}},
    {{{0x410, SceneKind::Image}, {0x5f0, SceneKind::Image}, {0xb50, SceneKind::Pointer, 0x90},
      {0xb60, SceneKind::Pointer, 0x5d0, 0x45c}}},
};

constexpr SceneComputeCapture Fp16ImageCompose {
    0xca0b17f9262dff2cull, 704, 0x402c0207u, 0x98cu, 0x41u,
    {{{0, SceneKind::BufferWindow, 0x38, 0x110}, {0x30, SceneKind::Image}, {0x50, SceneKind::Image},
      {0x70, SceneKind::Image}, {0x90, SceneKind::OutputImage},
      {0xb0, SceneKind::Pointer, 0x30, 0x210}, {0xb8, SceneKind::Pointer, 0x10, 0xc0},
      {0xc0, SceneKind::Pointer, 0x108, 0x10}}},
    {{{0x60, SceneKind::BufferWindow, 0x4, 0xc}, {0x80, SceneKind::BufferWindow, 0x158, 0xf4},
      {0x90, SceneKind::BufferWindow, 0x1e4, 0x4fc}, {0xb0, SceneKind::BufferWindow, 0x4, 0xb4},
      {0x190, SceneKind::Image}, {0x250, SceneKind::Image}, {0x610, SceneKind::Image},
      {0x6f0, SceneKind::Image}, {0x730, SceneKind::Image}, {0xa10, SceneKind::Image},
      {0xb60, SceneKind::Pointer, 0x450, 0x700}, {0xb70, SceneKind::Pointer, 0x10}}},
};

constexpr SceneComputeCapture Fp16SceneVolume {
    0x63780631f6cc4475ull, 1744, 0x402c0314u, 0x138cu, 0x41u,
    {{{0x10, SceneKind::BufferWindow, 0x4, 0x38}, {0x20, SceneKind::Image}, {0x40, SceneKind::Image},
      {0x60, SceneKind::OutputImage}, {0x80, SceneKind::OutputImage}, {0xa0, SceneKind::OutputImage},
      {0xc0, SceneKind::OutputImage}}},
    {{{0x60, SceneKind::BufferWindow, 0x8, 0x8}, {0x80, SceneKind::BufferWindow, 0x8, 0x258},
      {0x90, SceneKind::BufferWindow, 0x14, 0x6e0}, {0xb0, SceneKind::BufferWindow, 0x58, 0x48},
      {0x1f0, SceneKind::Image}, {0x230, SceneKind::Image}, {0x330, SceneKind::Image},
      {0x3d0, SceneKind::Image}, {0xa10, SceneKind::Image}, {0xb50, SceneKind::Pointer, 0x10, 0x20},
      {0xb60, SceneKind::Pointer, 0xac8, 0x290}}},
};

constexpr SceneComputeCapture SceneTileResolve {
    0xd55974de93ccf9a4ull, 2172, 0x402c0311u, 0x1898cu, 0x41u,
    {{{0x20, SceneKind::BufferWindow, 0x4, 0x38}, {0x30, SceneKind::OutputImage},
      {0x50, SceneKind::Pointer, 0x30, 0x210}, {0x58, SceneKind::Pointer, 0xc, 0xc0}}},
    {{{0x60, SceneKind::BufferWindow, 0x8, 0x8}, {0x80, SceneKind::BufferWindow, 0x8, 0x258},
      {0x90, SceneKind::BufferWindow, 0x4, 0x4c8}, {0xb0, SceneKind::BufferWindow, 0x4, 0x9c},
      {0x1f0, SceneKind::Image}, {0x230, SceneKind::Image}, {0x3d0, SceneKind::Image},
      {0x410, SceneKind::Image}, {0x5f0, SceneKind::Image}, {0x6f0, SceneKind::Image},
      {0x910, SceneKind::Image}, {0xa10, SceneKind::Image}, {0xb50, SceneKind::Pointer, 0xec},
      {0xb60, SceneKind::Pointer, 0xa04, 0x350}}},
};

constexpr SceneComputeCapture SceneWorklistSeed {
    0x9c4f41b34932260dull, 12, 0x402c0000u, 0x8u, 0x41u,
    {{{0, SceneKind::OutputBuffer}}}, {},
};

constexpr SceneComputeCapture SceneWorklistBuild {
    0x330991c4b54c06c9ull, 316, 0x402c01c2u, 0x988u, 0x41u,
    {{{0, SceneKind::OutputBuffer}, {0x10, SceneKind::OutputBuffer},
      {0x20, SceneKind::Pointer, 0x8, 0xc0}, {0x28, SceneKind::Pointer, 0x104, 0xc}}},
    {{{0x90, SceneKind::BufferWindow, 0x10, 0x6d0}}},
};

constexpr SceneComputeCapture SceneIndirectLight {
    0x281cc19510f237c4ull, 1800, 0x402c0109u, 0x38888u, 0x41u,
    {{{0, SceneKind::BufferWindow, 0x800}, {0x10, SceneKind::OutputImage},
      {0x30, SceneKind::Pointer, 0x8, 0xc0}, {0x38, SceneKind::Pointer, 0x104, 0xc}}},
    {{{0x60, SceneKind::BufferWindow, 0x8, 0x8}, {0x80, SceneKind::BufferWindow, 0x4, 0x728},
      {0x710, SceneKind::Image}, {0xb60, SceneKind::Pointer, 0x38, 0xadc}}},
};

constexpr SceneComputeCapture SceneComposite {
    0xd24c98c85da83cbcull, 908, 0x402c030du, 0x98cu, 0x41u,
    {{{0, SceneKind::BufferWindow, 0x38, 0x110}, {0x10, SceneKind::Image}, {0x30, SceneKind::Image},
      {0x50, SceneKind::Image}, {0x70, SceneKind::Image}, {0x90, SceneKind::OutputImage},
      {0xb0, SceneKind::Pointer, 0x30, 0x210}, {0xb8, SceneKind::Pointer, 0x10, 0xc0},
      {0xc0, SceneKind::Pointer, 0x108, 0x10}}},
    {{{0x60, SceneKind::BufferWindow, 0x8, 0x8}, {0x80, SceneKind::BufferWindow, 0x6ec, 0xec},
      {0x90, SceneKind::BufferWindow, 0x1e4, 0x4fc}, {0xb0, SceneKind::BufferWindow, 0x4, 0xb4},
      {0x190, SceneKind::Image}, {0x250, SceneKind::Image}, {0x610, SceneKind::Image},
      {0x6f0, SceneKind::Image}, {0x730, SceneKind::Image}, {0xa10, SceneKind::Image},
      {0xb60, SceneKind::Pointer, 0x450, 0x700}, {0xb70, SceneKind::Pointer, 0x10}}},
};

constexpr SceneComputeCapture SceneCompositeMips {
    0x876630febf4ff34aull, 208, 0x402c00c4u, 0x10988u, 0x41u,
    {{{0, SceneKind::Image}, {0x20, SceneKind::OutputImage}, {0x40, SceneKind::OutputImage},
      {0x60, SceneKind::OutputImage}, {0x80, SceneKind::OutputImage}, {0xa0, SceneKind::Pointer, 0x4, 0xfc}}},
    {},
};

constexpr SceneComputeCapture SceneLightingExpand {
    0x6c76b092d7b0d5c4ull, 216, 0x402c0148u, 0x988u, 0x41u,
    {{{0, SceneKind::Image}, {0x40, SceneKind::Image}, {0x60, SceneKind::Image}, {0x80, SceneKind::OutputImage},
      {0xa0, SceneKind::Pointer, 0x8, 0xc0}, {0xa8, SceneKind::Pointer, 0x108, 0x8}}},
    {{{0x90, SceneKind::BufferWindow, 0x14, 0x6e0}}},
};

constexpr SceneComputeCapture SceneMaterialTail {
    0xe4eb05f81e71dfb0ull, 3536, 0x402c030fu, 0x1008cu, 0x41u,
    {{{0, SceneKind::BufferWindow, 0x10, 0x12c}, {0x10, SceneKind::Buffer}, {0x20, SceneKind::Buffer},
      {0x30, SceneKind::BufferWindow, 8}, {0x40, SceneKind::Buffer}, {0x50, SceneKind::OutputBuffer},
      {0x60, SceneKind::OutputBuffer}, {0x70, SceneKind::Pointer, 0x30, 0x210},
      {0x78, SceneKind::Pointer, 0x10, 0xc0}, {0x80, SceneKind::Pointer, 0x1c}}},
    {{{0x30, SceneKind::Buffer}, {0x150, SceneKind::BufferWindow, 4, 8}, {0x160, SceneKind::Buffer},
      {0x250, SceneKind::Buffer}, {0x620, SceneKind::Image}, {0x960, SceneKind::Image},
      {0xa20, SceneKind::Image, 0x640000}, {0xbc0, SceneKind::Image}, {0x1040, SceneKind::Image}}},
};

constexpr SceneComputeCapture AssetRemap {
    0x12e1ff02b9c102a1ull, 48, 0x402c0040u, 0x84u, 0x41u,
    {{{0, SceneKind::OutputBuffer}, {0x10, SceneKind::Buffer}, {0x20, SceneKind::Pointer, 0x20}}},
    {},
};

constexpr SceneComputeCapture AssetQuantization {
    0xe6e82260a291789dull, 476, 0x402c0103u, 0x88u, 0x41u,
    {{{0, SceneKind::Buffer}, {0x10, SceneKind::Buffer}, {0x20, SceneKind::Buffer}, {0x30, SceneKind::OutputBuffer},
      {0x40, SceneKind::Buffer}, {0x50, SceneKind::Buffer}, {0x60, SceneKind::Buffer}, {0x70, SceneKind::Pointer, 0x40}}},
    {},
};

constexpr SceneComputeCapture AssetNormals {
    0x55fdac8f87ac9eecull, 316, 0x402c0044u, 0x60884u, 0x41u,
    {{{0, SceneKind::OutputBuffer}, {0x10, SceneKind::Buffer}, {0x20, SceneKind::Buffer},
      {0x30, SceneKind::Buffer}, {0x40, SceneKind::Pointer, 0x34, 0x4}}},
    {},
};

constexpr size_t SceneBindingBytes(SceneBindingKind kind) {
	switch (kind) {
		case SceneKind::Image:
		case SceneKind::ImageDescriptor:
		case SceneKind::OutputImage: return sizeof(ShaderTextureResource);
		case SceneKind::Buffer:
		case SceneKind::BufferWindow:
		case SceneKind::OutputBuffer: return sizeof(ShaderBufferResource);
		case SceneKind::Pointer: return sizeof(uint64_t);
		case SceneKind::None: return 0;
	}
	return 0;
}

std::optional<MemoryRange> SceneImageAllocation(const ShaderTextureResource& texture) {
	const auto type = texture.Type();
	const bool array = type == Prospero::ImageType::kColor2DArray;
	const bool volume = type == Prospero::ImageType::kColor3D;
	const bool one_dimensional = type == Prospero::ImageType::kColor1D;
	if (type == Prospero::ImageType::kColor2D || (array && texture.Depth() == 0)) {
		return PipelineImageAllocation(texture);
	}
	if (!array && !volume && !one_dimensional) {
		return std::nullopt;
	}
	const auto tile = texture.TileMode();
	if (tile != Prospero::TileMode::kStandard256B && tile != Prospero::TileMode::kStandard4KB &&
	    tile != Prospero::TileMode::kStandard64KB) {
		return array ? std::nullopt : TextureRange(texture, type);
	}
	if (texture.BaseArray5() != 0 || texture.ArrayPitch() != 0 || texture.BCSwizzle() != 0 ||
	    texture.MsaaDepth() || texture.MetaCompress() || texture.WriteCompress() || texture.MetaAddr() != 0 ||
	    texture.BaseLevel() > texture.LastLevel() || texture.LastLevel() > texture.MaxMip() ||
	    (one_dimensional && (texture.Height5() != 0 || texture.Depth() != 0))) {
		return std::nullopt;
	}
	const auto depth_or_layers = uint32_t {texture.Depth()} + 1u;
	return TiledImageAllocation(texture, volume ? TileSurfaceDimension::Dim3D : TileSurfaceDimension::Dim2D,
	                            volume ? depth_or_layers : 1u, array ? depth_or_layers : 1u,
	                            MaxPipelineImageAllocationBytes);
}

CapturedWrites CaptureSceneCompute(Capture& capture, const SceneComputeCapture& profile,
                                    const NeoQueue::ComputeRegisters& dispatch,
                                    std::span<const PriorWrite> earlier, bool untracked_write,
                                    size_t local_slot = 2u, size_t shared_slot = 0u) {
	const auto local = VolumeCaptureRoot(dispatch, local_slot);
	const auto shared = VolumeCaptureRoot(dispatch, shared_slot);
	size_t local_bytes = 0;
	for (const auto& binding: profile.local) {
		local_bytes = std::max(local_bytes, binding.offset + SceneBindingBytes(binding.kind));
	}
	const MemoryRange local_range {local, local_bytes};
	CapturedWrites outputs;
	outputs.fully_described = !HasPriorVolumeWrite(local_range, earlier) &&
	    CaptureTexture(capture, "scene-compute-local-srt.bin", local_range, earlier, untracked_write);
	const auto remember_write = [&](std::optional<MemoryRange> range) {
		if (range && std::ranges::any_of(outputs.WrittenRanges(), [&](const auto& written) {
			    return written.address == range->address && written.bytes == range->bytes;
		    })) {
			return;
		}
		if (range && outputs.count < outputs.ranges.size()) {
			outputs.Append(*range);
		} else {
			outputs.fully_described = false;
		}
	};
	const auto read_bindings = [&](const auto& bindings, uint64_t root, const char* table) {
		for (const auto& binding: bindings) {
			if (binding.kind == SceneKind::None) {
				break;
			}
			const MemoryRange descriptor {AddOffset(root, binding.offset), SceneBindingBytes(binding.kind)};
			const auto name = fmt::format("scene-compute-{}-{:04x}", table, binding.offset);
			const bool unresolved = untracked_write || HasPriorVolumeWrite(descriptor, earlier);
			if (binding.kind == SceneKind::Pointer) {
				std::array<uint32_t, 2> pointer {};
				if (CaptureTexture(capture, (name + "-pointer.bin").c_str(), descriptor,
				                   earlier, untracked_write, pointer.data())) {
					const MemoryRange scalar {AddOffset(NeoPm4::DecodeAddress(pointer[0], pointer[1]),
					                                    binding.payload_offset), binding.payload};
					CaptureTexture(capture, (name + "-scalars-before.bin").c_str(), scalar, earlier, unresolved);
				}
				continue;
			}
			const bool writable = binding.kind == SceneKind::OutputImage || binding.kind == SceneKind::OutputBuffer;
			std::optional<MemoryRange> range, metadata;
			if (binding.kind == SceneKind::Image || binding.kind == SceneKind::OutputImage ||
			    binding.kind == SceneKind::ImageDescriptor) {
				ShaderTextureResource texture {};
				if (CaptureTexture(capture, (name + "-tsharp.bin").c_str(), descriptor,
				                   earlier, untracked_write, texture.fields)) {
					const auto type = texture.Type();
					const bool depth_or_layers = type == Prospero::ImageType::kColor3D ||
					                             type == Prospero::ImageType::kColor2DArray;
					LogTexture(capture.Manifest(), name.c_str(), texture, depth_or_layers);
					if (binding.kind == SceneKind::ImageDescriptor) {
						continue;
					}
					range = SceneImageAllocation(texture);
					metadata = PipelineMetadataAllocation(texture);
					if (writable && texture.MetaAddr() != 0) {
						remember_write(metadata);
					}
				}
			} else {
				ShaderBufferResource buffer {};
				if (CaptureTexture(capture, (name + "-vsharp.bin").c_str(), descriptor,
				                   earlier, untracked_write, buffer.fields)) {
					capture.Manifest().Printf("%s V# %08x %08x %08x %08x\n", name.c_str(),
					                          buffer.fields[0], buffer.fields[1], buffer.fields[2], buffer.fields[3]);
					const bool scoped = binding.kind == SceneKind::BufferWindow ||
					    (binding.kind == SceneKind::OutputBuffer && binding.payload != 0u);
					range = scoped
					          ? VolumeBufferWindow(buffer, binding.payload_offset, binding.payload)
					          : VolumeBufferWindow(buffer, 0, buffer.GetSize());
				}
			}
			LogAllocation(capture.Manifest(), name.c_str(), range.value_or(MemoryRange {}), earlier, unresolved, writable);
			if (writable) {
				remember_write(range);
			}
			if (!range || HasPriorVolumeWrite(*range, earlier)) {
				continue;
			}
			const uint64_t limit = binding.payload ? binding.payload : writable ? 0x100000u : 0x400000u;
			const bool complete = range->bytes <= limit && range->bytes + 0x10000u <= capture.Remaining();
			const auto size = complete ? range->bytes : std::min(range->bytes, binding.payload ? limit : 0x1000u);
			const auto file = fmt::format("{}-before.{}.bin", name, size == range->bytes ? "storage" : "prefix");
			capture.ReadVolumeBacking(file.c_str(), {range->address, size});
		}
	};
	read_bindings(profile.local, local, "local");
	read_bindings(profile.shared, shared, "shared");
	return outputs;
}

CapturedWrites CaptureSceneMaterialTail(Capture& capture, const NeoQueue::DirectCompute& dispatch,
                                        std::span<const PriorWrite> earlier, bool untracked_write) {
	auto profile = SceneMaterialTail;
	const auto launched_records = 32u * dispatch.launch.counts[0];
	for (auto& binding: profile.local) {
		if (binding.kind == SceneKind::OutputBuffer) {
			binding.payload = launched_records * 16u;
		}
	}
	auto writes = CaptureSceneCompute(capture, profile, dispatch, earlier, untracked_write, 4u, 2u);
	std::array<uint32_t, 0x88u / 4u> local {};
	const MemoryRange local_range {VolumeCaptureRoot(dispatch, 4u), sizeof(local)};
	ShaderBufferResource table {};
	const MemoryRange table_descriptor {AddOffset(VolumeCaptureRoot(dispatch, 0u), 0x10u), sizeof(table)};
	if (HasPriorVolumeWrite(local_range, earlier) || HasPriorVolumeWrite(table_descriptor, earlier) ||
	    !CaptureTexture(capture, "scene-material-tail-local-srt.bin", local_range, earlier, untracked_write, local.data()) ||
	    !CaptureTexture(capture, "scene-material-tail-texture-table-vsharp.bin", table_descriptor,
	                    earlier, untracked_write, table.fields) || table.Stride() != 32u) {
		return writes;
	}
	std::array<uint32_t, 2> counts {};
	const auto count_range = VolumeBufferWindow(VisibilityDescriptor(local, 0x30u), 0u, sizeof(counts));
	if (!count_range || HasPriorVolumeWrite(*count_range, earlier) ||
	    !CaptureTexture(capture, "scene-material-tail-counts.bin", count_range, earlier, untracked_write, counts.data()) ||
	    std::ranges::any_of(counts, [&](auto count) { return count > launched_records; })) {
		return writes;
	}
	constexpr std::array record_slots {0x20u, 0x40u};
	std::vector<uint32_t> texture_slots;
	for (size_t half = 0; half < counts.size(); ++half) {
		if (counts[half] == 0u) {
			continue;
		}
		const auto view = VisibilityDescriptor(local, record_slots[half]);
		const auto range = VolumeBufferWindow(view, 0u, uint64_t {counts[half]} * 128u);
		if (view.Stride() != 128u || !range || HasPriorVolumeWrite(*range, earlier)) {
			continue;
		}
		std::vector<uint32_t> records(range->bytes / sizeof(uint32_t));
		const auto role = fmt::format("scene-material-tail-records-{}.bin", half);
		if (!CaptureTexture(capture, role.c_str(), range, earlier, untracked_write, records.data())) {
			continue;
		}
		for (uint32_t lane = 0; lane < counts[half]; ++lane) {
			for (const auto field: {0x74u, 0x78u}) {
				const auto index = records[lane * (128u / 4u) + field / 4u];
				if (std::ranges::find(texture_slots, index) == texture_slots.end()) {
					texture_slots.push_back(index);
				}
			}
		}
	}
	std::ranges::sort(texture_slots);
	for (const auto slot: texture_slots) {
		const auto descriptor = VolumeBufferWindow(table, uint64_t {slot} * 32u, 32u);
		ShaderTextureResource texture {};
		const auto role = fmt::format("scene-material-tail-texture-{:05d}", slot);
		if (!descriptor || HasPriorVolumeWrite(*descriptor, earlier) ||
		    !CaptureTexture(capture, (role + "-tsharp.bin").c_str(), descriptor,
		                    earlier, untracked_write, texture.fields)) {
			continue;
		}
		const auto type = texture.Type();
		LogTexture(capture.Manifest(), role.c_str(), texture,
		           type == Prospero::ImageType::kColor3D || type == Prospero::ImageType::kColor2DArray);
		const auto backing = SceneImageAllocation(texture);
		if (backing && backing->bytes <= 0x200000u && !HasPriorVolumeWrite(*backing, earlier)) {
			CaptureTexture(capture, (role + "-before.storage.bin").c_str(), backing, earlier, untracked_write);
		}
	}
	return writes;
}

CapturedWrites CaptureAssetRemap(Capture& capture, const NeoQueue::DirectCompute& dispatch,
                                 std::span<const PriorWrite> earlier, bool untracked_write) {
	auto profile = AssetRemap;
	std::array<uint32_t, 0x28u / 4u> bindings {};
	const MemoryRange root {VolumeCaptureRoot(dispatch, 0), sizeof(bindings)};
	if (!HasPriorVolumeWrite(root, earlier) &&
	    CaptureTexture(capture, "asset-remap-srt.bin", root, earlier, untracked_write, bindings.data())) {
		std::array<uint32_t, 8> constants {};
		const MemoryRange scalar {NeoPm4::DecodeAddress(bindings[8], bindings[9]), sizeof(constants)};
		if (!HasPriorVolumeWrite(scalar, earlier) &&
		    CaptureTexture(capture, "asset-remap-scalars.bin", scalar, earlier, untracked_write, constants.data())) {
			const auto count = constants[0];
			const auto stride = constants[7];
			if (count > 0 && count <= 12u * 256u && stride >= 0x10u && stride <= 0x100u) {
				profile.local[1] = {0x10u, SceneKind::BufferWindow, (count - 1u) * stride + 0x10u, constants[6]};
			}
		}
	}
	return CaptureSceneCompute(capture, profile, dispatch, earlier, untracked_write, 0u);
}

CapturedWrites CaptureFp16SceneVolume(Capture& capture, const NeoQueue::DirectCompute& dispatch,
                                      std::span<const PriorWrite> earlier, bool untracked_write) {
	const auto shared = VolumeCaptureRoot(dispatch, 2u);
	const MemoryRange pointer_range {AddOffset(shared, 0xb60u), sizeof(uint64_t)};
	std::array<uint32_t, 2> pointer {};
	uint32_t control = 0;
	bool known_output_pair = false;
	if (!untracked_write && !HasPriorVolumeWrite(pointer_range, earlier) &&
	    CaptureTexture(capture, "scene-volume-branch-pointer.bin", pointer_range, earlier, false, pointer.data())) {
		const auto table = NeoPm4::DecodeAddress(pointer[0], pointer[1]);
		const MemoryRange control_range {AddOffset(table, 0x96cu), sizeof(control)};
		known_output_pair = !HasPriorVolumeWrite(control_range, earlier) &&
		    CaptureTexture(capture, "scene-volume-branch-control.bin", control_range, earlier, false, &control);
	}
	const bool packed_output = (control & 0x20u) != 0;
	auto profile = Fp16SceneVolume;
	for (auto& binding: profile.local) {
		if (binding.kind != SceneKind::OutputImage) {
			continue;
		}
		const bool packed_descriptor = binding.offset == 0x80u || binding.offset == 0xc0u;
		if (!known_output_pair || packed_descriptor != packed_output) {
			binding.kind = SceneKind::ImageDescriptor;
		}
	}
	if (known_output_pair) {
		capture.Manifest().Printf("scene volume branch control 0x%08x selects local outputs %s\n",
		                          control, packed_output ? "+0x80/+0xc0" : "+0x60/+0xa0");
	}
	auto writes = CaptureSceneCompute(capture, profile, dispatch, earlier, untracked_write, 4u, 2u);
	writes.fully_described &= known_output_pair;
	return writes;
}

CapturedWrites CaptureFp16Reduction(Capture& capture, const NeoQueue::DirectCompute& dispatch,
                                    std::span<const PriorWrite> earlier, bool untracked_write) {
	auto& log = capture.Manifest();
	std::array<uint32_t, 0x40u / 4u> global {};
	std::array<uint32_t, 0x38u / 4u> local {};
	const MemoryRange global_root {VolumeCaptureRoot(dispatch, 0u), sizeof(global)};
	const MemoryRange local_root {VolumeCaptureRoot(dispatch, 2u), sizeof(local)};
	const bool global_read = CaptureTexture(capture, "fp16-reduce-global-before.bin", global_root,
	                                        earlier, untracked_write, global.data());
	const bool local_read = CaptureTexture(capture, "fp16-reduce-local-before.bin", local_root,
	                                       earlier, untracked_write, local.data());
	if (!global_read || !local_read || HasPriorVolumeWrite(global_root, earlier) ||
	    HasPriorVolumeWrite(local_root, earlier)) {
		return {};
	}
	const auto scalar = NeoPm4::DecodeAddress(local[0x30u / 4u], local[0x34u / 4u]);
	if ((scalar & 3u) == 0u && local[0x34u / 4u] <= 0xffffu) {
		CaptureTexture(capture, "fp16-reduce-scalars-before.bin", MemoryRange {scalar, 0x80u},
		               earlier, untracked_write);
	}
	const auto buffer = [&](const char* role, std::span<const uint32_t> root, size_t offset) {
		const auto view = VisibilityDescriptor(root, offset);
		log.Printf("%s V# base 0x%" PRIx64 " stride %u records %u raw %08x %08x %08x %08x\n",
		           role, view.Base48(), view.Stride(), view.NumRecords(), view.fields[0],
		           view.fields[1], view.fields[2], view.fields[3]);
		return view;
	};
	const auto scale = buffer("global+0x20 scale", global, 0x20u);
	const auto direction = buffer("global+0x30 direction", global, 0x30u);
	CaptureTexture(capture, "fp16-reduce-scale-before.bin", VolumeBufferWindow(scale, 8u, 4u),
	               earlier, untracked_write);
	CaptureTexture(capture, "fp16-reduce-direction-before.bin", VolumeBufferWindow(direction, 0xecu, 0x1cu),
	               earlier, untracked_write);

	ShaderTextureResource image {};
	std::memcpy(image.fields, local.data(), sizeof(image.fields));
	LogTexture(log, "local+0x00 sampled image", image, false);
	const auto source = PipelineImageAllocation(image, 2u * 1024u * 1024u);
	LogAllocation(log, "fp16-reduce image", source.value_or(MemoryRange {}), earlier, untracked_write, false);
	if (image.MetaAddr() != 0 || image.MetaCompress() || image.WriteCompress()) {
		LogAllocation(log, "fp16-reduce image metadata", PipelineMetadataAllocation(image).value_or(MemoryRange {}),
		              earlier, untracked_write, false);
	}
	if (source && !HasPriorVolumeWrite(*source, earlier) && image.MetaAddr() == 0 &&
	    !image.MetaCompress() && !image.WriteCompress()) {
		CaptureTexture(capture, "fp16-reduce-image-before.storage.bin", source, earlier, untracked_write);
	} else if (source) {
		log.Printf("fp16-reduce image backing omitted. Ordered contents require the producer or metadata decode.\n");
	}

	const auto output = buffer("local+0x20 output", local, 0x20u);
	const auto stride = output.Stride();
	// The exact launch stores indexed float3 records 0..7, 11..13, 15 and 17..20.
	// Treat the bounded interval as a conservative prior-write range, including holes.
	const auto destination = stride >= 12u && output.NumRecords() >= 21u
	                             ? VolumeBufferWindow(output, 0u, uint64_t {20u} * stride + 12u)
	                             : std::nullopt;
	LogAllocation(log, "fp16-reduce output envelope", destination.value_or(MemoryRange {}), earlier,
	              untracked_write, true);
	if (destination && destination->bytes <= 0x10000u) {
		CaptureTexture(capture, "fp16-reduce-output-before.bin", destination, earlier, untracked_write);
	}
	return CapturedWrites(destination);
}

CapturedWrites CaptureDepthPrefix(Capture& capture, const NeoQueue::DirectCompute& dispatch,
                                std::span<const PriorWrite> earlier, bool untracked_write) {
	auto& log = capture.Manifest();
	std::array<uint32_t, 6> srt {};
	const MemoryRange root {VolumeCaptureRoot(dispatch, 0u), sizeof(srt)};
	if (!CaptureTexture(capture, "df91-local-srt-before.bin", root, earlier, untracked_write, srt.data()) ||
	    HasPriorVolumeWrite(root, earlier)) {
		return {};
	}
	const auto address = AddOffset(NeoPm4::DecodeAddress(srt[0], srt[1]), 0x30u);
	const MemoryRange scalar {(address & 3u) == 0u ? address : 0u, sizeof(uint32_t)};
	uint32_t count = 0;
	if (!CaptureTexture(capture, "df91-count-0030-before.bin", scalar, earlier, untracked_write, &count) ||
	    HasPriorVolumeWrite(scalar, earlier)) {
		return {};
	}
	const auto view = VisibilityDescriptor(srt, 8u);
	log.Printf("DF91 output V# %08x %08x %08x %08x active count %u before submission\n",
	           view.fields[0], view.fields[1], view.fields[2], view.fields[3], count);
	const auto capacity = VolumeBufferWindow(view, 0u, 8u * 0x322u);
	const auto overlaps = [](MemoryRange a, MemoryRange b) {
		return a.address < b.address + b.bytes && b.address < a.address + a.bytes;
	};
	if ((view.fields[1] >> 16u) != 8u || view.NumRecords() != 0x322u || view.fields[3] != 0x5204u ||
	    count == 0u || count > view.NumRecords() || !capacity || (capacity->address & 7u) != 0u ||
	    overlaps(*capacity, root) || overlaps(*capacity, scalar)) {
		log.Printf("DF91 output differs from the verified stride-eight prefix\n");
		return {};
	}
	const MemoryRange output {capacity->address, uint64_t {count} * 8u};
	LogAllocation(log, "df91 output envelope", output, earlier, untracked_write, true);
	CaptureTexture(capture, "df91-output-before.bin", output, earlier, untracked_write);
	return CapturedWrites(output);
}

CapturedWrites Capture78bab(Capture& capture, const NeoQueue::DirectCompute& dispatch,
                           std::span<const PriorWrite> earlier, bool untracked_write) {
	constexpr uint64_t MaxRecordBytes = 256u * 1024u;
	constexpr uint64_t MaxImageBytes = 4u * 1024u * 1024u;
	auto& log = capture.Manifest();
	log.Printf("78BAB snapshots precede the rejected submission. Candidate sampling reads may be dormant.\n");
	const auto read_control = [&](const char* name, MemoryRange range, void* output) {
		const bool saved = CaptureTexture(capture, name, range, earlier, untracked_write, output);
		if (saved && HasPriorVolumeWrite(range, earlier)) {
			log.Printf("%s cannot select descendant windows without an ordered snapshot\n", name);
			return false;
		}
		return saved;
	};
	const auto read_buffer = [&](const char* name, const ShaderBufferResource& view, uint64_t offset,
	                             uint64_t bytes, void* output = nullptr) {
		constexpr uint64_t ScalarOffsetLimit = uint64_t {1} << 32u;
		const auto range = offset < ScalarOffsetLimit && bytes <= ScalarOffsetLimit - offset
		                     ? VolumeBufferWindow(view, offset, bytes)
		                     : std::nullopt;
		return range ? read_control(name, *range, output)
		             : CaptureTexture(capture, name, std::nullopt, earlier, untracked_write);
	};
	const auto summarize = [&](const char* name, const ShaderBufferResource& view) {
		log.Printf("%s V# base 0x%" PRIx64 " stride %u records %u raw %08x %08x %08x %08x\n",
		           name, view.Base48(), view.Stride(), view.NumRecords(), view.fields[0],
		           view.fields[1], view.fields[2], view.fields[3]);
	};
	const auto records = [&](const ShaderBufferResource& view, uint32_t count, uint32_t width) {
		if (count == 0 || count > view.NumRecords() || view.Stride() < 4u || (view.Stride() & 3u) != 0) {
			return std::optional<MemoryRange> {};
		}
		const auto bytes = uint64_t {count - 1u} * view.Stride() + width;
		return bytes <= MaxRecordBytes ? VolumeBufferWindow(view, 0u, bytes) : std::nullopt;
	};

	std::array<uint32_t, 4> sampler_table {};
	if (read_control("78bab-global-sampler-vsharp.bin",
	                 {VolumeCaptureRoot(dispatch, 0u), sizeof(sampler_table)}, sampler_table.data())) {
		const auto view = VisibilityDescriptor(sampler_table, 0u);
		summarize("78bab sampler table", view);
		read_buffer("78bab-sampler-0042-before.bin", view, 0x420u, 16u);
	}

	std::array<uint32_t, 2> pointer {};
	if (read_control("78bab-final-scale-pointer.bin", {VolumeCaptureRoot(dispatch, 6u), sizeof(pointer)},
	                 pointer.data())) {
		const auto scale = AddOffset(NeoPm4::DecodeAddress(pointer[0], pointer[1]), 0x40u);
		read_control("78bab-final-scale-0040-before.bin", {(scale & 3u) == 0 ? scale : 0, 4u}, nullptr);
	}

	const auto scene = VolumeCaptureRoot(dispatch, 2u);
	const auto scene_view = [&](uint32_t offset) -> ShaderBufferResource {
		ShaderBufferResource view {};
		const auto name = fmt::format("78bab-scene-{:04x}-vsharp.bin", offset);
		if (!read_control(name.c_str(), {AddOffset(scene, offset), sizeof(view.fields)}, view.fields)) {
			return {};
		}
		summarize(name.c_str(), view);
		return view;
	};
	const auto transforms = scene_view(0x1d0u);
	const auto remaps = scene_view(0x3c0u);
	const auto scalars = scene_view(0x4f0u);
	const auto entities = scene_view(0x590u);
	read_buffer("78bab-scene-04f0-0080-before.bin", scalars, 0x80u, 20u);

	const auto local_va = VolumeCaptureRoot(dispatch, 4u);
	std::array<uint32_t, 0x50u / 4u> local {};
	if (!read_control("78bab-local-srt-before.bin", {local_va, sizeof(local)}, local.data())) {
		return {};
	}
	const auto object = VisibilityDescriptor(local, 0u);
	const auto input = VisibilityDescriptor(local, 0x10u);
	const auto output = VisibilityDescriptor(local, 0x40u);
	summarize("78bab object", object);
	summarize("78bab input", input);
	summarize("78bab output", output);
	const auto count = std::min(output.NumRecords(), dispatch.launch.counts[0] * 64u);
	log.Printf("78BAB candidate ordinal count %u from destination NUM_RECORDS and launch\n", count);
	if (count == 0u) {
		CapturedWrites writes;
		writes.fully_described = true;
		return writes;
	}
	const auto destination = records(output, count, 4u);
	LogAllocation(log, "78bab output envelope", destination.value_or(MemoryRange {}), earlier,
	              untracked_write, true);
	if (destination) {
		CaptureTexture(capture, "78bab-output-before.bin", destination, earlier, untracked_write);
	}
	const auto valid_inputs = std::min(count, input.NumRecords());
	log.Printf("78BAB input descriptor has %u in-range ordinals and %u trailing OOB ordinals\n",
	           valid_inputs, count - valid_inputs);
	const auto source = records(input, valid_inputs, 12u);
	LogAllocation(log, "78bab input envelope", source.value_or(MemoryRange {}), earlier,
	              untracked_write, false);
	if (source) {
		CaptureTexture(capture, "78bab-input-before.bin", source, earlier, untracked_write);
	} else if (const auto positions = records(input, valid_inputs, 4u)) {
		log.Printf("78bab input can describe positions only. The optional DWORD at +8 needs separate proof.\n");
		CaptureTexture(capture, "78bab-input-positions-before.bin", positions, earlier, untracked_write);
	}
	ShaderTextureResource texture {};
	std::memcpy(texture.fields, local.data() + 0x20u / 4u, sizeof(texture.fields));
	capture.Save("78bab-source-tsharp.bin", AddOffset(local_va, 0x20u), std::as_bytes(std::span(texture.fields)));
	LogTexture(log, "78bab sampled image", texture, false);
	auto image = PipelineImageAllocation(texture, MaxImageBytes);
	// The R_X T# encodes its pipe-bank XOR in the low byte of the base field.
	// Save physical storage and preserve the original descriptor alongside it.
	constexpr std::array MeasuredColorControls {
	    0xc3800000u, 0x01ffc1ffu, 0x91b00facu, 0u, 0x00700000u, 0u, 0u,
	};
	if ((texture.fields[1] & ~0xffu) == MeasuredColorControls[0] &&
	    std::ranges::equal(std::span(texture.fields).subspan(2u), std::span(MeasuredColorControls).subspan(1u))) {
		const auto xor_value = texture.fields[0] & 0xffu;
		auto physical = texture;
		physical.fields[0] &= ~0xffu;
		image = PipelineImageAllocation(physical, MaxTextureBytes);
		if (image && image->bytes == MaxTextureBytes) {
			log.Printf("78bab R_X image physical base 0x%" PRIx64 " pipe-bank XOR 0x%02x\n",
			           image->address, xor_value);
		} else {
			image.reset();
		}
	}
	LogAllocation(log, "78bab image", image.value_or(MemoryRange {}), earlier, untracked_write, false);
	if (texture.MetaAddr() != 0 || texture.MetaCompress() || texture.WriteCompress()) {
		LogAllocation(log, "78bab image metadata", PipelineMetadataAllocation(texture).value_or(MemoryRange {}),
		              earlier, untracked_write, false);
	} else if (image && !HasPriorVolumeWrite(*image, earlier)) {
		capture.ReadVolumeBacking("78bab-image-before.storage.bin", *image);
	} else if (image) {
		log.Printf("78bab image backing requires an ordered producer snapshot\n");
	}

	uint32_t entity = 0;
	if (read_buffer("78bab-object-0014-before.bin", object, 0x14u, 4u, &entity)) {
		const auto offset = uint64_t {entity} * 48u;
		uint32_t selector = 0;
		if (read_buffer("78bab-entity-0008-before.bin", entities, offset + 8u, 4u, &selector)) {
			const auto row = uint64_t {selector >> 16u} * 64u;
			read_buffer("78bab-transform-0000-before.bin", transforms, row, 8u);
			read_buffer("78bab-transform-000c-before.bin", transforms, row + 0xcu, 8u);
			read_buffer("78bab-transform-001c-before.bin", transforms, row + 0x1cu, 8u);
		}
		if (read_buffer("78bab-entity-0018-before.bin", entities, offset + 0x18u, 4u, &selector)) {
			read_buffer("78bab-remap-0084-before.bin", remaps, uint64_t {selector >> 16u} * 0x390u + 0x84u, 4u);
		}
	}
	return CapturedWrites(destination);
}

constexpr size_t MaxPostWorldCaptureBytes = 84u * 1024u * 1024u;

struct PostWorldCaptureBudget {
	size_t bytes = MaxPostWorldCaptureBytes;
	bool sky = false;
	bool downsample = false;
	bool hdr_seed = false;
	bool material_resolve = false;
	size_t c91b_bytes = 12u * 1024u * 1024u;
};

constexpr uint32_t C91bRowBytes = 0xb0u;

bool MatchC91bCapture(const GuestShaderProgram& program, const NeoQueue::DirectCompute& dispatch) {
	const auto& user = dispatch.user_sgprs;
	const auto first = user[6].value_or(256u);
	const auto rows = user[7].value_or(0u);
	return program.type == Prospero::ShaderBinaryType::kCs && program.hash == 0xc91bddd7692c344bull &&
	       program.words.size() == 2188u && program.scratch_size_dwords == 0u &&
	       dispatch.rsrc1 == 0x402c0187u && dispatch.rsrc2 == 0x94u && dispatch.rsrc3 == 0u &&
	       dispatch.launch.initiator == 0x8041u && dispatch.launch.counts[0] >= 2u &&
	       dispatch.launch.counts[0] <= 10u && dispatch.launch.counts[1] == 1u &&
	       dispatch.launch.counts[2] == 1u &&
	       dispatch.thread_registers == std::array<std::optional<uint32_t>, 3> {32u, 1u, 1u} &&
	       std::ranges::all_of(dispatch.start, [](auto value) { return value.value_or(0u) == 0u; }) &&
	       std::ranges::all_of(std::span(user).first(10u), [](auto value) { return value.has_value(); }) &&
	       first < 256u && rows >= 1u && rows <= 3u && rows <= 256u - first && user[8] == 1u;
}

bool C91bLinearView(const ShaderBufferResource& view) {
	return view.Type() == 0u && (view.fields[1] >> 30u) == 0u && !view.AddTid();
}

void CaptureC91b(Capture& capture, const NeoQueue::DirectCompute& dispatch,
                 std::span<const PriorWrite> earlier, bool untracked_write, size_t& submission_budget) {
	constexpr size_t MaxBytes = 512u * 1024u;
	const auto limit = std::min({MaxBytes, capture.Remaining(), submission_budget});
	auto budget = limit;
	const auto global = VolumeCaptureRoot(dispatch, 0u);
	const auto scene = VolumeCaptureRoot(dispatch, 2u);
	const auto local = VolumeCaptureRoot(dispatch, 4u);
	const auto first = *dispatch.user_sgprs[6];
	const auto count = *dispatch.user_sgprs[7];
	const auto scalar = *dispatch.user_sgprs[9];
	auto& log = capture.Manifest();
	log.Printf("C91B rows %u..%u scalar selector 0x%x. These are pre-submission snapshots; "
	           "lane-dependent raw reads and writable ranges require the original GPU selectors.\n",
	           first, first + count, scalar);
	const auto read = [&](const char* name, std::optional<MemoryRange> range, void* out = nullptr) {
		if (range && range->bytes > budget) {
			log.Printf("%s exceeds the C91B branch snapshot budget\n", name);
			return false;
		}
		if (!CaptureTexture(capture, name, range, earlier, untracked_write, out)) {
			return false;
		}
		budget -= static_cast<size_t>(range->bytes);
		submission_budget -= static_cast<size_t>(range->bytes);
		return true;
	};
	const auto descriptor = [&](const char* name, uint64_t root, uint32_t offset, ShaderBufferResource& result) {
		return read(name, MemoryRange {AddOffset(root, offset), sizeof(result.fields)}, result.fields) &&
		       C91bLinearView(result);
	};
	const auto rows_window = [](const ShaderBufferResource& view, uint32_t index, uint32_t rows, uint32_t stride) {
		const auto range = VisibilityRecords(view, index, rows, stride);
		return ValidRange(range) ? std::optional {range} : std::nullopt;
	};
	const auto output_window = [&](const std::string& name, const ShaderBufferResource& view,
	                               uint64_t first_record, uint64_t end_record, uint32_t min_stride) {
		const auto stride = view.Stride();
		if (!C91bLinearView(view) || stride < min_stride || first_record >= end_record ||
		    end_record > view.NumRecords()) {
			log.Printf("%s candidate record range is outside its V#\n", name.c_str());
			return;
		}
		const auto range = VolumeBufferWindow(view, first_record * stride, (end_record - first_record) * stride);
		if (range) {
			LogAllocation(log, name.c_str(), *range, earlier, untracked_write, true);
			read(name.c_str(), range);
		}
	};

	ShaderBufferResource table {}, rows {}, metadata {}, palette {}, local_transforms {}, position {};
	const bool have_table = descriptor("c91b-global-0020-table-vsharp.bin", global, 0x20u, table);
	const bool have_rows = descriptor("c91b-scene-00e0-rows-vsharp.bin", scene, 0xe0u, rows);
	const bool have_metadata = descriptor("c91b-scene-0170-metadata-vsharp.bin", scene, 0x170u, metadata);
	const bool have_palette = descriptor("c91b-scene-0010-palette-vsharp.bin", scene, 0x10u, palette);
	const bool have_local_transforms = descriptor("c91b-local-0020-transforms-vsharp.bin", local, 0x20u, local_transforms);
	const bool have_position = descriptor("c91b-local-0080-position-vsharp.bin", local, 0x80u, position);

	std::array<uint32_t, 2> child {};
	if (read("c91b-local-0090-child-pointer.bin", MemoryRange {AddOffset(local, 0x90u), sizeof(child)}, child.data())) {
		read("c91b-local-child-before.bin", MemoryRange {NeoPm4::DecodeAddress(child[0], child[1]), 16u});
	}
	if (have_metadata && scalar != 0xffffffffu) {
		read("c91b-metadata-scalar-before.bin", VolumeBufferWindow(metadata, scalar & ~3u, 0x58u));
	}
	if (have_local_transforms && local_transforms.Stride() == 64u && local_transforms.GetSize() <= 0x10000u) {
		read("c91b-local-transforms-before.bin", VolumeBufferWindow(local_transforms, 0u, local_transforms.GetSize()));
	}
	if (!have_rows) {
		return;
	}
	std::array<std::array<uint32_t, C91bRowBytes / sizeof(uint32_t)>, 3> records {};
	if (!read("c91b-row-table-before.bin", rows_window(rows, first, count, C91bRowBytes), records.data())) {
		return;
	}

	const auto launched = dispatch.launch.counts[0] * 32u;
	for (uint32_t i = 0; i < count; ++i) {
		const auto& row = records[i];
		const auto name = fmt::format("c91b-row-{:04x}", first + i);
		const auto start = row[0x40u / 4u];
		const auto length = row[0x44u / 4u];
		const auto mesh_slot = row[0x48u / 4u];
		const auto packed = row[0x3cu / 4u];
		const auto bias = row[0x4cu / 4u] & 0xffffffu;
		log.Printf("%s launch interval [%u,+%u), mesh slot %u, packed slot %u scale %u, position bias %u\n",
		           name.c_str(), start, length, mesh_slot, packed & 0xffffffu, packed >> 24u, bias);
		if (length == 0u || start >= launched || length > UINT32_MAX - start) {
			continue;
		}
		const auto active = std::min(length, launched - start);
		const auto first_vertex = uint64_t {bias} + start;
		const auto end_vertex = first_vertex + active;
		if (have_position) {
			output_window(name + "-position-before.bin", position, first_vertex, end_vertex, 12u);
		}
		if (!have_table) {
			continue;
		}
		ShaderBufferResource mesh {};
		if (read((name + "-mesh-vsharp.bin").c_str(), rows_window(table, mesh_slot, 1u, 16u), mesh.fields)) {
			const auto base = mesh.Base48();
			const auto stream = [&](const char* role, uint32_t slot, uint32_t width) {
				const auto offset = row[slot];
				const auto stride = row[slot + 1u];
				const auto bytes = uint64_t {stride} * (active - 1u) + width;
				if (stride <= 0x400u && bytes <= UINT32_MAX - offset) {
					read((name + role).c_str(), MemoryRange {AddOffset(base, offset), bytes});
				}
			};
			const auto joints_width = [](uint32_t stride) { return stride == 8u || stride == 16u ? stride : 4u; };
			if (row[1] != 12u) {
				read((name + "-mesh-0060-before.bin").c_str(), MemoryRange {AddOffset(base, 0x60u), 28u});
			}
			stream("-mesh-positions-before.bin", 0u, row[1] == 12u ? 12u : 8u);
			stream("-mesh-normals-before.bin", 2u, 4u);
			if (row[5] != 0u) {
				stream("-mesh-tangents-before.bin", 4u, 4u);
			}
			if (row[7] != 0u) {
				stream("-mesh-primary-joints-before.bin", 6u, joints_width(row[7]));
				stream("-mesh-primary-weights-before.bin", 8u, 4u);
				if (row[11] != 0u) {
					stream("-mesh-secondary-joints-before.bin", 10u, joints_width(row[11]));
					stream("-mesh-secondary-weights-before.bin", 12u, 4u);
				}
			}
		}
		ShaderBufferResource packed_output {};
		const auto scale = packed >> 24u;
		if (read((name + "-packed-output-vsharp.bin").c_str(),
		         rows_window(table, packed & 0xffffffu, 1u, 16u), packed_output.fields)) {
			const auto last_index = (end_vertex - 1u) * scale;
			output_window(name + "-packed-output-before.bin", packed_output, first_vertex * scale,
			              last_index + (scale > 1u ? 2u : 1u), 1u);
		}
	}
	if (have_palette && palette.Stride() == 48u) {
		std::set<uint32_t> captured_bases;
		const auto capture_palette = [&](uint32_t base, std::string_view role) {
			if (base >= palette.NumRecords() || !captured_bases.insert(base).second) return;
			const auto name = fmt::format("c91b-palette-{:x}-{}-before.bin", base, role);
			const auto candidates = std::min(0x1000u, palette.NumRecords() - base);
			read(name.c_str(), rows_window(palette, base, candidates, 48u));
		};
		for (uint32_t i = 0; i < count; ++i) {
			const auto& row = records[i];
			if (row[7] == 0u || row[0x44u / 4u] == 0u || row[0x40u / 4u] >= launched) continue;
			capture_palette(row[0x38u / 4u], "candidate");
			const auto previous = std::bit_cast<float>(row[0xacu / 4u]);
			if ((row[0x3cu / 4u] >> 24u) > 1u && previous >= 0.0f &&
			    static_cast<double>(previous) < palette.NumRecords()) {
				capture_palette(static_cast<uint32_t>(previous), "previous-candidate");
			}
		}
	}
	log.Printf("C91B captured %zu bytes under the submission budget; dynamic vertex, palette and output "
	           "ownership remains unresolved.\n", limit - budget);
}

constexpr size_t AceBvhMetadataWords = 0x118u / sizeof(uint32_t);
constexpr size_t AceBvhBoundsBytes = 24u;
constexpr size_t AceBvhCallerWords = 152u;
constexpr uint64_t AceBvhCallerHash = 0xb87fee08df1e7705ull;
constexpr uint32_t MaxAceBvhCaptureTriangles = 0x69c2u;
constexpr size_t AceBvhGeometryBytes = 0x78u;
constexpr uint32_t MaxAceBvhGeometryRecords = 25u;
constexpr size_t AceBvhIndexCodeBytes = 0x154u;
constexpr size_t AceBvhPositionCodeBytes = 0xd8u;

bool IsAceBvhCaller(const GuestShaderProgram& program) {
	return program.type == Prospero::ShaderBinaryType::kCs && program.hash == AceBvhCallerHash &&
	       program.words.size() == AceBvhCallerWords && program.scratch_size_dwords == 0u &&
	       XXH3_64bits(program.words.data(), AceBvhCallerWords * sizeof(uint32_t)) == AceBvhCallerHash;
}

bool MatchAceBvhEmptyPrefix(const GuestShaderProgram& program, const NeoQueue::DirectCompute& dispatch) {
	constexpr std::array<uint32_t, 4> Empty {0xbf810000u, 0u, 0u, 0u};
	return program.type == Prospero::ShaderBinaryType::kCs && program.hash == 0x92aa3241e64cd3c4ull &&
	       program.scratch_size_dwords == 0u && std::ranges::equal(program.words, Empty) &&
	       dispatch.rsrc1 == 0x402c0040u && dispatch.rsrc2 == 0x10u && dispatch.rsrc3 == 0u &&
	       dispatch.launch.initiator == 0x41u && dispatch.launch.counts == std::array {1u, 1u, 1u} &&
	       dispatch.thread_registers == std::array<std::optional<uint32_t>, 3> {1u, 1u, 1u} &&
	       std::ranges::all_of(dispatch.start, [](auto value) { return value.value_or(0u) == 0u; });
}

std::optional<MemoryRange> MatchAceBvhBuild(const NeoQueue::DirectCompute& dispatch) {
	const auto& user = dispatch.user_sgprs;
	const auto count = user[14].value_or(0u);
	constexpr std::array<std::optional<uint32_t>, 3> Threads {64u, 1u, 1u};
	if (!dispatch.program_guest_va || dispatch.rsrc1 != 0x402c0287u || dispatch.rsrc2 != 0x809eu ||
	    dispatch.rsrc3 != 0u || dispatch.launch.initiator != 0x41u ||
	    dispatch.thread_registers != Threads || count == 0u || count > 0xffffu ||
	    dispatch.launch.counts != std::array {(count + 63u) / 64u, 1u, 1u} ||
	    !std::ranges::all_of(dispatch.start, [](auto value) { return value.value_or(0u) == 0u; }) ||
	    !std::ranges::all_of(std::span(user).first(15u), [](auto value) { return value.has_value(); }) ||
	    user[12].value_or(MaxAceBvhGeometryRecords) >= MaxAceBvhGeometryRecords || user[13] != 64u) {
		return std::nullopt;
	}
	const ShaderBufferResource metadata {{*user[0], *user[1], *user[2], *user[3]}};
	const MemoryRange range {metadata.Base48(), AceBvhMetadataWords * sizeof(uint32_t)};
	if (!C91bLinearView(metadata) || metadata.Stride() != 24u || metadata.NumRecords() != 1u ||
	    metadata.fields[3] != 0x5204u || (range.address & 7u) != 0u || !ValidRange(range)) {
		return std::nullopt;
	}
	return range;
}

std::optional<MemoryRange> MatchAceBvhGeometry(const NeoQueue::DirectCompute& dispatch,
                                             const NeoQueue::WriteData& metadata) {
	constexpr std::array Bounds {0x7f800000u, 0x7f800000u, 0x7f800000u,
	                             0xff800000u, 0xff800000u, 0xff800000u};
	const auto words = std::span(metadata.words);
	const auto count = dispatch.user_sgprs[14].value_or(0u);
	if (metadata.control != 0x00100200u || words.size() != AceBvhMetadataWords ||
	    !std::ranges::equal(words.first(Bounds.size()), Bounds) ||
	    count == 0u || count > words[0x80u / 4u] || words[0x84u / 4u] != words[0x80u / 4u]) {
		return std::nullopt;
	}
	const auto view = VisibilityDescriptor(words, 0xb0u);
	const auto row = dispatch.user_sgprs[12].value_or(MaxAceBvhGeometryRecords);
	if (view.Type() != 0u || view.NumRecords() > MaxAceBvhGeometryRecords ||
	    row >= view.NumRecords() || view.fields[3] != 0x5204u) {
		return std::nullopt;
	}
	const auto range = VisibilityRecords(view, 0u, view.NumRecords(), AceBvhGeometryBytes);
	const auto row_offset = uint64_t {row} * AceBvhGeometryBytes;
	if (!ValidRange(range) || (range.address & 7u) != 0u ||
	    VolumeCaptureRoot(dispatch, 6u) != AddOffset(range.address, row_offset + 8u) ||
	    VolumeCaptureRoot(dispatch, 10u) != AddOffset(range.address, row_offset + 16u)) {
		return std::nullopt;
	}
	return range;
}

void CaptureAceBvhMesh(Capture& capture, std::span<const uint32_t> geometry_row, uint32_t triangle_count,
                       std::span<const PriorWrite> earlier, bool c91b_prefix) {
	auto& log = capture.Manifest();
	log.Printf("B87F mesh data is CPU-visible backing at rejection. %s\n",
	           c91b_prefix ? "C91B precedes the builder and may modify the packed positions before it."
	                       : "Any preceding GPU effects remain unretired.");
	const auto index_base = NeoPm4::DecodeAddress(geometry_row[2], geometry_row[3]);
	const auto packed_base = NeoPm4::DecodeAddress(geometry_row[4], geometry_row[5]);
	std::array<uint32_t, 2> header {};
	const bool index_header = (index_base & 3u) == 0u &&
	    CaptureTexture(capture, "bvh-index-header-before.bin", MemoryRange {index_base, sizeof(header)},
	                   earlier, true, header.data());
	if ((packed_base & 3u) == 0u) {
		CaptureTexture(capture, "bvh-packed-header-before.bin", MemoryRange {AddOffset(packed_base, 0x60u), 0x1cu},
		               earlier, true);
	}
	const auto cluster_count = header[0] & 0x1ffffu;
	if (!index_header || !ValidRange({packed_base, 1u}) || (packed_base & 3u) != 0u ||
	    cluster_count == 0u || triangle_count == 0u || triangle_count > MaxAceBvhCaptureTriangles ||
	    triangle_count > header[1]) {
		log.Printf("B87F index/position windows outside the checked diagnostic bounds\n");
		return;
	}
	const auto triangle_start = 12u + 16u * uint64_t {cluster_count};
	const auto vertex_start = triangle_start + 4u * uint64_t {header[1]};
	if (vertex_start >= 0x80000000ull) {
		log.Printf("B87F vertex table outside the original masked byte aperture\n");
		return;
	}
	std::vector<uint32_t> triangles(triangle_count);
	if (!CaptureTexture(capture, "bvh-index-triangles-before.bin",
	                    MemoryRange {AddOffset(index_base, triangle_start), triangle_count * sizeof(uint32_t)},
	                    earlier, true, triangles.data())) {
		return;
	}

	VisibilityWindows windows(capture, earlier, true, 768u * 1024u);
	std::map<uint32_t, std::optional<std::array<uint32_t, 2>>> clusters;
	std::set<uint64_t> vertex_offsets;
	size_t skipped_triangles = 0;
	size_t outside_vertex_aperture = 0;
	for (const auto triangle: triangles) {
		const auto cluster = triangle >> 21u;
		if (cluster >= cluster_count) {
			++skipped_triangles;
			continue;
		}
		auto [entry, inserted] = clusters.try_emplace(cluster);
		if (inserted) {
			std::array<uint32_t, 2> control {};
			if (windows.Read(cluster, "bvh index cluster",
			                 {AddOffset(index_base, 12u + 16u * uint64_t {cluster}), sizeof(control)},
			                 control.data())) {
				entry->second = control;
			}
		}
		if (!entry->second) {
			++skipped_triangles;
			continue;
		}
		const auto [counts, offsets] = *entry->second;
		const auto first = (offsets & 0xffffu) | ((counts << 2u) & 0x10000u);
		for (const auto shift: {0u, 7u, 14u}) {
			const auto selector = (triangle >> shift) & 0x7fu;
			const auto offset = vertex_start + 2u * uint64_t {first + selector};
			// The callee masks bit 31 and rounds down before its full DWORD read.
			if (offset < 0x80000000ull) {
				vertex_offsets.insert(offset);
			} else {
				++outside_vertex_aperture;
			}
		}
	}

	std::set<uint32_t> packed_indices;
	size_t missing_vertices = 0;
	for (auto vertex = vertex_offsets.begin(); vertex != vertex_offsets.end();) {
		const auto word_base = *vertex & ~uint64_t {3};
		auto word_end = word_base + 4u;
		auto end = std::next(vertex);
		while (end != vertex_offsets.end() && (*end & ~uint64_t {3}) <= word_end) {
			word_end = (*end & ~uint64_t {3}) + 4u;
			++end;
		}
		std::vector<uint32_t> words((word_end - word_base) / sizeof(uint32_t));
		if (windows.Read(0u, "bvh vertex indices",
		                 {AddOffset(index_base, word_base), word_end - word_base}, words.data())) {
			for (auto index = vertex; index != end; ++index) {
				const auto word = words[(*index - word_base) / sizeof(uint32_t)];
				packed_indices.insert((word >> ((*index & 2u) * 8u)) & 0xffffu);
			}
		} else {
			missing_vertices += std::distance(vertex, end);
		}
		vertex = end;
	}

	size_t missing_positions = 0;
	for (auto vertex = packed_indices.begin(); vertex != packed_indices.end();) {
		auto end = std::next(vertex);
		while (end != packed_indices.end() && *end == *std::prev(end) + 1u) {
			++end;
		}
		const auto count = static_cast<uint64_t>(*std::prev(end) - *vertex) + 1u;
		const MemoryRange range {AddOffset(packed_base, 0x80u + 8u * uint64_t {*vertex}), 8u * count};
		if (!windows.Read(0u, "bvh packed positions", range)) {
			missing_positions += count;
		}
		vertex = end;
	}
	windows.Save("bvh-mesh-windows-before.bin");
	log.Printf("B87F captured %u triangle words, examined %zu clusters and %zu packed indices; "
	           "%zu skipped triangles, %zu indices outside the aperture, %zu unavailable vertex indices, "
	           "%zu unavailable positions.\n",
	           triangle_count, clusters.size(), packed_indices.size(), skipped_triangles,
	           outside_vertex_aperture, missing_vertices, missing_positions);
}

std::optional<MemoryRange> MatchAceBvhMorton(const NeoQueue::DirectCompute& dispatch,
                                            const NeoQueue::DirectCompute& bounds,
                                            const NeoQueue::WriteData& metadata, uint32_t first) {
	const auto& user = dispatch.user_sgprs;
	const auto count = user[13].value_or(0u);
	constexpr uint32_t RecordBytes = 16u;
	if (!dispatch.program_guest_va || dispatch.rsrc1 != 0x402c0288u || dispatch.rsrc2 != 0x9cu ||
	    dispatch.rsrc3 != 0u || dispatch.launch.initiator != 0x41u ||
	    dispatch.launch.counts != bounds.launch.counts || dispatch.thread_registers != bounds.thread_registers ||
	    std::ranges::any_of(dispatch.start, [](auto value) { return value.value_or(0u) != 0u; }) ||
	    !std::ranges::equal(std::span(user).first<8>(), std::span(bounds.user_sgprs).subspan<4, 8>()) ||
	    !user[8] || !user[9] || *user[9] > 0xffffu ||
	    NeoPm4::DecodeAddress(*user[8], *user[9]) != metadata.destination ||
	    user[10] != 64u || user[11] != bounds.user_sgprs[12] || user[12] != first ||
	    count == 0u || user[13] != bounds.user_sgprs[14] || metadata.words.size() != AceBvhMetadataWords ||
	    uint64_t {first} + count > metadata.words[0x80u / 4u] || metadata.words[0xacu / 4u] > 0xffffu) {
		return std::nullopt;
	}
	// D53E builds its V# from work+0xa8, a 16-byte stride, and the work count at +0x80.
	const auto base = NeoPm4::DecodeAddress(metadata.words[0xa8u / 4u], metadata.words[0xacu / 4u]);
	const MemoryRange output {AddOffset(base, uint64_t {first} * RecordBytes),
	                          uint64_t {count} * RecordBytes};
	return (output.address & 3u) == 0u && ValidRange(output) ? std::optional {output} : std::nullopt;
}

void CaptureAceBvhMorton(const std::filesystem::path& folder,
                        const NeoQueue::OrderedOperation& first_bounds,
                        std::span<const NeoQueue::OrderedOperation> following,
                        const NeoQueue::OrderedOperation& work_upload,
                        std::span<const PriorWrite> earlier) {
	constexpr size_t MortonDwords = 280u;
	constexpr uint64_t MortonHash = 0xd53e1aa139f3cbe3ull;
	const auto& bounds = std::get<NeoQueue::DirectCompute>(first_bounds.value);
	const auto& metadata = std::get<NeoQueue::WriteData>(work_upload.value);
	const MemoryRange work {metadata.destination, metadata.Bytes()};
	const auto capacity = metadata.words[0x80u / 4u];
	uint32_t first = 0;
	for (const auto& operation: std::span(&work_upload + 1, &first_bounds)) {
		const auto* prior = std::get_if<NeoQueue::DirectCompute>(&operation.value);
		const auto range = prior && prior->program_guest_va == bounds.program_guest_va ? MatchAceBvhBuild(*prior)
		                                                                              : std::nullopt;
		if (range && range->address == work.address) {
			const auto count = *prior->user_sgprs[14];
			if (count > capacity - first) {
				return;
			}
			first += count;
		}
	}
	std::vector<PriorWrite> writes(earlier.begin(), earlier.end());
	writes.push_back({{work.address, AceBvhBoundsBytes}, first_bounds.location});
	size_t index = 0;
	for (; index < following.size(); ++index) {
		const auto& operation = following[index];
		if (const auto* write = std::get_if<NeoQueue::WriteData>(&operation.value)) {
			const PriorWrite pending {{write->destination, write->Bytes()}, operation.location};
			if (HasPriorVolumeWrite(work, std::span(&pending, 1u))) {
				return;
			}
			writes.push_back(pending);
			continue;
		}
		const auto* dispatch = std::get_if<NeoQueue::DirectCompute>(&operation.value);
		if (!dispatch || dispatch->program_guest_va != bounds.program_guest_va) {
			break;
		}
		const auto range = MatchAceBvhBuild(*dispatch);
		if (!range) {
			return;
		}
		writes.push_back({{range->address, AceBvhBoundsBytes}, operation.location});
	}
	if (following.size() - index < 3u) {
		return;
	}
	const auto sequence = following.subspan(index);
	const auto* event = std::get_if<NeoQueue::Barrier>(&sequence[0].value);
	const auto* acquire = std::get_if<NeoQueue::Barrier>(&sequence[1].value);
	const auto* first_morton = std::get_if<NeoQueue::DirectCompute>(&sequence[2].value);
	if (!event || event->kind != NeoQueue::BarrierKind::Event || event->control != 0x407u ||
	    event->actions != 0u || event->address != 0u || event->size != 0u ||
	    !acquire || acquire->kind != NeoQueue::BarrierKind::AcquireMemory || acquire->control != 0u ||
	    acquire->actions != 0x380u || acquire->address != 0u || acquire->size != 0u ||
	    !first_morton || !first_morton->program_guest_va ||
	    HasPriorVolumeWrite({*first_morton->program_guest_va, MortonDwords * sizeof(uint32_t)}, writes)) {
		return;
	}
	const auto program = ShaderCopyGuestProgram(*first_morton->program_guest_va, MortonDwords);
	if (!program || program->type != Prospero::ShaderBinaryType::kCs || program->scratch_size_dwords != 0u ||
	    program->hash != MortonHash || program->words.size() != MortonDwords ||
	    XXH3_64bits(program->words.data(), MortonDwords * sizeof(uint32_t)) != MortonHash) {
		return;
	}

	// Other D53E slices can precede this work record after the shared fence.
	const NeoQueue::DirectCompute* dispatch = nullptr;
	const NeoQueue::OrderedOperation* consumer = nullptr;
	std::optional<MemoryRange> output;
	uint32_t covered = 0;
	for (const auto& operation: sequence.subspan(2u)) {
		const auto* candidate = std::get_if<NeoQueue::DirectCompute>(&operation.value);
		if (!candidate || operation.location.header != 0xc0031500u ||
		    candidate->program_guest_va != first_morton->program_guest_va ||
		    candidate->rsrc1 != first_morton->rsrc1 || candidate->rsrc2 != first_morton->rsrc2 ||
		    candidate->rsrc3 != first_morton->rsrc3 ||
		    candidate->launch.initiator != first_morton->launch.initiator ||
		    candidate->thread_registers != first_morton->thread_registers) {
			return;
		}
		if (VolumeCaptureRoot(*candidate, 8u) == work.address) {
			if (candidate->user_sgprs[12] != covered) {
				return;
			}
			if (covered == first) {
				output = MatchAceBvhMorton(*candidate, bounds, metadata, first);
				dispatch = candidate;
				consumer = &operation;
				break;
			}
			const auto count = candidate->user_sgprs[13].value_or(0u);
			if (count == 0u || count > first - covered) {
				return;
			}
			covered += count;
		}
	}
	if (!output) {
		return;
	}
	size_t budget = 1024u * 1024u + 4096u;
	VolumeBackingFiles unused_backing;
	Capture capture(folder / "d53e-successor", budget, unused_backing);
	if (!capture.IsOpen()) {
		return;
	}
	auto& log = capture.Manifest();
	const auto& location = consumer->location;
	log.Printf("ACE BVH D53E at 0x%" PRIx64 "+DWORD 0x%zx groups %u/%u/%u initiator 0x%08x, "
	           "after acquire 0x%" PRIx64 "+DWORD 0x%zx. Pre-submission diagnostics.\n",
	           location.buffer_guest_va, location.dword_offset, dispatch->launch.counts[0],
	           dispatch->launch.counts[1], dispatch->launch.counts[2], dispatch->launch.initiator,
	           sequence[1].location.buffer_guest_va, sequence[1].location.dword_offset);
	LogComputeRegisters(log, *dispatch);
	log.Printf("Work upload 0x%" PRIx64 "+DWORD 0x%zx. B87F retired bounds are unproven.\n",
	           work_upload.location.buffer_guest_va, work_upload.location.dword_offset);
	log.Printf("Matched Morton slice starts at work record %u.\n", first);
	capture.Save("CS_d53e1aa139f3cbe3.bin", *dispatch->program_guest_va, std::as_bytes(std::span(program->words)));
	capture.Save("d53e-work-inline-write.bin", work.address, std::as_bytes(std::span(metadata.words)));
	CaptureTexture(capture, "d53e-output-before.storage.bin", output, writes, true);
}

struct AceBvhCaptureCandidate {
	const NeoQueue::OrderedOperation* operation;
	const NeoQueue::OrderedOperation* work;
	const NeoQueue::OrderedOperation* header;
	MemoryRange geometry;
	size_t earlier_count;
	uint32_t triangles;
};

std::optional<MemoryRange> MatchAceBvhLeafCapture(const NeoQueue::DirectCompute& dispatch) {
	constexpr std::array<std::optional<uint32_t>, 3> Threads {64u, 1u, 1u};
	const auto& user = dispatch.user_sgprs;
	const auto count = dispatch.launch.counts[0];
	if (!dispatch.program_guest_va || dispatch.rsrc1 != 0x402c0306u || dispatch.rsrc2 != 0xa0u ||
	    dispatch.rsrc3 != 0u || dispatch.launch.initiator != 0x61u || dispatch.thread_registers != Threads ||
	    !std::ranges::all_of(dispatch.start, [](auto value) { return value.value_or(0u) == 0u; }) ||
	    !std::ranges::all_of(std::span(user).first(16u), [](auto value) { return value.has_value(); }) ||
	    count == 0u || count > 16272u || dispatch.launch.counts != std::array {count, 1u, 1u} ||
	    user[12] != user[14] || user[13] != 0u || (*user[15] & 0x40000000u) != 0u) {
		return std::nullopt;
	}
	for (const auto slot: {1u, 3u, 5u, 7u, 9u, 11u}) {
		if (*user[slot] > 0xffffu) {
			return std::nullopt;
		}
	}
	const MemoryRange work {VolumeCaptureRoot(dispatch, 0u), AceBvhMetadataWords * sizeof(uint32_t)};
	return ValidRange(work) && (work.address & 3u) == 0u ? std::optional {work} : std::nullopt;
}

bool CaptureAceBvhLeaf(const std::filesystem::path& folder, const NeoQueue::OrderedOperation& operation,
                       const NeoQueue::OrderedOperation& upload, std::span<const PriorWrite> earlier,
                       bool c91b_prefix) {
	constexpr uint64_t Hash = 0xa2c2ef490b824ac3ull;
	constexpr size_t Dwords = 160u;
	const auto& dispatch = std::get<NeoQueue::DirectCompute>(operation.value);
	const auto& meta = std::get<NeoQueue::WriteData>(upload.value);
	const auto& user = dispatch.user_sgprs;
	const auto count = dispatch.launch.counts[0];
	const auto first = *user[12];
	const auto mode = *user[15];
	const auto object = mode & 0x3fffffffu;
	if (operation.location.header != 0xc0031500u ||
	    operation.location.buffer_guest_va != upload.location.buffer_guest_va ||
	    meta.control != 0x00100200u || meta.words.size() != AceBvhMetadataWords ||
	    HasPriorVolumeWrite({*dispatch.program_guest_va, Dwords * sizeof(uint32_t)}, earlier)) {
		return false;
	}
	const auto words = std::span(meta.words);
	const auto leaves = words[0x80u / 4u];
	if (leaves < 2u || leaves > 41615u || uint64_t {first} + count > leaves ||
	    words[0x84u / 4u] != leaves || words[0x7cu / 4u] != leaves - 1u) {
		return false;
	}
	const auto geometry_view = VisibilityDescriptor(words, 0xb0u);
	const auto position_view = VisibilityDescriptor(words, 0xc0u);
	const auto object_view = VisibilityDescriptor(words, 0xe0u);
	if (geometry_view.Type() != 0u || geometry_view.fields[3] != 0x5204u ||
	    geometry_view.NumRecords() > 18u || object >= geometry_view.NumRecords() ||
	    geometry_view.Stride() != AceBvhGeometryBytes ||
	    position_view.NumRecords() != leaves || position_view.Stride() != 64u || position_view.fields[3] != 0x5204u ||
	    object_view.NumRecords() != leaves || object_view.Stride() != 4u || object_view.fields[3] != 0x5204u) {
		return false;
	}
	const auto geometry = VisibilityRecords(geometry_view, object, 1u, AceBvhGeometryBytes);
	const auto positions = VisibilityRecords(position_view, first, count, 64u);
	const auto ids = VisibilityRecords(object_view, first, count, 4u);
	if (!ValidRange(geometry) || !ValidRange(positions) || !ValidRange(ids) ||
	    VolumeCaptureRoot(dispatch, 10u) != geometry.address ||
	    VolumeCaptureRoot(dispatch, 4u) != AddOffset(geometry.address, 8u) ||
	    VolumeCaptureRoot(dispatch, 8u) != AddOffset(geometry.address, 16u)) {
		return false;
	}
	const auto code = ShaderCopyGuestProgram(*dispatch.program_guest_va, Dwords);
	if (!code || code->type != Prospero::ShaderBinaryType::kCs || code->hash != Hash ||
	    code->words.size() != Dwords || code->scratch_size_dwords != 0u ||
	    XXH3_64bits(code->words.data(), Dwords * sizeof(uint32_t)) != Hash) {
		return false;
	}
	size_t budget = 1024u * 1024u;
	VolumeBackingFiles unused_backing;
	Capture capture(folder, budget, unused_backing);
	if (!capture.IsOpen()) {
		return false;
	}
	auto& log = capture.Manifest();
	log.Printf("ACE BVH A2C2 at 0x%" PRIx64 "+DWORD 0x%zx. CPU-visible pre-submission data. "
	           "Inline work upload at +DWORD 0x%zx. Ordered producer retirement is unverified.\n",
	           operation.location.buffer_guest_va, operation.location.dword_offset, upload.location.dword_offset);
	LogComputeRegisters(log, dispatch);
	capture.Save("CS_a2c2ef490b824ac3.bin", *dispatch.program_guest_va, std::as_bytes(std::span(code->words)));
	capture.Save("a2c2-work-inline-write.bin", meta.destination, std::as_bytes(words));
	log.Printf("C0 preimage VA 0x%" PRIx64 " bytes %" PRIu64 " and E0 preimage VA 0x%" PRIx64
	           " bytes %" PRIu64 " need ordered snapshots. C0 writes row+0..35 and row+60..63.\n",
	           positions.address, positions.bytes, ids.address, ids.bytes);
	if ((mode & 0x80000000u) != 0u) {
		const auto remap = NeoPm4::DecodeAddress(words[0x40u / 4u], words[0x44u / 4u]);
		const auto link = NeoPm4::DecodeAddress(words[0xa0u / 4u], words[0xa4u / 4u]);
		log.Printf("F961 remap VA 0x%" PRIx64 " bytes %u and triggered A0 links "
		           "in pool VA 0x%" PRIx64 " bytes %u need ordered snapshots.\n",
		           AddOffset(remap, uint64_t {first} * 4u), count * 4u, link, leaves * 8u);
	}
	std::array<uint32_t, AceBvhGeometryBytes / sizeof(uint32_t)> row {};
	std::array<std::byte, AceBvhIndexCodeBytes> index {};
	std::array<std::byte, AceBvhPositionCodeBytes> vertex {};
	const bool have_geometry =
	    CaptureTexture(capture, "a2c2-geometry-row-before.bin", geometry, earlier, true, row.data());
	const bool have_index = CaptureTexture(capture, "a2c2-index-callable-before.bin",
	    MemoryRange {VolumeCaptureRoot(dispatch, 2u), index.size()}, earlier, true, index.data());
	const bool have_vertex = CaptureTexture(capture, "a2c2-vertex-callable-before.bin",
	    MemoryRange {VolumeCaptureRoot(dispatch, 6u), vertex.size()}, earlier, true, vertex.data());
	const auto index_hash = have_index ? XXH3_64bits(index.data(), index.size()) : 0u;
	const auto vertex_hash = have_vertex ? XXH3_64bits(vertex.data(), vertex.size()) : 0u;
	if (have_geometry && (index_hash == 0x2bc3d7e763aa7977ull || index_hash == 0x05b634f9f634e476ull) &&
	    vertex_hash == 0x3cb72988c872c290ull) {
		CaptureAceBvhMesh(capture, row, count, earlier, c91b_prefix);
	}
	return true;
}

std::optional<MemoryRange> MatchAceBvhNodeBoundsCapture(const NeoQueue::DirectCompute& dispatch) {
	constexpr std::array<std::optional<uint32_t>, 3> Threads {64u, 1u, 1u};
	constexpr std::array<std::optional<uint32_t>, 13> UserTail {
	    0u, 0x40000u, 0u, 0x5204u, 0u, 0x180000u, 0u, 0x5204u, 0u, 0x80000u, 0u, 0x5204u, 0u};
	const auto count = dispatch.launch.counts[0];
	if (!dispatch.program_guest_va || dispatch.launch.counts != std::array {count, 1u, 1u} ||
	    count < 2u || count > 41615u || dispatch.launch.initiator != 0x61u || dispatch.rsrc1 != 0x402c0144u ||
	    dispatch.rsrc2 != 0x9eu || dispatch.rsrc3 != 0u || dispatch.thread_registers != Threads ||
	    !dispatch.user_sgprs[0] || !dispatch.user_sgprs[1] || *dispatch.user_sgprs[1] > 0xffffu ||
	    !std::ranges::equal(std::span(dispatch.user_sgprs).subspan<2, UserTail.size()>(), UserTail) ||
	    !std::ranges::all_of(dispatch.start, [](auto value) { return value.value_or(0u) == 0u; })) {
		return std::nullopt;
	}
	const MemoryRange work {VolumeCaptureRoot(dispatch, 0u), AceBvhMetadataWords * sizeof(uint32_t)};
	return ValidRange(work) && (work.address & 7u) == 0u ? std::optional {work} : std::nullopt;
}

bool CaptureAceBvhNodeBounds(const std::filesystem::path& folder, const NeoQueue::OrderedOperation& operation,
                             const NeoQueue::OrderedOperation& upload, std::span<const PriorWrite> earlier) {
	constexpr uint64_t Hash = 0x6b9b828b7839bce1ull;
	constexpr size_t Dwords = 320u;
	const auto& dispatch = std::get<NeoQueue::DirectCompute>(operation.value);
	const auto& meta = std::get<NeoQueue::WriteData>(upload.value);
	const auto count = dispatch.launch.counts[0];
	const auto internal = count - 1u;
	if (operation.location.header != 0xc0031500u ||
	    operation.location.buffer_guest_va != upload.location.buffer_guest_va ||
	    meta.control != 0x00100200u || meta.words.size() != AceBvhMetadataWords ||
	    HasPriorVolumeWrite({*dispatch.program_guest_va, Dwords * sizeof(uint32_t)}, earlier)) {
		return false;
	}
	const auto words = std::span(meta.words);
	const auto address = [&](size_t offset) {
		const auto high = words[offset / 4u + 1u];
		return high <= 0xffffu ? NeoPm4::DecodeAddress(words[offset / 4u], high) : uint64_t {0u};
	};
	const auto positions = VisibilityDescriptor(words, 0xc0u);
	if (words[0x78u / 4u] != 16u * (count + 2u) || words[0x7cu / 4u] != internal ||
	    words[0x80u / 4u] != count || words[0x84u / 4u] != count || positions.Type() != 0u ||
	    positions.Stride() != 64u || positions.NumRecords() != count || positions.fields[3] != 0x5204u) {
		return false;
	}
	const auto root = address(0x18u);
	const std::array ranges {
	    MemoryRange {meta.destination, meta.Bytes()},
	    MemoryRange {address(0x50u), 12u * internal},
	    MemoryRange {address(0x58u), 64u * internal},
	    MemoryRange {address(0x60u), 4u * (count + internal)},
	    MemoryRange {address(0xa0u), 8u * count},
	    VisibilityRecords(positions, 0u, count, 64u),
	    MemoryRange {root ? AddOffset(root, 0x98u) : 0u, 24u},
	};
	for (size_t i = 0; i < ranges.size(); ++i) {
		const auto& range = ranges[i];
		if (!ValidRange(range) || std::ranges::any_of(std::span(ranges).first(i), [&](const auto& other) {
			    return range.address < other.address + other.bytes && other.address < range.address + range.bytes;
		    })) {
			return false;
		}
	}
	const auto code = ShaderCopyGuestProgram(*dispatch.program_guest_va, Dwords);
	if (!code || code->type != Prospero::ShaderBinaryType::kCs || code->hash != Hash ||
	    code->words.size() != Dwords || code->scratch_size_dwords != 0u ||
	    XXH3_64bits(code->words.data(), Dwords * sizeof(uint32_t)) != Hash) {
		return false;
	}
	size_t budget = 4096u;
	VolumeBackingFiles unused_backing;
	Capture capture(folder, budget, unused_backing);
	if (!capture.IsOpen()) {
		return false;
	}
	auto& log = capture.Manifest();
	log.Printf("ACE BVH 6B9B at 0x%" PRIx64 "+DWORD 0x%zx uses inline work upload +DWORD 0x%zx. "
	           "Ordered producer retirement is unverified.\n",
	           operation.location.buffer_guest_va, operation.location.dword_offset, upload.location.dword_offset);
	LogComputeRegisters(log, dispatch);
	capture.Save("CS_6b9b828b7839bce1.bin", *dispatch.program_guest_va, std::as_bytes(std::span(code->words)));
	capture.Save("6b9b-work-inline-write.bin", meta.destination, std::as_bytes(words));
	constexpr std::array labels {"work header after B87F", "F961 children and mutable arrival words",
	    "mutable 64-byte internal nodes", "F961 parent table and root sentinel", "A2C2 sorted leaf links",
	    "A2C2 triangle position rows", "root bounds output"};
	for (size_t i = 0; i < ranges.size(); ++i) {
		const auto& range = ranges[i];
		log.Printf("%s VA 0x%" PRIx64 " bytes %" PRIu64 " deferred until ordered compute retirement.\n",
		           labels[i], range.address, range.bytes);
	}
	return true;
}

void CaptureAceBvhCandidate(const std::filesystem::path& folder, const AceBvhCaptureCandidate& candidate,
                            std::span<const NeoQueue::OrderedOperation> following,
                            std::span<const PriorWrite> earlier, bool c91b_prefix) {
	const auto& location = candidate.operation->location;
	const auto* dispatch = &std::get<NeoQueue::DirectCompute>(candidate.operation->value);
	size_t budget = 1024u * 1024u;
	VolumeBackingFiles unused_backing;
	const auto builder_folder =
	    folder / fmt::format("{:012x}-{:04x}", location.buffer_guest_va, location.dword_offset);
	Capture capture(builder_folder, budget, unused_backing);
	if (!capture.IsOpen()) {
		return;
	}
	auto& log = capture.Manifest();
	log.Printf("ACE BVH candidate at 0x%" PRIx64 "+DWORD 0x%zx groups %u/%u/%u initiator 0x%08x. "
	           "Pre-submission diagnostics; this queue was not executed by the capture.\n",
	           location.buffer_guest_va, location.dword_offset, dispatch->launch.counts[0],
	           dispatch->launch.counts[1], dispatch->launch.counts[2], dispatch->launch.initiator);
	const auto builder = CaptureComputeProgram(capture, *dispatch);
	if (!builder || !IsAceBvhCaller(*builder)) {
		log.Printf("Candidate has no checked B87F caller snapshot\n");
		return;
	}

	const auto& metadata = std::get<NeoQueue::WriteData>(candidate.work->value);
	const auto& header = std::get<NeoQueue::WriteData>(candidate.header->value);
	log.Printf("Planned work upload at 0x%" PRIx64 "+DWORD 0x%zx, header at 0x%" PRIx64 "+DWORD 0x%zx. "
	           "Saved upload payloads are from PM4 and retirement remains unverified.\n",
	           candidate.work->location.buffer_guest_va, candidate.work->location.dword_offset,
	           candidate.header->location.buffer_guest_va, candidate.header->location.dword_offset);
	capture.Save("bvh-work-inline-write.bin", metadata.destination, std::as_bytes(std::span(metadata.words)));
	capture.Save("bvh-header-inline-write.bin", header.destination, std::as_bytes(std::span(header.words)));
	CaptureAceBvhMorton(builder_folder, *candidate.operation, following, *candidate.work, earlier);
	std::array<uint32_t, MaxAceBvhGeometryRecords * AceBvhGeometryBytes / sizeof(uint32_t)> geometry_words {};
	const bool have_geometry =
	    CaptureTexture(capture, "bvh-geometry-record-before.bin", candidate.geometry, earlier, true, geometry_words.data());
	// B87F calls these two guest code addresses via s_swappc_b64. Their
	// measured spacing bounds diagnostic prefixes and does not prove a return.
	constexpr uint64_t CallableSpacing = 0x800u;
	constexpr uint64_t ShortPrefix = 0x80u;
	const auto first_callable = VolumeCaptureRoot(*dispatch, 4u);
	const auto second_callable = VolumeCaptureRoot(*dispatch, 8u);
	const auto distance = second_callable > first_callable ? second_callable - first_callable : 0u;
	const auto code_bytes = distance == CallableSpacing || distance == CallableSpacing / 2u ? distance : ShortPrefix;
	std::array<uint64_t, 2> callable_hashes {};
	for (const auto slot: {4u, 8u}) {
		const auto name = fmt::format("bvh-callable-s{}-before.prefix.bin", slot);
		const auto address = VolumeCaptureRoot(*dispatch, slot);
		std::array<std::byte, CallableSpacing> code {};
		if (CaptureTexture(capture, name.c_str(), MemoryRange {address, code_bytes}, earlier, true, code.data())) {
			const auto measured = slot == 4u ? AceBvhIndexCodeBytes : AceBvhPositionCodeBytes;
			if (code_bytes >= measured) {
				callable_hashes[slot == 4u ? 0u : 1u] = XXH3_64bits(code.data(), measured);
			}
		} else if (code_bytes > ShortPrefix) {
			CaptureTexture(capture, name.c_str(), MemoryRange {address, ShortPrefix}, earlier, true);
		}
	}
	// Both original index callables differ in winding order and reach the
	// same storage. Any other code remains a prefix-only diagnostic.
	const bool index_known = callable_hashes[0] == 0x2bc3d7e763aa7977ull ||
	                         callable_hashes[0] == 0x05b634f9f634e476ull;
	if (have_geometry && index_known && callable_hashes[1] == 0x3cb72988c872c290ull) {
		const auto row = *dispatch->user_sgprs[12];
		constexpr auto RowWords = AceBvhGeometryBytes / sizeof(uint32_t);
		CaptureAceBvhMesh(capture, std::span(geometry_words).subspan(row * RowWords, RowWords),
		                  *dispatch->user_sgprs[14], earlier, c91b_prefix);
	} else {
		log.Printf("B87F mesh capture needs the measured complete index and position callables\n");
	}
}

void CaptureAceBvhBuilds(const NeoQueue::Plan& plan, const std::filesystem::path& folder) {
	// Empty dispatches can fill the regular detail budget. The bounded scan also covers
	// the later D53E band in the same captured parent.
	constexpr size_t MaxOperations = 4096u;
	const auto operations = std::span(plan.operations).first(std::min(MaxOperations, plan.operations.size()));
	const auto first = std::ranges::find_if(operations, [](const auto& operation) {
		return std::holds_alternative<NeoQueue::DirectCompute>(operation.value) ||
		       std::holds_alternative<NeoQueue::IndirectCompute>(operation.value);
	});
	if (first == operations.end()) {
		return;
	}
	const auto* initial = std::get_if<NeoQueue::DirectCompute>(&first->value);
	if (!initial || !initial->program_guest_va ||
	    (initial->rsrc1 != 0x402c0187u && initial->rsrc1 != 0x402c0040u)) {
		return;
	}
	const auto program = ShaderCopyGuestProgram(*initial->program_guest_va, 16u * 1024u);
	if (!program || (!MatchC91bCapture(*program, *initial) && !MatchAceBvhEmptyPrefix(*program, *initial))) {
		return;
	}
	const bool c91b_prefix = MatchC91bCapture(*program, *initial);

	std::vector<PriorWrite> earlier;
	std::vector<const NeoQueue::OrderedOperation*> inline_writes;
	const auto inline_writer = [&](MemoryRange range, bool work) -> const NeoQueue::OrderedOperation* {
		const auto found = std::find_if(earlier.rbegin(), earlier.rend(), [&](const PriorWrite& entry) {
			// Previously identified B87F launches update only the first six bounds of
			// this work record. Its remaining inline controls still identify geometry.
			if (work && entry.location.Opcode() == 0x15u && entry.range.address == range.address &&
			    entry.range.bytes == AceBvhBoundsBytes) {
				return false;
			}
			return ValidRange(entry.range) && range.address < entry.range.address + entry.range.bytes &&
			       entry.range.address < range.address + range.bytes;
		});
		if (found == earlier.rend() || found->range.address != range.address || found->range.bytes != range.bytes) {
			return nullptr;
		}
		const auto writer = std::find_if(inline_writes.rbegin(), inline_writes.rend(), [&](const auto* entry) {
			return entry->location.buffer_guest_va == found->location.buffer_guest_va &&
			       entry->location.dword_offset == found->location.dword_offset;
		});
		return writer == inline_writes.rend() ? nullptr : *writer;
	};

	std::map<uint64_t, bool> callers;
	std::optional<AceBvhCaptureCandidate> first_builder;
	std::optional<AceBvhCaptureCandidate> largest;
	std::array<bool, 2> leaf_captured {};
	std::array<uint32_t, 2> large_leaf_captures {};
	const NeoQueue::OrderedOperation* remapped_leaf_upload = nullptr;
	bool node_bounds_captured = false;
	for (const auto& operation: operations) {
		if (const auto* write = std::get_if<NeoQueue::WriteData>(&operation.value)) {
			inline_writes.push_back(&operation);
			earlier.push_back({{write->destination, write->Bytes()}, operation.location});
			continue;
		}
		if (const auto* copy = std::get_if<NeoQueue::DmaCopy>(&operation.value)) {
			earlier.push_back({{copy->destination, copy->bytes}, operation.location});
			continue;
		}
		if (const auto* release = std::get_if<NeoQueue::Release>(&operation.value)) {
			if (release->data != NeoQueue::ReleaseData::None) {
				const auto bytes = release->data == NeoQueue::ReleaseData::Immediate32 ? 4u : 8u;
				earlier.push_back({{release->barrier.address, bytes}, operation.location});
			}
			continue;
		}
		const auto* dispatch = std::get_if<NeoQueue::DirectCompute>(&operation.value);
		if (const auto leaf = dispatch ? MatchAceBvhLeafCapture(*dispatch) : std::nullopt) {
			const auto mode = *dispatch->user_sgprs[15] >> 31u;
			if (!leaf_captured[mode]) {
				if (const auto* upload = inline_writer(*leaf, true)) {
					const auto name = mode == 0u ? "ace-bvh-a2c2-direct" : "ace-bvh-a2c2-remapped";
					leaf_captured[mode] = CaptureAceBvhLeaf(folder / name, operation, *upload, earlier, c91b_prefix);
					if (mode == 1u && leaf_captured[mode]) {
						remapped_leaf_upload = upload;
					}
				}
			}
			if (dispatch->launch.counts[0] > 10870u && large_leaf_captures[mode] < 2u) {
				if (const auto* upload = inline_writer(*leaf, true)) {
					const auto name = fmt::format("ace-bvh-a2c2-large-{}-{:04x}", mode,
					                              operation.location.dword_offset);
					large_leaf_captures[mode] += CaptureAceBvhLeaf(folder / name, operation, *upload, earlier,
					                                               c91b_prefix);
				}
			}
		}
		if (dispatch && remapped_leaf_upload && !node_bounds_captured) {
			if (const auto work = MatchAceBvhNodeBoundsCapture(*dispatch);
			    work && inline_writer(*work, true) == remapped_leaf_upload) {
				const auto prior = std::span(operations).first(static_cast<size_t>(&operation - operations.data()));
				if (prior.size() >= 2u) {
					const auto fence = prior.last<2>();
					const auto* event = std::get_if<NeoQueue::Barrier>(&fence[0].value);
					const auto* acquire = std::get_if<NeoQueue::Barrier>(&fence[1].value);
					if (event && acquire && fence[0].location.buffer_guest_va == operation.location.buffer_guest_va &&
					    fence[1].location.buffer_guest_va == operation.location.buffer_guest_va &&
					    fence[0].location.header == 0xc0004600u && event->kind == NeoQueue::BarrierKind::Event &&
					    event->control == 0x407u && event->actions == 0u && event->address == 0u && event->size == 0u &&
					    fence[1].location.header == 0xc0065800u && acquire->kind == NeoQueue::BarrierKind::AcquireMemory &&
					    acquire->control == 0u && acquire->actions == 0x300u && acquire->address == 0u && acquire->size == 0u) {
						node_bounds_captured = CaptureAceBvhNodeBounds(
						    folder / "ace-bvh-6b9b-node-bounds", operation, *remapped_leaf_upload, earlier);
					}
				}
			}
		}
		const auto work = dispatch ? MatchAceBvhBuild(*dispatch) : std::nullopt;
		if (!work || HasPriorVolumeWrite({*dispatch->program_guest_va, AceBvhCallerWords * sizeof(uint32_t)}, earlier)) {
			continue;
		}
		auto [caller, inserted] = callers.try_emplace(*dispatch->program_guest_va, false);
		if (inserted) {
			const auto shader = ShaderCopyGuestProgram(caller->first, AceBvhCallerWords);
			caller->second = shader && IsAceBvhCaller(*shader);
		}
		if (!caller->second) {
			continue;
		}
		const auto earlier_count = earlier.size();
		const auto* work_op = inline_writer(*work, true);
		earlier.push_back({{work->address, AceBvhBoundsBytes}, operation.location});
		const auto triangles = *dispatch->user_sgprs[14];
		if (triangles > MaxAceBvhCaptureTriangles || (largest && triangles <= largest->triangles)) {
			continue;
		}
		const auto* metadata = work_op ? std::get_if<NeoQueue::WriteData>(&work_op->value) : nullptr;
		const auto geometry = metadata ? MatchAceBvhGeometry(*dispatch, *metadata) : std::nullopt;
		if (!geometry || work_op->location.buffer_guest_va != operation.location.buffer_guest_va) {
			continue;
		}
		const MemoryRange header {NeoPm4::DecodeAddress(metadata->words[6], metadata->words[7]), 0x100u};
		const auto* header_op = ValidRange(header) ? inline_writer(header, false) : nullptr;
		const auto* header_write = header_op ? std::get_if<NeoQueue::WriteData>(&header_op->value) : nullptr;
		if (!header_write || header_op >= work_op ||
		    header_op->location.buffer_guest_va != work_op->location.buffer_guest_va ||
		    header_write->control != 0x00000200u ||
		    header_write->words.size() != header.bytes / sizeof(uint32_t) ||
		    header_write->words[0] != 0x5f525350u || header_write->words[1] != 0x4c485642u ||
		    header_write->words[0x68u / 4u] != metadata->words[0x80u / 4u] ||
		    header_write->words[0x6cu / 4u] != geometry->bytes / AceBvhGeometryBytes) {
			continue;
		}
		largest = AceBvhCaptureCandidate {&operation, work_op, header_op, *geometry, earlier_count, triangles};
		if (!first_builder) {
			first_builder = largest;
		}
	}

	const auto capture = [&](const char* name, const AceBvhCaptureCandidate& candidate) {
		const auto index = static_cast<size_t>(candidate.operation - operations.data());
		CaptureAceBvhCandidate(folder / name, candidate, operations.subspan(index + 1u),
		                       std::span(earlier).first(candidate.earlier_count), c91b_prefix);
	};
	if (first_builder) {
		capture("ace-bvh-first", *first_builder);
		if (largest->operation != first_builder->operation) {
			capture("ace-bvh-largest", *largest);
		}
	}
}

enum class PostWorldOperation { Sky, Downsample };

std::optional<PostWorldOperation> MatchPostWorldCapture(const GuestShaderProgram& program,
                                                        const NeoQueue::DirectCompute& dispatch) {
	constexpr std::array<std::optional<uint32_t>, 3> Threads {8u, 8u, 1u};
	if (program.type != Prospero::ShaderBinaryType::kCs || program.scratch_size_dwords != 0u ||
	    dispatch.launch.initiator != 0x41u || dispatch.rsrc2 != 0x988u || dispatch.rsrc3 != 0u ||
	    dispatch.thread_registers != Threads ||
	    std::ranges::any_of(dispatch.start, [](auto start) { return start.value_or(0u) != 0u; })) {
		return std::nullopt;
	}
	if (program.hash == 0x66adf1d6caa2c27bull && program.words.size() == 792u &&
	    dispatch.rsrc1 == 0x402c0189u && dispatch.launch.counts == std::array {320u, 180u, 1u}) {
		return PostWorldOperation::Sky;
	}
	if (program.hash == 0x40d6dd3a8e052e56ull && program.words.size() == 140u &&
	    dispatch.rsrc1 == 0x402c0145u && dispatch.launch.counts == std::array {160u, 90u, 1u}) {
		return PostWorldOperation::Downsample;
	}
	return std::nullopt;
}

struct PostWorldImageCapture {
	const char* role;
	uint32_t offset;
	bool shared;
	bool writable;
	bool needs_producer;
	uint64_t bytes;
	std::array<uint32_t, 5> controls;
};

constexpr std::array SkyImages {
    PostWorldImageCapture {"depth", 0xf0u, false, false, true, 0xf00000u,
                           {0xc1600000u, 0x0167c27fu, 0x91800204u, 0u, 0x00700000u}},
    PostWorldImageCapture {"low-resolution-0", 0x90u, false, false, true, 0x15000u,
                           {0xc8400000u, 0x001ac02fu, 0x901003acu, 0u, 0x00700000u}},
    PostWorldImageCapture {"low-resolution-1", 0xb0u, false, false, true, 0x15000u,
                           {0xc8400000u, 0x001ac02fu, 0x901003acu, 0u, 0x00700000u}},
    PostWorldImageCapture {"bc3", 0x50u, false, false, false, 0x156000u,
                           {0xcad00000u, 0x00ffc0ffu, 0x905a0facu, 0u, 0x007000a0u}},
    PostWorldImageCapture {"bc1", 0x10u, false, false, false, 0x2ab000u,
                           {0xca900000u, 0x01ffc1ffu, 0x905b0facu, 0u, 0x007000b0u}},
    PostWorldImageCapture {"hdr", 0x110u, false, true, true, 0x1cc0000u,
                           {0xc4700000u, 0x0167c27fu, 0x91b00facu, 0u, 0x00700000u}},
};
constexpr std::array DownsampleImages {
    PostWorldImageCapture {"exposure", 0x960u, true, false, true, 0x100u,
                           {0x04d00000u, 0u, 0x90000facu, 0u, 0x00700000u}},
    PostWorldImageCapture {"hdr", 0x10u, false, false, true, 0x1cc0000u,
                           {0xc4700000u, 0x0167c27fu, 0x91b00facu, 0u, 0x00700000u}},
    PostWorldImageCapture {"half-rgb", 0x30u, false, true, false, 0x384000u,
                           {0xc2400000u, 0x00b3c13fu, 0x901003acu, 0u, 0x00700000u}},
};

bool MatchesPostWorldTexture(const ShaderTextureResource& view, const PostWorldImageCapture& profile) {
	const bool compressed_depth = view.TileMode() == Prospero::TileMode::kDepth;
	return (view.fields[1] & 0xffffff00u) == profile.controls[0] &&
	       std::ranges::equal(std::span(view.fields).subspan(2u, 4u),
	                          std::span(profile.controls).subspan(1u)) &&
	       (compressed_depth ? (view.fields[6] & 0x00ffffffu) == 0x00280000u && view.fields[7] != 0u
	                         : view.fields[6] == 0u && view.fields[7] == 0u);
}

std::optional<MemoryRange> PostWorldImageAllocation(const ShaderTextureResource& view,
                                                    const PostWorldImageCapture& profile) {
	if (!MatchesPostWorldTexture(view, profile)) {
		return std::nullopt;
	}
	auto range = PipelineImageAllocation(view, profile.bytes);
	if (view.TileMode() == Prospero::TileMode::kDepth) {
		TileSizeAlign depth {}, stencil {}, htile {};
		if (!TileGetDepthSize(view.Width5() + 1u, view.Height5() + 1u, Prospero::DepthFormat::kZ32F,
		                      Prospero::StencilFormat::kInvalid, true, stencil, htile, depth)) {
			return std::nullopt;
		}
		const MemoryRange allocation {view.Base40(), depth.size};
		range = ValidRange(allocation) && allocation.address % depth.align == 0u
		            ? std::optional {allocation} : std::nullopt;
	}
	return range && range->bytes == profile.bytes ? range : std::nullopt;
}

CapturedWrites CapturePostWorldComposition(Capture& capture, PostWorldOperation operation,
                                           const NeoQueue::DirectCompute& dispatch,
                                           std::span<const PriorWrite> earlier, bool untracked_write,
                                           PostWorldCaptureBudget& budget) {
	auto& log = capture.Manifest();
	const bool sky = operation == PostWorldOperation::Sky;
	const std::string label = sky ? "66ad" : "40d6";
	const auto local = VolumeCaptureRoot(dispatch, 2u);
	const auto shared = VolumeCaptureRoot(dispatch, 0u);
	log.Printf("%s diagnostic only. Producer-owned inputs require a matching retired writer and barrier. "
	           "Pre-submission bytes do not prove dispatch-time state.\n", label.c_str());
	const auto save = [&](const std::string& name, std::optional<MemoryRange> range, void* out = nullptr) {
		const auto file = fmt::format("{}-{}.bin", label, name);
		if (range && HasPriorVolumeWrite(*range, earlier)) {
			LogAllocation(log, file.c_str(), *range, earlier, untracked_write, false);
			log.Printf("%s deferred until its earlier command retires\n", file.c_str());
			return false;
		}
		return CaptureTexture(capture, file.c_str(), range, earlier, untracked_write, out, &budget.bytes);
	};
	const MemoryRange root {local, sky ? 0x140u : 0x50u};
	std::array<uint32_t, 0x140u / sizeof(uint32_t)> words {};
	if (!save("local-srt-before", root, words.data())) {
		return {};
	}

	const auto capture_buffer = [&](const char* role, uint64_t address, uint32_t offset, uint32_t bytes,
	                                uint32_t stride, uint32_t records, uint32_t controls) {
		ShaderBufferResource view {};
		if (!save(fmt::format("{}-vsharp", role), MemoryRange {address, sizeof(view)}, view.fields)) {
			return;
		}
		const bool known = view.Stride() == stride && view.NumRecords() == records && view.fields[3] == controls;
		const auto range = known ? VolumeBufferWindow(view, offset, bytes) : std::nullopt;
		save(fmt::format("{}-scalars-before", role), range);
	};
	const auto capture_child = [&](const char* role, uint64_t address, uint32_t offset, uint32_t bytes) {
		std::array<uint32_t, 2> pointer {};
		if (!save(fmt::format("{}-pointer", role), MemoryRange {address, sizeof(pointer)}, pointer.data())) {
			return;
		}
		const auto child = pointer[1] <= 0xffffu && (pointer[0] & 3u) == 0u
		                       ? NeoPm4::DecodeAddress(pointer[0], pointer[1]) : 0u;
		save(fmt::format("{}-scalars-before", role), MemoryRange {AddOffset(child, offset), bytes});
	};
	if (sky) {
		capture_buffer("local-controls", local, 0x10u, 0x44u, 1u, 0x120u, 0x30005004u);
		capture_buffer("shared-scale", AddOffset(shared, 0x20u), 4u, 4u, 16u, 1u, 0x5204u);
		capture_buffer("shared-lighting", AddOffset(shared, 0x40u), 0x4c8u, 0x34u, 0x800u, 1u, 0x5204u);
		capture_buffer("shared-detail", AddOffset(shared, 0x50u), 0xd8u, 0xcu, 12u, 0x20u, 0x5204u);
		capture_child("shared-0190", AddOffset(shared, 0x190u), 0u, 0x30u);
		capture_child("local-0130", AddOffset(local, 0x130u), 0xc0u, 0x10u);
		capture_child("local-0138", AddOffset(local, 0x138u), 0u, 0x190u);
	} else {
		capture_buffer("local-controls", local, 0x44u, 8u, 1u, 0x120u, 0x30005004u);
		capture_buffer("shared-scale", AddOffset(shared, 0x150u), 0u, 8u, 16u, 1u, 0x5204u);
	}

	CapturedWrites outputs;
	const auto images = sky ? std::span<const PostWorldImageCapture>(SkyImages)
	                        : std::span<const PostWorldImageCapture>(DownsampleImages);
	const auto capture_image = [&](const std::string& role, MemoryRange range) {
		if (HasPriorVolumeWrite(range, earlier)) {
			log.Printf("%s backing deferred until its earlier command retires\n", role.c_str());
			return;
		}
		if (range.bytes > budget.bytes) {
			log.Printf("%s backing exceeds the remaining post-world capture budget\n", role.c_str());
			return;
		}
		for (uint64_t offset = 0; offset < range.bytes; offset += MaxTextureBytes) {
			const auto bytes = std::min<uint64_t>(range.bytes - offset, MaxTextureBytes);
			const auto name = offset == 0u && bytes == range.bytes ? fmt::format("{}-before.storage", role)
			                  : fmt::format("{}-part-{:08x}-before.storage", role, offset);
			if (!save(name, MemoryRange {range.address + offset, bytes})) {
				break;
			}
		}
	};
	for (const auto& image: images) {
		ShaderTextureResource view {};
		const auto address = AddOffset(image.shared ? shared : local, image.offset);
		if (!save(fmt::format("{}-tsharp", image.role), MemoryRange {address, sizeof(view)}, view.fields)) {
			continue;
		}
		LogTexture(log, image.role, view, false);
		const auto range = PostWorldImageAllocation(view, image);
		LogAllocation(log, image.role, range.value_or(MemoryRange {}), earlier, untracked_write, image.writable);
		if (!range) {
			continue;
		}
		if (image.needs_producer) {
			log.Printf("%s requires an authenticated retired producer for in-order replay\n", image.role);
		}
		capture_image(image.role, *range);
		if (view.TileMode() == Prospero::TileMode::kDepth) {
			const auto metadata = DepthReductionMetadata(view);
			LogAllocation(log, "depth-htile", metadata.value_or(MemoryRange {}), earlier, untracked_write, false);
			if (metadata && metadata->bytes == 0x48000u) {
				capture_image("depth-htile", *metadata);
			}
		}
		if (image.writable) {
			outputs.Append(*range);
			outputs.fully_described = true;
		}
	}
	return outputs;
}

bool MatchWorldMaterialResolve(const GuestShaderProgram& program, const NeoQueue::DirectCompute& dispatch) {
	return program.type == Prospero::ShaderBinaryType::kCs && program.hash == 0x0115bb77aafe15afull &&
	       program.words.size() == 208u && program.scratch_size_dwords == 0u &&
	       dispatch.launch.counts == std::array {320u, 180u, 1u} && dispatch.launch.initiator == 0x41u &&
	       dispatch.thread_registers == std::array<std::optional<uint32_t>, 3> {8u, 8u, 1u} &&
	       dispatch.rsrc1 == 0x402c0205u && dispatch.rsrc2 == 0x98au && dispatch.rsrc3 == 0u &&
	       std::ranges::all_of(dispatch.start, [](auto value) { return value.value_or(0u) == 0u; });
}

CapturedWrites CaptureWorldMaterialResolve(Capture& capture, const NeoQueue::DirectCompute& dispatch,
                                           std::span<const PriorWrite> earlier, bool untracked_write,
                                           size_t& budget) {
	auto& log = capture.Manifest();
	const auto local = VolumeCaptureRoot(dispatch, 2u);
	const auto scene = VolumeCaptureRoot(dispatch, 0u);
	const auto save = [&](const std::string& role, std::optional<MemoryRange> range, void* out = nullptr) {
		const auto name = fmt::format("0115-{}.bin", role);
		if (range && HasPriorVolumeWrite(*range, earlier)) {
			LogAllocation(log, name.c_str(), *range, earlier, untracked_write, false);
			log.Printf("%s requires the preceding writer to retire before capturing\n", name.c_str());
			return false;
		}
		return CaptureTexture(capture, name.c_str(), range, earlier, untracked_write, out, &budget);
	};
	std::array<uint32_t, 0xd8u / sizeof(uint32_t)> root {};
	if (!save("local-srt-before", MemoryRange {local, sizeof(root)}, root.data())) {
		return {};
	}
	ShaderBufferResource constants {}, state {};
	std::ranges::copy(std::span(root).first(4u), constants.fields);
	save("local-0000-constants-before", VolumeBufferWindow(constants, 0u, 0x28u));
	save("local-004c-constants-before", VolumeBufferWindow(constants, 0x4cu, 8u));
	if (save("scene-0320-vsharp", MemoryRange {AddOffset(scene, 0x320u), sizeof(state)}, state.fields)) {
		for (const auto offset: {0x160u, 0x1f8u, 0x218u, 0x224u}) {
			save(fmt::format("scene-0320-{:04x}-before", offset), VolumeBufferWindow(state, offset, 4u));
		}
	}
	const auto child_low = root[0xd0u / 4u];
	const auto child_high = root[0xd4u / 4u];
	if ((child_low & 3u) == 0u && child_high <= 0xffffu) {
		save("local-00d0-00c0-before", MemoryRange {AddOffset(NeoPm4::DecodeAddress(child_low, child_high), 0xc0u), 8u});
	}

	CapturedWrites outputs;
	unsigned output_planes = 0u;
	const auto save_backing = [&](const std::string& role, MemoryRange range) {
		for (uint64_t offset = 0u; offset < range.bytes; offset += MaxTextureBytes) {
			const auto bytes = std::min<uint64_t>(range.bytes - offset, MaxTextureBytes);
			const auto name = offset == 0u && bytes == range.bytes ? fmt::format("{}-before.storage", role)
			                  : fmt::format("{}-part-{:08x}-before.storage", role, offset);
			if (!save(name, MemoryRange {range.address + offset, bytes})) {
				break;
			}
		}
	};
	for (const auto offset: {0x10u, 0x30u, 0x50u, 0x70u, 0x90u, 0xb0u, 0x670u}) {
		const bool scene_view = offset == 0x670u;
		const bool writable = !scene_view && offset >= 0x50u;
		const auto role = fmt::format("{}-{:04x}", scene_view ? "scene" : "local", offset);
		ShaderTextureResource view {};
		if (!save(role + "-tsharp", MemoryRange {AddOffset(scene_view ? scene : local, offset), sizeof(view)}, view.fields)) {
			continue;
		}
		LogTexture(log, role.c_str(), view, writable);
		const auto range = PipelineImageAllocation(view, 16u * 1024u * 1024u);
		LogAllocation(log, role.c_str(), range.value_or(MemoryRange {}), earlier, untracked_write, writable);
		if (!range) {
			continue;
		}
		save_backing(role, *range);
		const bool has_metadata = view.MetaAddr() != 0u || view.MetaCompress() || view.WriteCompress();
		const auto metadata = has_metadata ? (view.TileMode() == Prospero::TileMode::kDepth ? DepthReductionMetadata(view)
		                                                   : PipelineMetadataAllocation(view)) : std::nullopt;
		if (metadata) {
			save_backing(role + "-metadata", *metadata);
		}
		if (writable) {
			outputs.Append(*range);
			if (metadata) {
				outputs.Append(*metadata);
			}
			output_planes += !has_metadata || metadata.has_value();
		}
	}
	outputs.fully_described = output_planes == 4u;
	return outputs;
}

bool MatchBoundedImageClear(const GuestShaderProgram& program, const NeoQueue::DirectCompute& dispatch) {
	return program.type == Prospero::ShaderBinaryType::kCs && program.hash == 0x271139a9a60b7524ull &&
	       program.words.size() == 24u && program.scratch_size_dwords == 0u &&
	       dispatch.launch.counts == std::array {32u, 32u, 1u} && dispatch.launch.initiator == 0x41u &&
	       dispatch.thread_registers == std::array<std::optional<uint32_t>, 3> {8u, 8u, 1u} &&
	       dispatch.rsrc1 == 0x402c0041u && dispatch.rsrc2 == 0x98cu && dispatch.rsrc3 == 0u &&
	       std::ranges::all_of(dispatch.start, [](auto value) { return value.value_or(0u) == 0u; });
}

CapturedWrites CaptureBoundedImageClear(Capture& capture, const NeoQueue::DirectCompute& dispatch,
                                         std::span<const PriorWrite> earlier, bool untracked_write) {
	auto& log = capture.Manifest();
	const auto local = VolumeCaptureRoot(dispatch, 4u);
	std::array<uint32_t, 10> root {};
	const MemoryRange root_range {local, sizeof(root)};
	if (!CaptureTexture(capture, "2711-local-srt-before.bin", root_range, earlier, untracked_write, root.data()) ||
	    HasPriorVolumeWrite(root_range, earlier)) {
		return {};
	}
	if ((root[8] & 3u) == 0u && root[9] <= 0xffffu) {
		const auto child = NeoPm4::DecodeAddress(root[8], root[9]);
		CaptureTexture(capture, "2711-clear-edge-before.bin", MemoryRange {AddOffset(child, 4u), sizeof(uint32_t)},
		               earlier, untracked_write);
	}
	ShaderTextureResource target {};
	std::copy_n(root.begin(), std::size(target.fields), target.fields);
	LogTexture(log, "2711-target", target, true);
	const auto range = PipelineImageAllocation(target);
	LogAllocation(log, "2711-target", range.value_or(MemoryRange {}), earlier, untracked_write, true);
	if (!range) {
		return {};
	}
	CaptureTexture(capture, "2711-target-before.storage.bin", range, earlier, untracked_write);
	CapturedWrites writes(*range);
	if (target.MetaAddr() != 0u || target.MetaCompress() || target.WriteCompress()) {
		const auto metadata = PipelineMetadataAllocation(target);
		LogAllocation(log, "2711-target-metadata", metadata.value_or(MemoryRange {}), earlier, untracked_write, true);
		CaptureTexture(capture, "2711-target-before.dcc.bin", metadata, earlier, untracked_write);
		if (metadata) {
			writes.Append(*metadata);
		} else {
			writes.fully_described = false;
		}
	}
	return writes;
}

struct HdrSeedImage {
	const char* role;
	uint32_t offset;
	uint64_t bytes;
	std::array<uint32_t, 5> controls;
};

constexpr std::array HdrSeedOutputs {
    HdrSeedImage {"hdr", 0xd0u, 0x1cc0000u, {0xc4700000u, 0x0167c27fu, 0x91b00facu, 0u, 0x00700000u}},
    HdrSeedImage {"aux", 0x70u, 0xf00000u, {0xc1400000u, 0x0167c27fu, 0x91b00204u, 0u, 0x00700000u}},
    HdrSeedImage {"d16", 0x30u, 0x780000u, {0xc0700000u, 0x0167c27fu, 0x91800204u, 0u, 0x00700000u}},
    HdrSeedImage {"flags", 0xb0u, 0x3c0000u, {0xc0500000u, 0x0167c27fu, 0x91800204u, 0u, 0x00700000u}},
    HdrSeedImage {"half-mask", 0x10u, 0xf0000u, {0xc0500000u, 0x00b3c13fu, 0x91b00204u, 0u, 0x00700000u}},
    HdrSeedImage {"material-color", 0x50u, 0xe10000u, {0xc3800000u, 0x0167c27fu, 0x90100f2eu, 0u, 0x00700000u}},
    HdrSeedImage {"surface-color", 0x90u, 0xe10000u, {0xc3800000u, 0x0167c27fu, 0x90100facu, 0u, 0x00700000u}},
};
constexpr HdrSeedImage HdrSeedStencil {"s8", 0x3e0u, 0x3c0000u,
                                     {0xc0500000u, 0x0167c27fu, 0x91800204u, 0u, 0x00700000u}};
constexpr PostWorldImageCapture HdrSeedDepth {"d32", 0xae0u, true, false, true, 0xf00000u,
                                              {0xc1600000u, 0x0167c27fu, 0x91800204u, 0u, 0x00700000u}};

bool MatchHdrSeedCapture(const GuestShaderProgram& program, const NeoQueue::DirectCompute& dispatch) {
	return program.type == Prospero::ShaderBinaryType::kCs && program.hash == 0x081e31f6df5390c5ull &&
	       program.words.size() == 3556u && program.scratch_size_dwords == 0u &&
	       dispatch.launch.initiator == 0x41u && dispatch.rsrc1 == 0x402c028fu && dispatch.rsrc2 == 0x1818au &&
	       dispatch.rsrc3 == 0u && dispatch.launch.counts == std::array {320u, 180u, 1u} &&
	       dispatch.thread_registers == std::array<std::optional<uint32_t>, 3> {64u, 1u, 1u} &&
	       dispatch.user_sgprs[4] == 0u &&
	       std::ranges::all_of(dispatch.start, [](auto start) { return start.value_or(0u) == 0u; });
}

std::optional<MemoryRange> HdrSeedImageAllocation(const HdrSeedImage& profile, const ShaderTextureResource& view) {
	if ((view.fields[1] & 0xffffff00u) != profile.controls[0] ||
	    !std::ranges::equal(std::span(view.fields).subspan(2u, 4u), std::span(profile.controls).subspan(1u)) ||
	    view.fields[6] != 0u || view.fields[7] != 0u) {
		return std::nullopt;
	}
	const auto range = PipelineImageAllocation(view, profile.bytes);
	return range && range->bytes == profile.bytes ? range : std::nullopt;
}

CapturedWrites CaptureHdrSeed(Capture& capture, const NeoQueue::DirectCompute& dispatch,
                              std::span<const PriorWrite> earlier, bool untracked_write, size_t& budget) {
	auto& log = capture.Manifest();
	log.Printf("081e diagnostic: dispatch-time attachment preimages require current retired producer receipts.\n");
	const auto local = VolumeCaptureRoot(dispatch, 2u);
	const auto shared = VolumeCaptureRoot(dispatch, 0u);
	const MemoryRange local_range {local, 0xf8u};
	const MemoryRange shared_range {shared, 0x1290u};
	const auto save = [&](const std::string& role, std::optional<MemoryRange> range, void* output = nullptr) {
		const auto file = fmt::format("081e-{}.bin", role);
		if (range && HasPriorVolumeWrite(*range, earlier)) {
			LogAllocation(log, role.c_str(), *range, earlier, untracked_write, false);
			log.Printf("%s deferred until its earlier command retires\n", role.c_str());
			return false;
		}
		return CaptureTexture(capture, file.c_str(), range, earlier, untracked_write, output, &budget);
	};
	std::array<uint32_t, 0xf8u / sizeof(uint32_t)> local_words {};
	std::array<uint32_t, 0x1290u / sizeof(uint32_t)> shared_words {};
	const auto have_local = (local & 7u) == 0u && save("local-srt-before", local_range, local_words.data());
	const auto have_shared = (shared & 7u) == 0u && save("shared-srt-before", shared_range, shared_words.data());
	const auto child = [&](uint64_t root, uint32_t slot, uint32_t offset, uint32_t bytes) {
		std::array<uint32_t, 2> pointer {};
		const auto name = fmt::format("{:04x}-child-{:04x}", slot, offset);
		if (!save(name + "-pointer", MemoryRange {AddOffset(root, slot), sizeof(pointer)}, pointer.data()) ||
		    pointer[1] > 0xffffu || (pointer[0] & 3u) != 0u) {
			return;
		}
		const auto address = AddOffset(NeoPm4::DecodeAddress(pointer[0], pointer[1]), offset);
		save(name + "-before", MemoryRange {address, bytes});
	};
	const auto buffer = [&](uint64_t root, uint32_t slot, uint32_t stride, uint32_t records, uint32_t control,
	                        uint32_t offset, uint32_t bytes) {
		const auto role = fmt::format("{:04x}-vsharp", slot);
		ShaderBufferResource view {};
		if (!save(role, MemoryRange {AddOffset(root, slot), sizeof(view)}, view.fields) ||
		    view.Stride() != stride || view.NumRecords() != records || view.fields[3] != control) {
			return;
		}
		const auto range = VolumeBufferWindow(view, offset, bytes);
		if (range && !untracked_write) {
			save(role + "-before", range);
		} else if (range) {
			LogAllocation(log, role.c_str(), *range, earlier, untracked_write, false);
		}
	};
	if (have_local) {
		buffer(local, 0u, 1u, 0x120u, 0x30005004u, 0x10u, 0x44u);
		child(local, 0xf0u, 0xc8u, 4u);
	}
	if (have_shared) {
		child(shared, 0x1280u, 0x9d8u, 4u);
		child(shared, 0x1280u, 0x930u, 4u);
		child(shared, 0x1280u, 0x74cu, 4u);
		child(shared, 0x1288u, 0x3cu, 4u);
		child(shared, 0x1258u, 0xc0u, 0x230u);
		child(shared, 0x1268u, 0x1cu, 0x40u);
		buffer(shared, 0x20u, 0x1a0u, 0x960u, 0x5204u, 0u, 0xf3c00u);
		buffer(shared, 0xd0u, 4u, 0x1c200u, 0x14204u, 0u, 0x70800u);
		buffer(shared, 0xf0u, 0x3cu, 0x8au, 0x5204u, 0u, 0x2058u);
		buffer(shared, 0x160u, 0x7fcu, 1u, 0x5204u, 0x138u, 0xc4u);
		buffer(shared, 0x180u, 0x800u, 1u, 0x5204u, 0x160u, 0x4f0u);
		buffer(shared, 0x1f0u, 0x20u, 0x7ffu, 0x5204u, 0u, 0xffe0u);
		buffer(shared, 0x2a0u, 0x30u, 0x4e20u, 0x5204u, 0u, 0xea600u);
	}

	const auto texture = [&](const char* role, uint64_t root, uint32_t offset, ShaderTextureResource& view) {
		if (!save(fmt::format("{}-tsharp", role), MemoryRange {AddOffset(root, offset), sizeof(view)}, view.fields)) {
			return false;
		}
		LogTexture(log, role, view, false);
		return true;
	};
	const auto ordered = [&](const char* role, std::optional<MemoryRange> range) {
		LogAllocation(log, role, range.value_or(MemoryRange {}), earlier, untracked_write, false);
		if (range) {
			log.Printf("%s requires an in-order snapshot from its retired world attachment producer\n", role);
		}
	};
	if (have_shared) {
		ShaderTextureResource view {};
		if (texture(HdrSeedDepth.role, shared, HdrSeedDepth.offset, view)) {
			const auto depth = PostWorldImageAllocation(view, HdrSeedDepth);
			ordered("d32", depth);
			const auto htile = depth ? DepthReductionMetadata(view) : std::nullopt;
			ordered("htile", htile && htile->bytes == 0x48000u ? htile : std::nullopt);
		}
		if (texture(HdrSeedStencil.role, shared, HdrSeedStencil.offset, view)) {
			ordered("s8", HdrSeedImageAllocation(HdrSeedStencil, view));
		}
		// These shader-proven descriptor slots are captured without inferring backing for unverified variants.
		for (const auto slot : {0x2e0u, 0x3a0u, 0x4c0u, 0x640u, 0x780u, 0x8e0u, 0xac0u, 0xca0u,
		                        0xcc0u, 0xd00u, 0xf60u, 0x10e0u, 0x11a0u}) {
			const auto role = fmt::format("shared-{:04x}", slot);
			texture(role.c_str(), shared, slot, view);
		}
	}
	CapturedWrites outputs;
	if (!have_local) {
		return outputs;
	}
	for (const auto& profile: HdrSeedOutputs) {
		ShaderTextureResource view {};
		if (!texture(profile.role, local, profile.offset, view)) {
			continue;
		}
		const auto range = HdrSeedImageAllocation(profile, view);
		LogAllocation(log, profile.role, range.value_or(MemoryRange {}), earlier, untracked_write, true);
		if (!range) {
			continue;
		}
		outputs.Append(*range);
		if (untracked_write || HasPriorVolumeWrite(*range, earlier)) {
			log.Printf("%s preimage deferred until its previous owner is retired\n", profile.role);
			continue;
		}
		if (range->bytes > budget) {
			log.Printf("%s preimage exceeds the remaining bounded capture budget\n", profile.role);
			continue;
		}
		for (uint64_t offset = 0; offset < range->bytes; offset += MaxTextureBytes) {
			const auto size = std::min<uint64_t>(range->bytes - offset, MaxTextureBytes);
			const auto label = fmt::format("{}-part-{:08x}-before.storage", profile.role, offset);
			if (!save(label, MemoryRange {range->address + offset, size})) {
				break;
			}
		}
	}
	outputs.fully_described = outputs.count == HdrSeedOutputs.size();
	return outputs;
}

bool CaptureWave32TileListSetup(Capture& capture, const GuestShaderProgram& program,
                               const NeoQueue::DirectCompute& dispatch,
                               std::span<const PriorWrite> earlier, bool untracked_write) {
	const bool setup = program.hash == 0x81df546d78a54892ull && program.words.size() == 48u &&
	                   dispatch.rsrc1 == 0x402c0040u && dispatch.rsrc2 == 0x88u &&
	                   dispatch.launch.counts == std::array {5120u, 1u, 1u};
	const bool clear = program.hash == 0x739c594b5b76b5e7ull && program.words.size() == 24u &&
	                   dispatch.rsrc1 == 0x402c0080u && dispatch.rsrc2 == 0x188u &&
	                   dispatch.launch.counts == std::array {1024u, 5u, 1u};
	if ((!setup && !clear) || program.type != Prospero::ShaderBinaryType::kCs ||
	    program.scratch_size_dwords != 0u || dispatch.launch.initiator != 0x8041u || dispatch.rsrc3 != 0u ||
	    dispatch.thread_registers != std::array<std::optional<uint32_t>, 3> {32u, 1u, 1u} ||
	    std::ranges::any_of(dispatch.start, [](auto value) { return value.value_or(0u) != 0u; })) {
		return false;
	}

	auto& log = capture.Manifest();
	const auto label = setup ? "81df" : "739c";
	log.Printf("%s tile-list setup diagnostic only. Earlier writes may invalidate pre-submission bytes.\n", label);
	std::array<uint32_t, 0x50u / sizeof(uint32_t)> srt {};
	const MemoryRange root {VolumeCaptureRoot(dispatch, 2u), setup ? 0x50u : 0x28u};
	if (!CaptureTexture(capture, fmt::format("{}-local-srt.bin", label).c_str(), root, earlier,
	                    untracked_write, srt.data())) {
		return true;
	}
	for (size_t slot = 0; slot < (setup ? 5u : 2u); ++slot) {
		const auto view = VisibilityDescriptor(srt, slot * 0x10u);
		log.Printf("%s V# +0x%02zx %08x %08x %08x %08x\n", label, slot * 0x10u,
		           view.fields[0], view.fields[1], view.fields[2], view.fields[3]);
	}
	if (setup) {
		if (HasPriorVolumeWrite(root, earlier)) {
			return true;
		}
		// The argument buffers contain 12-byte writes in 32-byte records.
		// Keep the gaps so a replay can verify that the shader preserves them.
		constexpr std::array<unsigned, 5> records {6u, 24u, 5120u * 32u, 5120u * 32u, 22u};
		for (size_t slot = 0; slot < records.size(); ++slot) {
			const auto view = VisibilityDescriptor(srt, slot * 0x10u);
			const auto stride = view.Stride();
			const auto flags = view.fields[3];
			const bool checked = slot < 2u ? stride == 1u && flags == 0x30005004u
			                               : (stride == 1u && flags == 0x00005204u) ||
			                                 (stride == 4u && flags == 0x00014204u);
			const auto bytes = slot < 2u ? (records[slot] - 1u) * 32u + 12u : records[slot] * stride;
			const auto range = checked ? VolumeBufferWindow(view, 0u, bytes) : std::nullopt;
			CaptureTexture(capture, fmt::format("81df-output-{}-before.storage.bin", slot).c_str(),
			               range, earlier, untracked_write);
		}
		return true;
	}

	std::array<uint32_t, 1> pitch {};
	const MemoryRange pitch_range {AddOffset(NeoPm4::DecodeAddress(srt[8], srt[9]), 0x14u), sizeof(pitch)};
	if ((pitch_range.address & 3u) != 0u ||
	    !CaptureTexture(capture, "739c-row-pitch.bin", pitch_range, earlier, untracked_write, pitch.data()) ||
	    HasPriorVolumeWrite(root, earlier) || HasPriorVolumeWrite(pitch_range, earlier) ||
	    pitch[0] != 0x8000u) {
		return true;
	}
	constexpr uint32_t Records = 1024u * 32u * 5u;
	constexpr std::array strides {1u, 4u};
	constexpr std::array flags {0x00005204u, 0x00014204u};
	for (size_t slot = 0; slot < strides.size(); ++slot) {
		const auto view = VisibilityDescriptor(srt, slot * 0x10u);
		const auto range = view.fields[1] >> 16u == strides[slot] && view.NumRecords() == Records &&
		                           view.fields[3] == flags[slot]
		                       ? VolumeBufferWindow(view, 0u, uint64_t {Records} * strides[slot])
		                       : std::nullopt;
		CaptureTexture(capture, fmt::format("739c-output-{}-before.storage.bin", slot).c_str(),
		               range, earlier, untracked_write);
	}
	return true;
}

bool CaptureTileListRasterSetup(Capture& capture, const GuestShaderProgram& program,
                                const NeoQueue::DirectCompute& dispatch,
                                std::span<const PriorWrite> earlier, bool untracked_write) {
	constexpr std::array Groups {10u, 6u, 64u};
	constexpr std::array<std::optional<uint32_t>, 3> Threads {8u, 8u, 1u};
	if (program.hash != 0x12a4c2d1d106bb48ull || program.words.size() != 80u ||
	    program.type != Prospero::ShaderBinaryType::kCs || program.scratch_size_dwords != 0u ||
	    dispatch.rsrc1 != 0x402c0081u || dispatch.rsrc2 != 0xb8au || dispatch.rsrc3 != 0u ||
	    dispatch.launch.initiator != 0x41u || dispatch.launch.counts != Groups ||
	    dispatch.thread_registers != Threads || dispatch.user_sgprs[4] != 3u ||
	    std::ranges::any_of(dispatch.start, [](auto value) { return value.value_or(0u) != 0u; })) {
		return false;
	}

	auto& log = capture.Manifest();
	log.Printf("12a4 tile-list raster setup diagnostic only. Saved ranges are pre-submission backing.\n");
	std::array<uint32_t, 0x50u / sizeof(uint32_t)> srt {};
	const MemoryRange root {VolumeCaptureRoot(dispatch, 2u), sizeof(srt)};
	if (!CaptureTexture(capture, "12a4-local-srt.bin", root, earlier, untracked_write, srt.data())) {
		return true;
	}
	const auto constants = VisibilityDescriptor(srt, 0x00u);
	const auto arguments = VisibilityDescriptor(srt, 0x10u);
	const auto counts = VisibilityDescriptor(srt, 0x20u);
	for (const auto& [offset, view] : std::array {std::pair {0x00u, constants},
	                                            std::pair {0x10u, arguments},
	                                            std::pair {0x20u, counts}}) {
		log.Printf("12a4 V# +0x%02x %08x %08x %08x %08x\n", offset,
		           view.fields[0], view.fields[1], view.fields[2], view.fields[3]);
	}
	ShaderTextureResource image {};
	std::memcpy(image.fields, srt.data() + 0x30u / sizeof(uint32_t), sizeof(image.fields));
	capture.Save("12a4-tile-image-tsharp.bin", AddOffset(root.address, 0x30u),
	             std::as_bytes(std::span(image.fields)));
	LogTexture(log, "12a4 tile image", image, false);
	if (HasPriorVolumeWrite(root, earlier)) {
		log.Printf("12a4 descendant reads deferred because an earlier planned write overlaps the SRT\n");
		return true;
	}

	// +0x5c reads only the two viewport dimensions. Keep their original FP32 bits.
	CaptureTexture(capture, "12a4-viewport-0044-before.bin",
	               VolumeBufferWindow(constants, 0x44u, 8u), earlier, untracked_write);
	// At global x=y=0, each z lane stores four DWORDs at z*16.
	CaptureTexture(capture, "12a4-argument-rows-before.storage.bin",
	               VolumeBufferWindow(arguments, 0u, Groups[2] * 16u), earlier, untracked_write);
	// +0x110 indexes a DWORD with x*y*z. Use the launch envelope before the
	// dimension-based mask and retain the gaps as evidence of the sparse stores.
	constexpr uint64_t IndexCapacity = uint64_t {Groups[0] * *Threads[0] - 1u} *
	                                   (Groups[1] * *Threads[1] - 1u) * (Groups[2] - 1u) + 1u;
	const auto count_records = std::min<uint64_t>(counts.NumRecords(), IndexCapacity);
	const auto count_bytes = count_records == 0u ? 0u :
	    std::min(counts.GetSize(), (count_records - 1u) * counts.Stride() + sizeof(uint32_t));
	CaptureTexture(capture, "12a4-count-rows-before.storage.bin",
	               VolumeBufferWindow(counts, 0u, count_bytes), earlier, untracked_write);

	// The d16 image store addresses mip zero and one 2D layer. Preserve its
	// original layout and any described metadata, even if another stage owns the preimage.
	constexpr uint64_t MaxTileListImageBytes = 1024u * 1024u;
	const auto image_range = image.Type() == Prospero::ImageType::kColor2D && image.BaseLevel() == 0u &&
	                                 image.LastLevel() == 0u && image.MaxMip() == 0u
	                             ? PipelineImageAllocation(image, MaxTileListImageBytes) : std::nullopt;
	CaptureTexture(capture, "12a4-tile-image-before.storage.bin", image_range, earlier, untracked_write);
	if (image.MetaAddr() != 0u || image.MetaCompress() || image.WriteCompress()) {
		const auto metadata = image_range ? PipelineMetadataAllocation(image) : std::nullopt;
		CaptureTexture(capture, "12a4-tile-image-metadata-before.storage.bin", metadata, earlier, untracked_write);
	}
	return true;
}

CapturedWrites CaptureDispatch(Capture& capture, const NeoQueue::DirectCompute& dispatch,
                               const NeoPm4::PacketLocation& location,
                               std::span<const PriorWrite> earlier, bool untracked_write,
                               bool capture_unclassified_roots,
                               std::optional<NeoPm4::PacketLocation>& scene_atlas_encoder,
                               bool& large_a6_used, bool& large_7585_used, bool& large_8ca3_used,
                               bool& large_412d_used, size_t& index_image_budget,
                               PostWorldCaptureBudget& post_world) {
	auto&      log = capture.Manifest();
	const bool thread_counts =
	    (dispatch.launch.initiator & Pm4::COMPUTE_DISPATCH_INITIATOR_USE_THREAD_DIMENSIONS) != 0;
	log.Printf("DISPATCH_DIRECT buffer 0x%" PRIx64 " DWORD 0x%zx header 0x%08x "
	           "%s %u %u %u initiator 0x%08x wave %u\n",
	           location.buffer_guest_va, location.dword_offset, location.header,
	           thread_counts ? "threads" : "groups", dispatch.launch.counts[0],
	           dispatch.launch.counts[1], dispatch.launch.counts[2], dispatch.launch.initiator,
	           Pm4::ComputeWaveSize(dispatch.launch.initiator));
	const auto program = CaptureComputeProgram(capture, dispatch);
	if (!program) {
		return {};
	}
	if (CaptureWave32TileListSetup(capture, *program, dispatch, earlier, untracked_write) ||
	    CaptureTileListRasterSetup(capture, *program, dispatch, earlier, untracked_write)) {
		return {};
	}
	if (capture_unclassified_roots && MatchC91bCapture(*program, dispatch)) {
		if (post_world.c91b_bytes != 0u) {
			CaptureC91b(capture, dispatch, earlier, untracked_write, post_world.c91b_bytes);
		} else {
			log.Printf("C91B capture exhausted its submission budget\n");
		}
		return {};
	}
	if (MatchBoundedImageClear(*program, dispatch)) {
		return CaptureBoundedImageClear(capture, dispatch, earlier, untracked_write);
	}
	if (MatchWorldMaterialResolve(*program, dispatch)) {
		if (!post_world.material_resolve) {
			post_world.material_resolve = true;
			return CaptureWorldMaterialResolve(capture, dispatch, earlier, untracked_write, post_world.bytes);
		}
		log.Printf("0115 material resolve capture already attempted for this submission\n");
		return {};
	}
	if (MatchHdrSeedCapture(*program, dispatch)) {
		if (!post_world.hdr_seed) {
			post_world.hdr_seed = true;
			return CaptureHdrSeed(capture, dispatch, earlier, untracked_write, post_world.bytes);
		}
		log.Printf("081e capture already attempted for this submission\n");
		return {};
	}
	if (const auto kind = MatchPostWorldCapture(*program, dispatch)) {
		auto& used = *kind == PostWorldOperation::Sky ? post_world.sky : post_world.downsample;
		if (!used) {
			used = true;
			return CapturePostWorldComposition(capture, *kind, dispatch, earlier, untracked_write, post_world);
		}
		log.Printf("Post-world capture already attempted for this program in this submission\n");
		return {};
	}
	const auto groups_x = dispatch.launch.counts[0];
	if (program->hash == 0x787969daef15d3fcull && program->words.size() == 12u &&
	    program->scratch_size_dwords == 0u && dispatch.rsrc1 == 0x402c0000u &&
	    dispatch.rsrc2 == 0x86u && dispatch.rsrc3 == 0u && dispatch.launch.initiator == 0x41u &&
	    dispatch.launch.counts[1] == 1u && dispatch.launch.counts[2] == 1u &&
	    dispatch.thread_registers == std::array<std::optional<uint32_t>, 3> {64u, 1u, 1u} &&
	    std::ranges::all_of(dispatch.start, [](auto value) { return value.value_or(0u) == 0u; })) {
		const auto count = dispatch.user_sgprs[2].value_or(0u);
		ShaderBufferResource output {};
		const MemoryRange descriptor {AddOffset(VolumeCaptureRoot(dispatch, 0u), 0x1190u), sizeof(output.fields)};
		if (count == 0u || groups_x != count / 64u + (count % 64u != 0u) ||
		    !CaptureTexture(capture, "7879-scene-1190-vsharp.bin", descriptor, earlier, untracked_write,
		                    output.fields)) {
			return {};
		}
		log.Printf("7879 output V# %08x %08x %08x %08x count %u\n",
		           output.fields[0], output.fields[1], output.fields[2], output.fields[3], count);
		const MemoryRange allocation {output.Base48(), output.GetSize()};
		if (output.Type() != 0u || output.SwizzleEnabled() || output.AddTid() ||
		    output.Stride() == 0u || count > output.NumRecords() || !ValidRange(allocation)) {
			return {};
		}
		CaptureTexture(capture, "7879-output-before.prefix.bin",
		               MemoryRange {allocation.address, std::min(allocation.bytes, uint64_t {4096u})},
		               earlier, untracked_write);
		return CapturedWrites(allocation);
	}
	if (program->hash == 0x44d7e1bd85bee6c0ull && program->words.size() == 492u &&
	    program->scratch_size_dwords == 0u && dispatch.rsrc1 == 0x402c0184u &&
	    dispatch.rsrc2 == 0x84u && dispatch.rsrc3 == 0u && dispatch.launch.initiator == 0x41u &&
	    dispatch.launch.counts == std::array {1u, 1u, 1u} &&
	    dispatch.thread_registers == std::array<std::optional<uint32_t>, 3> {1024u, 1u, 1u} &&
	    std::ranges::all_of(dispatch.start, [](auto value) { return value.value_or(0u) == 0u; })) {
		// The work V#s share an arena. Save its audited active prefix while retaining
		// the full descriptor extents for overlap tracking.
		constexpr std::array<uint64_t, 7> prefixes {0, 0x13f8, 0, 0, 0, 0, 0x13f8};
		return CaptureBufferPipeline(capture, {7u, 0b1000110u, 0x18u, std::nullopt, 0u, true},
		                             dispatch, earlier, untracked_write, prefixes);
	}
	if (program->hash == 0x0e99c10e7b7cfd5cull && program->words.size() == 44u &&
	    program->scratch_size_dwords == 0u && dispatch.rsrc1 == 0x402c0040u &&
	    dispatch.rsrc2 == 0x84u && dispatch.rsrc3 == 0u && dispatch.launch.initiator == 0x41u &&
	    groups_x > 0u && dispatch.launch.counts[1] == 1u && dispatch.launch.counts[2] == 1u &&
	    dispatch.thread_registers == std::array<std::optional<uint32_t>, 3> {64u, 1u, 1u} &&
	    std::ranges::all_of(dispatch.start, [](auto value) { return value.value_or(0u) == 0u; })) {
		return CaptureBufferPipeline(capture, {2u, 0b10u, 0x20u, std::nullopt, 0u, true},
		                             dispatch, earlier, untracked_write);
	}
	if (program->hash == 0xdf91ec148bc0c0e2ull && program->words.size() == 20u &&
	    program->scratch_size_dwords == 0u && dispatch.rsrc1 == 0x402c0000u &&
	    dispatch.rsrc2 == 0x84u && dispatch.rsrc3 == 0u && dispatch.launch.initiator == 0x41u &&
	    dispatch.launch.counts == std::array {1u, 1u, 1u} &&
	    dispatch.thread_registers == std::array<std::optional<uint32_t>, 3> {1024u, 1u, 1u} &&
	    std::ranges::all_of(dispatch.start, [](auto value) { return value.value_or(0u) == 0u; })) {
		return CaptureDepthPrefix(capture, dispatch, earlier, untracked_write);
	}
	if (program->hash == 0x78bab943c3a965efull && program->words.size() == 144u &&
	    program->scratch_size_dwords == 0u && dispatch.rsrc1 == 0x402c0142u &&
	    dispatch.rsrc2 == 0x90u && dispatch.rsrc3 == 0u && dispatch.launch.initiator == 0x41u &&
	    groups_x > 0u && groups_x <= 256u &&
	    dispatch.launch.counts[1] == 1u && dispatch.launch.counts[2] == 1u &&
	    dispatch.thread_registers == std::array<std::optional<uint32_t>, 3> {64u, 1u, 1u} &&
	    std::ranges::all_of(dispatch.start, [](auto value) { return value.value_or(0u) == 0u; })) {
		return Capture78bab(capture, dispatch, earlier, untracked_write);
	}
	if (program->hash == 0xd4bb8c16b8193c55ull && program->words.size() == 832u &&
	    program->scratch_size_dwords == 0u && dispatch.rsrc1 == 0x402c014au &&
	    dispatch.rsrc2 == 0x00068088u && dispatch.rsrc3 == 0u && dispatch.launch.initiator == 0x41u &&
	    dispatch.launch.counts == std::array {1u, 1u, 1u} &&
	    dispatch.thread_registers == std::array<std::optional<uint32_t>, 3> {192u, 1u, 1u} &&
	    std::ranges::all_of(dispatch.start, [](auto value) { return value.value_or(0u) == 0u; })) {
		return CaptureFp16Reduction(capture, dispatch, earlier, untracked_write);
	}
	const auto skin_group_limit = program->hash == 0x9ef8f844ad1b6666ull ? 336u : 256u;
	if (program->scratch_size_dwords == 0u && dispatch.rsrc2 == 0x8cu &&
	    dispatch.rsrc3 == 0u && dispatch.launch.initiator == 0x8041u &&
	    dispatch.thread_registers == std::array<std::optional<uint32_t>, 3> {32u, 1u, 1u} &&
	    dispatch.launch.counts[0] > 0u && dispatch.launch.counts[0] <= skin_group_limit &&
	    dispatch.launch.counts[1] == 1u && dispatch.launch.counts[2] == 1u &&
	    std::ranges::all_of(dispatch.start, [](auto value) { return value.value_or(0u) == 0u; })) {
		const auto is_skin = [&](uint64_t hash, size_t words, uint32_t rsrc) {
			return program->hash == hash && program->words.size() == words && dispatch.rsrc1 == rsrc;
		};
		if (is_skin(0x21b8328405933e17ull, 448u, 0x402c0103u)) {
			return CaptureSkinningStreams(capture, dispatch, SkinStreamProgram::PositionOnly, earlier, untracked_write);
		}
		if (is_skin(0x1e78cde03ccbe58dull, 1704u, 0x402c0146u) ||
		    is_skin(0x330912b3cbbafa3full, 1136u, 0x402c0145u)) {
			return CaptureSkinningStreams(capture, dispatch, SkinStreamProgram::Base, earlier, untracked_write);
		}
		if (is_skin(0x9ef8f844ad1b6666ull, 1756u, 0x402c0149u)) {
			return CaptureSkinningStreams(capture, dispatch, SkinStreamProgram::BaseWithWeights, earlier, untracked_write);
		}
		if (is_skin(0xf462495b98ccd9edull, 2424u, 0x402c0147u)) {
			return CaptureSkinningStreams(capture, dispatch, SkinStreamProgram::Morph, earlier, untracked_write);
		}
		if (is_skin(0x37d22444fcd4979eull, 1868u, 0x402c0147u)) {
			return CaptureSkinningStreams(capture, dispatch, SkinStreamProgram::PrimaryMorph, earlier, untracked_write);
		}
		if (is_skin(0x3e63c492f760c7a6ull, 2488u, 0x402c018au)) {
			return CaptureSkinningStreams(capture, dispatch, SkinStreamProgram::MorphWithWeights, earlier, untracked_write);
		}
		if (is_skin(0x40994ded974c2796ull, 1200u, 0x402c0185u)) {
			return CaptureSkinningStreams(capture, dispatch, SkinStreamProgram::PositionDelta, earlier, untracked_write);
		}
		if (is_skin(0x2c06745267ef08e5ull, 2940u, 0x402c01c9u)) {
			return CaptureSkinningStreams(capture, dispatch, SkinStreamProgram::PoseTables, earlier, untracked_write);
		}
		if (is_skin(0xa6cefdb9a3c2fd5eull, 3512u, 0x402c0307u)) {
			return CaptureSkinningStreams(capture, dispatch, SkinStreamProgram::Terrain, earlier, untracked_write,
			                              groups_x == 31u || groups_x == 37u ? &large_a6_used : nullptr);
		}
		if (is_skin(0x96c27cf93785c8cbull, 3576u, 0x402c030au)) {
			return CaptureSkinningStreams(capture, dispatch, SkinStreamProgram::Terrain, earlier, untracked_write);
		}
		if (is_skin(0x7585afbadda1c134ull, 4208u, 0x402c0307u)) {
			return CaptureSkinningStreams(capture, dispatch, SkinStreamProgram::TerrainWithBlend, earlier, untracked_write,
			                              groups_x == 9u || groups_x == 17u ? &large_7585_used : nullptr);
		}
		if (is_skin(0x8ca38611286c5c1eull, 4296u, 0x402c030au)) {
			return CaptureSkinningStreams(capture, dispatch, SkinStreamProgram::TerrainWithBlend8ca3, earlier,
			                              untracked_write, groups_x == 70u ? &large_8ca3_used : nullptr);
		}
		if (is_skin(0x412d5f7cc017ed2bull, 4744u, 0x402c030au)) {
			return CaptureSkinningStreams(capture, dispatch, SkinStreamProgram::PoseTablesWithTerrain, earlier,
			                              untracked_write, &large_412d_used);
		}
		if (is_skin(0xed26cbe65641198bull, 980u, 0x402c0144u)) {
			return CaptureEd26Skin(capture, dispatch, earlier, untracked_write);
		}
	}
	const bool atlas_launch = program->scratch_size_dwords == 0 && dispatch.launch.initiator == 0x41u &&
	                          dispatch.rsrc3 == 0u &&
	                          dispatch.thread_registers == std::array<std::optional<uint32_t>, 3> {8u, 8u, 1u} &&
	                          std::ranges::all_of(dispatch.start, [](auto value) { return value.value_or(0) == 0; });
	if (atlas_launch && program->hash == SceneAtlasEncoder.hash && program->words.size() == SceneAtlasEncoder.shader_dwords &&
	    dispatch.rsrc1 == 0x402c0094u && dispatch.rsrc2 == 0x8984u &&
	    dispatch.launch.counts == std::array {42u, 42u, 1u}) {
		if (location.dword_offset == 0x7fu) {
			scene_atlas_encoder = location;
		}
		log.Printf("BC1 atlas encoder reads its source after the preceding draw and acquire. "
		           "Captured descriptors and constants are pre-submission snapshots.\n");
		return CaptureImagePipeline(capture, SceneAtlasEncoder, dispatch, earlier, untracked_write);
	}
	if (atlas_launch && SceneAtlasRelativeOffset(scene_atlas_encoder, location) == SceneAtlasTailOffsets.back() &&
	    dispatch.rsrc1 == 0x402c0040u && dispatch.rsrc2 == 0x984u &&
	    dispatch.launch.counts == std::array {31u, 17u, 1u}) {
		const auto local = VolumeCaptureRoot(dispatch, 0);
		log.Printf("BC1 atlas tail root prefix captured for analysis; no resource layout or write range is inferred.\n");
		CaptureTexture(capture, "cs-atlas-tail-srt-before.prefix.bin", MemoryRange {local, 0x40u},
		               earlier, untracked_write);
		return {};
	}
	if (program->scratch_size_dwords == 0 && dispatch.rsrc3 == 0) {
		const auto is_scene = [&](const SceneComputeCapture& profile) {
			return program->hash == profile.hash && program->words.size() == profile.words &&
			       dispatch.rsrc1 == profile.rsrc1 && dispatch.rsrc2 == profile.rsrc2 &&
			       dispatch.launch.initiator == profile.initiator;
		};
		const bool zero_start = std::ranges::all_of(dispatch.start, [](auto value) { return value.value_or(0u) == 0u; });
		if (zero_start && is_scene(AssetRemap) && dispatch.launch.counts == std::array {12u, 1u, 1u} &&
		    dispatch.thread_registers == std::array<std::optional<uint32_t>, 3> {256u, 1u, 1u}) {
			return CaptureAssetRemap(capture, dispatch, earlier, untracked_write);
		}
		if (zero_start && is_scene(AssetQuantization) && dispatch.launch.counts == std::array {2u, 1u, 1u} &&
		    dispatch.thread_registers == std::array<std::optional<uint32_t>, 3> {1024u, 1u, 1u} &&
		    dispatch.user_sgprs[3] == 0u) {
			return CaptureSceneCompute(capture, AssetQuantization, dispatch, earlier, untracked_write, 0u);
		}
		if (zero_start && is_scene(AssetNormals) && dispatch.launch.counts == std::array {7u, 1u, 1u} &&
		    dispatch.thread_registers == std::array<std::optional<uint32_t>, 3> {256u, 2u, 1u}) {
			return CaptureSceneCompute(capture, AssetNormals, dispatch, earlier, untracked_write, 0u);
		}
		if (zero_start && is_scene(Fp16ReductionResolve) && dispatch.launch.counts == std::array {1u, 1u, 1u} &&
		    dispatch.thread_registers == std::array<std::optional<uint32_t>, 3> {32u, 1u, 1u}) {
			return CaptureSceneCompute(capture, Fp16ReductionResolve, dispatch, earlier, untracked_write);
		}
		if (zero_start && is_scene(Fp16ImageCompose) && dispatch.launch.counts == std::array {16u, 16u, 1u} &&
		    dispatch.thread_registers == std::array<std::optional<uint32_t>, 3> {8u, 8u, 1u}) {
			return CaptureSceneCompute(capture, Fp16ImageCompose, dispatch, earlier, untracked_write, 4u, 2u);
		}
		if (zero_start && is_scene(Fp16SceneVolume) && dispatch.launch.counts == std::array {32u, 32u, 2u} &&
		    dispatch.thread_registers == std::array<std::optional<uint32_t>, 3> {4u, 4u, 4u}) {
			return CaptureFp16SceneVolume(capture, dispatch, earlier, untracked_write);
		}
		if (zero_start && is_scene(SceneTileResolve) && dispatch.launch.counts == std::array {64u, 64u, 1u} &&
		    dispatch.thread_registers == std::array<std::optional<uint32_t>, 3> {8u, 8u, 1u}) {
			return CaptureSceneCompute(capture, SceneTileResolve, dispatch, earlier, untracked_write, 4u, 2u);
		}
		if (zero_start && is_scene(SceneWorklistSeed) && dispatch.launch.counts == std::array {1u, 1u, 1u} &&
		    dispatch.thread_registers == std::array<std::optional<uint32_t>, 3> {1u, 1u, 1u}) {
			return CaptureSceneCompute(capture, SceneWorklistSeed, dispatch, earlier, untracked_write);
		}
		if (zero_start && is_scene(SceneWorklistBuild) && dispatch.launch.counts == std::array {2u, 2u, 1u} &&
		    dispatch.thread_registers == std::array<std::optional<uint32_t>, 3> {8u, 8u, 1u}) {
			return CaptureSceneCompute(capture, SceneWorklistBuild, dispatch, earlier, untracked_write);
		}
		if (zero_start && dispatch.launch.counts == std::array {16u, 16u, 1u} &&
		    dispatch.thread_registers == std::array<std::optional<uint32_t>, 3> {8u, 8u, 1u}) {
			if (is_scene(SceneComposite)) {
				return CaptureSceneCompute(capture, SceneComposite, dispatch, earlier, untracked_write, 4u, 2u);
			}
			if (is_scene(SceneCompositeMips)) {
				return CaptureSceneCompute(capture, SceneCompositeMips, dispatch, earlier, untracked_write);
			}
			if (is_scene(SceneLightingExpand)) {
				return CaptureSceneCompute(capture, SceneLightingExpand, dispatch, earlier, untracked_write);
			}
		}
		if (zero_start && is_scene(SceneMaterialTail) && dispatch.launch.counts[1] == 1u && dispatch.launch.counts[2] == 1u &&
		    (dispatch.launch.counts[0] == 1u || dispatch.launch.counts[0] == 2u ||
		     dispatch.launch.counts[0] == 4u || dispatch.launch.counts[0] == 5u) &&
		    dispatch.thread_registers == std::array<std::optional<uint32_t>, 3> {32u, 1u, 1u}) {
			return CaptureSceneMaterialTail(capture, dispatch, earlier, untracked_write);
		}
		const auto scene = std::ranges::find_if(SceneComputeCaptures, is_scene);
		if (scene != SceneComputeCaptures.end()) {
			return CaptureSceneCompute(capture, *scene, dispatch, earlier, untracked_write);
		}
	}
	if (program->scratch_size_dwords == 0 && dispatch.launch.initiator == 0x41u && dispatch.rsrc3 == 0) {
		if (program->hash == 0xc6febe6d0346d933ull && program->words.size() == 1256u &&
		    dispatch.rsrc1 == 0x402c014du && dispatch.rsrc2 == 0x138cu) {
			return CaptureWorldCluster(capture, dispatch, earlier, untracked_write);
		}
		if (program->hash == 0xf3ffc07608f55630ull && program->words.size() == 120u &&
		    dispatch.rsrc1 == 0x402c0081u && dispatch.rsrc2 == 0x988u &&
		    dispatch.launch.counts == std::array {320u, 180u, 1u} &&
		    dispatch.thread_registers == std::array<std::optional<uint32_t>, 3> {8u, 8u, 1u} &&
		    std::ranges::all_of(dispatch.start, [](auto value) { return value.value_or(0u) == 0u; })) {
			return CaptureTileBinWorklist(capture, dispatch, earlier, untracked_write, index_image_budget);
		}
		if (program->hash == 0x674fe2e2f701948bull && program->words.size() == 60u &&
		    dispatch.rsrc1 == 0x402c00c1u && dispatch.rsrc2 == 0x00000ba0u &&
		    dispatch.thread_registers == std::array<std::optional<uint32_t>, 3> {8u, 8u, 1u}) {
			return CaptureResonanceVolumeUpload(capture, dispatch, earlier, untracked_write);
		}
		if (program->hash == 0x6561730ac5dd9232ull && program->words.size() == 12u &&
		    dispatch.rsrc1 == 0x402c0040u && dispatch.rsrc2 == 0x90u &&
		    dispatch.launch.counts == std::array {16u, 1u, 1u} &&
		    dispatch.thread_registers == std::array<std::optional<uint32_t>, 3> {64u, 1u, 1u}) {
			return CaptureResonanceBufferFill(capture, dispatch, earlier, untracked_write);
		}
		const auto packed = std::ranges::find_if(PackedGridCaptures, [&](const auto& profile) {
			return program->hash == profile.hash && program->words.size() == profile.words &&
			       MatchesPackedGridRegisters(profile, dispatch);
		});
		if (packed != PackedGridCaptures.end()) {
			return CapturePackedGrid(capture, *packed, dispatch, earlier, untracked_write);
		}
	}
	const auto groups_z = dispatch.launch.counts[2];
	const bool volume_launch = program->scratch_size_dwords == 0 && dispatch.launch.initiator == 0x41u &&
	                           dispatch.rsrc3 == 0u && (groups_z == 8u || groups_z == 16u) &&
	                           dispatch.launch.counts == std::array {16u, 16u, groups_z} &&
	                           dispatch.thread_registers == std::array<std::optional<uint32_t>, 3> {4u, 4u, 4u} &&
	                           std::ranges::all_of(dispatch.start, [](auto value) { return value.value_or(0) == 0; });
	const auto seed_flags = dispatch.user_sgprs[7];
	const bool volume_seed_flags = groups_z == 8u ? seed_flags && *seed_flags <= 3u
	                                              : seed_flags == 13u || seed_flags == 15u;
	if (volume_launch && program->hash == 0x709a45954a5d601aull && program->words.size() == 368u &&
	    dispatch.rsrc1 == 0x402c0205u && dispatch.rsrc2 == 0x1390u && volume_seed_flags) {
		return CaptureVolumeSeed(capture, dispatch, earlier, untracked_write);
	}
	const auto auxiliary_groups = dispatch.launch.counts;
	const bool auxiliary_seed = program->scratch_size_dwords == 0 && dispatch.launch.initiator == 0x41u &&
	                            dispatch.rsrc1 == 0x402c01c6u && dispatch.rsrc2 == 0xb8cu && dispatch.rsrc3 == 0u &&
	                            dispatch.thread_registers == std::array<std::optional<uint32_t>, 3> {8u, 4u, 1u} &&
	                            std::ranges::all_of(dispatch.start, [](auto value) { return value.value_or(0) == 0; });
	if (auxiliary_seed &&
	    ((auxiliary_groups == std::array {8u, 8u, 2u} &&
	      ((program->hash == 0x0e630df75477aca1ull && program->words.size() == 408u) ||
	       (program->hash == 0xfdeb816aa6ced49aull && program->words.size() == 404u))) ||
	     (auxiliary_groups == std::array {8u, 16u, 2u} &&
	      program->hash == 0xf28ae73ca368ee89ull && program->words.size() == 408u))) {
		return CaptureVolumeAuxiliarySeed(capture, dispatch, earlier, untracked_write);
	}
	if (volume_launch && program->hash == 0xe6e6837722e138d5ull && program->words.size() == 36u &&
	    dispatch.rsrc1 == 0x402c00c2u && dispatch.rsrc2 == 0x1388u) {
		return CaptureVolumeCopy(capture, dispatch, earlier, untracked_write);
	}
	// Both captured propagation launches use the same bytecode and resource layout.
	if (volume_launch && program->hash == 0xca18b2b016a5f93aull && program->words.size() == 840u &&
	    dispatch.rsrc1 == 0x402c02c9u && dispatch.rsrc2 == 0x138cu) {
		return CaptureVolumePropagation(capture, dispatch, earlier, untracked_write);
	}
	if (volume_launch && groups_z == 16u && program->hash == 0x92dfdf42517fd60cull &&
	    program->words.size() == 1028u && dispatch.rsrc1 == 0x402c0249u && dispatch.rsrc2 == 0x138cu) {
		return CaptureVolumePropagation(capture, dispatch, earlier, untracked_write, true);
	}
	if (volume_launch && program->hash == 0x3027c733cffde0aeull && program->words.size() == 780u &&
	    dispatch.rsrc1 == 0x402c0208u && dispatch.rsrc2 == 0x3138cu) {
		return CaptureVolumeFilter(capture, dispatch, earlier, untracked_write);
	}
	if (volume_launch && groups_z == 16u && program->hash == 0xff8294f5923bb5f6ull &&
	    program->words.size() == 576u && dispatch.rsrc1 == 0x402c0247u && dispatch.rsrc2 == 0x3138cu) {
		return CaptureVolumeFilter(capture, dispatch, earlier, untracked_write, true);
	}
	if (program->scratch_size_dwords == 0 && program->hash == 0x865dd729ccaebc7dull &&
	    program->words.size() == 164u && dispatch.launch.initiator == 0x41u &&
	    dispatch.rsrc1 == 0x402c0102u && dispatch.rsrc2 == 0x1392u && dispatch.rsrc3 == 0u &&
	    dispatch.launch.counts == std::array {14u, 14u, 14u} &&
	    dispatch.thread_registers == std::array<std::optional<uint32_t>, 3> {4u, 4u, 4u}) {
		return CaptureVolumeReduction(capture, dispatch, earlier, untracked_write);
	}
	if (volume_launch && program->hash == 0x53678546e373e8e7ull && program->words.size() == 148u &&
	    dispatch.rsrc1 == 0x402c0083u && dispatch.rsrc2 == 0x1138cu) {
		return CaptureVolumeRelaxation(capture, dispatch, earlier, untracked_write);
	}
	if (volume_launch && program->hash == 0x2cb9229e84df449cull && program->words.size() == 180u &&
	    dispatch.rsrc1 == 0x402c00c3u && dispatch.rsrc2 == 0x1138cu) {
		return CaptureVolumeCorrection(capture, dispatch, earlier, untracked_write);
	}
	if (volume_launch && program->hash == 0x5726628aabef864bull && program->words.size() == 2012u &&
	    dispatch.rsrc1 == 0x402c020bu && dispatch.rsrc2 == 0x138eu) {
		return CaptureVolumeShapeForces(capture, dispatch, earlier, untracked_write);
	}
	if (volume_launch && groups_z == 16u) {
		if (program->hash == 0xcda581ed2c851c79ull && program->words.size() == 2696u &&
		    dispatch.rsrc1 == 0x402c030au && dispatch.rsrc2 == 0x138cu) {
			return CaptureVolumeRecombine(capture, dispatch, earlier, untracked_write);
		}
		const auto prep = std::ranges::find_if(VolumePreparationCaptures, [&](const auto& profile) {
			return program->hash == profile.hash && program->words.size() == profile.shader_dwords &&
			       dispatch.rsrc1 == profile.rsrc1 && dispatch.rsrc2 == profile.rsrc2;
		});
		if (prep != VolumePreparationCaptures.end() &&
		    (prep->role != VolumePreparation::BuildIndices ||
		     dispatch.user_sgprs[4] == 1u || dispatch.user_sgprs[4] == 2u)) {
			return CaptureVolumePreparation(capture, dispatch, *prep, earlier, untracked_write);
		}
	}
	if (program->hash == 0x46c32078de7135feull && program->words.size() == 20u &&
	    program->scratch_size_dwords == 0 && dispatch.launch.initiator == 0x41u &&
	    dispatch.rsrc1 == 0x402c0040u && dispatch.rsrc2 == 0x8u && dispatch.rsrc3 == 0u &&
	    dispatch.launch.counts == std::array {1u, 1u, 1u} &&
	    dispatch.thread_registers == std::array<std::optional<uint32_t>, 3> {1u, 1u, 1u} &&
	    std::ranges::all_of(dispatch.start, [](auto value) { return value.value_or(0) == 0; })) {
		return CaptureScalarReciprocals(capture, dispatch, earlier, untracked_write);
	}
	if (program->hash == 0x7163e8e80da3e373ull && program->words.size() == 16u &&
	    program->scratch_size_dwords == 0 && dispatch.launch.initiator == 0x41u &&
	    dispatch.rsrc1 == 0x402c0040u && dispatch.rsrc2 == 4u && dispatch.rsrc3 == 0u &&
	    dispatch.launch.counts == std::array {1u, 1u, 1u} &&
	    dispatch.thread_registers == std::array<std::optional<uint32_t>, 3> {1u, 1u, 1u} &&
	    std::ranges::all_of(dispatch.start, [](auto value) { return value.value_or(0) == 0; })) {
		return CaptureTileListArguments(capture, dispatch, earlier, untracked_write);
	}
	if (program->hash == 0xcfc1bfc6538b0b05ull && program->words.size() == 452u &&
	    program->scratch_size_dwords == 0) {
		return CaptureDepthReduction(capture, dispatch, earlier, untracked_write);
	}
	if (program->scratch_size_dwords == 0u && dispatch.launch.initiator == 0x41u &&
	    dispatch.rsrc1 == 0x402c00c3u && dispatch.rsrc2 == 0x990u && dispatch.rsrc3 == 0u &&
	    dispatch.launch.counts == std::array {128u, 64u, 1u} &&
	    dispatch.thread_registers == std::array<std::optional<uint32_t>, 3> {8u, 8u, 1u} &&
	    std::ranges::all_of(dispatch.start, [](auto value) { return value.value_or(0u) == 0u; }) &&
	    dispatch.user_sgprs[4] == 0x3a800000u && dispatch.user_sgprs[5] == 0x3b000000u &&
	    dispatch.user_sgprs[6] == 0x39cccccdu && dispatch.user_sgprs[7] == 0x3a360b61u) {
		capture.Manifest().Printf("Archived depth-reduction launch. Capture candidate bindings for shader inspection.\n");
		CaptureDepthReduction(capture, dispatch, earlier, untracked_write, true);
		return {};
	}
	const bool depth_pyramid_four = program->hash == 0xe86d8b83c44afaf7ull && program->words.size() == 100u;
	const bool depth_pyramid_two = program->hash == 0x37926200310d8b5dull && program->words.size() == 68u;
	if ((depth_pyramid_four || depth_pyramid_two) && program->scratch_size_dwords == 0 &&
	    dispatch.launch.initiator == 0x41u && dispatch.rsrc1 == 0x402c00c1u && dispatch.rsrc2 == 0x98cu) {
		return CaptureDepthPyramid(capture, dispatch, depth_pyramid_four, earlier, untracked_write);
	}
	const auto groups = dispatch.launch.counts[0];
	if (program->hash == 0x0d5b15f9e3a2c2d9ull && program->words.size() == 64u &&
	    program->scratch_size_dwords == 0 && dispatch.launch.initiator == 0x41u &&
	    dispatch.rsrc1 == 0x402c0183u && dispatch.rsrc2 == 0x984u && dispatch.rsrc3 == 0u &&
	    (groups == 128u || groups == 8u || groups == 256u) &&
	    dispatch.launch.counts == std::array {groups, groups, 1u} &&
	    dispatch.thread_registers == std::array<std::optional<uint32_t>, 3> {8u, 8u, 1u}) {
		return CaptureMultiMipClear(capture, dispatch, earlier, untracked_write);
	}
	// The measured preceding HTILE update embeds its writable V# in SGPR0..3.
	if (program->hash == 0x9ccc0a7ae8209510ull && program->words.size() == 48u &&
	    program->scratch_size_dwords == 0 && dispatch.launch.initiator == 0x61u &&
	    dispatch.launch.counts == std::array {18432u, 1u, 1u} &&
	    dispatch.user_sgprs[0] && dispatch.user_sgprs[1] && dispatch.user_sgprs[2] == 18432u &&
	    dispatch.user_sgprs[3] == 0x00005204u) {
		const auto hi = *dispatch.user_sgprs[1];
		const MemoryRange htile {NeoPm4::DecodeAddress(*dispatch.user_sgprs[0], hi & 0xffffu),
		                         uint64_t {dispatch.launch.counts[0]} * 16u};
		if (hi >> 16u == 16u && (htile.address & 0x7fffu) == 0 && ValidRange(htile)) {
			LogAllocation(log, "depth HTILE update destination", htile, earlier, untracked_write, true);
			return htile;
		}
	}
	if (program->scratch_size_dwords == 0 &&
	    ((program->hash == 0x6e02cb3ba0679e38ull && program->words.size() == 8u) ||
	     (program->hash == 0x7b387203887cec38ull && program->words.size() == 16u))) {
		return CaptureBufferPipeline(capture, {1, 1u, 0, std::nullopt, 0}, dispatch, earlier,
		                             untracked_write);
	}
	const auto visibility = std::ranges::find(VisibilityCaptures, program->hash, &VisibilityCapture::hash);
	if (capture_unclassified_roots && visibility != VisibilityCaptures.end() &&
	    program->words.size() == visibility->words && program->scratch_size_dwords == 0) {
		return CaptureVisibility(capture, *visibility, dispatch, earlier, untracked_write);
	}
	if (program->words.size() == 12u && program->scratch_size_dwords == 0) {
		if (program->hash == 0xbe05498c0fb4cac4ull) {
			return CaptureBufferPipeline(capture, {1, 1u, 0, std::nullopt, 0}, dispatch, earlier,
			                             untracked_write);
		}
		if (program->hash == 0xb3c1890e30ad9509ull) {
			return CaptureBufferPipeline(capture, {1, 1u, 0, 0u, 0}, dispatch, earlier, untracked_write);
		}
	}
	if (program->scratch_size_dwords == 0) {
		if (program->hash == 0x54440fa51594a0f0ull && program->words.size() == 32u) {
			return CaptureBufferPipeline(capture, {2, 0b11, 0, std::nullopt, 0}, dispatch, earlier,
			                             untracked_write);
		}
		if (program->hash == 0x368fb5e940c95104ull && program->words.size() == 44u) {
			return CaptureBufferPipeline(capture, {3, 0b110, 0, std::nullopt, 0}, dispatch, earlier,
			                             untracked_write);
		}
	}
	if (program->hash == 0xc438fb1232f4148aull && program->words.size() == 512u &&
	    program->scratch_size_dwords == 0) {
		return CaptureBufferPipeline(capture, {3, 0b111, 0x30u, 1u}, dispatch, earlier,
		                             untracked_write);
	}
	if (program->hash == 0xfd95496c880dedf7ull && program->words.size() == 340u &&
	    program->scratch_size_dwords == 0) {
		return CaptureBufferPipeline(capture, {2, 0b11, 0x2cu, std::nullopt}, dispatch, earlier,
		                             untracked_write);
	}
	if (program->hash == 0x6ab6344b391575dbull && program->words.size() == 24u &&
	    program->scratch_size_dwords == 0) {
		return CaptureBufferPipeline(capture, {2, 0b11, 0, std::nullopt}, dispatch, earlier,
		                             untracked_write);
	}
	const auto pipeline = std::ranges::find(ImagePipelineCaptures, program->hash,
	                                        &ImagePipelineCapture::hash);
	if (pipeline != ImagePipelineCaptures.end()) {
		if (program->words.size() != pipeline->shader_dwords || program->scratch_size_dwords != 0) {
			log.Printf("image pipeline CS has an unexpected program size or scratch allocation\n");
			return {};
		}
		log.Printf("image pipeline provenance spans whole allocations; saved backing is from before submission\n");
		return CaptureImagePipeline(capture, *pipeline, dispatch, earlier, untracked_write);
	}
	if (program->hash == NeoDccResources::ShaderHash) {
		const auto fill = NeoDccResources::Decode(dispatch);
		if (!fill) {
			log.Printf("DCC init does not have the verified inline V# and fill SGPR shape\n");
			return {};
		}
		log.Printf("DCC destination 0x%" PRIx64 " size %" PRIu64
		           " bytes, stride 16, records %u, U32x4, writable %u\n",
		           fill->destination.address, fill->destination.bytes, fill->descriptor[2],
		           LibKernel::Memory::CheckGuestMemoryRange(fill->destination.address,
		                                                    fill->destination.bytes, true));
		log.Printf("DCC V# and fill pattern originate from user SGPRs, with no guest memory VA\n");
		capture.Save("dcc-destination-vsharp.bin", 0, std::as_bytes(std::span(fill->descriptor)));
		capture.Save("dcc-fill-pattern.bin", 0, std::as_bytes(std::span(fill->pattern)));
		CaptureTexture(capture, "dcc-output-before.storage.bin", fill->destination, earlier,
		               untracked_write);
		return fill->destination;
	}
	const auto writer = std::ranges::find(NeoCurveResources::Profiles, program->hash,
	                                     &NeoCurveResources::Profile::hash);
	if (writer != NeoCurveResources::Profiles.end()) {
		if (program->words.size() != writer->shader_dwords || program->scratch_size_dwords != 0) {
			log.Printf("1D texture writer has an unexpected program size or scratch allocation\n");
			return {};
		}
		return CaptureTextureWriter(capture, *writer, dispatch, earlier, untracked_write);
	}
	if (program->hash != NeoLutResources::ShaderHash || !dispatch.user_sgprs[2] ||
	    !dispatch.user_sgprs[3]) {
		log.Printf("no qualified resource layout for this CS hash and user SGPR state\n");
		if (capture_unclassified_roots) {
			CaptureUnclassifiedRoots(capture, dispatch);
		}
		return {};
	}
	const auto srt = NeoPm4::DecodeAddress(*dispatch.user_sgprs[2], *dispatch.user_sgprs[3]);
	NeoLutResources::Srt words {};
	if (!capture.Read("cs-srt.bin", {srt, sizeof(words)}, words.data())) {
		return {};
	}
	ShaderTextureResource source;
	ShaderTextureResource output;
	std::memcpy(source.fields, words.data(), sizeof(source.fields));
	std::memcpy(output.fields, words.data() + 8, sizeof(output.fields));
	capture.Save("source-tsharp.bin", srt, std::as_bytes(std::span(source.fields)));
	capture.Save("output-tsharp.bin", AddOffset(srt, 0x20),
	             std::as_bytes(std::span(output.fields)));
	LogTexture(log, "source", source, false);
	LogTexture(log, "output", output, true);
	const auto layout = NeoLutResources::Describe(words);
	capture.Read("cs-uniform-0000-007c.bin", layout.constants[0]);
	capture.Read("cs-table-0720-098c.bin", layout.constants[1]);
	CaptureTexture(capture, "source-before.storage.bin", layout.source, earlier, untracked_write);
	CaptureTexture(capture, "output-before.storage.bin", layout.output, earlier, untracked_write);
	return layout.output;
}

CapturedWrites CaptureIndirectVisibility(Capture& capture, const NeoQueue::IndirectCompute& dispatch,
                                         std::span<const PriorWrite> earlier, bool untracked_write) {
	auto& log = capture.Manifest();
	log.Printf("6D9F indirect visibility snapshots are from before the rejected submission. "
	           "Argument values and append-list records must come from completed producers for replay.\n");
	CaptureTexture(capture, "indirect-arguments-before.bin", MemoryRange {dispatch.args_guest_va, 12u},
	               earlier, untracked_write);

	const MemoryRange global_view {AddOffset(VolumeCaptureRoot(dispatch, 0u), 0x20u), sizeof(ShaderBufferResource)};
	ShaderBufferResource table {};
	if (CaptureTexture(capture, "cs-6d9f-global-0020-vsharp.bin", global_view, earlier, untracked_write, table.fields)) {
		const auto range = VolumeBufferWindow(table, 0u, table.GetSize());
		LogAllocation(log, "6D9F dynamic buffer descriptor table", range.value_or(MemoryRange {}), earlier,
		              untracked_write, false);
		log.Printf("Dynamic table slots are selected from ordered append-list records.\n");
	}

	std::array<uint32_t, 0x78u / sizeof(uint32_t)> local {};
	const MemoryRange root {VolumeCaptureRoot(dispatch, 2u), sizeof(local)};
	if (!CaptureTexture(capture, "cs-6d9f-local-srt.bin", root, earlier, untracked_write, local.data()) ||
	    HasPriorVolumeWrite(root, earlier)) {
		return {};
	}
	const auto transform = NeoPm4::DecodeAddress(local[0x70u / 4u], local[0x74u / 4u]);
	if ((transform & 3u) == 0u) {
		CaptureTexture(capture, "cs-6d9f-transform-before.bin", MemoryRange {transform, 0x1a0u}, earlier,
		               untracked_write);
	}

	struct BufferBinding {
		uint32_t offset;
		uint32_t stride;
		uint32_t records;
		uint32_t format;
		const char* role;
		bool writable;
	};
	constexpr std::array bindings {
	    BufferBinding {0x00u, 4u, 0xe2u, 0x00014204u, "bucket counts", false},
	    BufferBinding {0x10u, 1u, 0x120u, 0x30005004u, "scalar state", false},
	    BufferBinding {0x20u, 16u, 0x8000u, 0x00005204u, "append list", false},
	    BufferBinding {0x50u, 4u, 0x40000u, 0x00014204u, "visibility output", true},
	    BufferBinding {0x60u, 1u, 0xe20u, 0x30005004u, "atomic output", true},
	};
	const auto count_rows = VisibilityDescriptor(local, 0x00u).NumRecords();
	const bool known_count = count_rows > 0u && count_rows <= 1447u;
	CapturedWrites outputs;
	for (const auto& binding: bindings) {
		const auto view = VisibilityDescriptor(local, binding.offset);
		const auto name = fmt::format("cs-6d9f-local-{:04x}", binding.offset);
		log.Printf("%s %s V# %08x %08x %08x %08x\n", name.c_str(), binding.role,
		           view.fields[0], view.fields[1], view.fields[2], view.fields[3]);
		const auto records = view.NumRecords();
		const bool measured_records = binding.offset == 0x00u ? known_count :
		                              binding.offset == 0x60u ? known_count && records == count_rows * 16u :
		                              records == binding.records;
		const auto range = view.Stride() != binding.stride || !measured_records ||
		                           view.fields[3] != binding.format
		                       ? std::nullopt
		                       : binding.offset == 0x10u ? VolumeBufferWindow(view, 0x44u, 8u)
		                                                 : VolumeBufferWindow(view, 0u, view.GetSize());
		LogAllocation(log, name.c_str(), range.value_or(MemoryRange {}), earlier, untracked_write, binding.writable);
		if (!range) {
			continue;
		}
		if (binding.writable) {
			outputs.Append(*range);
		}
		if (binding.offset == 0x10u) {
			CaptureTexture(capture, "cs-6d9f-local-0010-scalars-0044-004c.bin", range, earlier, untracked_write);
		} else if (range->bytes > 4096u && HasPriorVolumeWrite(*range, earlier)) {
			CaptureTexture(capture, (name + "-before.prefix.bin").c_str(),
			               MemoryRange {range->address, 4096u}, earlier, untracked_write);
		} else {
			capture.ReadVolumeBacking((name + "-before.storage.bin").c_str(), *range);
		}
	}

	ShaderTextureResource depth {};
	std::memcpy(depth.fields, local.data() + 0x30u / sizeof(uint32_t), sizeof(depth.fields));
	capture.Save("cs-6d9f-occlusion-tsharp.bin", AddOffset(root.address, 0x30u),
	             std::as_bytes(std::span(depth.fields)));
	LogTexture(log, "6D9F occlusion image", depth, false);
	const auto image = VisibilityOcclusionAllocation(depth);
	LogAllocation(log, "6D9F occlusion image", image.value_or(MemoryRange {}), earlier, untracked_write, false);
	if (image && !HasPriorVolumeWrite(*image, earlier)) {
		capture.ReadVolumeBacking("cs-6d9f-occlusion-before.storage.bin", *image);
	}
	log.Printf("Output envelopes are descriptor bounds. Exact stores depend on ordered arguments and records.\n");
	return outputs;
}

CapturedWrites CaptureIndirectDispatch(Capture& capture, const NeoQueue::IndirectCompute& dispatch,
                                       const NeoPm4::PacketLocation& location,
                                       std::span<const PriorWrite> earlier, bool untracked_write,
                                       bool capture_unclassified_roots) {
	capture.Manifest().Printf("DISPATCH_INDIRECT buffer 0x%" PRIx64 " DWORD 0x%zx header 0x%08x "
	                          "arguments 0x%" PRIx64 " initiator 0x%08x\n", location.buffer_guest_va,
	                          location.dword_offset, location.header, dispatch.args_guest_va,
	                          dispatch.initiator);
	const auto program = CaptureComputeProgram(capture, dispatch);
	if (!program) {
		return {};
	}
	constexpr auto VisibilityThreads = std::array<std::optional<uint32_t>, 3> {64u, 1u, 1u};
	if (program->type == Prospero::ShaderBinaryType::kCs && program->scratch_size_dwords == 0u &&
	    program->hash == 0x6d9f6f2cddeeabcaull && program->words.size() == 852u &&
	    dispatch.initiator == 0x41u && dispatch.rsrc1 == 0x402c0185u && dispatch.rsrc2 == 0x8cu &&
	    dispatch.rsrc3 == 0u && dispatch.thread_registers == VisibilityThreads &&
	    std::ranges::all_of(dispatch.start, [](auto value) { return value.value_or(0u) == 0u; })) {
		return CaptureIndirectVisibility(capture, dispatch, earlier, untracked_write);
	}
	constexpr auto FirstThreads = std::array<std::optional<uint32_t>, 3> {32u, 2u, 1u};
	constexpr auto SecondThreads = std::array<std::optional<uint32_t>, 3> {16u, 4u, 1u};
	if (program->scratch_size_dwords == 0u && dispatch.initiator == SceneIndirectLight.initiator &&
	    dispatch.rsrc1 == SceneIndirectLight.rsrc1 && dispatch.rsrc2 == SceneIndirectLight.rsrc2 && dispatch.rsrc3 == 0u &&
	    std::ranges::all_of(dispatch.start, [](auto value) { return value.value_or(0u) == 0u; }) &&
	    ((program->hash == SceneIndirectLight.hash && program->words.size() == SceneIndirectLight.words &&
	      dispatch.thread_registers == FirstThreads) ||
	     (program->hash == 0xe4ea1f79509364e7ull && program->words.size() == 1548u &&
	      dispatch.thread_registers == SecondThreads))) {
		CaptureTexture(capture, "indirect-arguments-before.bin", MemoryRange {dispatch.args_guest_va, 12u},
		               earlier, untracked_write);
		return CaptureSceneCompute(capture, SceneIndirectLight, dispatch, earlier, untracked_write);
	}
	if (program->scratch_size_dwords == 0 && program->hash == 0x7b387203887cec38ull &&
	    program->words.size() == 16u) {
		CaptureTexture(capture, "indirect-arguments-before.bin", MemoryRange {dispatch.args_guest_va, 12},
		               earlier, untracked_write);
		return CaptureBufferPipeline(capture, {1, 1u, 0, std::nullopt, 0}, dispatch, earlier,
		                             untracked_write);
	}
	if (program->scratch_size_dwords == 0 &&
	    ((program->hash == 0xb266c38aef99ada8ull && program->words.size() == 1064u) ||
	     (program->hash == 0x1ea29c1ce16971ebull && program->words.size() == 968u) ||
	     (program->hash == 0xc5b4611a45379050ull && program->words.size() == 952u))) {
		return CaptureIndirectCull(capture, dispatch, program->hash != 0xb266c38aef99ada8ull,
		                           program->hash == 0xc5b4611a45379050ull, false, earlier, untracked_write);
	}
	const bool static_plane_cull = program->hash == 0x98c5f94028e214d7ull && program->words.size() == 1140u;
	const bool clustered_plane_cull = program->hash == 0x101ed3c17cd4be30ull && program->words.size() == 996u;
	if (program->type == Prospero::ShaderBinaryType::kCs && program->scratch_size_dwords == 0u &&
	    (static_plane_cull || clustered_plane_cull)) {
		return CaptureIndirectCull(capture, dispatch, clustered_plane_cull, clustered_plane_cull, true,
		                           earlier, untracked_write);
	}
	if (program->hash != 0x33fe0755e36247a1ull || program->words.size() != 176u ||
	    program->scratch_size_dwords != 0) {
		if (capture_unclassified_roots) {
			capture.Read("indirect-arguments-before.bin", {dispatch.args_guest_va, 12});
			CaptureUnclassifiedRoots(capture, dispatch);
		}
		return {};
	}
	CaptureTexture(capture, "indirect-arguments-before.bin", MemoryRange {dispatch.args_guest_va, 12},
	               earlier, untracked_write);
	return CaptureBufferPipeline(capture, {4, 0b0111, 0x2cu, std::nullopt}, dispatch, earlier,
	                             untracked_write);
}

void RecordDrawWrite(const NeoGraphics::FirstDraw& draw, const NeoPm4::PacketLocation& location,
                     std::vector<PriorWrite>& writes, bool& untracked_write) {
	const auto context = [&](uint32_t reg) { return draw.context.Value(reg).value_or(0); };
	const auto address = [&](uint32_t low, uint32_t high) {
		return uint64_t {context(low)} << 8u | uint64_t {context(high) & 0xffu} << 40u;
	};
	const auto& color = draw.color0;
	if ((context(Pm4::CB_TARGET_MASK) & ~0xfu) != 0 || (context(Pm4::DB_DEPTH_CONTROL) & 7u) != 0) {
		untracked_write = true;
	}
	const auto depth_control = context(Pm4::DB_DEPTH_CONTROL);
	if ((depth_control == 0x00700766u || depth_control == 0x00700767u) &&
	    context(Pm4::DB_DEPTH_SIZE_XY) == 0x059f09ffu && context(Pm4::DB_Z_INFO) == 0x22900983u &&
	    context(Pm4::DB_STENCIL_INFO) == 0x20000181u && context(Pm4::DB_DEPTH_VIEW) == 0u) {
		TileSizeAlign depth {}, stencil {}, htile {};
		if (TileGetDepthSize(2560u, 1440u, Prospero::DepthFormat::kZ32F, Prospero::StencilFormat::k8UInt,
		                     true, stencil, htile, depth)) {
			const std::array planes {
			    MemoryRange {address(Pm4::DB_Z_WRITE_BASE, Pm4::DB_Z_WRITE_BASE_HI), depth.size},
			    MemoryRange {address(Pm4::DB_STENCIL_WRITE_BASE, Pm4::DB_STENCIL_WRITE_BASE_HI),
			                 depth_control & 1u ? stencil.size : 0u},
			    MemoryRange {address(Pm4::DB_HTILE_DATA_BASE, Pm4::DB_HTILE_DATA_BASE_HI), htile.size},
			};
			for (const auto& range: planes) {
				if (ValidRange(range)) {
					writes.push_back({range, location});
				}
			}
		}
	}
	// The measured point pass writes stencil with depth disabled and no color attachment.
	if (context(Pm4::DB_DEPTH_CONTROL) == 0x00700771u && context(Pm4::DB_DEPTH_SIZE_XY) == 0x07ff07ffu &&
	    context(Pm4::DB_Z_INFO) == 0x22900983u && context(Pm4::DB_STENCIL_INFO) == 0x20000181u &&
	    context(Pm4::DB_DEPTH_VIEW) == 0u) {
		TileSizeAlign depth {}, stencil {}, htile {};
		if (TileGetDepthSize(2048u, 2048u, Prospero::DepthFormat::kZ32F, Prospero::StencilFormat::k8UInt,
		                     true, stencil, htile, depth)) {
			const MemoryRange range {address(Pm4::DB_STENCIL_WRITE_BASE, Pm4::DB_STENCIL_WRITE_BASE_HI),
			                         stencil.size};
			if (ValidRange(range)) {
				writes.push_back({range, location});
			}
		}
	}
	if (color.write_mask == 0) {
		return;
	}
	const bool compressed_color = color.info == 0x10008028u || color.info == 0x10008628u;
	const bool typed_mip_zero = color.attrib3 == 0x4dc6c000u && color.dcc_control == 0x48u &&
	                            context(Pm4::CB_COLOR0_VIEW) == 0u;
	const bool r8 = typed_mip_zero && color.info == 0x8004u && color.width == 64u && color.height == 64u;
	const bool rg16f = typed_mip_zero && color.info == 0x40714u &&
	                   color.width == 512u && color.height == 512u;
	const bool r16 = typed_mip_zero && color.info == 0x800cu &&
	                 color.width == 2048u && color.height == 2048u;
	const auto bytes_per_pixel = r8 ? 1u : r16 ? 2u : 4u;
	TileSizeAlign size {};
	if (!(color.info == 0x8028u || compressed_color || r8 || rg16f || r16) || color.attrib != 0 ||
	    !TileGetRenderTargetSize(color.width, color.height,
	                             TileGetRenderTargetPitch(color.width, bytes_per_pixel), bytes_per_pixel,
	                             size) ||
	    !ValidRange({color.base_guest_va, size.size})) {
		untracked_write = true;
		return;
	}
	writes.push_back({{color.base_guest_va, size.size}, location});
	if (compressed_color) {
		const bool render_tile =
		    KYTY_PM4_GET(color.attrib3, CB_COLOR0_ATTRIB3, COLOR_SW_MODE) ==
		    static_cast<uint32_t>(Prospero::TileMode::kRenderTarget);
		if (render_tile && TileGetDccSize(color.width, color.height, 1, 4,
		                                 KYTY_PM4_GET(color.attrib2, CB_COLOR0_ATTRIB2, MAX_MIP) + 1u,
		                                 Prospero::TileMode::kRenderTarget, size)) {
			const MemoryRange range {address(Pm4::CB_COLOR0_DCC_BASE, Pm4::CB_COLOR0_DCC_BASE_EXT),
			                         size.size};
			if (ValidRange(range)) {
				writes.push_back({range, location});
				return;
			}
		}
		untracked_write = true;
	}
}

} // namespace

bool NeoCurveResources::MatchesLaunch(const NeoQueue::DirectCompute& dispatch) {
	constexpr std::array groups {32u, 1u, 1u};
	constexpr std::array<std::optional<uint32_t>, 3> threads {128u, 1u, 1u};
	return dispatch.program_guest_va && dispatch.launch.counts == groups &&
	       dispatch.launch.initiator == 0x41u && dispatch.thread_registers == threads &&
	       dispatch.rsrc1 == 0x402c0082u && dispatch.rsrc2 == 0x88u && dispatch.rsrc3 == 0u &&
	       std::ranges::all_of(dispatch.start, [](auto value) { return value.value_or(0) == 0; }) &&
	       std::ranges::all_of(std::span(dispatch.user_sgprs).first<4>(),
	                           [](auto value) { return value.has_value(); });
}

std::optional<NeoCurveResources::Layout>
NeoCurveResources::Decode(const Srt& words, const Profile& profile) {
	ShaderBufferResource coefficients;
	ShaderTextureResource output;
	std::memcpy(coefficients.fields, words.data(), sizeof(coefficients.fields));
	std::memcpy(output.fields, words.data() + 4, sizeof(output.fields));

	// Compare all captured descriptor bits except the relocatable base addresses.
	constexpr std::array output_view {0xc1600000u, 0x000003ffu, 0x80000204u, 0u,
	                                  0x00700000u, 0u, 0u};
	if ((coefficients.fields[1] & 0xffff0000u) != 0x00200000u ||
	    coefficients.fields[3] != 0x00005204u ||
	    coefficients.GetSize() != profile.coefficient_bytes ||
	    (output.fields[1] & ~0xffu) != output_view.front() ||
	    !std::equal(output_view.begin() + 1, output_view.end(), output.fields + 2)) {
		return std::nullopt;
	}
	const MemoryRange coefficient_range {coefficients.Base48(), profile.coefficient_bytes};
	const MemoryRange constants {NeoPm4::DecodeAddress(words[12], words[13]), sizeof(Constants)};
	const auto  output_range = TextureRange(output, Prospero::ImageType::kColor1D);
	if (!ValidRange(coefficient_range) || (coefficient_range.address & 15u) != 0 ||
	    !ValidRange(constants) || (constants.address & 7u) != 0 ||
	    !output_range || output_range->bytes != Width * sizeof(float)) {
		return std::nullopt;
	}
	return Layout {coefficient_range, constants, *output_range};
}

NeoLutResources::Layout NeoLutResources::Describe(const Srt& words) {
	ShaderTextureResource source;
	ShaderTextureResource output;
	std::memcpy(source.fields, words.data(), sizeof(source.fields));
	std::memcpy(output.fields, words.data() + 8, sizeof(output.fields));
	const auto uniform = NeoPm4::DecodeAddress(words[16], words[17]);
	const auto table   = NeoPm4::DecodeAddress(words[18], words[19]);
	return {{Range {uniform, 0x7c}, Range {AddOffset(table, 0x720), 0x98c - 0x720}},
	        TextureRange(source, Prospero::ImageType::kColor2D),
	        TextureRange(output, Prospero::ImageType::kColor3D)};
}

bool NeoLutResources::MatchesVerifiedTextureViews(const Srt& words) {
	// Compare the complete measured views apart from their relocatable base addresses.
	constexpr std::array rgba32f_source {
	    0x44d00000u, 0x00004000u, 0x90100facu, 0u, 0x00700000u, 0u, 0u,
	};
	constexpr std::array rgba8_source {
	    0x03800000u, 0x00000000u, 0x90500facu, 0u, 0x00700000u, 0u, 0u,
	};
	constexpr std::array output {
	    0x04700000u, 0x00080008u, 0xa0500facu, 0x20u, 0x00700000u, 0u, 0u,
	};
	const auto matches = [&](size_t offset, const auto& expected) {
		return (words[offset] & ~0xffu) == expected.front() &&
		       std::equal(expected.begin() + 1, expected.end(), words.begin() + offset + 1u);
	};
	return (matches(1u, rgba32f_source) || matches(1u, rgba8_source)) && matches(9u, output);
}

std::optional<NeoDccResources::Fill>
NeoDccResources::Decode(const NeoQueue::DirectCompute& dispatch) {
	Fill fill {};
	for (size_t index = 0; index < fill.descriptor.size(); ++index) {
		if (!dispatch.user_sgprs[index] || !dispatch.user_sgprs[index + 4u]) {
			return std::nullopt;
		}
		fill.descriptor[index] = *dispatch.user_sgprs[index];
		fill.pattern[index]    = *dispatch.user_sgprs[index + 4u];
	}
	ShaderBufferResource resource;
	std::memcpy(resource.fields, fill.descriptor.data(), sizeof(resource.fields));
	fill.destination = {resource.Base48(), resource.GetSize()};
	const auto records = resource.NumRecords();
	if (resource.Stride() != 16 || !SupportedInvocations(records) ||
	    dispatch.launch.counts != std::array {records, 1u, 1u} ||
	    resource.fields[3] != 0x0004bfacu || resource.SwizzleEnabled() ||
	    !ValidRange(fill.destination) || (fill.destination.address & 15u) != 0u) {
		return std::nullopt;
	}
	return fill;
}

void CaptureNeoPackedGridPreflight(const NeoQueue::Plan& plan, uint64_t submission_guest_va,
                                   uint64_t anchor_ib, uint64_t fence_guest_va) {
	if (!Config::GraphicsDebugDumpEnabled() || plan.operations.empty() || anchor_ib == 0u ||
	    fence_guest_va == 0u || plan.operations.front().location.buffer_guest_va != anchor_ib) {
		return;
	}
	constexpr size_t MaxCaptures = 8u;
	constexpr size_t MaxOperations = 4096u;
	constexpr size_t MaxCandidates = 512u;
	static std::atomic<size_t> next_capture {0u};
	if (next_capture.load() >= MaxCaptures) {
		return;
	}
	const auto capture_id = next_capture.fetch_add(1u);
	if (capture_id >= MaxCaptures) {
		return;
	}
	const auto folder = Config::GetShaderLogFolder() / "neo-packed-grid-preflight" /
	                    fmt::format("{:02d}-{:012x}-{:012x}", capture_id, submission_guest_va, anchor_ib);
	size_t remaining_code_bytes = 0x10000u;
	VolumeBackingFiles unused_backing;
	Capture capture(folder, remaining_code_bytes, unused_backing);
	if (!capture.IsOpen()) {
		return;
	}
	auto& log = capture.Manifest();
	log.Printf("Packed-grid metadata before checkpoint execution. SRT and scalar words are snapshots; "
	           "later ordered producers may change them. Payload and after-state are omitted. "
	           "Unprogrammed launch fields are shown as zero.\n");
	log.Printf("submission VA 0x%" PRIx64 " anchor IB 0x%" PRIx64 " fence VA 0x%" PRIx64 "\n",
	           submission_guest_va, anchor_ib, fence_guest_va);
	const auto ops = std::span(plan.operations).first(std::min(plan.operations.size(), MaxOperations));
	std::set<uint64_t> saved_shaders;
	size_t candidates = 0;
	size_t captured = 0;
	bool logged_candidate_limit = false;
	for (const auto& op: ops) {
		const auto& location = op.location;
		if (location.buffer_guest_va != anchor_ib) {
			continue;
		}
		if (const auto* release = std::get_if<NeoQueue::Release>(&op.value);
		    release && release->barrier.address == fence_guest_va) {
			log.Printf("release DWORD 0x%zx control 0x%08x actions 0x%08x data %u value 0x%" PRIx64 "\n",
			           location.dword_offset, release->barrier.control, release->barrier.actions,
			           static_cast<unsigned>(release->data), release->value);
		}
		if (const auto* wait = std::get_if<NeoQueue::Wait>(&op.value); wait && wait->address == fence_guest_va) {
			log.Printf("wait DWORD 0x%zx reference 0x%08" PRIx64 " mask 0x%08" PRIx64 " comparison %u\n",
			           location.dword_offset, wait->reference, wait->mask,
			           static_cast<unsigned>(wait->comparison));
		}
		if (const auto* barrier = std::get_if<NeoQueue::Barrier>(&op.value);
		    barrier && barrier->kind == NeoQueue::BarrierKind::AcquireMemory) {
			log.Printf("acquire DWORD 0x%zx control 0x%08x actions 0x%08x\n",
			           location.dword_offset, barrier->control, barrier->actions);
		}
		const auto* dispatch = std::get_if<NeoQueue::DirectCompute>(&op.value);
		if (!dispatch) {
			continue;
		}
		log.Printf("launch DWORD 0x%zx header 0x%08x counts %u %u %u initiator 0x%08x "
		           "program VA 0x%" PRIx64 " rsrc %08x/%08x/%08x threads %u %u %u\n",
		           location.dword_offset, location.header, dispatch->launch.counts[0], dispatch->launch.counts[1],
		           dispatch->launch.counts[2], dispatch->launch.initiator, dispatch->program_guest_va.value_or(0u),
		           dispatch->rsrc1.value_or(0u), dispatch->rsrc2.value_or(0u), dispatch->rsrc3.value_or(0u),
		           dispatch->thread_registers[0].value_or(0u), dispatch->thread_registers[1].value_or(0u),
		           dispatch->thread_registers[2].value_or(0u));
		if (!dispatch->program_guest_va || dispatch->launch.initiator != 0x41u || dispatch->rsrc3 != 0u) {
			continue;
		}
		size_t max_words = 0u;
		for (const auto& candidate: PackedGridCaptures) {
			if (MatchesPackedGridRegisters(candidate, *dispatch)) {
				max_words = std::max(max_words, candidate.words);
			}
		}
		if (max_words == 0u) {
			continue;
		}
		if (candidates == MaxCandidates) {
			if (!logged_candidate_limit) {
				log.Printf("Stopped snapshot reads after %zu candidate dispatches\n", candidates);
				logged_candidate_limit = true;
			}
			continue;
		}
		++candidates;
		const auto program_va = *dispatch->program_guest_va;
		const auto program = ShaderCopyGuestProgram(program_va, max_words);
		const auto profile = std::ranges::find_if(PackedGridCaptures, [&](const auto& candidate) {
			return program && program->hash == candidate.hash && program->words.size() == candidate.words &&
			       MatchesPackedGridRegisters(candidate, *dispatch);
		});
		if (!program || program->type != Prospero::ShaderBinaryType::kCs || program->scratch_size_dwords != 0u ||
		    profile == PackedGridCaptures.end()) {
			log.Printf("candidate DWORD 0x%zx program VA 0x%" PRIx64 " unrecognized code snapshot\n",
			           location.dword_offset, program_va);
			continue;
		}
		const auto name = fmt::format("CS_{:016x}.bin", program->hash);
		log.Printf("dispatch DWORD 0x%zx header 0x%08x groups %u %u %u initiator 0x%08x "
		           "program VA 0x%" PRIx64 " hash %016" PRIx64 " DWORDs %zu\n",
		           location.dword_offset, location.header, dispatch->launch.counts[0],
		           dispatch->launch.counts[1], dispatch->launch.counts[2], dispatch->launch.initiator,
		           program_va, program->hash, program->words.size());
		if (!saved_shaders.contains(program->hash) &&
		    capture.Save(name.c_str(), program_va, std::as_bytes(std::span(program->words)))) {
			saved_shaders.insert(program->hash);
		}
		LogComputeRegisters(log, *dispatch);
		LogPackedGridPreflightBindings(log, *profile, *dispatch);
		++captured;
	}
	if (ops.size() < plan.operations.size()) {
		log.Printf("Examined the first %zu of %zu ordered operations\n", ops.size(), plan.operations.size());
	}
	log.Printf("Captured %zu recognized dispatches and %zu unique program files\n", captured, saved_shaders.size());
}

void CaptureNeoHdr2064Preflight(const NeoQueue::IndirectCompute& dispatch,
                               const NeoPm4::PacketLocation& location, const NeoQueue::Release& release,
                               uint64_t submission_guest_va, size_t retired_write_count,
                               NeoHdr2064CaptureRead read, const void* context) {
	if (!Config::GraphicsDebugDumpEnabled() || !dispatch.program_guest_va || !read ||
	    location.header != 0xc0011600u || dispatch.initiator != 0x8041u ||
	    dispatch.rsrc1 != 0x402c0183u || dispatch.rsrc2 != 0x88u || dispatch.rsrc3 != 0u ||
	    dispatch.thread_registers != std::array<std::optional<uint32_t>, 3> {32u, 1u, 1u} ||
	    std::ranges::any_of(dispatch.start, [](auto value) { return value.value_or(0u) != 0u; })) {
		return;
	}
	const auto program = ShaderCopyGuestProgram(*dispatch.program_guest_va, 628u);
	if (!program || program->hash != 0x20644393a7cac91bull || program->words.size() != 628u ||
	    program->type != Prospero::ShaderBinaryType::kCs || program->scratch_size_dwords != 0u) {
		return;
	}
	constexpr size_t MaxCaptures = 4u;
	static std::atomic<size_t> capture_count {0u};
	if (capture_count.fetch_add(1u) >= MaxCaptures) {
		return;
	}
	const auto folder = Config::GetShaderLogFolder() / "neo-hdr-2064-preflight" /
	                    fmt::format("{:012x}-{:012x}-{:04x}", submission_guest_va,
	                                location.buffer_guest_va, location.dword_offset);
	size_t remaining = 0x300000u;
	VolumeBackingFiles unused_backing;
	Capture capture(folder, remaining, unused_backing);
	if (!capture.IsOpen()) {
		return;
	}
	auto& log = capture.Manifest();
	log.Printf("2064 before original dispatch, after checked producer checkpoint retirement\n");
	log.Printf("submission VA 0x%" PRIx64 " IB 0x%" PRIx64 " dword offset 0x%zx header 0x%08x\n",
	           submission_guest_va, location.buffer_guest_va, location.dword_offset, location.header);
	log.Printf("release VA 0x%" PRIx64 " value 0x%" PRIx64 " control 0x%08x actions 0x%08x retired writes %zu\n",
	           release.barrier.address, release.value, release.barrier.control, release.barrier.actions,
	           retired_write_count);
	log.Printf("initiator 0x%08x threads 32 1 1 start 0 0 0 rsrc 0x402c0183 0x00000088 0x00000000\n",
	           dispatch.initiator);
	std::array<uint32_t, 4> users {};
	for (size_t i = 0; i < users.size(); ++i) {
		users[i] = dispatch.user_sgprs[i].value_or(0u);
	}
	log.Printf("user %08x %08x %08x %08x\n", users[0], users[1], users[2], users[3]);
	capture.Save("2064-program.bin", *dispatch.program_guest_va, std::as_bytes(std::span(program->words)));
	using Role = NeoHdr2064ReadRole;
	using Origin = NeoHdr2064ReadOrigin;
	const auto origin_name = [](Origin origin) {
		switch (origin) {
			case Origin::CurrentMapping: return "current-mapping-no-raw-writer";
			case Origin::RetiredWrite: return "covered-by-current-retired-write";
			case Origin::MixedRetired: return "mixed-current-mapping-and-retired-write";
			case Origin::Bb3bState: return "retired-BB3B-slot-state";
			case Origin::Hdr8448Arguments: return "retired-8448-arguments";
			case Origin::Hdr8448Counts: return "retired-8448-counts";
			case Origin::Hdr8de9Packed: return "retired-8DE9-packed-records";
		}
		return "unknown";
	};
	const auto save = [&](const std::string& file, MemoryRange range, Role role, void* output = nullptr) {
		if (!ValidRange(range) || (range.address & 3u) != 0u ||
		    range.bytes > 0xa0000u || range.bytes > capture.Remaining()) {
			log.Printf("%s VA 0x%" PRIx64 " size %" PRIu64 " outside bounded 2064 window\n",
			           file.c_str(), range.address, range.bytes);
			return false;
		}
		std::vector<std::byte> data(static_cast<size_t>(range.bytes));
		const auto snapshot = read(context, role, range.address, data.data(), data.size());
		if (!snapshot) {
			log.Printf("%s VA 0x%" PRIx64 " size %" PRIu64 " missing current mapped bytes or required producer\n",
			           file.c_str(), range.address, range.bytes);
			return false;
		}
		log.Printf("%s provenance %s", file.c_str(), origin_name(snapshot->origin));
		if (snapshot->write_index) {
			log.Printf(" raw write index %zu", *snapshot->write_index);
		}
		log.Printf("\n");
		if (!capture.Save(file.c_str(), range.address, data)) {
			return false;
		}
		if (output) {
			std::memcpy(output, data.data(), data.size());
		}
		return true;
	};

	std::array<uint32_t, 3> args {};
	if (save("2064-arguments-before.bin", {dispatch.args_guest_va, sizeof(args)}, Role::Arguments, args.data())) {
		log.Printf("retired indirect groups %u %u %u\n", args[0], args[1], args[2]);
	}
	const auto local_va = VolumeCaptureRoot(dispatch, 2u);
	const auto shared_va = VolumeCaptureRoot(dispatch, 0u);
	std::array<uint32_t, 0x140u / sizeof(uint32_t)> local {};
	const auto have_local = save("2064-local-srt-before.bin", {local_va, sizeof(local)}, Role::Ordinary, local.data());

	struct BufferSpec {
		uint32_t offset;
		uint32_t stride;
		uint32_t records;
		uint32_t control;
		Role role;
	};
	constexpr std::array local_views {
	    BufferSpec {0x000u, 4u, 0x1000u, 0x14204u, Role::Ordinary},
	    BufferSpec {0x010u, 1u, 0x1000u, 0x05204u, Role::Ordinary},
	    BufferSpec {0x020u, 1u, 0x1000u, 0x05204u, Role::Ordinary},
	    BufferSpec {0x030u, 4u, 0x28000u, 0x14204u, Role::Packed},
	    BufferSpec {0x040u, 8u, 0x1000u, 0x3e22cu, Role::Ordinary},
	    BufferSpec {0x050u, 4u, 0x1000u, 0x14204u, Role::Ordinary},
	    BufferSpec {0x060u, 8u, 0x1000u, 0x3e22cu, Role::Ordinary},
	    BufferSpec {0x070u, 4u, 0x1000u, 0x14204u, Role::Ordinary},
	    BufferSpec {0x080u, 1u, 0x1000u, 0x05204u, Role::Ordinary},
	    BufferSpec {0x090u, 8u, 0x1000u, 0x3e22cu, Role::Ordinary},
	    BufferSpec {0x0a0u, 2u, 0x1000u, 0x0b204u, Role::Ordinary},
	    BufferSpec {0x0b0u, 4u, 0x1000u, 0x14204u, Role::Ordinary},
	    BufferSpec {0x0c0u, 4u, 0x28000u, 0x14204u, Role::SlotState},
	    BufferSpec {0x0d0u, 4u, 0x1000u, 0x14204u, Role::Ordinary},
	    BufferSpec {0x0e0u, 4u, 0x1000u, 0x14204u, Role::Ordinary},
	    BufferSpec {0x0f0u, 4u, 22u, 0x14204u, Role::Counts},
	    BufferSpec {0x100u, 8u, 0x1000u, 0x3e22cu, Role::Ordinary},
	    BufferSpec {0x110u, 1u, 0x1000u, 0x05204u, Role::Ordinary},
	    BufferSpec {0x120u, 4u, 0x1000u, 0x14204u, Role::Ordinary},
	};
	constexpr std::array shared_views {
	    BufferSpec {0x050u, 4u, 0x28000u, 0x14204u, Role::Ordinary},
	    BufferSpec {0x140u, 0x7fcu, 1u, 0x05204u, Role::Ordinary},
	};
	const auto buffer = [&](const std::string& name, const BufferSpec& spec,
	                        const ShaderBufferResource& view) {
		if ((view.fields[1] >> 16u) != spec.stride || view.NumRecords() != spec.records ||
		    view.fields[3] != spec.control) {
			log.Printf("%s unrecognized V# %08x %08x %08x %08x\n", name.c_str(),
			           view.fields[0], view.fields[1], view.fields[2], view.fields[3]);
			return;
		}
		std::array<uint32_t, 22> counts {};
		if (save(name + "-before.storage.bin", {view.Base48(), view.GetSize()}, spec.role,
		         spec.role == Role::Counts ? counts.data() : nullptr) && spec.role == Role::Counts) {
			log.Printf("retired counts raw %u capped %u out3 %u out4 %u out6 %u out7 %u out10 %u\n",
			           counts[0], counts[1], counts[3], counts[4], counts[6], counts[7], counts[10]);
		}
	};
	if (have_local) {
		for (const auto& spec: local_views) {
			ShaderBufferResource view {};
			std::memcpy(view.fields, local.data() + spec.offset / sizeof(uint32_t), sizeof(view));
			buffer(fmt::format("2064-local-vsharp-{:03x}", spec.offset), spec, view);
		}
		const auto child = [&](uint32_t slot, std::span<const ScalarWindow> windows) {
			const auto pos = slot / sizeof(uint32_t);
			const uint64_t address = local[pos + 1u] <= 0xffffu && (local[pos] & 3u) == 0u
			                             ? NeoPm4::DecodeAddress(local[pos], local[pos + 1u])
			                             : 0u;
			for (const auto& window: windows) {
				save(fmt::format("2064-child-{:03x}-{:03x}-before.bin", slot, window.offset),
				     {AddOffset(address, window.offset), window.bytes}, Role::Ordinary);
			}
		};
		constexpr std::array translation {ScalarWindow {0xc0u, 16u}};
		constexpr std::array parameters {ScalarWindow {0x10u, 4u}, ScalarWindow {0x18u, 4u},
		                                ScalarWindow {0xccu, 4u}, ScalarWindow {0xe0u, 0x40u},
		                                ScalarWindow {0x124u, 4u}, ScalarWindow {0x128u, 8u}};
		child(0x130u, translation);
		child(0x138u, parameters);
	}
	for (const auto& spec: shared_views) {
		const auto name = fmt::format("2064-shared-vsharp-{:03x}", spec.offset);
		ShaderBufferResource view {};
		if (save(name + ".bin", {AddOffset(shared_va, spec.offset), sizeof(view)}, Role::Ordinary, view.fields)) {
			buffer(name, spec, view);
		}
	}
}

void CaptureNeoPackedGridPermutationInputs(
    std::span<const NeoQueue::SnapshotRange, 4> ranges,
    std::span<const std::span<const uint8_t>, 4> inputs) {
	if (!Config::GraphicsDebugDumpEnabled()) {
		return;
	}
	constexpr std::array<size_t, 4> Sizes {0x38u, 0x1cu, 0xf198u, 0x78ccu};
	for (size_t i = 0; i < Sizes.size(); ++i) {
		if (ranges[i].bytes != Sizes[i] || inputs[i].size() != Sizes[i] ||
		    !ValidRange({ranges[i].address, ranges[i].bytes})) {
			return;
		}
	}
	static std::atomic_bool captured {};
	if (captured.exchange(true, std::memory_order_relaxed)) {
		return;
	}
	const auto folder = Config::GetShaderLogFolder() / "neo-packed-grid-permutation-ordered" /
	                    fmt::format("{:012x}", ranges.front().address);
	size_t remaining = MaxCaptureBytes;
	VolumeBackingFiles backing;
	Capture capture(folder, remaining, backing);
	if (!capture.IsOpen()) {
		return;
	}
	capture.Manifest().Printf("Ordered CS139A external permutation inputs copied before native execution.\n");
	constexpr std::array names {"srt.bin", "scalars.bin", "selectors.bin", "source.bin"};
	for (size_t i = 0; i < ranges.size(); ++i) {
		capture.Save(names[i], ranges[i].address, std::as_bytes(inputs[i]));
	}
}

void CaptureRejectedNeoComputes(const NeoQueue::Plan& plan, uint64_t submission_guest_va,
                                const NeoPm4::PacketLocation* rejected_operation,
                                bool capture_unclassified_roots) {
	if (!Config::GraphicsDebugDumpEnabled()) {
		return;
	}
	const auto folder = Config::GetShaderLogFolder() / "neo-rejected-queue" /
	                    fmt::format("{:012x}", submission_guest_va);
	if (capture_unclassified_roots) {
		CaptureAceBvhBuilds(plan, folder);
		// Large ACE chains repeat a program hundreds of times before its successor.
		// Keep one program snapshot per address independently of resource sampling.
		constexpr size_t MaxPrograms = 64u;
		size_t program_bytes = 2u * 1024u * 1024u;
		std::set<uint64_t> programs;
		VolumeBackingFiles program_backing;
		for (const auto& operation: plan.operations) {
			const auto* direct = std::get_if<NeoQueue::DirectCompute>(&operation.value);
			const NeoQueue::ComputeRegisters* dispatch = direct ? direct :
			    static_cast<const NeoQueue::ComputeRegisters*>(std::get_if<NeoQueue::IndirectCompute>(&operation.value));
			if (!dispatch || !dispatch->program_guest_va || !programs.insert(*dispatch->program_guest_va).second) {
				continue;
			}
			Capture capture(folder / "ace-programs" / fmt::format("{:012x}", *dispatch->program_guest_va),
			                program_bytes, program_backing);
			if (capture.IsOpen()) {
				capture.Manifest().Printf("First observed ACE use at 0x%" PRIx64 "+DWORD 0x%zx. "
				                          "Shader bytes are CPU-visible before executing the queue.\n",
				                          operation.location.buffer_guest_va, operation.location.dword_offset);
				CaptureComputeProgram(capture, *dispatch);
			}
			if (programs.size() == MaxPrograms || program_bytes == 0u) {
				break;
			}
		}
	}
	size_t                  remaining = rejected_operation ? MaxCaptureBytes / 2u : MaxCaptureBytes;
	size_t                  focused_remaining = MaxCaptureBytes - remaining;
	size_t                  index_image_budget = F3ffIndexImageBytes;
	PostWorldCaptureBudget  post_world;
	size_t                  index     = 0;
	size_t                  captured  = 0;
	constexpr size_t MaxDispatchesBeforeRejection = 8u;
	constexpr size_t MaxDispatchesAtRejection = 16u;
	std::optional<size_t> focus;
	if (rejected_operation) {
		size_t ordinal = 0;
		for (const auto& op: plan.operations) {
			if (op.location.buffer_guest_va == rejected_operation->buffer_guest_va &&
			    op.location.dword_offset == rejected_operation->dword_offset) {
				focus = ordinal;
				break;
			}
			ordinal += std::holds_alternative<NeoQueue::DirectCompute>(op.value) ||
			           std::holds_alternative<NeoQueue::IndirectCompute>(op.value);
		}
	}
	const auto first_focused = focus.value_or(0) - std::min(focus.value_or(0), MaxDispatchesBeforeRejection);
	std::vector<PriorWrite> writes;
	VolumeBackingFiles      volume_backing_files;
	bool                    untracked_write = false;
	bool                    large_a6_used = false;
	bool                    large_7585_used = false;
	bool                    large_8ca3_used = false;
	bool                    large_412d_used = false;
	std::optional<NeoPm4::PacketLocation> scene_atlas_encoder;
	for (const auto& op: plan.operations) {
		if (const auto* draw = std::get_if<NeoGraphics::FirstDraw>(&op.value)) {
			RecordDrawWrite(*draw, op.location, writes, untracked_write);
		} else if (const auto* indirect = std::get_if<NeoQueue::IndirectDraw>(&op.value)) {
			RecordDrawWrite(indirect->draw, op.location, writes, untracked_write);
		} else if (const auto* copy = std::get_if<NeoQueue::DmaCopy>(&op.value)) {
			// Capture small ordered uploads so a later dispatch's inputs can be
			// reconstructed at the point the queue would use them.
			if (copy->bytes <= 0x20000u) {
				const auto location = op.location;
				const auto path = folder / fmt::format("dma-{:012x}-{:04x}", location.buffer_guest_va,
				                                       location.dword_offset);
				Capture capture(path, remaining, volume_backing_files);
				if (capture.IsOpen()) {
					CaptureTexture(capture, "source-before.bin", MemoryRange {copy->source, copy->bytes},
					               writes, untracked_write);
					capture.Manifest().Printf("DMA destination VA 0x%" PRIx64 " bytes %" PRIu64 "\n",
					                          copy->destination, uint64_t {copy->bytes});
				}
			}
			writes.push_back({{copy->destination, copy->bytes}, op.location});
		} else if (const auto* write = std::get_if<NeoQueue::WriteData>(&op.value)) {
			writes.push_back({{write->destination, write->Bytes()}, op.location});
		} else if (const auto* release = std::get_if<NeoQueue::Release>(&op.value)) {
			if (release->data != NeoQueue::ReleaseData::None) {
				const auto size = release->data == NeoQueue::ReleaseData::Immediate32 ? 4u : 8u;
				if (ValidRange({release->barrier.address, size})) {
					writes.push_back({{release->barrier.address, size}, op.location});
				}
			}
		} else if (std::holds_alternative<NeoQueue::DirectCompute>(op.value) ||
		           std::holds_alternative<NeoQueue::IndirectCompute>(op.value)) {
			const auto ordinal = index++;
			const bool near_focus = focus && ordinal >= first_focused &&
			                        ordinal < *focus + MaxDispatchesAtRejection;
			const auto atlas_offset = SceneAtlasRelativeOffset(scene_atlas_encoder, op.location);
			const bool atlas_tail = atlas_offset && std::ranges::find(SceneAtlasTailOffsets, *atlas_offset) !=
			                                        SceneAtlasTailOffsets.end();
			if (ordinal >= MaxDispatches && !near_focus && !atlas_tail) {
				const bool before_atlas_tail = atlas_offset && *atlas_offset < SceneAtlasTailOffsets.back();
				if (!before_atlas_tail && (!focus || ordinal >= first_focused)) {
					break;
				}
				untracked_write = true;
				continue;
			}
			if (focus && ordinal == first_focused) {
				focused_remaining += remaining;
				remaining = 0;
			}
			++captured;
			Capture    capture(folder / fmt::format("compute-{:02d}-{:012x}-{:04x}", ordinal,
			                                        op.location.buffer_guest_va,
			                                        op.location.dword_offset),
			                   focus && ordinal >= first_focused ? focused_remaining : remaining,
			                   volume_backing_files);
			CapturedWrites outputs;
			if (capture.IsOpen()) {
				if (const auto* dispatch = std::get_if<NeoQueue::DirectCompute>(&op.value)) {
					bool focused_412d_used = false;
					outputs = CaptureDispatch(capture, *dispatch, op.location, writes, untracked_write,
					                          capture_unclassified_roots && !atlas_tail, scene_atlas_encoder,
					                          large_a6_used, large_7585_used, large_8ca3_used,
					                          focus == ordinal ? focused_412d_used : large_412d_used,
					                          index_image_budget, post_world);
				} else {
					outputs = CaptureIndirectDispatch(capture, std::get<NeoQueue::IndirectCompute>(op.value),
					                                  op.location, writes, untracked_write,
					                                  capture_unclassified_roots);
				}
			}
			for (const auto& range: outputs.WrittenRanges()) {
				writes.push_back({range, op.location});
			}
			untracked_write |= !outputs.fully_described;
		}
	}
	if (captured != 0 && Config::NeoVerboseEnabled()) {
		std::fprintf(stderr,
		             "Neo guest inspected %zu queued compute dispatches (%zu captured bytes)\n",
		             captured, MaxCaptureBytes - remaining - focused_remaining + F3ffIndexImageBytes - index_image_budget +
		             MaxPostWorldCaptureBytes - post_world.bytes);
	}
}

} // namespace Libs::Graphics
