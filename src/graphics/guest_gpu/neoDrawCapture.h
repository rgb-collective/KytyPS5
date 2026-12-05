#ifndef GRAPHICS_GUEST_GPU_NEO_DRAW_CAPTURE_H_
#define GRAPHICS_GUEST_GPU_NEO_DRAW_CAPTURE_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace Libs::Graphics::NeoQueue {
struct IndirectDraw;
struct IndexedIndirectDraw;
struct Plan;
struct SnapshotRange;
}

namespace Libs::Graphics::NeoGraphics {
struct FirstDraw;
}

namespace Libs::Graphics::NeoPm4 {
struct PacketLocation;
}

namespace Libs::Graphics::Pm4 {
struct DrawIndexedIndirectCommand;
}

namespace Libs::Graphics {

namespace NeoDrawResources {

inline constexpr uint64_t RectangleGeometry = 0x5295df3ff5605952ull;
inline constexpr uint64_t RectanglePixel    = 0x1a89aaa32a58a1f0ull;
inline constexpr uint64_t Procedural64Pixel = 0x31d8c9db70eebac7ull;
inline constexpr uint64_t LayeredMaterialPixel = 0xad33a0d94e8c3611ull;
inline constexpr uint64_t AlphaTextureRectanglePixel = 0x9e529c54ce644d82ull;
inline constexpr uint64_t CompositeGeometry = 0x1a10d6433146efbaull;
inline constexpr uint64_t CompositePixel    = 0x9610322441735e79ull;
inline constexpr uint64_t AceIndexedWorldGeometry = 0x74df214777000cbbull;
inline constexpr uint64_t AceIndexedWorldPixel = 0xd4505565fea463d6ull;
inline constexpr size_t AceIndexedWorldGeometryWords = 956u;
inline constexpr size_t AceIndexedWorldPixelWords = 852u;
inline constexpr uint64_t IndexedGeometry   = 0xf4ec3a583a3ff4f3ull;
inline constexpr uint64_t IndexedPixel      = 0x44dbed3fe69fc2b4ull;
inline constexpr uint64_t IndexedConstantTableGeometry = 0xf2f6af20bb917844ull;
inline constexpr size_t IndexedConstantTableBytes = 8192u;
inline constexpr uint64_t IndexedLargeConstantTableGeometry = 0x86f7ddcb5cce2701ull;
inline constexpr size_t IndexedLargeConstantTableBytes = 16384u;
inline constexpr uint64_t IndexedFourParamGeometry = 0xfc57064579adc6f8ull;
inline constexpr size_t IndexedFourParamConstantBytes = 64u;
inline constexpr uint64_t IndexedFourParamPixel = 0xdd676f6833d36e5bull;
inline constexpr uint64_t NavigationDualTextureGeometry = 0x16b79d5e6a304dffull;
inline constexpr uint64_t NavigationDualTexturePixel = 0x9ef2d4638c869b4aull;
inline constexpr uint64_t NavigationTransformTableGeometry = 0x6f8d36619e2fedccull;
inline constexpr uint64_t NavigationTransformTablePixel = 0xe4a300d307fa9a33ull;
inline constexpr uint64_t IndexedTexturedGeometry = 0xfba11d057157d7afull;
inline constexpr uint64_t IndexedTexturedPixel = 0x1aae1e1b31660ca6ull;
inline constexpr uint64_t IndexedImageLoadGeometry = 0x89c153e2bfdc76e7ull;
inline constexpr uint64_t IndexedImageLoadPixel = 0xb755c1e33779d46eull;
inline constexpr uint64_t IndexedVanityGeometry = 0xd35a3fe4485cff95ull;
inline constexpr uint64_t IndexedVanityPixel = 0xf6d6f8f4b5b3519dull;
inline constexpr uint64_t IndexedVanitySampledGeometry = 0xf7db09b00da3a4f5ull;
inline constexpr uint64_t IndexedVanitySampledPixel = 0xf305d236d1b68035ull;
inline constexpr uint64_t IndexedVanityModulatedGeometry = 0x2eb602077c55bd1eull;
inline constexpr uint64_t IndexedVanityModulatedPixel = 0xb6ce9e5cda22b3d5ull;
inline constexpr uint64_t IndexedVanityTexturedDitherGeometry = IndexedTexturedGeometry;
inline constexpr uint64_t IndexedVanityTexturedDitherPixel = 0x537fa8579fd92623ull;
inline constexpr uint64_t VideoStripGeometry = 0x749d74816bdb309eull;
inline constexpr uint64_t VideoStripPixel = 0xc7b5e00decd03926ull;
inline constexpr uint64_t CompositeStripPixel = 0x67e171285a5122c0ull;

struct DepthPointPixel {
	uint64_t hash;
	size_t dwords;
	uint32_t input_mask;
	uint32_t interpolants;
	uint32_t color_formats;
	bool full_scissor;
};

std::optional<DepthPointPixel> GetDepthPointPixel(const NeoGraphics::FirstDraw& draw);

enum class DrawKind {
	Rectangle, Composite, Indexed, VideoStrip, CompositeStrip, IndexedTextured, IndexedImageLoad,
	IndexedVanity, IndexedVanitySampled, IndexedVanityModulated, IndexedVanityTexturedDither,
	AlphaTextureRectangle, NavigationDualTexture, NavigationTransformTable,
};

struct ReadRange {
	std::string          name;
	uint64_t             address;
	std::vector<uint8_t> bytes;
};

struct StencilPointInputs {
	uint64_t               srt_address = 0;
	uint64_t               stream_address = 0;
	size_t                 stream_bytes = 0;
	std::vector<ReadRange> ranges;
	const char*            error = nullptr;
};

struct MeshTextureSlot {
	uint32_t                slot;
	std::array<uint32_t, 8> words;
};

struct MeshColorInputs : StencilPointInputs {
	uint64_t                    ps_global = 0;
	std::vector<MeshTextureSlot> textures;
};

struct FullscreenMaterialInputs {
	uint64_t ps_global = 0;
	uint64_t ps_srt = 0;
	std::vector<ReadRange> ranges;
	const char* error = nullptr;
};

struct IndexedImageLoadInputs {
	// Mandatory image at SRT +0x30, then the conditional image at +0x10.
	std::array<std::array<uint32_t, 8>, 2> textures {};
	std::array<uint32_t, 8> scalar_words {};
	uint64_t scalar_address = 0;
	uint64_t transform_address = 0;
	bool srt_available = false;
	bool scalars_available = false;
};

struct IndexedVanityInputs {
	// Optional array image-load view, then the sampled view.
	std::array<std::array<uint32_t, 8>, 2> textures {};
	uint64_t phase_address = 0;
	uint64_t transform_address = 0;
	uint32_t phase_word = 0;
	bool srt_available = false;
	bool phase_available = false;
};

struct Inputs {
	uint64_t                gs_descriptors = 0;
	uint64_t                gs_metadata    = 0;
	uint64_t                gs_root        = 0;
	uint64_t                ps_root        = 0;
	std::array<uint32_t, 8> texture {};
	uint64_t                ps_global = 0;
	uint32_t                sampler_index = 0;
	std::array<uint32_t, 4> sampler_table {};
	std::array<uint32_t, 4> sampler {};
	std::array<std::array<uint32_t, 8>, 4> strip_textures {};
	uint32_t                video_lut_enable = 0;
	IndexedImageLoadInputs image_load;
	IndexedVanityInputs vanity;
	std::optional<std::array<std::array<uint32_t, 8>, 2>> alpha_rectangle_textures;
	std::optional<std::array<std::array<uint32_t, 8>, 2>> navigation_textures;
	std::vector<ReadRange>  ranges;
	const char*             error = nullptr;
};

struct IndexedTextureStorage {
	uint64_t address;
	uint64_t bytes;
	uint64_t pitch;
	uint32_t alignment;
};

struct IndexedImageLoadTextureStorage {
	IndexedTextureStorage color;
	uint64_t dcc_address = 0;
	uint32_t dcc_bytes = 0;
	uint32_t dcc_alignment = 0;
};

[[nodiscard]] std::optional<IndexedTextureStorage>
DescribeIndexedTexture(const std::array<uint32_t, 8>& words);

// Describes only the measured vanity image or sampled-texture backing ranges.
[[nodiscard]] std::optional<IndexedTextureStorage>
DescribeIndexedVanityTexture(const std::array<uint32_t, 8>& words);

[[nodiscard]] std::optional<IndexedTextureStorage>
DescribeMeshTexture(const std::array<uint32_t, 8>& words);

// Reports allocation geometry. The caller must validate metadata contents or an ordered producer.
[[nodiscard]] std::optional<IndexedImageLoadTextureStorage>
DescribeIndexedImageLoadTexture(const std::array<uint32_t, 8>& words);

[[nodiscard]] Inputs Copy(const NeoGraphics::FirstDraw& draw, DrawKind kind,
                          size_t indexed_constants_bytes = 0);

[[nodiscard]] StencilPointInputs CopyStencilPoint(const NeoGraphics::FirstDraw& draw);
[[nodiscard]] MeshColorInputs CopyMeshColor(const NeoGraphics::FirstDraw& draw);
[[nodiscard]] FullscreenMaterialInputs CopyFullscreenMaterials(const NeoGraphics::FirstDraw& draw);
[[nodiscard]] FullscreenMaterialInputs CopyFullscreenBlur(const NeoGraphics::FirstDraw& draw);

} // namespace NeoDrawResources

[[nodiscard]] bool IsNeoRg32InstancedStripCapture(const NeoGraphics::FirstDraw& draw);
void CaptureNeoRg32InstancedStripCandidate(const NeoQueue::Plan& plan, uint64_t submission_guest_va,
                                          const NeoPm4::PacketLocation& location);

// Snapshot checked CPU-visible inputs for the draws in a rejected queue plan.
void CaptureRejectedNeoDraws(const NeoQueue::Plan& plan, uint64_t submission_guest_va,
                             const NeoPm4::PacketLocation* rejected_draw = nullptr);

// Capture the indexed input snapshot; supplied arguments were checked at ordered execution.
void CaptureRejectedNeoIndexedDraw(const NeoQueue::IndexedIndirectDraw& draw, uint64_t submission_guest_va,
                                   const Pm4::DrawIndexedIndirectCommand* ordered_args = nullptr);

// Capture a rejected point draw using arguments read at its ordered execution point.
void CaptureRejectedNeoOrderedPointDraw(const NeoQueue::IndirectDraw& draw, uint64_t submission_guest_va,
                                        const std::array<uint32_t, 4>& args);

// Capture positive arguments from the completed cull. The caller proves their producer and
// supplies the write ranges before this draw in the unexecuted suffix.
bool CaptureNeoCullCheckpointPointDraw(const NeoQueue::IndirectDraw& draw, uint64_t submission_guest_va,
                                       const std::array<uint32_t, 4>& args,
                                       const NeoPm4::PacketLocation& producer,
                                       NeoQueue::SnapshotRange completed_list,
                                       std::span<const NeoQueue::SnapshotRange> intervening_writes,
                                       size_t* remaining_queue_bytes = nullptr);

bool IsNeoIndirectDepthAtlasCapture(const NeoQueue::IndirectDraw& draw);
bool CaptureNeoIndirectDepthAtlas(const NeoQueue::IndirectDraw& draw, uint64_t submission_guest_va,
                                 const std::array<uint32_t, 4>& args, uint64_t cull_args_guest_va,
                                 NeoQueue::SnapshotRange completed_list,
                                 std::span<const NeoQueue::SnapshotRange> intervening_writes,
                                 bool capture_attachments);

// Capture the standalone argument snapshot and its disjoint mapped inputs.
bool CaptureNeoWorldStandaloneDraw(const NeoQueue::IndirectDraw& draw, uint64_t submission_guest_va,
                                   const std::array<uint32_t, 4>& args,
                                   std::span<const NeoQueue::SnapshotRange> writes);

// Capture measured five-target mesh bindings using the caller-verified cull checkpoint.
bool CaptureNeoWorldIndirectDraw(const NeoQueue::IndirectDraw& draw, uint64_t submission_guest_va,
                                 const std::array<uint32_t, 4>& args, const NeoPm4::PacketLocation& producer,
                                 NeoQueue::SnapshotRange completed_list,
                                 std::span<const NeoQueue::SnapshotRange> intervening_writes,
                                 size_t* remaining_queue_bytes = nullptr);

} // namespace Libs::Graphics

#endif // GRAPHICS_GUEST_GPU_NEO_DRAW_CAPTURE_H_
