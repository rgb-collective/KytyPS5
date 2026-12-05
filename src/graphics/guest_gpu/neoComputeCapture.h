#ifndef GRAPHICS_GUEST_GPU_NEO_COMPUTE_CAPTURE_H_
#define GRAPHICS_GUEST_GPU_NEO_COMPUTE_CAPTURE_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

namespace Libs::Graphics::NeoPm4 {
struct PacketLocation;
} // namespace Libs::Graphics::NeoPm4

namespace Libs::Graphics::NeoQueue {
struct DirectCompute;
struct IndirectCompute;
struct Release;
struct Plan;
struct SnapshotRange;
} // namespace Libs::Graphics::NeoQueue

namespace Libs::Graphics {

namespace NeoLutResources {

inline constexpr uint64_t ShaderHash   = 0x77740beff9e19676ull;
inline constexpr size_t   ShaderDwords = 3196u;
using Srt                              = std::array<uint32_t, 20>;

struct Range {
	uint64_t address;
	uint64_t bytes;
};

struct Layout {
	std::array<Range, 2> constants;
	std::optional<Range> source;
	std::optional<Range> output;
};

[[nodiscard]] Layout Describe(const Srt& words);
[[nodiscard]] bool   MatchesVerifiedTextureViews(const Srt& words);

} // namespace NeoLutResources

namespace NeoCurveResources {

struct Profile {
	uint64_t hash;
	size_t   shader_dwords;
	uint64_t coefficient_bytes;
};

inline constexpr std::array Profiles {
    Profile {0xaf4a688f1851a255ull, 560u, 64u},
    Profile {0x820a1ab8545fe0ccull, 832u, 96u},
};
inline constexpr uint32_t Width = 4096u;
using Srt = std::array<uint32_t, 14>;
using Constants = std::array<uint32_t, 4>;

struct Layout {
	NeoLutResources::Range coefficients;
	NeoLutResources::Range constants;
	NeoLutResources::Range output;
};

[[nodiscard]] bool MatchesLaunch(const NeoQueue::DirectCompute& dispatch);
[[nodiscard]] std::optional<Layout> Decode(const Srt& words, const Profile& profile);

} // namespace NeoCurveResources

namespace NeoDccResources {

inline constexpr uint64_t ShaderHash   = 0x444dcb1ad39517daull;
inline constexpr uint32_t Initiator    = 0x61u;
inline constexpr size_t   ShaderDwords = 12u;
inline constexpr uint32_t ThreadsPerGroup = 64u;
inline constexpr uint32_t MaxInvocations = 0x40000u;
inline constexpr uint32_t LargeFillInvocations = 0x80000u;

constexpr bool SupportedInvocations(uint32_t count) {
	return (count != 0 && count <= MaxInvocations && count % ThreadsPerGroup == 0) ||
	       count == LargeFillInvocations;
}

struct Fill {
	std::array<uint32_t, 4> descriptor;
	std::array<uint32_t, 4> pattern;
	NeoLutResources::Range  destination;
};

[[nodiscard]] std::optional<Fill> Decode(const NeoQueue::DirectCompute& dispatch);

} // namespace NeoDccResources

// Called with an already matched packed-grid checkpoint, before taking its first prefix.
void CaptureNeoPackedGridPreflight(const NeoQueue::Plan& plan, uint64_t submission_guest_va,
                                   uint64_t anchor_ib, uint64_t fence_guest_va);

// The caller supplies the exact retired CS139A SRT, scalar, selector and source snapshots in order.
void CaptureNeoPackedGridPermutationInputs(
    std::span<const NeoQueue::SnapshotRange, 4> ranges,
    std::span<const std::span<const uint8_t>, 4> inputs);

enum class NeoHdr2064ReadRole { Ordinary, Arguments, Counts, Packed, SlotState };
enum class NeoHdr2064ReadOrigin {
	CurrentMapping, RetiredWrite, MixedRetired, Bb3bState, Hdr8448Arguments, Hdr8448Counts, Hdr8de9Packed,
};

struct NeoHdr2064ReadReceipt {
	NeoHdr2064ReadOrigin origin;
	std::optional<size_t> write_index;
};

using NeoHdr2064CaptureRead = std::optional<NeoHdr2064ReadReceipt> (*)(
    const void* context, NeoHdr2064ReadRole role, uint64_t address, void* data, size_t bytes);

// Called at the isolated original 2064 checkpoint with its predecessors retired.
void CaptureNeoHdr2064Preflight(const NeoQueue::IndirectCompute& dispatch,
                               const NeoPm4::PacketLocation& location, const NeoQueue::Release& release,
                               uint64_t submission_guest_va, size_t retired_write_count,
                               NeoHdr2064CaptureRead read, const void* context);

void CaptureRejectedNeoComputes(const NeoQueue::Plan& plan, uint64_t submission_guest_va,
                                const NeoPm4::PacketLocation* rejected_operation = nullptr,
                                bool capture_unclassified_roots = false);

} // namespace Libs::Graphics

#endif // GRAPHICS_GUEST_GPU_NEO_COMPUTE_CAPTURE_H_
