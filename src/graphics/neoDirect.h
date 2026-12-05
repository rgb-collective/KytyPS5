#ifndef GRAPHICS_NEO_DIRECT_H_
#define GRAPHICS_NEO_DIRECT_H_

#include "graphics/guest_gpu/neoEngineQueue.h"

#include <cstdint>
#include <stop_token>
#include <vector>

// The direct-drive executor of the native renderer: guest memory is mapped into the Radeon's
// address space at the guest's own addresses, guest programs are re-encoded for the host generation,
// and guest register state and launches are passed through in submission order. Everything a guest
// program selects through its tables therefore resolves on the GPU.
namespace Libs::Graphics::NeoDirectDrive {

enum class Mode { Off, Dry, Gpu };

// KYTY_NEO_DIRECT: unset or 0 is off; "dry" runs every CPU-visible queue effect without the GPU and
// reports a census; any other value drives the GPU.
[[nodiscard]] Mode GetMode();

void SubmitGraphics(std::stop_token stop, const QueuedGraphics& submitted, NeoEngineQueue& engine);
[[nodiscard]] NeoEngineQueue::SubmitResult SubmitCompute(NeoEngineQueue& engine, uint32_t queue,
                                                         uint64_t address,
                                                         std::vector<uint32_t> commands);
void Shutdown();

} // namespace Libs::Graphics::NeoDirectDrive

#endif // GRAPHICS_NEO_DIRECT_H_
