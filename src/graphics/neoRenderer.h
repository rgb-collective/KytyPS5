#ifndef GRAPHICS_NEO_RENDERER_H_
#define GRAPHICS_NEO_RENDERER_H_

#include "common/config.h"

#include <cstdint>
#include <string_view>

namespace Libs::Graphics {

[[noreturn]] void StopNeoGuest(std::string_view message);

#if KYTY_ENABLE_NEO_RENDERER
enum class NeoGuestEngine { Graphics, Compute };

void InitializeNeoGuestRenderer();
void ShutdownNeoGuestRenderer();
// Admit one ordered frame boundary ahead of retirement, as on the Vulkan guest queue.
void SuspendNeoGuestGraphics();
// Graphics success acknowledges FIFO admission only. Guest command memory must stay valid
// until the queue consumes it, including publication behind REWIND.
void SubmitNeoGuestCommands(NeoGuestEngine engine, uint32_t queue, const uint32_t* commands,
                            uint32_t size_in_dwords);

// Run the native renderer and check the resulting RGBA8 frame without initializing a game.
[[nodiscard]] int RunNeoRendererDiagnostic();
#endif

} // namespace Libs::Graphics

#endif // GRAPHICS_NEO_RENDERER_H_
