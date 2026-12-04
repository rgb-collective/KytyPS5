#ifndef EMULATOR_INCLUDE_EMULATOR_GRAPHICS_WINDOW_H_
#define EMULATOR_INCLUDE_EMULATOR_GRAPHICS_WINDOW_H_

#include "common/abi.h"
#include "common/common.h"

#include <vector>

namespace Libs::VideoOut {
struct NeoVideoOutHandoff;
}

namespace Libs::Graphics {

class Presenter;

[[nodiscard]] Presenter& WindowInit(uint32_t width, uint32_t height);
void                     WindowInitNeo(uint32_t width, uint32_t height);
// On success the window takes ownership of the tightly packed, top-down RGBA8 frame.
[[nodiscard]] bool       WindowQueueNeoRgba8(uint32_t width, uint32_t height,
                                             std::vector<uint8_t>&& pixels,
                                             uint64_t trace_frame_id,
                                             const VideoOut::NeoVideoOutHandoff& handoff);
void                     WindowRun();
void                     WindowShutdown();

// Nits of the display showing the game window; the defaults apply when the host reports none.
struct DisplayLuminance {
	float max_full_frame = 80.0f;
	float max            = 1000.0f;
	float min            = 0.0f;
};

[[nodiscard]] DisplayLuminance WindowGetDisplayLuminance();

} // namespace Libs::Graphics

#endif /* EMULATOR_INCLUDE_EMULATOR_GRAPHICS_WINDOW_H_ */
