#ifndef EMULATOR_INCLUDE_EMULATOR_GRAPHICS_VIDEOOUT_H_
#define EMULATOR_INCLUDE_EMULATOR_GRAPHICS_VIDEOOUT_H_

#include "common/common.h"
// #include "common/subsystems.h"

#include "common/abi.h"
#include "kernel/eventQueue.h"

#include <memory>
#include <optional>
#include <vector>

namespace Libs::Graphics {
class CommandBuffer;
class Presenter;
} // namespace Libs::Graphics

namespace Libs::VideoOut {

struct VideoOutBufferAttribute2;
struct VideoOutFlipStatus;
struct VideoOutVblankStatus;
struct VideoOutOutputStatus;
struct VideoOutOutputOptions;
struct VideoOutBuffers;
struct VideoOutColorSettings;

class VideoOutDriver final {
public:
	struct Impl;

	VideoOutDriver(uint32_t width, uint32_t height, Graphics::Presenter* vulkan_presenter);
	~VideoOutDriver();
	KYTY_CLASS_NO_COPY(VideoOutDriver);

	int  SubmitFlipFromGpu(Graphics::CommandBuffer& buffer, int handle, int index, int flip_mode,
	                       int64_t flip_arg, uint64_t& request_id);
	void PrepareFlip(uint64_t request_id, Graphics::CommandBuffer& buffer);
	void CompleteFlip(uint64_t request_id);
	void WaitForSubmitSlot(int handle);
	void WaitFlipDone(const uint64_t* label);

	[[nodiscard]] Impl& State() noexcept;

private:
	std::unique_ptr<Impl> m_impl;
};

[[nodiscard]] VideoOutDriver& VideoOutInit(uint32_t width, uint32_t height,
                                           Graphics::Presenter& presenter);
void                          VideoOutInitNeo(uint32_t width, uint32_t height);
void                          VideoOutShutdown();
// Check the submission target and its opaque VideoOut label without queueing a frame.
[[nodiscard]] int VideoOutValidateNeoFrame(int handle, int index, int flip_mode, uint64_t label,
                                           uint64_t color_guest_va, uint32_t width,
                                           uint32_t height);
struct NeoWorldFrameCandidate {
	uint64_t submission_guest_va;
	int64_t submission_start_ns;
};

struct NeoVideoOutHandoff {
	uint64_t color_guest_va;
	int buffer_index;
	uint64_t vblank_count;
	std::optional<NeoWorldFrameCandidate> world_candidate;
};

// Retain a completed, tightly packed SDR RGBA8 readback until the guest's vblank.
[[nodiscard]] int VideoOutSubmitNeoFrame(int handle, int index, int flip_mode, int64_t flip_arg,
                                         uint64_t color_guest_va, uint32_t width, uint32_t height,
                                         std::vector<uint8_t> rgba, uint64_t trace_frame_id = 0,
                                         std::optional<NeoWorldFrameCandidate> world_candidate = {});
struct NeoInitialRgb10Frame {
	uint64_t address;
	uint64_t bytes;
	uint32_t width;
	uint32_t height;
	uint64_t port_generation;

	bool operator==(const NeoInitialRgb10Frame&) const = default;
};
// Return the registered startup surface's full tiled extent and current port identity.
[[nodiscard]] std::optional<NeoInitialRgb10Frame> VideoOutDescribeNeoInitialRgb10Frame(
    int handle, int index, int flip_mode, uint64_t label);
// The caller has checked the complete original surface backing before deriving zero RGBA8 rows.
[[nodiscard]] int VideoOutSubmitNeoInitialRgb10Frame(
    int handle, int index, int flip_mode, int64_t flip_arg, uint64_t label,
    const NeoInitialRgb10Frame& source, std::vector<uint8_t> rgba, uint64_t trace_frame_id);
// A registered buffer of the Neo main port, as the guest described it.
struct NeoBufferInfo {
	uint64_t address;
	uint64_t size;
	uint64_t metadata_address;
	uint64_t metadata_size;
	uint64_t pixel_format;
	uint32_t width;
	uint32_t height;
	uint32_t tiling_mode;
	uint64_t label;
};
[[nodiscard]] std::optional<NeoBufferInfo> VideoOutDescribeNeoBuffer(int handle, int index);
// Queue tightly packed RGBA8 rows for a registered buffer of any pixel format. The direct-drive
// renderer converts the guest surface itself.
[[nodiscard]] int VideoOutSubmitNeoDirectFrame(int handle, int index, int flip_mode,
                                               int64_t flip_arg, std::vector<uint8_t> rgba,
                                               uint64_t trace_frame_id = 0);
enum class NeoLabelStatus { Invalid, Pending, Complete };
// Poll for queued flips to the buffer named by an exact label on the main port.
[[nodiscard]] NeoLabelStatus VideoOutCheckNeoLabel(uint64_t address, int index);
// Check registered tiled color, DCC and label ranges on the open Neo main port.
[[nodiscard]] bool VideoOutNeoOverlapsRegisteredBuffer(uint64_t address, uint64_t size);
// The labels the flip and wait packets name a port's buffers by, and the port's bus; nullptr for a
// closed port.
uint64_t* VideoOutGetBufferLabels(int handle, int* bus);

KYTY_SYSV_ABI int  VideoOutOpen(int user_id, int bus_type, int index, const void* param);
KYTY_SYSV_ABI int  VideoOutClose(int handle);
KYTY_SYSV_ABI int  VideoOutSetFlipMaster(int slave_handle, int master_handle);
KYTY_SYSV_ABI void VideoOutAddBufferAttributeOption(VideoOutBufferAttribute2* attribute,
                                                   uint64_t option);
KYTY_SYSV_ABI void VideoOutSetBufferAttribute2(VideoOutBufferAttribute2* attribute,
                                               uint64_t pixel_format, uint32_t tiling_mode,
                                               uint32_t width, uint32_t height, uint64_t option,
                                               uint32_t dcc_control,
                                               uint64_t dcc_cb_register_clear_color);
KYTY_SYSV_ABI int  VideoOutSetFlipRate(int handle, int rate);
KYTY_SYSV_ABI int  VideoOutAddFlipEvent(LibKernel::EventQueue::KernelEqueue eq, int handle,
                                        void* udata);
KYTY_SYSV_ABI int  VideoOutAddVblankEvent(LibKernel::EventQueue::KernelEqueue eq, int handle,
                                          void* udata);
KYTY_SYSV_ABI int VideoOutAddPreVblankStartEvent(LibKernel::EventQueue::KernelEqueue eq, int handle,
                                                 void* udata);
KYTY_SYSV_ABI int VideoOutAddOutputModeEvent(LibKernel::EventQueue::KernelEqueue eq, int handle,
                                             void* udata);
KYTY_SYSV_ABI int VideoOutDeleteFlipEvent(LibKernel::EventQueue::KernelEqueue eq, int handle);
KYTY_SYSV_ABI int VideoOutDeleteVblankEvent(LibKernel::EventQueue::KernelEqueue eq, int handle);
KYTY_SYSV_ABI int VideoOutDeletePreVblankStartEvent(LibKernel::EventQueue::KernelEqueue eq,
                                                    int                                 handle);
KYTY_SYSV_ABI int VideoOutRegisterBuffers2(int handle, int set_index, int buffer_index_start,
                                           const VideoOutBuffers* buffers, int buffer_num,
                                           const VideoOutBufferAttribute2* attribute, int category,
                                           void* option);
KYTY_SYSV_ABI int VideoOutSubmitChangeBufferAttribute2(int handle, int set_index,
                                                       const VideoOutBufferAttribute2* attribute,
                                                       void*                           option);
KYTY_SYSV_ABI int VideoOutUnregisterBuffers(int handle, int set_index);
KYTY_SYSV_ABI int VideoOutSubmitFlip(int handle, int index, int flip_mode, int64_t flip_arg);
KYTY_SYSV_ABI int VideoOutGetFlipStatus(int handle, VideoOutFlipStatus* status);
KYTY_SYSV_ABI int VideoOutIsFlipPending(int handle);
KYTY_SYSV_ABI int VideoOutGetVblankStatus(int handle, VideoOutVblankStatus* status);
KYTY_SYSV_ABI int VideoOutGetEventId(const LibKernel::EventQueue::KernelEvent* ev);
KYTY_SYSV_ABI int VideoOutGetEventData(const LibKernel::EventQueue::KernelEvent* ev, int64_t* data);
KYTY_SYSV_ABI int VideoOutGetEventCount(const LibKernel::EventQueue::KernelEvent* ev);
KYTY_SYSV_ABI int VideoOutWaitVblank(int handle);
KYTY_SYSV_ABI int VideoOutGetOutputStatus(int handle, VideoOutOutputStatus* status);
KYTY_SYSV_ABI int VideoOutAllowOutputResolutionWqhdDetection(int handle);
KYTY_SYSV_ABI int VideoOutVrrPegToFixedRate(int handle, uint64_t arg1, uint64_t arg2);
KYTY_SYSV_ABI int VideoOutVrrUnpegFromFixedRate(int handle);
KYTY_SYSV_ABI int VideoOutInitializeOutputOptions(VideoOutOutputOptions* options);
KYTY_SYSV_ABI int VideoOutIsOutputSupported(int handle, uint64_t mode,
                                            const VideoOutOutputOptions* options,
                                            void* reserved_ptr, uint64_t reserved);
KYTY_SYSV_ABI int VideoOutConfigureOutput(int handle, uint64_t mode,
                                          const VideoOutOutputOptions* options, void* reserved_ptr,
                                          uint64_t reserved);
KYTY_SYSV_ABI int VideoOutSetWindowModeMargins(int handle, int top, int bottom);
KYTY_SYSV_ABI int VideoOutLatencyControlWaitBeforeInput(int handle);
KYTY_SYSV_ABI int VideoOutLatencyMeasureSetStartPoint(int handle, uint32_t point);
KYTY_SYSV_ABI int VideoOutColorSettingsSetGamma(VideoOutColorSettings* settings, float gamma);
KYTY_SYSV_ABI int VideoOutAdjustColor(int handle, const VideoOutColorSettings* settings);

} // namespace Libs::VideoOut

#endif /* EMULATOR_INCLUDE_EMULATOR_GRAPHICS_VIDEOOUT_H_ */
