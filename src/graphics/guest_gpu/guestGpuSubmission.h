#ifndef GRAPHICS_GUEST_GPU_GUEST_GPU_SUBMISSION_H_
#define GRAPHICS_GUEST_GPU_GUEST_GPU_SUBMISSION_H_

#include <cstdint>
#include <span>

namespace Libs::Graphics {

// Guest driver submissions and synchronization, independent of host rendering commands.
class GuestGpuSubmission {
public:
	virtual ~GuestGpuSubmission() = default;

	// The caller keeps command memory valid until GPU execution completes.
	virtual void Submit(std::span<const uint32_t> commands)                        = 0;
	virtual void SubmitCompute(uint32_t queue, std::span<const uint32_t> commands) = 0;
	// Insert an ordered graphics drain. A previous suspend point can block the caller.
	virtual void              SuspendPoint()      = 0;
	[[nodiscard]] virtual int GetFrameNum() const = 0;
};

} // namespace Libs::Graphics

#endif // GRAPHICS_GUEST_GPU_GUEST_GPU_SUBMISSION_H_
