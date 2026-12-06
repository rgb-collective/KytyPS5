#ifndef KYTY_GRAPHICS_GUEST_GPU_GPU_SAMPLER_H_
#define KYTY_GRAPHICS_GUEST_GPU_GPU_SAMPLER_H_

namespace Libs::Graphics::GpuSampler {

// Starts sampling the calling thread when KYTY_GPU_SAMPLE names an output file.
void StartOnCurrentThread();

} // namespace Libs::Graphics::GpuSampler

#endif /* KYTY_GRAPHICS_GUEST_GPU_GPU_SAMPLER_H_ */
