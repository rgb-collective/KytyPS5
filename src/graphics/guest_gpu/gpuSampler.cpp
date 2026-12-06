// Diagnostic sampling profiler for the GPU thread. Enabled with KYTY_GPU_SAMPLE=<path>.
// A wall-clock timer delivers SIGPROF to the GPU thread every millisecond, so time blocked on
// the host GPU is sampled too; the handler records a short backtrace into a fixed array. A
// writer thread dumps every stack with the module of each frame, for offline symbolization
// against the linker map.

#include "graphics/guest_gpu/gpuSampler.h"

#include "common/debugCounters.h"
#include "libs/controller.h"

#include <magic_enum.hpp>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <pthread.h>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <dlfcn.h>
#include <execinfo.h>
#include <link.h>
#include <sys/syscall.h>
#include <thread>
#include <unistd.h>

namespace Libs::Graphics::GpuSampler {

static void StartCounterLog();

namespace {

constexpr int    MaxFrames  = 30;
constexpr size_t MaxSamples = 400000;

struct Sample {
	uint32_t count;
	void*    frames[MaxFrames];
};

Sample*               g_samples = nullptr;
std::atomic<size_t>   g_next {0};
std::atomic<size_t>   g_written {0};
const char*           g_path = nullptr;
std::atomic<bool>     g_active {false};
std::chrono::steady_clock::time_point g_from {};

void Handler(int, siginfo_t*, void*) {
	const int saved = errno;
	// KYTY_GPU_SAMPLE_FROM=<seconds> leaves out the start of the run, so the buffer is not spent on boot.
	if (std::chrono::steady_clock::now() < g_from) {
		errno = saved;
		return;
	}
	const auto index = g_next.fetch_add(1, std::memory_order_relaxed);
	if (index < MaxSamples) {
		auto& sample = g_samples[index];
		sample.count = static_cast<uint32_t>(backtrace(sample.frames, MaxFrames));
		g_written.fetch_add(1, std::memory_order_release);
	}
	errno = saved;
}

void Dump() {
	const auto total = std::min(g_written.load(std::memory_order_acquire), MaxSamples);
	char tmp[4096];
	std::snprintf(tmp, sizeof(tmp), "%s.tmp", g_path);
	FILE* file = std::fopen(tmp, "w");
	if (file == nullptr) {
		return;
	}
	std::fprintf(file, "samples %zu\n", total);
	for (size_t i = 0; i < total; i++) {
		const auto& sample = g_samples[i];
		// Skip the handler and the signal trampoline.
		for (uint32_t f = 2; f < sample.count; f++) {
			Dl_info info {};
			const auto* address = sample.frames[f];
			if (dladdr(address, &info) != 0 && info.dli_fname != nullptr) {
				const char* name = std::strrchr(info.dli_fname, '/');
				std::fprintf(file, "%s+%lx ", name != nullptr ? name + 1 : info.dli_fname,
				             static_cast<unsigned long>(reinterpret_cast<uintptr_t>(address) -
				                                        reinterpret_cast<uintptr_t>(info.dli_fbase)));
			} else {
				std::fprintf(file, "?+%lx ",
				             static_cast<unsigned long>(reinterpret_cast<uintptr_t>(address)));
			}
		}
		std::fputc('\n', file);
	}
	std::fclose(file);
	std::rename(tmp, g_path);
}

} // namespace

// KYTY_PERF_LOG=<seconds> prints what every debug counter gained over each interval to stderr.
static void StartCounterLog() {
	const char* text    = std::getenv("KYTY_PERF_LOG");
	const auto  seconds = text != nullptr ? std::atoi(text) : 0;
	if (seconds <= 0) {
		return;
	}
	Common::DebugCounters::SetEnabled(true);
	std::thread([seconds] {
		using Common::DebugCounters::Counter;
		constexpr auto count = static_cast<int>(Counter::Count);
		uint64_t       last[count] {};
		const auto     start = std::chrono::steady_clock::now();
		for (;;) {
			std::this_thread::sleep_for(std::chrono::seconds(seconds));
			char   line[4096];
			size_t used = static_cast<size_t>(std::snprintf(
			    line, sizeof(line), "perf [%.0f s]",
			    std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count()));
			for (int i = 0; i < count && used < sizeof(line) - 64; i++) {
				const auto value = Common::DebugCounters::Get(static_cast<Counter>(i));
				const auto name  = magic_enum::enum_name(static_cast<Counter>(i));
				if (value != last[i]) {
					used += static_cast<size_t>(std::snprintf(line + used, sizeof(line) - used, " %.*s=%llu",
					                                          static_cast<int>(name.size()), name.data(),
					                                          static_cast<unsigned long long>(value - last[i])));
				}
				last[i] = value;
			}
			std::fprintf(stderr, "%s\n", line);
		}
	}).detach();
}

// KYTY_AUTOPRESS_SECS=<seconds> taps cross for that long, for unattended runs where no tool can
// reach the window (Wayland).
static void StartAutoPress() {
	const char* text    = std::getenv("KYTY_AUTOPRESS_SECS");
	const auto  seconds = text != nullptr ? std::atoi(text) : 0;
	if (seconds <= 0) {
		return;
	}
	std::thread([seconds] {
		for (int tick = 0; tick < seconds * 10 / 7; tick++) {
			if (tick % 4 < 2) {
				Libs::Controller::SetButton(Libs::Controller::HOST_INPUT_CONTROLLER_ID,
				                            Libs::Controller::PAD_BUTTON_CROSS, tick % 4 == 0);
			}
			std::this_thread::sleep_for(std::chrono::milliseconds(700));
		}
	}).detach();
}

void StartOnCurrentThread() {
	StartCounterLog();
	StartAutoPress();
	g_path = std::getenv("KYTY_GPU_SAMPLE");
	if (g_path == nullptr || g_path[0] == '\0' || g_active.exchange(true)) {
		return;
	}
	if (const char* from = std::getenv("KYTY_GPU_SAMPLE_FROM"); from != nullptr) {
		g_from = std::chrono::steady_clock::now() + std::chrono::seconds(std::atoi(from));
	}
	g_samples = static_cast<Sample*>(std::calloc(MaxSamples, sizeof(Sample)));
	if (g_samples == nullptr) {
		return;
	}
	// Load the unwinder before the first signal.
	void* warm[4];
	(void)backtrace(warm, 4);

	struct sigaction action {};
	action.sa_sigaction = Handler;
	action.sa_flags     = SA_SIGINFO | SA_RESTART;
	sigemptyset(&action.sa_mask);
	sigaction(SIGPROF, &action, nullptr);
	sigset_t unblock;
	sigemptyset(&unblock);
	sigaddset(&unblock, SIGPROF);
	pthread_sigmask(SIG_UNBLOCK, &unblock, nullptr);

	// Wall-clock samples, so time blocked on the host GPU shows up too.
	const clockid_t clock = CLOCK_MONOTONIC;
	sigevent event {};
	event.sigev_notify            = SIGEV_THREAD_ID;
	event.sigev_signo             = SIGPROF;
	event._sigev_un._tid          = static_cast<pid_t>(syscall(SYS_gettid));
	timer_t timer {};
	if (timer_create(clock, &event, &timer) != 0) {
		std::fprintf(stderr, "GpuSampler: timer_create failed\n");
		return;
	}
	itimerspec spec {};
	spec.it_interval.tv_nsec = 1'000'000;
	spec.it_value.tv_nsec    = 1'000'000;
	timer_settime(timer, 0, &spec, nullptr);
	std::fprintf(stderr, "GpuSampler: sampling GPU thread into %s\n", g_path);

	std::thread([] {
		for (;;) {
			std::this_thread::sleep_for(std::chrono::seconds(10));
			Dump();
		}
	}).detach();
}

} // namespace Libs::Graphics::GpuSampler
