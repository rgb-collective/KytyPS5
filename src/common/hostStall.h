#ifndef KYTY_COMMON_HOST_STALL_H_
#define KYTY_COMMON_HOST_STALL_H_

#include "common/timer.h"

#include <atomic>
#include <cstdint>

// Time the emulator spends where a console spends almost none. Guest sleeps leave it out, so a
// game that watches its own render thread (RAGE aborts after 30 one-second sleeps without a
// frame) sees a suspended process, which it tolerates, instead of a hang.
namespace Common::HostStall {

class Tracker final {
public:
	// Total time so far, including the stretch in progress.
	[[nodiscard]] uint64_t TotalNs() const noexcept {
		const auto total = m_total_ns.load(std::memory_order_relaxed);
		const auto since = m_active_since.load(std::memory_order_relaxed);
		const auto now   = SteadyNs();
		return total + (since != 0 && now > since ? now - since : 0);
	}

private:
	friend class Scope;
	std::atomic<uint64_t> m_total_ns {0};
	std::atomic<uint64_t> m_active_since {0}; // Start of the stretch in progress, 0 when none.
};

// Host-only work: translating a shader, or the driver compiling a pipeline.
inline Tracker g_compile;
// The GPU thread working through guest commands, which includes the above. At emulated speeds
// one guest frame can keep it busy for longer than a game allows a frame to take.
inline Tracker g_gpu_busy;

class Scope final {
public:
	explicit Scope(Tracker& tracker = g_compile) noexcept
	    : m_tracker(tracker), m_start(SteadyNs()) {
		uint64_t idle = 0;
		m_owner = m_tracker.m_active_since.compare_exchange_strong(idle, m_start,
		                                                           std::memory_order_relaxed);
	}
	~Scope() {
		// Only the outermost scope counts, so nested and concurrent stretches are not added twice.
		if (m_owner) {
			m_tracker.m_total_ns.fetch_add(SteadyNs() - m_start, std::memory_order_relaxed);
			m_tracker.m_active_since.store(0, std::memory_order_relaxed);
		}
	}
	Scope(const Scope&)            = delete;
	Scope& operator=(const Scope&) = delete;

private:
	Tracker& m_tracker;
	uint64_t m_start;
	bool     m_owner = false;
};

} // namespace Common::HostStall

#endif /* KYTY_COMMON_HOST_STALL_H_ */
