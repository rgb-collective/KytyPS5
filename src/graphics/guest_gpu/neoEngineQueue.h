#ifndef GRAPHICS_GUEST_GPU_NEO_ENGINE_QUEUE_H_
#define GRAPHICS_GUEST_GPU_NEO_ENGINE_QUEUE_H_

#ifdef __linux__
#include <pthread.h>
#endif
#include "graphics/guest_gpu/neoQueue.h"

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <optional>
#include <span>
#include <stop_token>
#include <thread>
#include <utility>

namespace Libs::Graphics {

struct QueuedGraphics {
	uint32_t queue;
	uint64_t guest_address;
	uint32_t dword_count;
};

class NeoEngineQueue {
public:
	using GraphicsHandler = void (*)(std::stop_token, const QueuedGraphics&, NeoEngineQueue&);
	// One worker step. Return false while the head must yield for a guest wait.
	using ComputeTask = std::function<bool(std::stop_token, std::span<const NeoQueue::SnapshotRange>)>;
	enum class SubmitResult { Accepted, Full, Stopped };

	explicit NeoEngineQueue(GraphicsHandler handler)
	    : m_handler(handler), m_worker([this](std::stop_token stop) { Run(stop); }) {}

	~NeoEngineQueue() { Shutdown(); }

	SubmitResult Submit(QueuedGraphics commands) {
		std::scoped_lock lock(m_mutex);
		if (!m_accepting) {
			return SubmitResult::Stopped;
		}
		if (m_graphics.size() >= MaxQueuedGraphics) {
			return SubmitResult::Full;
		}
		m_graphics.emplace_back(commands);
		m_changed.notify_all();
		return SubmitResult::Accepted;
	}

	SubmitResult SubmitCompute(ComputeTask task) {
		std::scoped_lock lock(m_mutex);
		if (!m_accepting || !task) {
			return SubmitResult::Stopped;
		}
		if (m_compute_count >= MaxQueuedCompute) {
			return SubmitResult::Full;
		}
		m_compute.emplace_back(std::move(task));
		++m_compute_count;
		m_changed.notify_all();
		return SubmitResult::Accepted;
	}

	bool Suspend() {
		if (s_current_worker == this) {
			return false;
		}
		std::unique_lock lock(m_mutex);
		m_changed.wait(lock, [this] { return !m_accepting || m_suspend_permit; });
		if (!m_accepting) {
			return false;
		}
		m_suspend_permit = false;
		// The marker owns the one permit and can use the reserved graphics FIFO slot.
		m_graphics.emplace_back(std::nullopt);
		m_changed.notify_all();
		return true;
	}

	// Cooperate at a graphics wait using the stop token passed to GraphicsHandler.
	// Only the worker can run the head, and completion removes exactly that task.
	bool PumpCompute(std::stop_token stop, std::span<const NeoQueue::SnapshotRange> protected_ranges = {}) {
		if (s_current_worker != this || m_in_compute || stop.stop_requested()) {
			return false;
		}
		{
			std::scoped_lock lock(m_mutex);
			if (!m_accepting) {
				return false;
			}
			if (!m_active_compute && !m_compute.empty()) {
				m_active_compute = std::move(m_compute.front());
				m_compute.pop_front();
			}
		}
		if (!m_active_compute || stop.stop_requested()) {
			return false;
		}
		m_in_compute         = true;
		const bool completed = m_active_compute(stop, protected_ranges);
		if (completed) {
			m_active_compute = {};
			std::scoped_lock lock(m_mutex);
			--m_compute_count;
		}
		m_in_compute = false;
		return completed;
	}

	void Shutdown() {
		// The lifecycle owner joins the worker after closing both producer queues.
		if (s_current_worker == this) {
			return;
		}
		std::call_once(m_shutdown, [this] {
			{
				std::scoped_lock lock(m_mutex);
				m_accepting = false;
			}
			m_worker.request_stop();
			m_changed.notify_all();
			m_worker.join();
		});
	}

private:
	void Run(std::stop_token stop) {
#ifdef __linux__
		pthread_setname_np(pthread_self(), "NeoQueue");
#endif
		s_current_worker = this;
		while (!stop.stop_requested()) {
			PumpCompute(stop);
			std::optional<QueuedGraphics> item;
			{
				std::unique_lock lock(m_mutex);

				const auto wake = [this] { return !m_accepting || !m_graphics.empty(); };
				if (m_active_compute) {
					// A guest write can make the blocked head ready without waking this worker.
					m_changed.wait_for(lock, std::chrono::milliseconds(1), wake);
				} else {
					m_changed.wait(lock, [&] { return wake() || !m_compute.empty(); });
				}
				if (!m_accepting || stop.stop_requested()) {
					break;
				}
				if (m_graphics.empty()) {
					continue;
				}
				item = m_graphics.front();
				m_graphics.pop_front();
				if (!item) {
					m_suspend_permit = true;
					m_changed.notify_all();
					continue;
				}
			}
			if (!stop.stop_requested()) {
				m_handler(stop, *item, *this);
			}
		}

		// Destroy in-flight and queued task captures before the device owner can tear down.
		m_active_compute = {};
		std::deque<ComputeTask> discarded;
		{
			std::scoped_lock lock(m_mutex);
			m_graphics.clear();
			discarded.swap(m_compute);
			m_compute_count = 0;
		}
	}

	static constexpr std::size_t               MaxQueuedGraphics = 64;
	static constexpr std::size_t               MaxQueuedCompute  = 64;
	static inline thread_local NeoEngineQueue* s_current_worker  = nullptr;

	const GraphicsHandler                     m_handler;
	std::mutex                                m_mutex;
	std::condition_variable                   m_changed;
	std::deque<std::optional<QueuedGraphics>> m_graphics;
	std::deque<ComputeTask>                   m_compute;
	std::size_t                               m_compute_count  = 0;
	bool                                      m_accepting      = true;
	bool                                      m_suspend_permit = true;
	ComputeTask                               m_active_compute;     // worker only
	bool                                      m_in_compute = false; // worker only
	std::once_flag                            m_shutdown;
	std::jthread                              m_worker;
};

} // namespace Libs::Graphics

#endif // GRAPHICS_GUEST_GPU_NEO_ENGINE_QUEUE_H_
