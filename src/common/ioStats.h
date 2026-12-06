#ifndef KYTY_COMMON_IO_STATS_H_
#define KYTY_COMMON_IO_STATS_H_

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>

// Guest file I/O totals, printed to stderr every five seconds when KYTY_IO_STATS is set.
namespace Common::IoStats {

enum class Stat {
	AprSubmissions,
	AprQueueNs, // Submit to completion, summed over submissions.
	AprReads,
	AprReadBytes,
	AprOpenNs,
	AprReadNs,
	AprCopyNs,
	AprInvalidateNs,
	FsReads,
	FsReadBytes,
	FsReadNs,
	FsInvalidateNs,
	GpuUnmaps,
	GpuUnmapQueueNs,   // Until the GPU thread picked the unmap up.
	GpuUnmapFinishes,
	GpuUnmapFinishNs,
	GpuUnmapRestNs,
	GpuMapNs,
	MapBackingNs,
	AmmCommands,
	AmmNs,
	Count
};

namespace Detail {
inline std::atomic<uint64_t> g_stats[static_cast<int>(Stat::Count)] {};

inline bool Start() {
	if (std::getenv("KYTY_IO_STATS") == nullptr) {
		return false;
	}
	std::thread([] {
		uint64_t   last[static_cast<int>(Stat::Count)] {};
		const auto start = std::chrono::steady_clock::now();
		for (;;) {
			std::this_thread::sleep_for(std::chrono::seconds(5));
			uint64_t d[static_cast<int>(Stat::Count)] {};
			bool     any = false;
			for (int i = 0; i < static_cast<int>(Stat::Count); i++) {
				const auto now = g_stats[i].load(std::memory_order_relaxed);
				d[i]           = now - last[i];
				last[i]        = now;
				any            = any || d[i] != 0;
			}
			if (!any) {
				continue;
			}
			const auto t  = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
			const auto ms = [&](Stat s) { return static_cast<double>(d[static_cast<int>(s)]) / 1e6; };
			const auto mb = [&](Stat s) { return static_cast<double>(d[static_cast<int>(s)]) / 1048576.0; };
			const auto n  = [&](Stat s) { return static_cast<unsigned long long>(d[static_cast<int>(s)]); };
			std::fprintf(stderr,
			             "[io %7.1fs] apr: subs=%llu queue=%.0fms reads=%llu %.1fMB open=%.0fms read=%.0fms "
			             "copy=%.0fms inval=%.0fms | fs: reads=%llu %.1fMB read=%.0fms inval=%.0fms\n",
			             t, n(Stat::AprSubmissions), ms(Stat::AprQueueNs), n(Stat::AprReads),
			             mb(Stat::AprReadBytes), ms(Stat::AprOpenNs), ms(Stat::AprReadNs), ms(Stat::AprCopyNs),
			             ms(Stat::AprInvalidateNs), n(Stat::FsReads), mb(Stat::FsReadBytes),
			             ms(Stat::FsReadNs), ms(Stat::FsInvalidateNs));
			std::fprintf(stderr,
			             "[io %7.1fs] amm: cmds=%llu %.0fms | gpu unmap: n=%llu queue=%.0fms "
			             "finishes=%llu finish=%.0fms rest=%.0fms | gpu map=%.0fms backing=%.0fms\n",
			             t, n(Stat::AmmCommands), ms(Stat::AmmNs), n(Stat::GpuUnmaps),
			             ms(Stat::GpuUnmapQueueNs), n(Stat::GpuUnmapFinishes),
			             ms(Stat::GpuUnmapFinishNs), ms(Stat::GpuUnmapRestNs), ms(Stat::GpuMapNs),
			             ms(Stat::MapBackingNs));
		}
	}).detach();
	return true;
}
} // namespace Detail

[[nodiscard]] inline bool Enabled() {
	static const bool enabled = Detail::Start();
	return enabled;
}

inline void Add(Stat stat, uint64_t value = 1) {
	if (Enabled()) {
		Detail::g_stats[static_cast<int>(stat)].fetch_add(value, std::memory_order_relaxed);
	}
}

[[nodiscard]] inline uint64_t NowNs() {
	return Enabled() ? static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
	                                             std::chrono::steady_clock::now().time_since_epoch())
	                                             .count())
	                 : 0;
}

} // namespace Common::IoStats

#endif /* KYTY_COMMON_IO_STATS_H_ */
