#ifndef KYTY_COMMON_HOST_MAPPINGS_H_
#define KYTY_COMMON_HOST_MAPPINGS_H_

#include <atomic>
#include <cstdint>

// Counts changes to the host's own memory mappings: every map, unmap and protection change the
// emulator makes. A device that mirrors the host's mappings reads them again only when the count
// has moved. The count moves after the change is in place, so a reader that saw the old count
// with the new mappings merely reads them once more.
namespace Common {

inline std::atomic<uint64_t> g_host_mapping_epoch {0};

inline void HostMappingsChanged() noexcept {
	g_host_mapping_epoch.fetch_add(1, std::memory_order_release);
}

[[nodiscard]] inline uint64_t HostMappingEpoch() noexcept {
	return g_host_mapping_epoch.load(std::memory_order_acquire);
}

} // namespace Common

#endif /* KYTY_COMMON_HOST_MAPPINGS_H_ */
