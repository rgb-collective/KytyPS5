#ifndef KYTY_COMMON_NEO_TRACE_H_
#define KYTY_COMMON_NEO_TRACE_H_

#include <cstdint>
#include <string_view>

namespace Common::NeoTrace {

// The trace is a diagnostic channel only. It must never change renderer scheduling.
void Initialize();
void Shutdown();
[[nodiscard]] bool Enabled();

// Returns a process-unique frame ID, or 0 when tracing is disabled.
[[nodiscard]] uint64_t NextFrameId();

// Merges the members of a compact JSON object into the event. Omit `fields` for no extra members.
void Event(std::string_view stream, uint64_t frame_id, std::string_view event,
           std::string_view fields = {});

} // namespace Common::NeoTrace

#endif /* KYTY_COMMON_NEO_TRACE_H_ */
