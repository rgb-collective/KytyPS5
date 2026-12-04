#ifndef GRAPHICS_GUEST_GPU_NEO_PM4_H_
#define GRAPHICS_GUEST_GPU_NEO_PM4_H_

#include "graphics/guest_gpu/pm4.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace Libs::Graphics::NeoPm4 {

using ReadGuest = bool (*)(uint64_t, void*, uint64_t);

struct PacketLocation {
	uint64_t buffer_guest_va = 0;
	size_t   dword_offset    = 0;
	uint32_t header          = 0;

	[[nodiscard]] uint32_t Opcode() const { return (header >> 8u) & 0xffu; }
};

struct Packet {
	PacketLocation            location;
	std::span<const uint32_t> body;
	// From this packet's header to the end of the current buffer, including body.
	std::span<const uint32_t> remaining;
};

struct ReadBudget {
	size_t used_dwords;
	size_t requested_dwords;
	size_t limit_dwords;
};

struct BufferCursor {
	uint64_t guest_va;
	size_t   full_dwords;
	size_t   next_dword;
	size_t   depth;
};

struct RejectedBuffer {
	BufferCursor          cursor;
	std::vector<uint32_t> words;
};

struct Error {
	PacketLocation          location;
	const char*             reason;
	uint64_t                referenced_guest_va = 0;
	std::optional<uint32_t> register_offset;
	std::optional<ReadBudget> read_budget = std::nullopt;
	std::optional<std::array<uint32_t, 7>> packet_payload = std::nullopt;
	std::optional<std::array<uint32_t, 8>> wait64_payload = std::nullopt;
	std::optional<RejectedBuffer> command_snapshot = std::nullopt;
};

enum class WalkAction { Continue, Stop, Error, Pause };

struct VisitResult {
	VisitResult(WalkAction next_action, size_t advance = 0)
	    : action(next_action), extra_dwords(advance) {}
	WalkAction action;
	// The visitor is responsible for checking any words skipped as part of a composite packet.
	size_t extra_dwords;
};

inline uint64_t DecodeAddress(uint32_t low, uint32_t high) {
	return low | (static_cast<uint64_t>(high) << 32u);
}

inline constexpr size_t MaxDwords = 64 * 1024;
inline constexpr size_t MaxResumedDwords = 4 * MaxDwords;
inline constexpr size_t MaxRegisterDwords = 4 * MaxDwords;
inline constexpr size_t MaxRefreshDwords = 4 * MaxDwords;
inline constexpr size_t MaxRewindPauses = 64;

struct RewindPause {
	PacketLocation location;
	uint64_t       control_guest_va;
	uint32_t       observed_control;
};

class GuestReader {
public:
	GuestReader(ReadGuest read, std::optional<Error>& error, size_t used_dwords,
	            size_t structural_limit = MaxDwords, bool capture_rejected_buffer = false)
	    : m_read(read), m_error(error), m_used_dwords(used_dwords),
	      m_structural_limit(structural_limit), m_capture_rejected_buffer(capture_rejected_buffer) {}

	WalkAction Reject(const PacketLocation& location, const char* reason, uint64_t address = 0,
	                  std::optional<uint32_t> reg = std::nullopt) {
		m_error = Error {location, reason, address, reg};
		return WalkAction::Error;
	}

	WalkAction RejectWithPayload(const Packet& packet, const char* reason) {
		const auto result = Reject(packet.location, reason);
		if (packet.body.size() == 7u) {
			auto& payload = m_error->packet_payload.emplace();
			for (size_t i = 0; i < payload.size(); ++i) {
				payload[i] = packet.body[i];
			}
		} else if (packet.location.Opcode() == Pm4::IT_WAIT_REG_MEM_64 && packet.body.size() == 8u) {
			auto& payload = m_error->wait64_payload.emplace();
			for (size_t i = 0; i < payload.size(); ++i) {
				payload[i] = packet.body[i];
			}
		}
		return result;
	}

	WalkAction CaptureRejection(BufferCursor cursor, std::span<const uint32_t> words) {
		if (m_capture_rejected_buffer && m_error && !m_error->command_snapshot &&
		    m_error->location.buffer_guest_va == cursor.guest_va &&
		    cursor.full_dwords <= MaxDwords && cursor.next_dword <= cursor.full_dwords &&
		    words.size() == cursor.full_dwords - cursor.next_dword &&
		    m_error->location.dword_offset >= cursor.next_dword &&
		    m_error->location.dword_offset - cursor.next_dword < words.size()) {
			m_error->command_snapshot.emplace(RejectedBuffer {cursor, {words.begin(), words.end()}});
		}
		return WalkAction::Error;
	}

	bool ReadWords(const PacketLocation& location, uint64_t address, size_t count,
	               std::vector<uint32_t>& words) {
		if (count > MaxDwords) {
			return RejectReadBudget(location, "guest PM4 command buffer read budget exceeded",
			                        address, 0u, count, MaxDwords);
		}
		return CopyWords(location, address, count, words, m_used_dwords, m_structural_limit,
		                 "guest PM4 read budget exceeded");
	}

	// Indirect register tables do not extend the command buffer or its chain.
	bool ReadRegisterWords(const PacketLocation& location, uint64_t address, size_t count,
	                       std::vector<uint32_t>& words) {
		return CopyWords(location, address, count, words, m_register_dwords, MaxRegisterDwords,
		                 "guest PM4 register read budget exceeded");
	}

private:
	friend class ResumableWalk;

	bool RejectReadBudget(const PacketLocation& location, const char* reason, uint64_t address,
	                      size_t used, size_t requested, size_t limit) {
		Reject(location, reason, address);
		m_error->read_budget = ReadBudget {used, requested, limit};
		return false;
	}

	bool CopyWords(const PacketLocation& location, uint64_t address, size_t count,
	               std::vector<uint32_t>& words, size_t& used, size_t limit,
	               const char* budget_error) {
		if (used > limit || count > limit - used) {
			return RejectReadBudget(location, budget_error, address, used, count, limit);
		}
		const uint64_t bytes = count * sizeof(uint32_t);
		if (address == 0 || (address & 3u) != 0 || count == 0 ||
		    address > std::numeric_limits<uint64_t>::max() - (bytes - 1)) {
			Reject(location, "invalid guest PM4 memory range", address);
			return false;
		}
		used += count;
		words.resize(count);
		if (m_read == nullptr || !m_read(address, words.data(), bytes)) {
			Reject(location, "unreadable guest PM4 memory range", address);
			return false;
		}
		return true;
	}

	ReadGuest             m_read;
	std::optional<Error>& m_error;
	size_t                m_used_dwords;
	size_t                m_register_dwords = 0;
	const size_t          m_structural_limit;
	const bool            m_capture_rejected_buffer;
};

namespace Detail {

inline constexpr size_t MaxIndirectDepth = 8;
inline constexpr uint32_t RewindHeader = KYTY_PM4(2, Pm4::IT_REWIND, 0);
inline constexpr uint32_t RewindReady = 0x80000000u;
inline constexpr uint32_t RewindControlMask = RewindReady | 0x01000000u;

struct Continuation {
	std::optional<RewindPause> rewind;
	std::vector<BufferCursor>  buffers;
};

template <typename Visitor>
WalkAction WalkBuffer(std::span<const uint32_t> commands, BufferCursor cursor,
                      Visitor& visitor, GuestReader& reader, Continuation* continuation = nullptr) {
	std::vector<uint32_t> chained_words;
	std::vector<uint32_t> called_words;
	const auto reject = [&](const PacketLocation& location, const char* reason, uint64_t address = 0) {
		reader.Reject(location, reason, address);
		return reader.CaptureRejection(cursor, commands);
	};
	for (size_t offset = 0; offset < commands.size();) {
		const auto           header = commands[offset];
		const PacketLocation location {cursor.guest_va, cursor.next_dword + offset, header};
		if (header == 0x80000000u) {
			++offset;
			continue;
		}
		if ((header >> 30u) != 3u) {
			return reject(location, "unsupported PM4 packet type");
		}
		const auto   remaining = commands.subspan(offset);
		const size_t size      = Pm4::PacketSizeDw(header);
		if (size > remaining.size()) {
			return reject(location, "truncated PM4 packet");
		}
		const auto        body  = remaining.subspan(1, size - 1);
		const VisitResult visit = visitor(Packet {location, body, remaining}, reader);
		if (visit.action == WalkAction::Pause) {
			if (!continuation || header != RewindHeader || visit.extra_dwords != 0 ||
			    (body[0] & ~RewindControlMask) != 0) {
				return reject(location, "unsupported PM4 pause");
			}
			const auto control = cursor.guest_va + (location.dword_offset + 1u) * sizeof(uint32_t);
			continuation->rewind = RewindPause {location, control, body[0]};
			cursor.next_dword = location.dword_offset;
			continuation->buffers.push_back(cursor);
			return WalkAction::Pause;
		}
		if (visit.action != WalkAction::Continue) {
			return visit.action == WalkAction::Error ? reader.CaptureRejection(cursor, commands) : visit.action;
		}
		if (visit.extra_dwords > remaining.size() - size) {
			return reject(location, "composite packet exceeds PM4 buffer");
		}
		offset += size + visit.extra_dwords;
		if (location.Opcode() != Pm4::IT_INDIRECT_BUFFER) {
			continue;
		}
		if ((header & 0xffu) != 0 || body.size() != 3 || visit.extra_dwords != 0) {
			return reject(location, "unsupported indirect buffer packet form");
		}
		const auto count = body[2] & 0xfffffu;
		if (count == 0) {
			continue;
		}
		const auto target = DecodeAddress(body[0] & ~3u, body[1]);
		const bool chain  = (body[2] & (1u << 20u)) != 0;
		if (!chain && cursor.depth >= MaxIndirectDepth) {
			return reject(location, "indirect buffer depth limit exceeded", target);
		}
		if (!reader.ReadWords(location, target, count, called_words)) {
			return reader.CaptureRejection(cursor, commands);
		}
		if (chain) {
			// The target replaces this frame. Only an indirect call leaves a return cursor.
			chained_words.swap(called_words);
			commands = chained_words;
			cursor   = {target, count, 0, cursor.depth};
			offset   = 0;
			continue;
		}
		const auto nested = WalkBuffer(called_words, {target, count, 0, cursor.depth + 1},
		                               visitor, reader, continuation);
		if (nested == WalkAction::Pause && offset < commands.size()) {
			cursor.next_dword += offset;
			continuation->buffers.push_back(cursor);
		}
		if (nested != WalkAction::Continue) {
			return nested;
		}
	}
	return WalkAction::Continue;
}

} // namespace Detail

// Parse a bounded command stream without executing any guest command. The visitor
// consumes Type 3 packets in order, including each standard IB before its target.
template <typename Visitor>
[[nodiscard]] WalkAction Walk(std::span<const uint32_t> commands, ReadGuest read,
                              uint64_t root_guest_va, Visitor&& visitor,
                              std::optional<Error>& error, bool capture_rejected_buffer = false) {
	error.reset();
	GuestReader reader(read, error, commands.size(), MaxDwords, capture_rejected_buffer);
	if (commands.size() > MaxDwords) {
		return reader.Reject({root_guest_va, 0, commands[0]}, "root PM4 read budget exceeded");
	}
	return Detail::WalkBuffer(commands, {root_guest_va, commands.size(), 0, 0}, visitor, reader);
}

// One side-effect-free walk of one guest submission. A visitor can pause at a
// REWIND without decoding its tail. Keep the visitor's own planning state
// between calls. Do not execute a prefix solely because the walker paused.
class ResumableWalk {
public:
	ResumableWalk() = default;
	ResumableWalk(const ResumableWalk&) = delete;
	ResumableWalk& operator=(const ResumableWalk&) = delete;

	[[nodiscard]] const std::optional<RewindPause>& PausedRewind() const {
		return m_continuation.rewind;
	}

	// The innermost frame starts at the paused REWIND header. Subsequent frames
	// resume after completed indirect calls. Chains discard their caller tails.
	[[nodiscard]] std::span<const BufferCursor> PendingBuffers() const {
		return m_continuation.buffers;
	}

	template <typename Visitor>
	[[nodiscard]] WalkAction Begin(std::span<const uint32_t> commands, ReadGuest read,
	                               uint64_t root_guest_va, Visitor&& visitor,
	                               std::optional<Error>& error, bool capture_rejected_buffer = false) {
		error.reset();
		GuestReader reader(read, error, commands.size(), MaxDwords, capture_rejected_buffer);
		const PacketLocation root {root_guest_va, 0, commands.empty() ? 0 : commands.front()};
		if (m_started) {
			return reader.Reject(root, "resumable PM4 walk already started");
		}
		m_started = true;
		m_read = read;
		m_capture_rejected_buffer = capture_rejected_buffer;
		if (commands.size() > MaxDwords) {
			return reader.Reject(root, "root PM4 read budget exceeded");
		}
		if (root_guest_va == 0 || (root_guest_va & 3u) != 0 ||
		    (!commands.empty() &&
		     root_guest_va > std::numeric_limits<uint64_t>::max() - (commands.size_bytes() - 1))) {
			return reader.Reject(root, "invalid root PM4 memory range", root_guest_va);
		}
		return Finish(Detail::WalkBuffer(commands, {root_guest_va, commands.size(), 0, 0},
		                                 visitor, reader, &m_continuation),
		              reader);
	}

	// acquired_control is the value returned from a checked acquire load of
	// PausedRewind()->control_guest_va. The paused packet must still agree with
	// it in the freshly copied tail. A resumed REWIND is consumed exactly once.
	template <typename Visitor>
	[[nodiscard]] WalkAction Resume(uint32_t acquired_control, Visitor&& visitor,
	                                std::optional<Error>& error) {
		error.reset();
		// Keep the initial command reads charged to this submission. An acquired
		// REWIND permits a larger aggregate, with the same per-buffer limit.
		GuestReader reader(m_read, error, m_structural_dwords, MaxResumedDwords, m_capture_rejected_buffer);
		reader.m_register_dwords = m_register_dwords;
		auto paused = std::exchange(m_continuation, {});
		if (!paused.rewind) {
			return reader.Reject({}, "resumable PM4 walk is not paused");
		}
		const auto& rewind = *paused.rewind;
		if ((acquired_control & Detail::RewindReady) == 0 ||
		    (acquired_control & ~Detail::RewindControlMask) != 0) {
			return reader.Reject(rewind.location, "invalid acquired PM4 REWIND control",
			                     rewind.control_guest_va);
		}
		for (size_t i = 0; i < paused.buffers.size(); ++i) {
			auto cursor = paused.buffers[i];
			const uint64_t address = cursor.guest_va + cursor.next_dword * sizeof(uint32_t);
			std::vector<uint32_t> words;
			if (!reader.CopyWords(rewind.location, address, cursor.full_dwords - cursor.next_dword,
			                      words, m_refresh_dwords, MaxRefreshDwords,
			                      "guest PM4 refresh budget exceeded")) {
				return WalkAction::Error;
			}
			auto tail = std::span<const uint32_t> {words};
			if (i == 0) {
				if (tail[0] != rewind.location.header || tail[1] != acquired_control) {
					reader.Reject(rewind.location, "PM4 REWIND changed after acquire",
					              rewind.control_guest_va);
					return reader.CaptureRejection(cursor, tail);
				}
				tail = tail.subspan(2);
				cursor.next_dword += 2;
			}
			const auto outcome = Detail::WalkBuffer(tail, cursor, visitor, reader, &m_continuation);
			if (outcome == WalkAction::Pause) {
				m_continuation.buffers.insert(m_continuation.buffers.end(),
				                             paused.buffers.begin() + i + 1, paused.buffers.end());
			}
			if (outcome != WalkAction::Continue) {
				return Finish(outcome, reader);
			}
		}
		return Finish(WalkAction::Continue, reader);
	}

private:
	WalkAction Finish(WalkAction outcome, GuestReader& reader) {
		m_structural_dwords = reader.m_used_dwords;
		m_register_dwords = reader.m_register_dwords;
		if (outcome == WalkAction::Pause && ++m_pauses > MaxRewindPauses) {
			const auto rewind = *m_continuation.rewind;
			m_continuation = {};
			return reader.Reject(rewind.location, "guest PM4 REWIND pause limit exceeded",
			                     rewind.control_guest_va);
		}
		return outcome;
	}

	ReadGuest            m_read = nullptr;
	Detail::Continuation m_continuation;
	size_t               m_structural_dwords = 0;
	size_t               m_register_dwords = 0;
	size_t               m_refresh_dwords = 0;
	size_t               m_pauses = 0;
	bool                 m_started = false;
	bool                 m_capture_rejected_buffer = false;
};

} // namespace Libs::Graphics::NeoPm4

#endif // GRAPHICS_GUEST_GPU_NEO_PM4_H_
