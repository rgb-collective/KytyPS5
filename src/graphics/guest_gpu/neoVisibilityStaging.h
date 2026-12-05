#ifndef GRAPHICS_GUEST_GPU_NEO_VISIBILITY_STAGING_H_
#define GRAPHICS_GUEST_GPU_NEO_VISIBILITY_STAGING_H_

#include "kernel/memory.h"

#include <neo_renderer.h>

#if defined(NEO_RENDERER_HAS_GUEST_VISIBILITY)
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <span>
#include <utility>
#include <vector>

namespace Libs::Graphics::NeoVisibility {

using Range = NeoGuestBufferRange;

inline constexpr size_t IndirectReadSpanLimit = 16384;

enum class Role { Arguments, Counts, Append, Arena, Feedback, Auxiliary, Compact };

struct Binding {
	Role role;
	Range range;
};

#if defined(NEO_RENDERER_HAS_GUEST_VISIBILITY_INDEXED_RECEIPTS)
constexpr uint32_t IndexedInstanceLimit = 32u;

constexpr bool IsIndexedInstanceProducer(uint64_t hash) {
	return hash == 0x2a1be7bc6e4ece70ull || hash == 0x292fe274938575f6ull;
}

struct IndexedInstanceReceipt {
	Range count;
	Range remap;
	uint64_t producer;
	uint32_t phase;
	uint32_t instances;
};

struct PublishedIndexedInstanceReceipt {
	IndexedInstanceReceipt source;
	uint64_t generation;
	std::array<uint32_t, IndexedInstanceLimit> remap_words;
};
#endif

struct Callbacks {
	void* user;
	// Deny writes to live GFX/VideoOut resources, program snapshots, and semaphore labels.
	bool (*protected_write)(void*, Range);
	// Accept only the exact physical mip chain with a verified, current GFX producer.
	bool (*read_pyramid)(void*, Range, std::span<uint8_t>);
	bool (*allow_carry)(void*, Role, uint32_t prior, uint32_t next);
};

// One transaction for the matched ACE submission. Prepare and retire phases in
// original packet order, then publish raw bytes before the original releases.
class Staging {
public:
	Staging(Callbacks callbacks, std::span<const Binding> shared): m_callbacks(callbacks) {
		if (!callbacks.protected_write || !ValidBindings(shared)) {
			Fail("invalid visibility bindings or protection callback");
		} else {
			m_shared.assign(shared.begin(), shared.end());
		}
	}

	const char* Error() const { return m_error; }

	[[nodiscard]] bool Begin(uint32_t ordinal, std::span<const Binding> scopes) {
		if (m_error || m_committed || m_active || ordinal != m_next || ordinal >= PhaseLimit ||
		    !ValidBindings(scopes)) {
			return Fail("invalid visibility phase order or bindings");
		}
		m_scopes.assign(scopes.begin(), scopes.end());
		m_indirect_phase = std::ranges::any_of(scopes, [](const Binding& binding) {
			return binding.role == Role::Compact;
		});
		m_active = true;
		return true;
	}

	// The failed indirect phase can be inspected against its original bindings
	// and retired layers, even when its preflight exhausted the read budget.
	[[nodiscard]] bool BeginFailedIndirectCapture() {
		if (m_committed || !m_active || !m_indirect_phase || m_capture_only) {
			return false;
		}
		m_capture_only = true;
		m_reserved = false;
		m_error = nullptr;
		m_read_count = 0;
		m_read_bytes = 0;
		return true;
	}

	// NeoGuestSceneRead signature. Visibility has its own tag namespace.
	static int32_t Read(void* user, uint32_t kind, uint64_t address, uint8_t* out, size_t bytes) noexcept {
		if (!user) {
			return 0;
		}
		auto& staging = *static_cast<Staging*>(user);
		if (!out || bytes == 0) {
			return staging.Fail("invalid visibility read output");
		}
#if defined(__cpp_exceptions)
		try {
#endif
			const Range range {address, bytes};
			const std::span output(out, bytes);
			switch (kind) {
				case NEO_GUEST_VISIBILITY_READ_ORDINARY:
					return staging.ReadOrdinary(range, output);
				case NEO_GUEST_VISIBILITY_READ_INITIALIZED_ARGUMENTS:
					return staging.ReadOrdered(Role::Arguments, range, output, true);
				case NEO_GUEST_VISIBILITY_READ_INITIALIZED_COUNTS:
					return staging.ReadOrdered(Role::Counts, range, output, true);
				case NEO_GUEST_VISIBILITY_READ_DEPTH_PYRAMID:
					return staging.ReadImmutable(range, output, true);
				case NEO_GUEST_VISIBILITY_READ_APPEND_LIST:
					return staging.ReadOrdered(Role::Append, range, output, staging.m_indirect_phase);
				case NEO_GUEST_VISIBILITY_READ_ARENA_STATE:
					return staging.ReadOrdered(Role::Arena, range, output, false);
				case NEO_GUEST_VISIBILITY_READ_FEEDBACK_STATE:
					return staging.ReadOrdered(Role::Feedback, range, output, false);
				case NEO_GUEST_VISIBILITY_READ_INDIRECT_COMPACT_STATE:
					return staging.ReadOrdered(Role::Compact, range, output, false);
				default: return staging.Fail("unknown visibility read role");
			}
#if defined(__cpp_exceptions)
		} catch (...) {
			return staging.Fail("visibility snapshot capture failed");
		}
#endif
	}

	[[nodiscard]] bool ReadOrdinary(Range range, std::span<uint8_t> output) {
		return ReadImmutable(range, output, false);
	}

	// require_retired applies to arguments, initialized counts, and the used
	// indirect list prefix. Other mutable preimages can contain untouched bytes.
	[[nodiscard]] bool ReadOrdered(Role role, Range range, std::span<uint8_t> output,
	                               bool require_retired) {
		const auto* binding = Scope(range);
		if (!StartRead(range, output) || !binding || binding->role != role) {
			return Fail("visibility ordered read is outside its binding");
		}
		if (!(require_retired ? LibKernel::Memory::CheckGuestMemoryRange(range.address, range.bytes, false)
		                      : LibKernel::Memory::TryCopyGuestMemory(range.address, output.data(), range.bytes))) {
			return Fail("visibility ordered input lost its checked mapping");
		}
		if (!VisitLatest(range, [&](Range part, const Layer* writer) {
			    if (!writer) {
				    return !require_retired;
			    }
			    if (!CanCarry(role, *writer)) {
				    return false;
			    }
			    CopyPart(part, *writer, output.data() + (part.address - range.address));
			    return true;
		    })) {
			return Fail("visibility input has no permitted retired writer");
		}
		m_reads.push_back({role, range});
		return true;
	}

	// Call after all prepare reads and before native submit. The plan's exact
	// maximum output envelope must fit the authenticated phase bindings.
	[[nodiscard]] bool Reserve(std::span<const Range> reported) {
		if (m_error || !m_active || m_reserved || m_capture_only || reported.size() > RangeLimit) {
			return Fail("invalid visibility write envelope state");
		}
		uint64_t bytes = 0;
		for (auto range: reported) {
			const auto* binding = Scope(range);
			if (!binding || !Writable(range) || range.bytes > ByteLimit - bytes ||
			    !VisitLatest(range, [&](Range part, const Layer* writer) {
				    return !writer || (CanCarry(binding->role, *writer) && HasPreimage(binding->role, part));
			    })) {
				return Fail("visibility write outside a protected or ordered binding");
			}
			bytes += range.bytes;
			m_envelope.push_back({binding->role, range});
		}
		std::ranges::sort(m_envelope, {}, [](const Binding& b) { return b.range.address; });
		for (size_t i = 1; i < m_envelope.size(); i++) {
			if (Overlaps(m_envelope[i - 1].range, m_envelope[i].range)) {
				return Fail("visibility plan reports overlapping writable ranges");
			}
		}
		m_reserved = true;
		return true;
	}

	// Own the native bytes before dropping its opaque result. The legacy
	// worklist sink may supply its disjoint writes in descriptor order.
	[[nodiscard]] bool Retire(std::span<const NeoGuestVisibilityWrite> writes) {
		return RetireWrites(writes.size(), [&](size_t index) { return writes[index]; });
	}

	[[nodiscard]] bool Retire(std::span<const LibKernel::Memory::GuestMemoryWrite> writes) {
		return RetireWrites(writes.size(), [&](size_t index) {
			const auto& write = writes[index];
			return NeoGuestVisibilityWrite {{write.address, write.size}, static_cast<const uint8_t*>(write.data)};
		});
	}

	// One mapping-checked batch; the caller runs the original EOP stores only
	// after success. Nothing in the earlier phases writes to guest memory.
	[[nodiscard]] bool Commit(uint32_t expected_phases) {
		if (m_error || m_committed || m_active || m_next == 0 || m_next != expected_phases) {
			return Fail("visibility transaction did not complete the matched phases");
		}
		std::vector<Range> ranges;
		for (const auto& layer: m_layers) {
			ranges.push_back(layer.range);
		}
		std::ranges::sort(ranges, {}, &Range::address);
		std::vector<Range> touched;
		for (auto range: ranges) {
			if (!touched.empty() && Overlaps(touched.back(), range)) {
				auto& last = touched.back();
				last.bytes = std::max(End(last), End(range)) - last.address;
			} else {
				touched.push_back(range);
			}
		}
		std::vector<std::vector<uint8_t>> buffers;
		std::vector<LibKernel::Memory::GuestMemoryWrite> writes;
		buffers.reserve(touched.size());
		writes.reserve(touched.size());
		for (auto range: touched) {
			if (!Writable(range)) {
				return Fail("visibility publication lost its checked writable range");
			}
			auto& buffer = buffers.emplace_back(range.bytes);
			if (!VisitLatest(range, [&](Range part, const Layer* writer) {
				    if (!writer) {
					    return false;
				    }
				    CopyPart(part, *writer, buffer.data() + (part.address - range.address));
				    return true;
			    })) {
				return Fail("visibility publication contains a gap in retired bytes");
			}
			writes.push_back({range.address, buffer.data(), range.bytes});
		}
		if (!writes.empty() && !LibKernel::Memory::TryCopyToGuestMemory(writes)) {
			return Fail("visibility publication failed the batched mapping check");
		}
		m_committed = true;
		return true;
	}

	// View of the last native writer for every written byte inside a checked range.
	// An uncovered part has no completed ACE writer and is not reported.
	template <typename Visit>
	[[nodiscard]] bool VisitCommittedWrites(Range range, size_t limit, Visit visit) const {
		if (!m_committed || !Valid(range)) {
			return false;
		}
		return VisitLatest(range, [&](Range part, const Layer* writer) {
			if (!writer) {
				return true;
			}
			if (limit == 0) {
				return false;
			}
			--limit;
			const auto bytes = std::span(writer->data).subspan(part.address - writer->range.address, part.bytes);
			visit(part, writer->role, writer->ordinal, bytes);
			return true;
		});
	}

#if defined(NEO_RENDERER_HAS_GUEST_VISIBILITY_INDEXED_RECEIPTS)
	// Called immediately after the dispatch's raw writes have retired.
	void RetainIndexedReceipts(uint64_t producer, std::span<const NeoGuestVisibilityIndexedReceipt> receipts) {
		if (!IsIndexedInstanceProducer(producer) || m_error || m_active || m_committed || m_next == 0u ||
		    receipts.size() > RangeLimit - m_indexed_receipts.size()) {
			return;
		}
		const auto phase = m_next - 1u;
		const auto previous_size = m_indexed_receipts.size();
		for (const auto& receipt: receipts) {
			const Range count {receipt.instance_word_va, sizeof(uint32_t)};
			if (receipt.reserved != 0u || receipt.instances == 0u || receipt.instances > IndexedInstanceLimit ||
			    receipt.remap.bytes != uint64_t {receipt.instances} * sizeof(uint32_t) ||
			    !Valid(count) || !Valid(receipt.remap) || Overlaps(count, receipt.remap)) {
				m_indexed_receipts.resize(previous_size);
				return;
			}
			m_indexed_receipts.push_back({count, receipt.remap, producer, phase, receipt.instances});
		}
		auto appended = std::span(m_indexed_receipts).subspan(previous_size);
		const auto count_address = [](const auto& receipt) { return receipt.count.address; };
		std::ranges::sort(appended, {}, count_address);
		if (std::ranges::adjacent_find(appended, {}, count_address) != appended.end()) {
			m_indexed_receipts.resize(previous_size);
		}
	}

	// The caller still has to retire the original queue release stores before exposing these receipts.
	[[nodiscard]] std::vector<PublishedIndexedInstanceReceipt> CommittedIndexedReceipts(uint64_t generation) const {
		std::vector<PublishedIndexedInstanceReceipt> published;
		if (!m_committed || generation == 0u) {
			return published;
		}
		const auto copy_latest = [&](Range range, uint32_t phase, void* output) {
			return VisitLatest(range, [&](Range part, const Layer* writer) {
				if (!writer || writer->role != Role::Arena || writer->ordinal != phase ||
				    part.bytes != range.bytes || writer->range.address != range.address ||
				    writer->range.bytes != range.bytes) {
					return false;
				}
				std::memcpy(output, writer->data.data(), writer->data.size());
				return true;
			});
		};
		published.reserve(m_indexed_receipts.size());
		for (const auto& receipt: m_indexed_receipts) {
			PublishedIndexedInstanceReceipt record {receipt, generation, {}};
			uint32_t instances = 0;
			if (copy_latest(receipt.count, receipt.phase, &instances) && instances == receipt.instances &&
			    copy_latest(receipt.remap, receipt.phase, record.remap_words.data())) {
				published.push_back(record);
			}
		}
		return published;
	}
#endif

private:
	// The matched route has 12 direct dispatches and one indirect dispatch.
	static constexpr uint32_t PhaseLimit = 13;
	// Direct reads and all write/binding envelopes keep the original span limit.
	static constexpr size_t RangeLimit = 4096;
	static constexpr uint64_t ByteLimit = 8u * 1024u * 1024u;

	struct Layer {
		Role role;
		Range range;
		uint32_t ordinal;
		std::vector<uint8_t> data;
	};

	static uint64_t End(Range range) { return range.address + range.bytes; }
	static bool Overlaps(Range a, Range b) { return a.address < End(b) && b.address < End(a); }
	static bool Contains(Range outer, Range inner) {
		return outer.address <= inner.address && End(inner) <= End(outer);
	}
	static bool Valid(Range range) {
		constexpr uint64_t Limit = uint64_t {1} << 48u;
		return range.address >= 4096 && range.address < Limit && range.bytes != 0 &&
		       range.bytes <= Limit - range.address && ((range.address | range.bytes) & 3u) == 0;
	}

	static bool ValidBindings(std::span<const Binding> bindings) {
		if (bindings.size() > RangeLimit || std::ranges::any_of(bindings, [](const Binding& b) {
			    return !Valid(b.range);
		    })) {
			return false;
		}
		const auto nests = [](const Binding& outer, const Binding& inner) {
			return outer.role == Role::Arena && inner.role != Role::Arena &&
			       outer.range.bytes > inner.range.bytes && Contains(outer.range, inner.range);
		};
		for (size_t i = 0; i < bindings.size(); i++) {
			for (const auto& previous: bindings.first(i)) {
				if (Overlaps(bindings[i].range, previous.range) && !nests(bindings[i], previous) &&
				    !nests(previous, bindings[i])) {
					return false;
				}
			}
		}
		return true;
	}

	const Binding* Scope(Range range) const {
		if (!Valid(range)) {
			return nullptr;
		}
		const Binding* smallest = nullptr;
		for (const auto& binding: m_scopes) {
			if (Overlaps(binding.range, range)) {
				if (!Contains(binding.range, range)) {
					return nullptr;
				}
				if (!smallest || binding.range.bytes < smallest->range.bytes) {
					smallest = &binding;
				}
			}
		}
		// The broad arena can enclose a named resource, but may never replace
		// that resource's role or permit reads crossing one of its boundaries.
		if (!smallest || std::ranges::any_of(m_shared, [&](const Binding& binding) {
			    return binding.role != Role::Arena && Overlaps(binding.range, range) &&
			           (binding.role != smallest->role || !Contains(binding.range, range));
		    })) {
			return nullptr;
		}
		return smallest;
	}

	bool StartRead(Range range, std::span<uint8_t> output) {
		if (m_error || !m_active || m_reserved || !Valid(range) || output.size() != range.bytes || !output.data()) {
			return false;
		}
		// The indirect phase checks the retired allocator cursor and launch triplet
		// before its shader preflight. AMD-Direct still bounds that preflight independently.
		const auto control_reads = m_indirect_phase ? 2u : 0u;
		const auto control_bytes = m_indirect_phase ? 4u * sizeof(uint32_t) : 0u;
		const auto read_limit = m_indirect_phase ? IndirectReadSpanLimit : RangeLimit;
		if (m_read_count >= read_limit + control_reads) {
			return Fail("visibility phase exceeded its snapshot span budget");
		}
		if (range.bytes > ByteLimit + control_bytes - m_read_bytes) {
			return Fail("visibility phase exceeded its snapshot byte budget");
		}
		++m_read_count;
		m_read_bytes += range.bytes;
		return true;
	}

	bool ReadImmutable(Range range, std::span<uint8_t> output, bool pyramid) {
		if (!StartRead(range, output) ||
		    std::ranges::any_of(m_shared, [&](const Binding& binding) {
			    return binding.role != Role::Arena && Overlaps(binding.range, range);
		    }) ||
		    std::ranges::any_of(m_layers, [&](const Layer& writer) { return Overlaps(writer.range, range); })) {
			return Fail("visibility immutable input aliases a mutable binding or exceeds its bounds");
		}
		if (!(pyramid ? m_callbacks.read_pyramid &&
		                    LibKernel::Memory::CheckGuestMemoryRange(range.address, range.bytes, false) &&
		                    m_callbacks.read_pyramid(m_callbacks.user, range, output)
		              : LibKernel::Memory::TryCopyGuestMemory(range.address, output.data(), range.bytes))) {
			return Fail(pyramid ? "visibility needs the current retired depth pyramid"
			                    : "visibility immutable input lost its checked mapping");
		}
		m_immutable.push_back(range);
		return true;
	}

	bool Writable(Range range) const {
		return !m_callbacks.protected_write(m_callbacks.user, range) &&
		       std::ranges::none_of(m_immutable, [&](Range input) { return Overlaps(range, input); }) &&
		       LibKernel::Memory::CheckGuestMemoryRange(range.address, range.bytes, true);
	}

	bool CanCarry(Role role, const Layer& writer) const {
		return writer.role == role && m_callbacks.allow_carry &&
		       m_callbacks.allow_carry(m_callbacks.user, role, writer.ordinal, m_next);
	}

	bool HasPreimage(Role role, Range range) const {
		auto cursor = range.address;
		while (cursor < End(range)) {
			auto end = cursor;
			for (const auto& read: m_reads) {
				if (read.role == role && read.range.address <= cursor) {
					end = std::max(end, End(read.range));
				}
			}
			if (cursor == end) {
				return false;
			}
			cursor = end;
		}
		return true;
	}

	// Split only at actual write boundaries. A newer completed phase owns its
	// bytes even if an older layer covered a wider address span.
	template <typename Visit>
	bool VisitLatest(Range range, Visit visit) const {
		for (auto cursor = range.address; cursor < End(range);) {
			auto end = End(range);
			const Layer* writer = nullptr;
			for (auto it = m_layers.rbegin(); it != m_layers.rend(); ++it) {
				if (cursor < it->range.address) {
					end = std::min(end, it->range.address);
				} else if (cursor < End(it->range)) {
					end = std::min(end, End(it->range));
					writer = &*it;
					break;
				}
			}
			if (!visit(Range {cursor, end - cursor}, writer)) {
				return false;
			}
			cursor = end;
		}
		return true;
	}

	static void CopyPart(Range part, const Layer& writer, uint8_t* destination) {
		std::memcpy(destination, writer.data.data() + (part.address - writer.range.address), part.bytes);
	}

	template <typename Get>
	bool RetireWrites(size_t count, Get get) {
		if (m_error || !m_active || !m_reserved || count > RangeLimit) {
			return Fail("invalid visibility result state");
		}
		std::vector<NeoGuestVisibilityWrite> writes;
		writes.reserve(count);
		for (size_t i = 0; i < count; i++) {
			auto write = get(i);
			if (!write.data || !Valid(write.range)) {
				return Fail("invalid visibility result range");
			}
			writes.push_back(write);
		}
		std::ranges::sort(writes, {}, [](const auto& write) { return write.range.address; });
		std::vector<Layer> retired;
		uint64_t previous_end = 0;
		for (const auto& write: writes) {
			if (write.range.address < previous_end) {
				return Fail("visibility result writes overlap");
			}
			previous_end = End(write.range);
			auto slot = m_envelope.begin();
			for (auto cursor = write.range.address; cursor < End(write.range);) {
				while (slot != m_envelope.end() && End(slot->range) <= cursor) {
					++slot;
				}
				if (slot == m_envelope.end() || slot->range.address > cursor) {
					return Fail("visibility result exceeds its reserved write envelope");
				}
				const Range part {cursor, std::min(End(slot->range), End(write.range)) - cursor};
				if (!Writable(part)) {
					return Fail("visibility result lost its checked writable mapping");
				}
				const auto* begin = write.data + (cursor - write.range.address);
				retired.push_back({slot->role, part, m_next, {begin, begin + part.bytes}});
				cursor = End(part);
			}
		}
		m_layers.insert(m_layers.end(), std::make_move_iterator(retired.begin()), std::make_move_iterator(retired.end()));
		m_envelope.clear();
		m_reads.clear();
		m_read_count = 0;
		m_read_bytes = 0;
		m_active = false;
		m_reserved = false;
		++m_next;
		return true;
	}

	bool Fail(const char* reason) {
		if (!m_error) {
			m_error = reason;
		}
		return false;
	}

	Callbacks m_callbacks;
	std::vector<Binding> m_shared;
	std::vector<Binding> m_scopes;
	std::vector<Binding> m_reads;
	std::vector<Binding> m_envelope;
	std::vector<Range> m_immutable;
	std::vector<Layer> m_layers;
#if defined(NEO_RENDERER_HAS_GUEST_VISIBILITY_INDEXED_RECEIPTS)
	std::vector<IndexedInstanceReceipt> m_indexed_receipts;
#endif
	uint64_t m_read_bytes = 0;
	size_t m_read_count = 0;
	uint32_t m_next = 0;
	bool m_indirect_phase = false;
	bool m_active = false;
	bool m_reserved = false;
	bool m_committed = false;
	bool m_capture_only = false;
	const char* m_error = nullptr;
};

} // namespace Libs::Graphics::NeoVisibility
#endif
#endif // GRAPHICS_GUEST_GPU_NEO_VISIBILITY_STAGING_H_
