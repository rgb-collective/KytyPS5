#ifndef GRAPHICS_GUEST_GPU_NEO_VISIBILITY_INDIRECT_CAPTURE_H_
#define GRAPHICS_GUEST_GPU_NEO_VISIBILITY_INDIRECT_CAPTURE_H_

#include "graphics/guest_gpu/neoVisibilityStaging.h"

#if defined(NEO_RENDERER_HAS_GUEST_VISIBILITY)
#include "graphics/guest_gpu/neoQueue.h"
#include "graphics/shader/shader.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <sstream>
#include <string>
#include <vector>

namespace Libs::Graphics::NeoVisibility {
namespace IndirectCaptureDetail {

inline constexpr uint64_t AddressLimit = uint64_t {1} << 48u;
inline constexpr uint64_t ByteLimit = 8u * 1024u * 1024u;
inline constexpr uint32_t EntryLimit = 0x8000u;
inline constexpr uint64_t GeometryLaneLimit = 262144u;
inline constexpr uint32_t BucketLimit = 1447u;
inline constexpr uint32_t Structured = 0x5204u;
inline constexpr uint32_t Raw = 0x30005004u;
inline constexpr uint32_t U32 = 0x14204u;
inline constexpr uint64_t ShaderHash = 0x6d9f6f2cddeeabcaull;
inline constexpr size_t ShaderWords = 852u;

inline bool Valid(Range range) {
	return range.address >= 4096u && range.address < AddressLimit && range.bytes != 0 &&
	       range.bytes <= AddressLimit - range.address && ((range.address | range.bytes) & 3u) == 0;
}

inline bool Same(Range a, Range b) {
	return a.address == b.address && a.bytes == b.bytes;
}

inline bool Overlaps(Range a, Range b) {
	return a.address < b.address + b.bytes && b.address < a.address + a.bytes;
}

inline bool Contains(Range outer, Range inner) {
	return outer.address <= inner.address && inner.address + inner.bytes <= outer.address + outer.bytes;
}

inline std::optional<Range> Subrange(Range range, uint64_t offset, uint64_t bytes) {
	if (!Valid(range) || offset > range.bytes || bytes > range.bytes - offset) {
		return std::nullopt;
	}
	const Range selected {range.address + offset, bytes};
	return Valid(selected) ? std::optional {selected} : std::nullopt;
}

inline std::optional<Range> View(std::span<const uint32_t, 4> words, uint32_t stride, uint32_t format) {
	if ((words[1] >> 16u) != stride || words[3] != format) {
		return std::nullopt;
	}
	const Range range {NeoPm4::DecodeAddress(words[0], words[1] & 0xffffu), uint64_t {stride} * words[2]};
	return Valid(range) ? std::optional {range} : std::nullopt;
}

inline uint32_t Word(std::span<const uint8_t> bytes, size_t offset) {
	uint32_t value = 0;
	std::memcpy(&value, bytes.data() + offset, sizeof(value));
	return value;
}

struct Snapshot {
	const char* role;
	Range range;
	size_t offset;
};

class Bundle {
public:
	Bundle(Staging& staging, const std::filesystem::path& path): m_staging(staging), m_path(path) {}

	bool Open() {
		std::error_code error;
		std::filesystem::create_directories(m_path, error);
		if (error) {
			return false;
		}
		const bool complete = std::filesystem::exists(m_path / "6d9f-ordered-complete", error);
		return !error && !complete;
	}

	bool Read(const char* name, Range range, std::span<uint8_t> destination,
	          std::optional<Role> role = std::nullopt, bool retired = false) {
		if (!Valid(range) || destination.size() != range.bytes || m_reads == IndirectReadSpanLimit ||
		    range.bytes > ByteLimit - m_bytes) {
			return false;
		}
		++m_reads;
		m_bytes += range.bytes;
		const auto success = role ? m_staging.ReadOrdered(*role, range, destination, retired)
		                          : m_staging.ReadOrdinary(range, destination);
		if (!success) {
			m_notes << "failed read " << name << " VA 0x" << std::hex << range.address << std::dec
			        << " bytes " << range.bytes << '\n';
		}
		return success;
	}

	bool SaveWindow(const char* name, Range range, std::span<uint8_t> destination,
	                std::optional<Role> role = std::nullopt) {
		if (!Read(name, range, destination, role)) {
			return false;
		}
		m_windows.push_back({name, range, m_storage.size()});
		m_storage.insert(m_storage.end(), destination.begin(), destination.end());
		return true;
	}

	bool SaveWindow(const char* name, Range range, std::optional<Role> role = std::nullopt) {
		if (range.bytes > ByteLimit - m_bytes) {
			return false;
		}
		std::vector<uint8_t> bytes(static_cast<size_t>(range.bytes));
		return SaveWindow(name, range, bytes, role);
	}

	void ViewSelected(const char* role, uint32_t index, Range range) {
		m_notes << role << " slot 0x" << std::hex << index << " VA 0x" << range.address << std::dec << '\n';
	}

	bool ReadFile(const char* file, Range range, std::optional<Role> role = std::nullopt) {
		if (range.bytes > ByteLimit - m_bytes) {
			return false;
		}
		auto& entry = m_files.emplace_back(file, range, role.has_value(),
		                                  std::vector<uint8_t>(static_cast<size_t>(range.bytes)));
		if (!Read(file, range, entry.bytes, role, entry.retired)) {
			m_files.pop_back();
			return false;
		}
		return true;
	}

	std::span<const uint8_t> File(const char* file) const {
		const auto at = std::ranges::find_if(m_files, [&](const auto& entry) { return entry.name == file; });
		return at == m_files.end() ? std::span<const uint8_t> {} : std::span<const uint8_t> {at->bytes};
	}

	std::optional<std::string> Finish(std::optional<std::string> reason) const {
		const auto save = [&](const char* name, std::span<const uint8_t> bytes) {
			std::ofstream file(m_path / name, std::ios::binary | std::ios::trunc);
			if (!bytes.empty()) {
				file.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
			}
			file.close();
			return file.good();
		};
		for (const auto& entry: m_files) {
			if (!save(entry.name.c_str(), entry.bytes)) {
				return "could not write 6D9F ordered replay files";
			}
		}
		if (!save("6d9f-ordered-windows.bin", m_storage)) {
			return "could not write 6D9F ordered replay windows";
		}

		std::ofstream manifest(m_path / "6d9f-ordered-manifest.txt", std::ios::trunc);
		manifest << "6D9F ordered staging capture\n"
		         << (reason ? "incomplete: " + *reason : "complete selected read capture") << '\n'
		         << "Only the listed ranges are included. No guest writes or releases were published.\n";
		for (const auto& file: m_files) {
			manifest << file.name << (file.retired ? " retired VA 0x" : " immutable preimage VA 0x")
			         << std::hex << file.range.address << std::dec
			         << " bytes " << file.range.bytes << '\n';
		}
		manifest << m_notes.str();
		for (const auto& window: m_windows) {
			manifest << window.role << " VA 0x" << std::hex << window.range.address << std::dec
			         << " bytes " << window.range.bytes << " file offset " << window.offset << '\n';
		}
		manifest.close();
		if (!manifest.good()) {
			return "could not write 6D9F ordered replay manifest";
		}
		if (!reason && !save("6d9f-ordered-complete", {})) {
			return "could not mark 6D9F ordered replay capture complete";
		}
		return reason;
	}

private:
	struct NamedFile {
		std::string name;
		Range range;
		bool retired;
		std::vector<uint8_t> bytes;
	};

	Staging& m_staging;
	std::filesystem::path m_path;
	std::vector<uint8_t> m_storage;
	std::vector<Snapshot> m_windows;
	std::vector<NamedFile> m_files;
	std::ostringstream m_notes;
	uint64_t m_bytes = 0;
	size_t m_reads = 0;
};

inline std::optional<uint64_t> Root(const NeoQueue::IndirectCompute& request, size_t i) {
	const auto lo = request.user_sgprs[i];
	const auto hi = request.user_sgprs[i + 1u];
	if (!lo || !hi || *hi > 0xffffu) {
		return std::nullopt;
	}
	const auto address = NeoPm4::DecodeAddress(*lo, *hi);
	return (address >= 4096u && (address & 7u) == 0) ? std::optional {address} : std::nullopt;
}

struct Job {
	uint32_t mesh;
	uint32_t instance;
	uint32_t token;
	uint32_t start;
	bool structured;
};

inline std::optional<std::string> Capture(Bundle& bundle, const NeoQueue::IndirectCompute& request,
                                         Range arguments, Range counts, Range append, Range arena) {
	constexpr std::array<std::optional<uint32_t>, 3> Threads {64u, 1u, 1u};
	const auto buckets = counts.bytes / 4u;
	if (!request.program_guest_va || request.initiator != 0x41u || request.rsrc1 != 0x402c0185u ||
	    request.rsrc2 != 0x8cu || request.rsrc3 != 0u || request.thread_registers != Threads ||
	    request.user_sgprs[4] != 0u || request.user_sgprs[5] != 16u ||
	    std::ranges::any_of(request.start, [](const auto& x) { return x.value_or(0) != 0; }) ||
	    !Same(arguments, {request.args_guest_va, 12u}) || !Valid(counts) || buckets > BucketLimit ||
	    append.bytes != 16u * EntryLimit || !Valid(arena) || arena.bytes != 0xae00000u) {
		return "6D9F indirect launch or ordered bindings differ";
	}
	const auto global = Root(request, 0u);
	const auto local = Root(request, 2u);
	if (!global || !local) {
		return "6D9F global or local root is unavailable";
	}
	const auto program = ShaderCopyGuestProgram(*request.program_guest_va, ShaderWords);
	if (!program || program->type != Prospero::ShaderBinaryType::kCs || program->hash != ShaderHash ||
	    program->words.size() != ShaderWords || program->scratch_size_dwords != 0u) {
		return "6D9F shader identity differs from the measured original";
	}
	std::array<uint8_t, ShaderWords * sizeof(uint32_t)> code {};
	if (!bundle.SaveWindow("shader", {*request.program_guest_va, code.size()}, code) ||
	    std::memcmp(code.data(), program->words.data(), code.size()) != 0) {
		return "6D9F shader snapshot failed or changed";
	}

	std::array<uint32_t, 4> table_words {};
	std::array<uint32_t, 0x78 / 4> local_words {};
	const auto bytes = [](auto& words) {
		return std::span(reinterpret_cast<uint8_t*>(words.data()), sizeof(words));
	};
	if (!bundle.SaveWindow("global descriptor table V#", {*global + 0x20u, sizeof(table_words)}, bytes(table_words)) ||
	    !bundle.SaveWindow("local root", {*local, sizeof(local_words)}, bytes(local_words))) {
		return "6D9F descriptor roots could not be staged";
	}
	const auto words = std::span<const uint32_t, 0x78 / 4> {local_words};
	const auto table = View(table_words, 16u, Structured);
	const auto count_view = View(words.subspan<0x00 / 4, 4>(), 4u, U32);
	const auto scalar_view = View(words.subspan<0x10 / 4, 4>(), 1u, Raw);
	const auto list_view = View(words.subspan<0x20 / 4, 4>(), 16u, Structured);
	const auto output_view = View(words.subspan<0x50 / 4, 4>(), 4u, U32);
	const auto atomic_view = View(words.subspan<0x60 / 4, 4>(), 1u, Raw);
	if (!table || table->bytes != 0x30000u * 16u || !count_view || !Same(*count_view, counts) ||
	    !list_view || !Same(*list_view, append) || !scalar_view || scalar_view->bytes != 0x120u ||
	    !output_view || output_view->bytes != 0x100000u || !atomic_view || atomic_view->bytes != 16u * buckets ||
	    !Contains(arena, *atomic_view) || Overlaps(arena, *output_view)) {
		return "6D9F local V#s or global table differ from measured bounds";
	}
	const auto scalars = Subrange(*scalar_view, 0x44u, 8u);
	const auto transform = NeoPm4::DecodeAddress(words[0x70u / 4u], words[0x74u / 4u]);
	if (!scalars || !bundle.SaveWindow("projection extent", *scalars) ||
	    !bundle.SaveWindow("projection transform", {transform, 0x1a0u})) {
		return "6D9F projection state could not be captured";
	}

	if (!bundle.ReadFile("6d9f-ordered-args.bin", arguments, Role::Arguments) ||
	    !bundle.ReadFile("6d9f-ordered-counts.bin", counts, Role::Counts)) {
		return "6D9F arguments or allocation tokens have no checked retired source";
	}
	const auto args = bundle.File("6d9f-ordered-args.bin");
	const auto groups = Word(args, 0u);
	if (groups == 0u || groups > EntryLimit || Word(args, 4u) != 1u || Word(args, 8u) != 1u ||
	    !bundle.ReadFile("6d9f-ordered-list.bin", {append.address, uint64_t {groups} * 16u}, Role::Append)) {
		return "6D9F current argument triplet or append-list coverage differs";
	}
	const auto records = bundle.File("6d9f-ordered-list.bin");
	const auto tokens = bundle.File("6d9f-ordered-counts.bin");
	std::vector<Job> jobs;
	std::set<uint32_t> mesh_slots;
	std::map<uint32_t, bool> instance_slots;
	std::set<uint32_t> rows;
	for (size_t i = 0; i < groups; i++) {
		const auto cursor = i * 16u;
		const auto tag = Word(records, cursor);
		const auto instance = Word(records, cursor + 4u);
		const auto token = Word(records, cursor + 8u);
		const auto meshlet = Word(records, cursor + 12u);
		const auto row = (instance >> 22u) | ((token >> 24u) << 10u);
		if (row >= buckets) {
			return "6D9F append record row exceeds the allocation token table";
		}
		rows.insert(row);
		const auto bucket = Word(tokens, row * 4u);
		if (bucket == 0xffffffffu) {
			continue; // This branch only increments the selected atomic counter.
		}
		if ((bucket & 0xffff8000u) != 0x80000000u || (meshlet & 63u) != 0u) {
			return "6D9F append record has an unverified allocation token or lane base";
		}
		const auto mesh = tag & 0x1fffffu;
		const auto slot = instance & 0x1fffffu;
		const auto structured = (instance & 0x200000u) != 0u;
		const auto flags = (tag >> 21u) & 7u;
		if (mesh >= 0x30000u || slot >= 0x30000u || (!structured && slot != 1u) ||
		    (flags != 6u && flags != 7u)) {
			return "6D9F append record requests an unverified descriptor branch";
		}
		const auto [seen, inserted] = instance_slots.try_emplace(slot, structured);
		if (!inserted && seen->second != structured) {
			return "6D9F selects conflicting interpretations of one instance descriptor";
		}
		mesh_slots.insert(mesh);
		jobs.push_back({mesh, slot, token & 0xffffffu, meshlet & 0xffffu, structured});
	}
	if (mesh_slots.size() + instance_slots.size() > 512u) {
		return "6D9F selected descriptor count exceeds the diagnostic budget";
	}

	struct Mesh {
		Range allocation;
		uint32_t count = 0;
	};
	std::map<uint32_t, Mesh> meshes;
	std::map<uint32_t, Range> instances;
	bool unqualified_descriptor = false;
	const auto read_view = [&](uint32_t slot, const char* role, uint32_t stride, uint32_t format,
	                           std::optional<Range>& result) {
		const auto selected = Subrange(*table, uint64_t {slot} * 16u, 16u);
		std::array<uint32_t, 4> descriptor {};
		if (!selected || !bundle.SaveWindow(role, *selected, bytes(descriptor))) {
			return false;
		}
		bundle.ViewSelected(role, slot, *selected);
		result = View(descriptor, stride, format);
		unqualified_descriptor |= !result.has_value();
		return true;
	};
	for (auto slot: mesh_slots) {
		std::optional<Range> view;
		if (!read_view(slot, "mesh V#", 1u, Raw, view)) {
			return "6D9F selected mesh descriptor was unavailable";
		}
		if (view) {
			meshes.emplace(slot, Mesh {*view});
		}
	}
	for (const auto& [slot, structured]: instance_slots) {
		std::optional<Range> view;
		if (mesh_slots.contains(slot) || !read_view(slot, "instance V#", structured ? 64u : 1u,
		                                           structured ? Structured : Raw, view)) {
			return "6D9F selected instance descriptor was unavailable or overlapped a mesh slot";
		}
		if (view) {
			instances.emplace(slot, *view);
			unqualified_descriptor |= !structured && !Same(*view, arena);
		}
	}
	if (!bundle.ReadFile("6d9f-ordered-compact-before.bin", *output_view)) {
		return "6D9F compact output preimage could not be captured";
	}
	if (unqualified_descriptor) {
		return "6D9F selected V#s captured, but at least one backing shape requires review";
	}
	const auto source_role = [&](Range range) {
		return Contains(arena, range) ? std::optional {Role::Arena} : std::nullopt;
	};
	for (auto& [slot, mesh]: meshes) {
		std::array<uint8_t, 4> header {};
		const auto range = Subrange(mesh.allocation, 0u, header.size());
		if (!range || !bundle.SaveWindow("mesh header", *range, header, source_role(*range))) {
			return "6D9F selected mesh header was unavailable";
		}
		mesh.count = Word(header, 0u) & 0x1ffffu;
	}

	std::vector<Range> geometry;
	std::vector<Range> matrices;
	uint64_t candidates = 0u;
	for (const auto& job: jobs) {
		const auto& mesh = meshes.at(job.mesh);
		if (job.start >= mesh.count) {
			continue;
		}
		const auto lanes = std::min(64u, mesh.count - job.start);
		candidates += lanes;
		if (candidates > GeometryLaneLimit) {
			return "6D9F selected meshlet count exceeds the diagnostic budget";
		}
		// The last lane ends at +28. The 16-byte interval starting at +12
		// covers the three scalar fields and fits the declared mesh backing.
		const auto fields = Subrange(mesh.allocation, uint64_t {job.start} * 16u + 12u, uint64_t {lanes} * 16u);
		const auto matrix = Subrange(instances.at(job.instance),
		                             uint64_t {job.token} * (job.structured ? 64u : 16u), 48u);
		if (!fields || !matrix) {
			return "6D9F selected geometry or matrix leaves its declared backing";
		}
		geometry.push_back(*fields);
		matrices.push_back(*matrix);
	}
	const auto capture_ranges = [&](const char* label, std::vector<Range>& ranges) {
		std::ranges::sort(ranges, {}, &Range::address);
		std::vector<Range> merged;
		for (auto range: ranges) {
			if (!merged.empty() && range.address <= merged.back().address + merged.back().bytes &&
			    source_role(range) == source_role(merged.back())) {
				auto& previous = merged.back();
				previous.bytes = std::max(previous.address + previous.bytes, range.address + range.bytes) - previous.address;
			} else {
				merged.push_back(range);
			}
		}
		return std::ranges::all_of(merged, [&](auto range) { return bundle.SaveWindow(label, range, source_role(range)); });
	};
	if (!capture_ranges("meshlet fields", geometry) || !capture_ranges("instance matrix", matrices)) {
		return "6D9F selected geometry or matrix windows could not be staged";
	}
	for (auto row: rows) {
		const auto atom = Subrange(*atomic_view, uint64_t {row} * 16u, 4u);
		if (!atom || !bundle.SaveWindow("arena atomic preimage", *atom, Role::Arena)) {
			return "6D9F selected atomic preimage could not be staged";
		}
	}
	return std::nullopt;
}

} // namespace IndirectCaptureDetail

// Capture the failed indirect phase with fresh accounting and its original
// checked scopes and retired layers. The staging transaction cannot publish.
[[nodiscard]] inline std::optional<std::string> CaptureIndirectInputs(
    Staging& staging, const NeoQueue::IndirectCompute& request, Range arguments, Range counts, Range append,
    Range arena, const std::filesystem::path& folder) {
	if (!staging.BeginFailedIndirectCapture()) {
		return "no active indirect visibility phase to capture";
	}
	IndirectCaptureDetail::Bundle bundle(staging, folder);
	if (!bundle.Open()) {
		return "could not open a new 6D9F ordered diagnostic capture";
	}
	return bundle.Finish(IndirectCaptureDetail::Capture(bundle, request, arguments, counts, append, arena));
}

} // namespace Libs::Graphics::NeoVisibility
#endif
#endif // GRAPHICS_GUEST_GPU_NEO_VISIBILITY_INDIRECT_CAPTURE_H_
