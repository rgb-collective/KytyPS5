#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"

#include "common/logging/log.h"
#include "common/parallelFor.h"
#include "common/stringUtils.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/shader/recompiler/ShaderRecompiler.h"
#include "graphics/shader/recompiler/ir/Serialize.h"

#include <cstdlib>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <fmt/format.h>
#include <iterator>
#include <ranges>
#include <unordered_set>
#include <xxhash.h>
#include <zstd.h>

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#elif defined(__APPLE__)
#include <mach-o/dyld.h>
#endif

// The shader store: a header, then zstd-compressed records of everything a run created first.
// Records are only appended, so a store cut short by a crash keeps every complete record.
namespace Libs::Graphics {

namespace {

using ShaderRecompiler::IR::IoAll;
using ShaderRecompiler::IR::Reader;
using ShaderRecompiler::IR::Writer;

enum class Record : uint8_t { Module, GraphicsPipeline, TessellationLayout, Source };

// Precedes each record's zstd frame.
struct Frame {
	uint32_t compressed_size = 0;
	uint32_t raw_size        = 0;
	uint64_t checksum        = 0; // XXH3 of the compressed bytes.
};

// Changes with every build, so records never meet code that encodes them differently. Zero when
// the executable cannot be found.
uint64_t BuildStamp() {
	// KYTY_SHADER_STORE_STAMP=<n> pins the stamp, so the store survives rebuilds that do not change
	// how shaders are translated or records are encoded. Delete the store after one that does.
	if (const char* pinned = std::getenv("KYTY_SHADER_STORE_STAMP"); pinned != nullptr && pinned[0] != 0) {
		return std::strtoull(pinned, nullptr, 0);
	}
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	std::array<wchar_t, 32768> name {};
	GetModuleFileNameW(nullptr, name.data(), static_cast<DWORD>(name.size()));
	const std::filesystem::path path = name.data();
#elif defined(__APPLE__)
	std::array<char, 4096> name {};
	auto size = static_cast<uint32_t>(name.size());
	_NSGetExecutablePath(name.data(), &size);
	const std::filesystem::path path = name.data();
#else
	const std::filesystem::path path = "/proc/self/exe";
#endif
	std::error_code error;
	const auto      time = std::filesystem::last_write_time(path, error).time_since_epoch().count();
	return error ? 0 : static_cast<uint64_t>(time);
}

// What every record depends on besides its own fields; empty when the build is unknown.
std::vector<uint8_t> StoreHeader(const GraphicContext& graphics) {
	const auto stamp = BuildStamp();
	if (stamp == 0) {
		return {};
	}
	Writer header;
	IoAll(header, stamp, SpirvProfile(graphics),
	      graphics.GetPhysicalDeviceProperties().limits.maxComputeSharedMemorySize);
	return std::move(header.bytes);
}

static_assert(std::is_trivially_copyable_v<ShaderComputeInputInfo> &&
              std::is_trivially_copyable_v<ShaderPixelInputInfo> &&
              std::is_trivially_copyable_v<ShaderVertexInputInfo>);

// The source store changes only when these layouts do; bump the version for any other change
// to what a source record means.
std::vector<uint8_t> SourceHeader() {
	constexpr uint32_t Magic = 0x4352534bu, Version = 1u; // "KSRC"
	Writer             header;
	const uint32_t     fields[] = {Magic,
	                               Version,
	                               sizeof(ShaderComputeInputInfo),
	                               sizeof(ShaderPixelInputInfo),
	                               sizeof(ShaderVertexInputInfo),
	                               sizeof(GraphicsPipelineKey),
	                               sizeof(ShaderTessellationInputInfo)};
	header.Raw(fields, sizeof(fields));
	return std::move(header.bytes);
}

// One decompressed record off the front of `records`; empty once they end or one is damaged.
std::vector<uint8_t> NextRecord(std::span<const uint8_t>& records) {
	Frame frame;
	if (records.size() < sizeof(frame)) return {};
	std::memcpy(&frame, records.data(), sizeof(frame));
	if (records.size() - sizeof(frame) < frame.compressed_size) return {};
	const auto compressed = records.subspan(sizeof(frame), frame.compressed_size);
	if (XXH3_64bits(compressed.data(), compressed.size()) != frame.checksum ||
	    ZSTD_getFrameContentSize(compressed.data(), compressed.size()) != frame.raw_size ||
	    frame.raw_size == 0) {
		return {};
	}
	std::vector<uint8_t> raw(frame.raw_size);
	if (ZSTD_decompress(raw.data(), raw.size(), compressed.data(), compressed.size()) != raw.size()) {
		return {};
	}
	records = records.subspan(sizeof(frame) + compressed.size());
	return raw;
}

// Record fields, shared by writing and reading.
template <class S, class Key> void IoKey(S& io, Key& key) {
	auto& [stage, hash, user_data_count, static_state] = key;
	IoAll(io, stage, hash, user_data_count, static_state);
}

template <class S, class Source> void IoSource(S& io, Source& source) {
	IoAll(io, source.id);
	IoKey(io, source.key);
	IoAll(io, source.stage, source.wave_size, source.user_data_base, source.code, source.user_data,
	      source.back_code, source.input_info, source.push_data.begin, source.push_data.end,
	      source.specialization);
}

template <class S, class Module> void IoModule(S& io, Module& stage) {
	// The handle comes from the SPIR-V; stored programs have no function code.
	auto& [id, handle, info, specialization, function_code, rect_parameters, mesh_task, guest_hash, guest_words,
	       spirv_words, has_source] = stage;
	(void)has_source;
	(void)guest_hash;
	(void)guest_words;
	(void)spirv_words;
	IoAll(io, id, info, specialization, rect_parameters, mesh_task);
}

} // namespace

void ShaderStoreWriter::Open(const std::filesystem::path& path, std::span<const uint8_t> header,
                             uint64_t kept) {
	Common::File::CreateDirectories(path.parent_path());
	if (kept == 0) {
		if (m_file.Create(path)) {
			m_file.Write(header.data(), static_cast<uint32_t>(header.size()));
		}
	} else if (m_file.Open(path, Common::File::Mode::ReadWrite)) {
		m_file.Truncate(kept);
		m_file.Seek(kept);
	}
}

ShaderStoreWriter::ShaderStoreWriter() {
	m_thread = std::jthread([this](std::stop_token stop) {
		std::unique_lock lock(m_mutex);
		// Once stop is requested the wait returns false only when the queue is empty.
		while (m_ready.wait(lock, stop, [this] { return !m_jobs.empty(); })) {
			const auto job = std::move(m_jobs.front());
			m_jobs.pop();
			lock.unlock();
			job();
			lock.lock();
		}
	});
}

void ShaderStoreWriter::Append(std::vector<uint8_t>&& record) {
	Post([this, record = std::move(record)] {
		std::vector<uint8_t> bytes(sizeof(Frame) + ZSTD_compressBound(record.size()));
		const auto size = ZSTD_compress(bytes.data() + sizeof(Frame), bytes.size() - sizeof(Frame),
		                                record.data(), record.size(), 3);
		EXIT_IF(ZSTD_isError(size));
		const Frame frame {.compressed_size = static_cast<uint32_t>(size),
		                   .raw_size        = static_cast<uint32_t>(record.size()),
		                   .checksum        = XXH3_64bits(bytes.data() + sizeof(Frame), size)};
		std::memcpy(bytes.data(), &frame, sizeof(frame));
		// A failed write leaves a partial record; the next run drops it and everything after it.
		m_file.Write(bytes.data(), static_cast<uint32_t>(sizeof(Frame) + size));
	});
}

void ShaderStoreWriter::Post(Common::UniqueFunction<void>&& job) {
	{
		std::scoped_lock lock(m_mutex);
		m_jobs.push(std::move(job));
	}
	m_ready.notify_one();
}

void PipelineCache::WarmUp(const std::filesystem::path& path) {
	if (path.empty()) {
		return;
	}
	const auto header = StoreHeader(m_graphics);
	if (header.empty()) {
		return;
	}
	const auto           start = std::chrono::steady_clock::now();
	std::vector<uint8_t> bytes;
	if (Common::File file;
	    Common::File::IsFileExisting(path) && file.Open(path, Common::File::Mode::Read)) {
		bytes.resize(file.Size());
		uint32_t read = 0;
		file.Read(bytes.data(), static_cast<uint32_t>(bytes.size()), &read);
		bytes.resize(read);
	}
	Log::WriteToConsoleAndLog(fmt::format(
	    "Shader cache: compiling shaders and pipelines from {} ({:.1f} MB) with {} threads\n",
	    Common::PathToString(path), static_cast<double>(bytes.size()) / 1'000'000.0,
	    Common::AllThreads()));
	auto       records = std::span<const uint8_t>(bytes);
	const bool reusable =
	    records.size() >= header.size() && std::ranges::equal(records.first(header.size()), header);
	if (reusable) {
		records = records.subspan(header.size());
		while (LoadRecord(records)) {
		}
	}
	// A damaged record ends the store; the records before it stay.
	m_store.Open(path, header, reusable ? bytes.size() - records.size() : 0);

	auto sources_path = path;
	sources_path.replace_extension(".sources");
	// After a rebuild of the emulator the shader store is void, but what it was made from is not.
	if (auto sources = OpenSources(sources_path, !reusable); !sources.empty()) {
		Rebuild(sources);
	}
	// A shader store from before the source store existed holds these; copy them over.
	m_loading_sources = true;
	for (const auto& key: m_graphics_pipelines | std::views::keys) {
		StorePipeline(key);
	}
	for (const auto& [key, layout]: m_tess_layouts) {
		StoreLayout(key, layout);
	}
	m_loading_sources = false;
	for (auto& program: m_program_cache | std::views::values) {
		for (auto& module: program.modules) {
			module.has_source = m_source_ids.contains(module.id);
		}
	}

	const auto modules = MapModules();
	std::vector<Common::UniqueFunction<void>> jobs;
	jobs.reserve(m_graphics_pipelines.size() + modules.size());
	for (auto& node: m_graphics_pipelines) {
		jobs.emplace_back([this, &modules, &node] {
			CreateGraphicsPipeline(node.second, node.first, modules);
		});
	}
	// A compute pipeline depends only on its module. The driver's compile time grows with the
	// module's size, and the largest take many seconds each: started first, they run beside the
	// rest instead of after it.
	std::vector<const ShaderModule*> compute;
	for (const auto* module: modules | std::views::values) {
		if (module != nullptr && module->info.stage == ShaderType::Compute) {
			compute.push_back(module);
		}
	}
	std::ranges::sort(compute, [](const ShaderModule* a, const ShaderModule* b) {
		return a->spirv_words != b->spirv_words ? a->spirv_words > b->spirv_words : a->id < b->id;
	});
	std::vector<Common::UniqueFunction<void>> large;
	for (const auto* module: compute) {
		large.emplace_back([this, module, &pipeline = m_compute_pipelines[module->id]] {
			CreatePipelineInternal(m_graphics, pipeline, *module, m_driver_cache);
		});
	}
	std::ranges::move(jobs, std::back_inserter(large));
	jobs = std::move(large);
	// Nothing else runs yet, so this takes every hardware thread.
	Common::ParallelFor(jobs.size(), [&](size_t i) { jobs[i](); }, Common::AllThreads());
	// A key with a stage missing from the store keeps no pipeline.
	std::erase_if(m_graphics_pipelines,
	              [](const auto& entry) { return entry.second.pipeline == nullptr; });
	if (!m_graphics_pipelines.empty() || !m_compute_pipelines.empty()) {
		CheckpointDriverCache();
	}
	Log::WriteToConsoleAndLog(fmt::format(
	    "Shader cache: loaded {} programs, {} modules, {} pipelines in {} ms\n",
	    m_program_cache.size(), modules.size() - 1,
	    m_graphics_pipelines.size() + m_compute_pipelines.size(),
	    std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() -
	                                                          start)
	        .count()));
}

bool PipelineCache::LoadRecord(std::span<const uint8_t>& records) {
	Frame frame;
	if (records.size() < sizeof(frame)) {
		return false;
	}
	std::memcpy(&frame, records.data(), sizeof(frame));
	if (records.size() - sizeof(frame) < frame.compressed_size) {
		return false;
	}
	const auto compressed = records.subspan(sizeof(frame), frame.compressed_size);
	if (XXH3_64bits(compressed.data(), compressed.size()) != frame.checksum ||
	    ZSTD_getFrameContentSize(compressed.data(), compressed.size()) != frame.raw_size) {
		return false;
	}
	std::vector<uint8_t> raw(frame.raw_size);
	if (ZSTD_decompress(raw.data(), raw.size(), compressed.data(), compressed.size()) != raw.size()) {
		return false;
	}
	Reader     reader {raw};
	auto       type     = Record::Module;
	const auto complete = [&] { return reader.ok && reader.bytes.empty(); };
	IoAll(reader, type);
	switch (type) {
		case Record::Module: {
			ProgramKey            key;
			std::vector<uint8_t>  plan;
			ShaderModule          module;
			std::vector<uint32_t> spirv;
			IoKey(reader, key);
			IoAll(reader, plan);
			IoModule(reader, module);
			IoAll(reader, spirv);
			if (!complete()) {
				return false;
			}
			const auto [program, inserted] = m_program_cache.try_emplace(std::move(key));
			if (inserted &&
			    !ShaderRecompiler::IR::LoadResourcePlan(plan, program->second.resource_plan)) {
				m_program_cache.erase(program);
				return false;
			}
			module.module      = CompileSPV(spirv, m_graphics.device);
			module.guest_hash  = program->first.hash;
			module.spirv_words = static_cast<uint32_t>(spirv.size());
			program->second.modules.push_back(std::move(module));
			break;
		}
		case Record::GraphicsPipeline: {
			GraphicsPipelineKey key;
			reader.Raw(&key, sizeof(key));
			if (!complete()) {
				return false;
			}
			// WarmUp creates the pipeline once every record is loaded.
			m_graphics_pipelines.try_emplace(key);
			break;
		}
		case Record::TessellationLayout: {
			uint64_t                    key = 0;
			ShaderTessellationInputInfo layout;
			IoAll(reader, key, layout);
			if (!complete()) {
				return false;
			}
			m_tess_layouts.try_emplace(key, layout);
			break;
		}
		default: return false;
	}
	records = records.subspan(sizeof(frame) + compressed.size());
	return true;
}

// Records are encoded here, since programs and modules change later.
void PipelineCache::StoreModule(const ProgramKey& key, const Program& program,
                                const ShaderModule& module, const std::vector<uint32_t>& spirv) {
	if (!m_store) {
		return;
	}
	Writer record;
	IoAll(record, Record::Module);
	IoKey(record, key);
	IoAll(record, ShaderRecompiler::IR::SaveResourcePlan(program.resource_plan));
	IoModule(record, module);
	IoAll(record, spirv);
	m_store.Append(std::move(record.bytes));
}

// The source store keeps one copy of each pipeline key and tessellation layout.
void PipelineCache::StoreShared(std::vector<uint8_t>&& record) {
	if (m_sources && m_source_records.insert(XXH3_64bits(record.data(), record.size())).second) {
		m_sources.Append(std::vector<uint8_t>(record));
	}
	if (m_store && !m_loading_sources) {
		m_store.Append(std::move(record));
	}
}

void PipelineCache::StorePipeline(const GraphicsPipelineKey& key) {
	Writer record;
	IoAll(record, Record::GraphicsPipeline);
	record.Raw(&key, sizeof(key));
	StoreShared(std::move(record.bytes));
}

void PipelineCache::StoreLayout(uint64_t key, const ShaderTessellationInputInfo& layout) {
	Writer record;
	IoAll(record, Record::TessellationLayout, key, layout);
	StoreShared(std::move(record.bytes));
}

void PipelineCache::StoreSource(const ProgramKey& key, const ShaderModule& module,
                                const ShaderRecompiler::CompileOptions& options,
                                std::span<const uint32_t>               code,
                                ShaderRecompiler::IR::PushData::Window  push_data) {
	module.has_source = true;
	if (!m_sources || !m_source_ids.insert(module.id).second) {
		return;
	}
	ModuleSource source {.id             = module.id,
	                     .key            = key,
	                     .stage          = options.stage,
	                     .wave_size      = options.wave_size,
	                     .user_data_base = options.user_data_base,
	                     .code           = {code.begin(), code.end()},
	                     .user_data      = {options.user_data.begin(), options.user_data.end()},
	                     .back_code      = {options.back_code.begin(), options.back_code.end()},
	                     .push_data      = push_data,
	                     .specialization = module.specialization};
	// The runtime pointers mean nothing later, and must not make equal inputs differ.
	const auto capture = [&](auto info) {
		info.stage = {};
		source.input_info.resize(sizeof(info));
		std::memcpy(source.input_info.data(), static_cast<const void*>(&info), sizeof(info));
	};
	if (options.stage == ShaderType::Compute) {
		capture(*options.input_info.compute);
	} else if (options.stage == ShaderType::Pixel) {
		capture(*options.input_info.pixel);
	} else {
		capture(*options.input_info.vertex);
	}
	Writer record;
	IoAll(record, Record::Source);
	IoSource(record, source);
	m_sources.Append(std::move(record.bytes));
}

std::vector<PipelineCache::ModuleSource>
PipelineCache::OpenSources(const std::filesystem::path& path, bool rebuild) {
	const auto           header = SourceHeader();
	std::vector<uint8_t> bytes;
	if (Common::File file;
	    Common::File::IsFileExisting(path) && file.Open(path, Common::File::Mode::Read)) {
		bytes.resize(file.Size());
		uint32_t read = 0;
		file.Read(bytes.data(), static_cast<uint32_t>(bytes.size()), &read);
		bytes.resize(read);
	}
	auto       records = std::span<const uint8_t>(bytes);
	const bool usable =
	    records.size() >= header.size() && std::ranges::equal(records.first(header.size()), header);
	std::vector<ModuleSource>    sources;
	std::unordered_set<uint64_t> distinct;
	size_t                       recorded = 0, unreadable = 0;
	if (usable) {
		records = records.subspan(header.size());
		for (auto remaining = records;; records = remaining) {
			const auto raw = NextRecord(remaining);
			if (raw.empty()) break;
			Reader reader {raw};
			auto   type = Record::Module;
			IoAll(reader, type);
			// A whole record this build cannot read was written under another layout of what it
			// holds. It is passed over, and the module is recorded again when the game uses it.
			const auto complete = [&] {
				const bool read = reader.ok && reader.bytes.empty();
				unreadable += read ? 0 : 1;
				return read;
			};
			if (type == Record::Source) {
				ModuleSource source;
				IoSource(reader, source);
				if (!complete()) continue;
				m_source_ids.insert(source.id);
				// A module recorded again under a later build's id is the same source: skip the
				// record type and the id.
				const auto content = raw.size() > 9 ? XXH3_64bits(raw.data() + 9, raw.size() - 9) : 0;
				recorded++;
				if (distinct.insert(content).second && rebuild) sources.push_back(std::move(source));
			} else if (type == Record::GraphicsPipeline) {
				GraphicsPipelineKey key;
				reader.Raw(&key, sizeof(key));
				if (!complete()) continue;
				m_source_records.insert(XXH3_64bits(raw.data(), raw.size()));
				if (rebuild) m_graphics_pipelines.try_emplace(key);
			} else if (type == Record::TessellationLayout) {
				uint64_t                    key = 0;
				ShaderTessellationInputInfo layout;
				IoAll(reader, key, layout);
				if (!complete()) continue;
				m_source_records.insert(XXH3_64bits(raw.data(), raw.size()));
				if (rebuild) m_tess_layouts.try_emplace(key, layout);
			} else {
				unreadable++;
			}
		}
	}
	Log::WriteToConsoleAndLog(fmt::format(
	    "Shader cache: {} module sources on record, {} distinct, {} records unreadable\n", recorded,
	    distinct.size(), unreadable));
	// A damaged record ends the store; the records before it stay.
	m_sources.Open(path, header, usable ? bytes.size() - records.size() : 0);
	return sources;
}

void PipelineCache::Rebuild(std::vector<ModuleSource>& sources) {
	const auto start = std::chrono::steady_clock::now();
	Log::WriteToConsoleAndLog(fmt::format(
	    "Shader cache: retranslating {} modules from their sources with {} threads\n",
	    sources.size(), Common::AllThreads()));
	std::vector<BuiltModule> built(sources.size());
	std::atomic<size_t>      done {0};
	Common::ParallelFor(sources.size(), [&](size_t i) {
		built[i] = BuildFromSource(sources[i]);
		if (const auto count = done.fetch_add(1) + 1; count % 250 == 0) {
			std::printf("Shader cache: retranslated %zu of %zu\n", count, sources.size());
		}
	}, Common::AllThreads());
	size_t kept = 0, renamed = 0;
	for (size_t i = 0; i < sources.size(); i++) {
		if (!built[i].built) continue;
		// The source store names the module by the id it had when recorded.
		if (built[i].module.id != sources[i].id) {
			renamed++;
			m_source_ids.erase(sources[i].id);
			m_source_ids.insert(built[i].module.id);
		}
		const auto [program, inserted] = m_program_cache.try_emplace(sources[i].key);
		if (inserted &&
		    !ShaderRecompiler::IR::LoadResourcePlan(built[i].plan, program->second.resource_plan)) {
			m_program_cache.erase(program);
			continue;
		}
		if (std::ranges::find(program->second.modules, built[i].module.id, &ShaderModule::id) !=
		    program->second.modules.end()) {
			continue;
		}
		built[i].module.module = CompileSPV(built[i].spirv, m_graphics.device);
		auto& module = program->second.modules.emplace_back(std::move(built[i].module));
		StoreModule(program->first, program->second, module, built[i].spirv);
		kept++;
	}
	// The pipeline keys and layouts loaded with the sources go into the new shader store too.
	if (m_store) {
		for (const auto& key: m_graphics_pipelines | std::views::keys) {
			Writer record;
			IoAll(record, Record::GraphicsPipeline);
			record.Raw(&key, sizeof(key));
			m_store.Append(std::move(record.bytes));
		}
		for (const auto& [key, layout]: m_tess_layouts) {
			Writer record;
			IoAll(record, Record::TessellationLayout, key, layout);
			m_store.Append(std::move(record.bytes));
		}
	}
	Log::WriteToConsoleAndLog(fmt::format(
	    "Shader cache: retranslated {} of {} modules ({} under a new id) in {} ms\n", kept,
	    sources.size(), renamed,
	    std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() -
	                                                          start)
	        .count()));
}

PipelineCache::ModuleMap PipelineCache::MapModules() const {
	ModuleMap modules {{0, nullptr}};
	for (const auto& program: m_program_cache | std::views::values) {
		for (const auto& module: program.modules) {
			modules.emplace(module.id, &module);
		}
	}
	return modules;
}

bool PipelineCache::CreateGraphicsPipeline(Pipeline& pipeline, const GraphicsPipelineKey& key,
                                           const ModuleMap& modules) {
	std::array<const ShaderModule*, 4> stages {};
	for (size_t i = 0; i < stages.size(); i++) {
		const auto found = modules.find(key.stage_ids[i]);
		if (found == modules.end()) {
			return false;
		}
		stages[i] = found->second;
	}
	CreatePipelineInternal(m_graphics, pipeline, key, stages, m_driver_cache);
	return true;
}

} // namespace Libs::Graphics
