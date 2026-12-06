#include "graphics/neoDirect.h"

#if KYTY_ENABLE_NEO_RENDERER
#include <neo_renderer.h>
#endif

#if KYTY_ENABLE_NEO_RENDERER && defined(NEO_RENDERER_HAS_DIRECT)

#include "common/emulatorConfig.h"
#include "common/hostMappings.h"
#include "common/hostStall.h"
#include "graphics/guest_gpu/neoGraphics.h"
#include "graphics/guest_gpu/neoQueue.h"
#include "graphics/guest_gpu/pm4.h"
#include "graphics/host_gpu/renderer/sync.h"
#include "graphics/neoRenderer.h"
#include "graphics/presentation/videoOut.h"
#include "graphics/shader/shader.h"
#include "kernel/memory.h"
#include "libs/agc.h"
#include "libs/errno.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <sstream>
#include <sys/uio.h>
#include <unistd.h>
#include <fmt/format.h>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <span>
#include <utility>
#include <variant>
#include <vector>

namespace Libs::Graphics::NeoDirectDrive {

namespace {

using Clock = std::chrono::steady_clock;

struct Target {
	uint32_t info        = 0;
	uint32_t attrib2     = 0;
	uint32_t attrib3     = 0;
	uint64_t frame       = 0;
	uint64_t dcc         = 0;
	uint32_t dcc_control = 0;

	// The color-compression metadata and the T# word 6 fields that read the surface as it was
	// written: block sizes, pipe alignment, compression enabled, alpha in the high bits.
	[[nodiscard]] uint64_t Meta() const { return (info & (1u << 28u)) != 0 ? dcc : 0; }
	[[nodiscard]] uint32_t MetaBits() const {
		return (((dcc_control >> 2u) & 3u) << 15u) | (((dcc_control >> 5u) & 3u) << 17u) |
		       (((attrib3 >> 30u) & 1u) << 19u) | (1u << 21u) | (1u << 22u);
	}
};

struct Census {
	uint64_t draws             = 0;
	uint64_t indirect_draws    = 0;
	uint64_t indexed_indirect  = 0;
	uint64_t dispatches        = 0;
	uint64_t indirect_dispatch = 0;
	uint64_t skipped           = 0;
	uint64_t releases          = 0;
	uint64_t flushes           = 0;
	uint64_t cpu_writes        = 0;
	uint64_t submissions       = 0;
	uint64_t ace               = 0;
	uint64_t counter_dumps     = 0;
};

// Used only on the engine queue's worker thread.
struct State {
	NeoDirect*                                                         direct = nullptr;
	bool                                                               opened = false;
	bool                                                               flush_each = false;
	bool                                                               log_ops    = false;
	// KYTY_NEO_DIRECT_PROVE: the first launch of every program runs in a submission of its own, so
	// that a program this GPU cannot finish is named when it stops the run.
	bool                                                               prove      = false;
	bool                                                               describe   = false;
	// KYTY_NEO_DIRECT_TRACE=<first>,<last>: frames whose draws and dispatches are listed in the dump
	// directory, one file per frame, with the targets and depth state of each draw. With a leading
	// '+' the range counts from the first frame that has an indirect draw, which is where a GPU
	// driven game starts rendering its world; loading takes a different number of frames each run.
	// Why work was sent to the GPU since the last flip.
	std::map<std::string_view, uint32_t>                               flush_reasons;
	uint64_t                                                           trace_first = 1;
	uint64_t                                                           trace_last  = 0;
	bool                                                               trace_relative = false;
	uint64_t                                                           trace_base     = 0;
	// Per records buffer of a traced frame: how many records each of its megabytes held.
	FILE*                                                              trace_file  = nullptr;
	std::vector<uint64_t>                                              watch_only;
	uint64_t                                                           trace_frame = 0;
	// What has been recorded since the last flush, kept while operations are described.
	std::vector<std::string>                                           recorded;
	// User data of the last dispatch, for the buffers it names when it fails.
	std::array<uint32_t, 16>                                           last_user {};
	// The last few dispatches: program, counts and user data.
	struct Launched {
		uint64_t                 hash;
		std::array<uint32_t, 3>  counts;
		std::array<uint32_t, 16> user;
	};
	std::vector<Launched>                                              launched;
	// KYTY_NEO_DIRECT_PACKETS=<program hash>,...: the guest packets that follow each dispatch of
	// one of these programs are listed, to see what the guest puts between dependent launches.
	std::vector<uint64_t>                                              watched;
	// Diagnostics: programs whose dispatches are each submitted alone, or each followed by a barrier.
	std::vector<uint64_t>                                              alone;
	std::vector<uint64_t>                                              ordered;
	std::set<uint64_t>                                                 dumped;
	int                                                                packets_left  = 0;
	int                                                                packets_total = 0;
	std::unordered_set<uint64_t>                                       proven;
	bool                                                               pending    = false;
	std::unordered_map<uint64_t, std::optional<GuestShaderProgram>>    programs;
	std::map<uint64_t, Target>                                         targets;
	std::optional<NeoQueue::WaitForFlip>                               flip;
	// Guest interrupts whose release is recorded but not yet completed by the GPU.
	std::vector<std::pair<uint32_t, uint32_t>>                         interrupts;
	// Words written in command order that the GPU has not yet stored, by address.
	std::unordered_map<uint64_t, uint32_t>                             overlay;
	bool                                                               in_graphics = false;
	std::unordered_set<std::string>                                    reported;
	std::string                                                        error;
	std::string                                                        last_op;
	std::string                                                        dump_dir;
	bool                                                               dump_targets = false;
	uint64_t                                                           frames = 0;
	Census                                                             census;
	Census                                                             frame_census;
	NeoDirectStats                                                     frame_stats {};
	Clock::time_point                                                  frame_start = Clock::now();
};

State g;

bool Verbose() {
	return Config::NeoVerboseEnabled();
}

const Clock::time_point g_started = Clock::now();

double Elapsed() {
	return std::chrono::duration<double>(Clock::now() - g_started).count();
}

template <class... Args>
void Log(fmt::format_string<Args...> format, Args&&... args) {
	const auto line = fmt::format(format, std::forward<Args>(args)...);
	std::fprintf(stderr, "Neo direct: [%.1f s] %s\n", Elapsed(), line.c_str());
}

// What the queue thread is doing, for the report of a run that stops making progress.
std::atomic<const char*> g_activity {"waiting for a submission"};
std::atomic<uint64_t>    g_progress {0};

class Activity {
public:
	explicit Activity(const char* what): m_previous(g_activity.exchange(what)) { ++g_progress; }
	~Activity() {
		g_activity = m_previous;
		++g_progress;
	}
	Activity(const Activity&)            = delete;
	Activity& operator=(const Activity&) = delete;

private:
	const char* m_previous;
};

void WatchProgress() {
	static std::jthread watcher([](std::stop_token stop) {
		uint64_t seen  = g_progress;
		auto     since = Clock::now();
		int      told  = 0;
		while (!stop.stop_requested()) {
			std::this_thread::sleep_for(std::chrono::seconds(1));
			const uint64_t now = g_progress;
			if (now != seen) {
				seen  = now;
				since = Clock::now();
				told  = 0;
				continue;
			}
			const auto quiet = std::chrono::duration_cast<std::chrono::seconds>(Clock::now() - since).count();
			if (quiet >= 5 * (told + 1)) {
				++told;
				Log("no progress for {} s while {}", quiet, g_activity.load());
			}
		}
	});
}

void ReportOnce(const std::string& message) {
	if (g.reported.size() < 4096 && g.reported.insert(message).second) {
		Log("{}", message);
	}
}

bool Driving() {
	return g.direct != nullptr;
}

void Record(std::string op) {
	if (g.describe && g.recorded.size() < 8192) {
		g.recorded.push_back(std::move(op));
	}
}

bool Tracing();

// KYTY_NEO_DIRECT_SNAP=<hex address>:<hex size>[,...]: keeps those ranges of guest memory as they
// are at the flip of every traced frame, to look for the game state that goes with a kind of frame.
void SnapMemory() {
	static const std::vector<std::pair<uint64_t, uint64_t>> ranges = [] {
		std::vector<std::pair<uint64_t, uint64_t>> out;
		const char*                                text = std::getenv("KYTY_NEO_DIRECT_SNAP");
		while (text != nullptr && *text != 0) {
			char*      end     = nullptr;
			const auto address = std::strtoull(text, &end, 16);
			const auto size    = *end == ':' ? std::strtoull(end + 1, &end, 16) : 0;
			if (size != 0) {
				out.emplace_back(address, size);
			}
			text = *end == ',' ? end + 1 : nullptr;
		}
		return out;
	}();
	if (ranges.empty() || g.dump_dir.empty() || !Tracing()) {
		return;
	}
	std::vector<uint8_t> piece(size_t {1} << 20u);
	for (const auto& [address, size]: ranges) {
		auto* file = std::fopen(fmt::format("{}/snap-{:05}-{:x}.bin", g.dump_dir, g.frames, address).c_str(), "wb");
		for (uint64_t done = 0; file != nullptr && done < size; done += piece.size()) {
			const auto part = std::min<uint64_t>(piece.size(), size - done);
			if (!LibKernel::Memory::TryCopyGuestMemory(address + done, piece.data(), part)) {
				std::fill(piece.begin(), piece.end(), 0);
			}
			std::fwrite(piece.data(), 1, part, file);
		}
		if (file != nullptr) {
			std::fclose(file);
		}
	}
}

bool Tracing() {
	if (g.trace_relative && g.trace_base == 0) {
		if (g.census.indirect_draws == 0) {
			return false;
		}
		g.trace_base = g.frames;
		Log("tracing counts from frame {}, the first with an indirect draw", g.trace_base);
	}
	return g.frames >= g.trace_base + g.trace_first && g.frames <= g.trace_base + g.trace_last && !g.dump_dir.empty();
}

void DumpTargets(const std::string& stage = {});
bool ReadSurface(uint64_t address, uint32_t width, uint32_t height, uint32_t sw_mode, uint64_t meta,
                 uint32_t meta_bits, std::vector<uint32_t>& raw);

void Trace(const std::string& line) {
	// KYTY_NEO_DIRECT_WATCH=<n>[:<address>,...]: in traced frames, dumps the targets (or only the
	// named ones) as they are before every n-th traced launch, to find the pass that spoils one.
	static const std::pair<uint64_t, std::vector<uint64_t>> watch = [] {
		std::pair<uint64_t, std::vector<uint64_t>> out {};
		if (const char* text = std::getenv("KYTY_NEO_DIRECT_WATCH")) {
			char* end = nullptr;
			out.first = std::strtoull(text, &end, 0);
			while (end != nullptr && (*end == ':' || *end == ',')) {
				out.second.push_back(std::strtoull(end + 1, &end, 16));
			}
		}
		return out;
	}();
	static uint64_t lines = 0;
	if (g.trace_file == nullptr || g.trace_frame != g.frames) {
		if (g.trace_file != nullptr) {
			std::fclose(g.trace_file);
		}
		lines         = 0;
		g.trace_frame = g.frames;
		g.trace_file  = std::fopen(fmt::format("{}/trace-{:05}.txt", g.dump_dir, g.frames).c_str(), "a");
	}
	if (g.trace_file != nullptr) {
		std::fprintf(g.trace_file, "%s\n", line.c_str());
		std::fflush(g.trace_file);
	}
	// KYTY_NEO_DIRECT_TRACE_TABLES=1: what each launch's user data points at, to find the images and
	// buffers it uses. Every word followed by the guest's high address word is taken as a pointer.
	static const bool tables = std::getenv("KYTY_NEO_DIRECT_TRACE_TABLES") != nullptr;
	// KYTY_NEO_DIRECT_WATCH_IMAGES=1: the 32-bit images a named launch's tables describe are written
	// raw around it as well, since compute outputs are not render targets.
	static const bool                                  probe = std::getenv("KYTY_NEO_DIRECT_WATCH_IMAGES") != nullptr;
	static std::vector<std::array<uint32_t, 8>>        images;
	std::vector<std::array<uint32_t, 8>>               found;
	if ((tables || probe) && g.trace_file != nullptr) {
		std::vector<uint64_t> words;
		std::istringstream    in(line);
		for (std::string token; in >> token;) {
			char*      end  = nullptr;
			const auto word = std::strtoull(token.c_str(), &end, 16);
			words.push_back(*end == 0 && token.find("0x") == std::string::npos ? word : 0);
		}
		for (size_t i = 0; i + 1 < words.size(); ++i) {
			if (words[i + 1] != 0x10 || words[i] < 0x10000) {
				continue;
			}
			std::array<uint32_t, 128> memory {};
			iovec                     local {memory.data(), sizeof(memory)};
			iovec remote {reinterpret_cast<void*>((words[i + 1] << 32u) | words[i]), sizeof(memory)};
			if (process_vm_readv(getpid(), &local, 1, &remote, 1, 0) != static_cast<ssize_t>(sizeof(memory))) {
				continue;
			}
			for (size_t w = 0; w + 8 <= memory.size(); ++w) {
				const auto format = (memory[w + 1] >> 20u) & 0x1ffu;
				if ((memory[w + 3] >> 28u) == 9 && (memory[w + 1] >> 30u) == 3 && memory[w + 4] == 0 &&
				    (format == 0x14 || format == 0x84 || format == 0x16 || format == 0x1d || format == 0x32 || format == 0x38 || format == 0x5 ||
				     format == 0x24)) {
					std::array<uint32_t, 8> image {};
					std::copy_n(memory.begin() + w, 8, image.begin());
					if (std::ranges::find(found, image) == found.end()) {
						found.push_back(image);
					}
				}
			}
			if (!tables) {
				continue;
			}
			std::string dump = fmt::format("  at {}:", remote.iov_base);
			for (const auto word: memory) {
				dump += fmt::format(" {:x}", word);
			}
			std::fprintf(g.trace_file, "%s\n", dump.c_str());
		}
	}
	// With n = 0 the named targets are dumped before each launch that renders to one of them and
	// before the launch after it, which is what that launch left behind.
	static bool after = false;
	bool        due   = watch.first != 0 && lines % watch.first == 0;
	if (watch.first == 0 && !watch.second.empty()) {
		const bool named = std::ranges::any_of(
		    watch.second, [&](uint64_t address) {
			    // A target by its address, or a compute program by its hash.
			    return line.find(fmt::format(":{:#x}", address)) != std::string::npos ||
			           line.starts_with(fmt::format("dispatch {:016x}", address));
		    });
		due   = named || after;
		after = named;
		if (named && probe) {
			for (const auto& image: found) {
				if (std::ranges::find(images, image) == images.end()) {
					images.push_back(image);
				}
			}
		}
	}
	lines++;
	if (due && Driving()) {
		// KYTY_NEO_DIRECT_WATCH_ALL=1: every target at those points, to see the launch's inputs too.
		static const bool all = std::getenv("KYTY_NEO_DIRECT_WATCH_ALL") != nullptr;
		g.watch_only          = all ? std::vector<uint64_t> {} : watch.second;
		DumpTargets(fmt::format("-s{:05}", lines - 1));
		g.watch_only.clear();
		for (const auto& image: images) {
			const auto address = (uint64_t {image[0]} << 8u) | (uint64_t {image[1] & 0xffu} << 40u);
			const auto width   = ((image[1] >> 30u) | ((image[2] & 0xfffu) << 2u)) + 1u;
			const auto height  = ((image[2] >> 14u) & 0x3fffu) + 1u;
			const auto meta    = (uint64_t {image[7]} << 16u) | (uint64_t {image[6] >> 24u} << 8u);
			std::vector<uint32_t> raw;
			if (!ReadSurface(address, width, height, (image[3] >> 20u) & 0x1fu, meta, image[6], raw)) {
				Log("{}", g.error);
				g.error.clear();
				continue;
			}
			const auto path = fmt::format("{}/image-{:05}-s{:05}-{:x}-{}x{}-f{:x}.u32", g.dump_dir, g.frames, lines - 1,
			                              address, width, height, (image[1] >> 20u) & 0x1ffu);
			if (auto* file = std::fopen(path.c_str(), "wb"); file != nullptr) {
				std::fwrite(raw.data(), 4, raw.size(), file);
				std::fclose(file);
			}
		}
	}
}

// Writes what the failed submission held next to the frame dumps.
void DumpRecorded() {
	if (!g.dump_dir.empty()) {
		// The last dispatches and what their user data points at, taken as buffer descriptors.
		auto* list = std::fopen((g.dump_dir + "/failed-user.txt").c_str(), "w");
		for (size_t index = 0; index < g.launched.size(); ++index) {
			const auto& launch = g.launched[index];
			if (list != nullptr) {
				std::fprintf(list, "%zu: %016llx %ux%ux%u", index, static_cast<unsigned long long>(launch.hash),
				             launch.counts[0], launch.counts[1], launch.counts[2]);
				for (const auto value: launch.user) {
					std::fprintf(list, " %#x", value);
				}
				std::fprintf(list, "\n");
			}
			for (size_t slot = 0; slot + 1 < launch.user.size(); ++slot) {
				const auto address = launch.user[slot] | (uint64_t {launch.user[slot + 1] & 0xffu} << 32u);
				if (address < 0x100000000ull) {
					continue;
				}
				std::vector<uint8_t> piece(size_t {1} << 16u);
				std::FILE*           file = nullptr;
				for (uint64_t done = 0; done < (uint64_t {4} << 20u); done += piece.size()) {
					if (!LibKernel::Memory::TryCopyGuestMemory(address + done, piece.data(), piece.size())) {
						break;
					}
					if (file == nullptr) {
						file = std::fopen(
						    fmt::format("{}/failed-{}-user{}-{:x}.bin", g.dump_dir, index, slot, address).c_str(), "wb");
						if (file == nullptr) {
							break;
						}
					}
					std::fwrite(piece.data(), 1, piece.size(), file);
				}
				if (file != nullptr) {
					std::fclose(file);
				}
			}
		}
		if (list != nullptr) {
			std::fclose(list);
		}
	}
	if (g.recorded.empty()) {
		return;
	}
	const auto path = (g.dump_dir.empty() ? std::string(".") : g.dump_dir) + "/failed-submission.txt";
	if (auto* file = std::fopen(path.c_str(), "w")) {
		for (const auto& op: g.recorded) {
			std::fprintf(file, "%s\n", op.c_str());
		}
		std::fclose(file);
		Log("the {} operations of the failed submission are in {}", g.recorded.size(), path);
	}
}

void EnsureOpen() {
	if (g.opened) {
		return;
	}
	g.opened     = true;
	WatchProgress();
	g.flush_each = std::getenv("KYTY_NEO_DIRECT_FLUSH_EACH") != nullptr;
	g.log_ops    = std::getenv("KYTY_NEO_DIRECT_LOG") != nullptr;
	g.prove      = std::getenv("KYTY_NEO_DIRECT_PROVE") != nullptr;
	const auto hashes = [](const char* name) {
		std::vector<uint64_t> list;
		if (const char* text = std::getenv(name)) {
			for (const char* at = text; *at != '\0';) {
				char* end = nullptr;
				list.push_back(std::strtoull(at, &end, 16));
				if (end == at) {
					break;
				}
				at = *end == ',' ? end + 1 : end;
			}
		}
		return list;
	};
	g.watched = hashes("KYTY_NEO_DIRECT_PACKETS");
	g.alone   = hashes("KYTY_NEO_DIRECT_ALONE");
	g.ordered = hashes("KYTY_NEO_DIRECT_ORDERED");
	if (const char* text = std::getenv("KYTY_NEO_DIRECT_TRACE")) {
		char* end        = nullptr;
		g.trace_relative = *text == '+';
		g.trace_first    = std::strtoull(text, &end, 0);
		g.trace_last  = *end == ',' ? std::strtoull(end + 1, nullptr, 0) : g.trace_first;
	}
	g.describe   = g.log_ops || g.flush_each || g.prove || g.trace_last >= g.trace_first;
	if (const char* dir = std::getenv("KYTY_NEO_DIRECT_DUMP")) {
		g.dump_dir = dir;
	}
	g.dump_targets = std::getenv("KYTY_NEO_DIRECT_DUMP_TARGETS") != nullptr;
	if (GetMode() != Mode::Gpu) {
		Log("dry run: guest GPU work is skipped and only counted");
		return;
	}
	std::array<char, 512> error {};
	// Render node numbers change between boots: without --neo-render-node, the first node the
	// amdgpu driver serves is the one.
	std::string node = Config::GetNeoRenderNode();
	if (node.empty()) {
		std::error_code failed;
		for (const auto& entry : std::filesystem::directory_iterator("/sys/class/drm", failed)) {
			const auto name   = entry.path().filename().string();
			const auto driver = std::filesystem::read_symlink(entry.path() / "device" / "driver", failed);
			if (name.starts_with("renderD") && !failed && driver.filename() == "amdgpu" &&
			    (node.empty() || "/dev/dri/" + name < node)) {
				node = "/dev/dri/" + name;
			}
			failed.clear();
		}
		if (node.empty()) {
			StopNeoGuest("direct drive found no render node served by the amdgpu driver under /sys/class/drm");
		}
		Log("using {}", node);
	}
	g.direct = neo_direct_open(node.c_str(), error.data(), error.size());
	if (g.direct == nullptr) {
		StopNeoGuest(fmt::format("direct drive could not open the Radeon: {}", error.data()));
	}
	neo_direct_set_memory_epoch(g.direct, +[]() -> uint64_t { return Common::HostMappingEpoch(); });
	neo_direct_set_memory_guard(
	    g.direct, +[]() -> bool { return LibKernel::Memory::TryHoldGuestMappings(); },
	    +[]() { LibKernel::Memory::ReleaseGuestMappings(); });
	int      file = -1;
	uint64_t size = 0;
	if (std::getenv("KYTY_NEO_DIRECT_WRAP_ONLY") == nullptr && LibKernel::Memory::GuestBackingFile(&file, &size)) {
		if (neo_direct_set_backing(g.direct, file, size, error.data(), error.size()) == 0) {
			Log("the Radeon maps the guest's direct memory file ({} MiB) itself", size >> 20u);
		} else {
			Log("the guest's direct memory file is wrapped view by view instead: {}", error.data());
		}
	}
	Log("driving the Radeon with guest memory at guest addresses");
}

// All recorded GPU work has completed: the CPU sees its results, and what waited for them goes out.
void AfterFlush() {
	g.pending = false;
	g.recorded.clear();
	g.overlay.clear();
	++g.census.flushes;
	for (const auto& [event, context]: std::exchange(g.interrupts, {})) {
		if (!AgcDriver::TriggerNeoGraphicsEop(event, context)) {
			Log("the guest refused interrupt event {:#x} context {:#x}", event, context);
		}
	}
}

// Completes all recorded GPU work, so that its results are in guest memory.
void Flush(const char* why) {
	if (!Driving() || !g.pending) {
		return;
	}
	const Activity        activity(why);
	++g.flush_reasons[why];
	std::array<char, 512> error {};
	if (neo_direct_flush(g.direct, error.data(), error.size()) != 0) {
		DumpRecorded();
		StopNeoGuest(fmt::format("direct drive stopped at {}: {} (last operation: {})", why, error.data(),
		                         g.last_op));
	}
	AfterFlush();
}

const GuestShaderProgram* Program(uint64_t address) {
	const auto [entry, inserted] = g.programs.try_emplace(address);
	if (inserted) {
		entry->second = ShaderCopyGuestProgram(address, size_t {1} << 20u);
	}
	return entry->second ? &*entry->second : nullptr;
}

// The last value the guest wrote to each register of one bank.
class Shadow {
public:
	explicit Shadow(size_t count): m_values(count), m_present(count) {}

	void Set(uint32_t offset, uint32_t value) {
		if (offset < m_values.size()) {
			m_values[offset]  = value;
			m_present[offset] = 1;
		}
	}
	[[nodiscard]] std::optional<uint32_t> Get(uint32_t offset) const {
		return offset < m_values.size() && m_present[offset] != 0 ? std::optional {m_values[offset]} : std::nullopt;
	}
	[[nodiscard]] uint32_t Or(uint32_t offset, uint32_t fallback = 0) const { return Get(offset).value_or(fallback); }
	[[nodiscard]] size_t   Size() const { return m_values.size(); }
	void Clear() { std::ranges::fill(m_present, uint8_t {0}); }
	// The registers that hold a value, as two lists of the same length.
	void Present(std::vector<uint32_t>& offsets, std::vector<uint32_t>& values) const {
		for (size_t offset = 0; offset < m_values.size(); ++offset) {
			if (m_present[offset] != 0) {
				offsets.push_back(static_cast<uint32_t>(offset));
				values.push_back(m_values[offset]);
			}
		}
	}

private:
	std::vector<uint32_t> m_values;
	std::vector<uint8_t>  m_present;
};

struct BoundProgram {
	uint64_t address = 0;
	uint64_t hash    = 0;
	uint32_t rsrc1   = 0;
	bool     valid   = false;
};

// Register state of one guest queue. The graphics queue uses all of it; a compute queue only its
// compute registers.
struct QueueState {
	Shadow                      context {Pm4::CX_NUM};
	Shadow                      shader {Pm4::SH_NUM};
	Shadow                      uconfig {Pm4::UC_NUM};
	uint64_t                    compute_base = 0;
	uint64_t                    draw_base    = 0;
	std::array<BoundProgram, 6> bound {};
	// Context registers the guest set aside with a context state push.
	std::vector<Shadow> saved_context;
};

QueueState                                             g_graphics;
std::unordered_map<uint32_t, std::unique_ptr<QueueState>> g_compute;

constexpr uint32_t BankContext = 0;
constexpr uint32_t BankShader  = 1;
constexpr uint32_t BankUconfig = 2;

void Check(int32_t status, const std::array<char, 512>& error, std::string_view what) {
	if (status != 0) {
		DumpRecorded();
		StopNeoGuest(fmt::format("direct drive: {}: {} (last operation: {})", what, error.data(), g.last_op));
	}
}

void NativeSet(uint32_t bank, uint32_t offset, std::span<const uint32_t> values) {
	if (!Driving() || values.empty()) {
		return;
	}
	std::array<char, 512> error {};
	Check(neo_direct_set(g.direct, bank, offset, values.data(), values.size(), error.data(), error.size()), error,
	      "register write");
}

void NativePacket(std::span<const uint32_t> words, uint32_t kind, uint32_t key = 0) {
	if (!Driving()) {
		return;
	}
	std::array<char, 512> error {};
	Check(neo_direct_packet(g.direct, words.data(), words.size(), kind, key, error.data(), error.size()), error,
	      "packet");
}

uint64_t ProgramAddress(const Shadow& shader, uint32_t low) {
	const auto lo = shader.Get(low);
	if (!lo) {
		return 0;
	}
	return (uint64_t {*lo} << 8u) | (uint64_t {shader.Or(low + 1) & 0xffu} << 40u);
}

void TrackTargets(const Shadow& context) {
	const auto mask = context.Or(Pm4::CB_TARGET_MASK);
	for (uint32_t slot = 0; slot < 8; ++slot) {
		if (((mask >> (slot * 4u)) & 0xfu) == 0) {
			continue;
		}
		const auto base = context.Or(Pm4::CB_COLOR0_BASE + slot * 15u);
		if (base == 0) {
			continue;
		}
		const auto address = (uint64_t {base} << 8u) |
		                     (uint64_t {context.Or(Pm4::CB_COLOR0_BASE_EXT + slot) & 0xffu} << 40u);
		// CB_COLOR0_DCC_BASE and its extension, and CB_COLOR0_DCC_CONTROL.
		const auto dcc = (uint64_t {context.Or(0x325u + slot * 15u)} << 8u) |
		                 (uint64_t {context.Or(0x3a8u + slot) & 0xffu} << 40u);
		g.targets[address] = Target {context.Or(Pm4::CB_COLOR0_INFO + slot * 15u),
		                             context.Or(Pm4::CB_COLOR0_ATTRIB2 + slot),
		                             context.Or(Pm4::CB_COLOR0_ATTRIB3 + slot),
		                             g.frames,
		                             dcc,
		                             context.Or(0x31eu + slot * 15u)};
	}
}

constexpr std::array<uint32_t, 6> StageProgramRegisters {
    Pm4::SPI_SHADER_PGM_LO_PS, Pm4::SPI_SHADER_PGM_LO_ES, Pm4::SPI_SHADER_PGM_LO_GS, 0x48u,
    Pm4::SPI_SHADER_PGM_LO_HS, Pm4::SPI_SHADER_PGM_LO_LS,
};

// The register that sizes the program addressed at `low`: the merged geometry program is addressed
// through the ES registers and sized by the GS ones.
constexpr uint32_t Rsrc1Register(uint32_t low) {
	return low == Pm4::SPI_SHADER_PGM_LO_ES ? Pm4::SPI_SHADER_PGM_LO_GS + 2u : low + 2u;
}

// Program addresses and their sizing registers are bound at each draw, where the re-encoded program
// replaces the guest's.
bool IsDeferredShaderRegister(uint32_t offset) {
	for (const auto low: StageProgramRegisters) {
		if (offset == low || offset == low + 1u || (offset == low + 2u && low != Pm4::SPI_SHADER_PGM_LO_ES)) {
			return true;
		}
	}
	return false;
}

// With KYTY_NEO_DIRECT_TRACE_TABLES=<words>, follows a traced launch's user data: each pair of
// registers that reads as a guest address gets a line with the memory it points at.
void TraceTables(const Shadow& registers, uint32_t first, uint32_t count) {
	static const size_t words = [] {
		const char* text = std::getenv("KYTY_NEO_DIRECT_TRACE_TABLES");
		return text != nullptr ? std::min<size_t>(std::strtoull(text, nullptr, 0), 4096) : size_t {0};
	}();
	// KYTY_NEO_DIRECT_TRACE_LISTS=<bytes> adds that much of each list a launch's own table names.
	static const size_t lists = [] {
		const char* text = std::getenv("KYTY_NEO_DIRECT_TRACE_LISTS");
		return text != nullptr ? std::min<size_t>(std::strtoull(text, nullptr, 0), size_t {1} << 20u) : size_t {0};
	}();
	// KYTY_NEO_DIRECT_TRACE_RECORDS=<slot>:<offset>:<bytes> names a buffer descriptor, at that byte
	// offset in the table that user data slot points at, whose buffer holds records that the
	// entries of a launch's first list of 32-bit values are byte offsets of.
	struct Records {
		uint32_t slot   = 0;
		uint64_t offset = 0;
		size_t   bytes  = 0;
	};
	static const Records records = [] {
		Records     out;
		const char* text = std::getenv("KYTY_NEO_DIRECT_TRACE_RECORDS");
		char*       end  = nullptr;
		if (text != nullptr) {
			out.slot   = static_cast<uint32_t>(std::strtoul(text, &end, 0));
			out.offset = *end == ':' ? std::strtoull(end + 1, &end, 0) : 0;
			out.bytes  = *end == ':' ? std::min<size_t>(std::strtoull(end + 1, &end, 0), 4096) : 0;
		}
		return out;
	}();
	if (words == 0) {
		return;
	}
	uint64_t records_base = 0;
	bool     recorded     = false;
	if (records.bytes != 0 && records.slot + 1 < count) {
		const auto table =
		    uint64_t {registers.Or(first + records.slot)} | (uint64_t {registers.Or(first + records.slot + 1u) & 0xffu} << 32u);
		std::array<uint32_t, 2> descriptor {};
		if (LibKernel::Memory::TryCopyGuestMemory(table + records.offset, descriptor.data(), sizeof(descriptor))) {
			records_base = uint64_t {descriptor[0]} | (uint64_t {descriptor[1] & 0xffu} << 32u);
			Trace(fmt::format("  records at {:#x} ({:#x} {:#x})", records_base, descriptor[0], descriptor[1]));
		}
	}
	std::vector<uint32_t> memory(words);
	for (uint32_t slot = 0; slot + 1 < count; ++slot) {
		const auto high = registers.Or(first + slot + 1u);
		if (high == 0 || high > 0xffu) {
			continue;
		}
		const auto address = uint64_t {registers.Or(first + slot)} | (uint64_t {high} << 32u);
		if (!LibKernel::Memory::TryCopyGuestMemory(address, memory.data(), words * sizeof(uint32_t))) {
			continue;
		}
		auto line = fmt::format("  table {} {:#x}:", slot, address);
		for (const auto word: memory) {
			line += fmt::format(" {:x}", word);
		}
		Trace(line);
		// The table's buffer descriptors of small elements: the lists a launch works through.
		for (size_t index = 0; lists != 0 && slot >= 4 && index + 3 < words;) {
			const auto stride = memory[index + 1] >> 16u;
			const auto top    = memory[index + 1] & 0xffffu;
			if (top == 0 || top > 0xffu || stride == 0 || stride > 16 || (memory[index + 3] & 0xfffu) != 0x204u) {
				++index;
				continue;
			}
			const auto            base = uint64_t {memory[index]} | (uint64_t {top} << 32u);
			const auto            size = std::min<size_t>(size_t {memory[index + 2]} * stride, lists) / 4u;
			std::vector<uint32_t> list(size);
			if (size != 0 && LibKernel::Memory::TryCopyGuestMemory(base, list.data(), size * sizeof(uint32_t))) {
				auto text = fmt::format("    list {:#x} stride {} count {}:", base, stride, memory[index + 2]);
				for (const auto word: list) {
					text += fmt::format(" {:x}", word);
				}
				Trace(text);
				// Each distinct entry of a list of offsets, read as a record in the records buffer.
				if (records_base != 0 && stride == 4 && !recorded) {
					recorded = true;
					std::vector<uint32_t> seen;
					std::vector<uint32_t> record(records.bytes / 4u);
					for (const auto entry: list) {
						if (std::find(seen.begin(), seen.end(), entry) != seen.end()) {
							continue;
						}
						seen.push_back(entry);
						if (!LibKernel::Memory::TryCopyGuestMemory(records_base + entry, record.data(),
						                                           record.size() * sizeof(uint32_t))) {
							continue;
						}
						auto row = fmt::format("    record {:x}:", entry);
						for (const auto word: record) {
							row += fmt::format(" {:x}", word);
						}
						Trace(row);
					}
				}
			}
			index += 4;
		}
		++slot;
	}
}

bool IsPassedShaderRegister(uint32_t offset) {
	// Each stage's resource and user data registers, and the user data addresses that the GS and HS
	// stages take ahead of them. The wave limit and CU mask registers stay this GPU's own.
	if (offset == 0x82u || offset == 0x83u || offset == 0x102u || offset == 0x103u) {
		return true;
	}
	// Compute programs keep their scratch in a guest buffer whose address they read themselves.
	// This register lays that buffer out in per-wave pieces, and the GPU hands each wave its own.
	if (offset == Pm4::COMPUTE_TMPRING_SIZE) {
		return true;
	}
	for (const auto low: StageProgramRegisters) {
		if (offset >= low && offset < low + 0x24u) {
			return true;
		}
	}
	return false;
}

// Points every stage this draw uses at its re-encoded program. Returns false when one does not
// re-encode, so that the draw is left out.
bool BindPrograms(QueueState& state) {
	const auto& sh        = state.shader;
	const auto  stages    = state.context.Or(Pm4::VGT_SHADER_STAGES_EN);
	const bool  primgen   = (stages & (1u << 13u)) != 0;
	const bool  hs        = (stages & (1u << 2u)) != 0;
	const bool  gs_wave32 = (stages & (1u << 22u)) != 0;
	const bool  hs_wave32 = (stages & (1u << 21u)) != 0;
	const bool  vs_wave32 = (stages & (1u << 23u)) != 0;
	const bool  ps_wave32 = (state.context.Or(Pm4::SPI_PS_IN_CONTROL) & (1u << 15u)) != 0;
	const std::array<bool, 6> wave32 {ps_wave32, gs_wave32, gs_wave32, vs_wave32, hs_wave32, hs_wave32};
	const std::array<bool, 6> used {true, true, true, !primgen, hs, hs};
	for (size_t stage = 0; stage < StageProgramRegisters.size(); ++stage) {
		if (!used[stage]) {
			continue;
		}
		const auto low     = StageProgramRegisters[stage];
		const auto address = ProgramAddress(sh, low);
		if (address == 0) {
			continue;
		}
		const auto  rsrc1   = sh.Or(Rsrc1Register(low));
		const auto* program = Program(address);
		const auto  hash    = program != nullptr ? program->hash : 0;
		auto&       bound   = state.bound[stage];
		if (g.describe) {
			g.last_op += fmt::format(" {:#x}:{:016x}", low, hash);
		}
		if (bound.valid && bound.address == address && bound.hash == hash && bound.rsrc1 == rsrc1) {
			continue;
		}
		if (program == nullptr) {
			ReportOnce(fmt::format("program at {:#x} (stage register {:#x}) is not a registered guest shader; "
			                       "it runs as the guest encoded it",
			                       address, low));
			const std::array raw {static_cast<uint32_t>(address >> 8u), static_cast<uint32_t>(address >> 40u)};
			NativeSet(BankShader, low, raw);
			NativeSet(BankShader, Rsrc1Register(low), std::array {rsrc1});
		} else if (Driving()) {
			const NeoDirectProgram native {low, wave32[stage] ? 1u : 0u, address, program->hash,
			                               program->words.data(), program->words.size()};
			std::array<char, 512>  error {};
			const auto status = neo_direct_bind(g.direct, &native, rsrc1, error.data(), error.size());
			if (status == 2) {
				ReportOnce(fmt::format("skipping draws with {}", error.data()));
				bound.valid = false;
				return false;
			}
			Check(status, error, "program binding");
		}
		bound = {address, hash, rsrc1, true};
	}
	return true;
}

// KYTY_NEO_DIRECT_STATE=<count>: writes the guest's whole register state at each of the first
// draws that use a program pair not seen before, to compare with what this GPU needs.
void DumpState(const QueueState& state, std::span<const uint32_t> packet) {
	static const uint32_t limit = [] {
		const char* text = std::getenv("KYTY_NEO_DIRECT_STATE");
		return text != nullptr ? static_cast<uint32_t>(std::strtoul(text, nullptr, 0)) : 0u;
	}();
	static std::set<std::pair<uint64_t, uint64_t>> seen;
	if (seen.size() >= limit || g.dump_dir.empty() ||
	    !seen.emplace(state.bound[0].hash, state.bound[1].hash).second) {
		return;
	}
	const auto path = fmt::format("{}/state-{:03}-{:016x}-{:016x}.txt", g.dump_dir, seen.size(), state.bound[0].hash,
	                              state.bound[1].hash);
	FILE*      file = std::fopen(path.c_str(), "w");
	if (file == nullptr) {
		return;
	}
	fmt::print(file, "frame {} packet", g.frames);
	for (const auto word: packet) {
		fmt::print(file, " {:#010x}", word);
	}
	fmt::print(file, "\n");
	const std::array<std::pair<const char*, const Shadow*>, 3> banks {
	    std::pair {"cx", &state.context}, std::pair {"sh", &state.shader}, std::pair {"uc", &state.uconfig}};
	for (const auto& [name, bank]: banks) {
		for (uint32_t offset = 0; offset < bank->Size(); ++offset) {
			if (const auto value = bank->Get(offset)) {
				fmt::print(file, "{} {:#05x} {:#010x}\n", name, offset, *value);
			}
		}
	}
	// What the user data points at, read both as a plain address and as the packed form the
	// guest's programs unpack (address in 16-byte units below bit 44).
	for (const uint32_t base: {Pm4::SPI_SHADER_PGM_LO_PS + 4u, Pm4::SPI_SHADER_PGM_LO_GS + 4u}) {
		for (uint32_t slot = 0; slot + 1 < 16; ++slot) {
			const auto low  = state.shader.Get(base + slot);
			const auto high = state.shader.Get(base + slot + 1);
			if (!low || !high) {
				continue;
			}
			const auto value = uint64_t {*low} | (uint64_t {*high} << 32u);
			for (const uint64_t address: {value, (value & ((uint64_t {1} << 44u) - 1u)) << 4u}) {
				std::array<uint32_t, 256> words {};
				if (address < 0x100000000ull || address >= (uint64_t {1} << 44u) ||
				    !LibKernel::Memory::TryCopyGuestMemory(address, words.data(), sizeof(words))) {
					continue;
				}
				fmt::print(file, "sh {:#05x} -> {:#x}:", base + slot, address);
				for (const auto word: words) {
					fmt::print(file, " {:08x}", word);
				}
				fmt::print(file, "\n");
			}
		}
	}
	std::fclose(file);
}

// With KYTY_NEO_DIRECT_PROVE, separates the first launch of a program from the work before it.
bool ProveBefore(uint64_t key) {
	if (!g.prove || !Driving() || !g.proven.insert(key).second) {
		return false;
	}
	const auto op = g.last_op;
	Flush("the work before a new program");
	g.last_op = op;
	return true;
}

// Keeps the guest's encoding of a program that is on trial, for a look at what it does.
void DumpProgram(const GuestShaderProgram& program) {
	if (g.dump_dir.empty()) {
		return;
	}
	const auto path = fmt::format("{}/program-{:016x}.bin", g.dump_dir, program.hash);
	if (auto* file = std::fopen(path.c_str(), "wb")) {
		std::fwrite(program.words.data(), sizeof(uint32_t), program.words.size(), file);
		std::fclose(file);
	}
}

// Keeps the programs of traced frames next to the trace, once each.
void DumpTraced(const GuestShaderProgram* program) {
	static std::unordered_set<uint64_t> kept;
	if (program != nullptr && kept.insert(program->hash).second) {
		DumpProgram(*program);
	}
}

void AfterLaunch(bool prove = false) {
	if (Driving()) {
		g.pending = true;
		if (g.flush_each || prove) {
			Flush(prove ? "the first launch of a program" : "a single operation");
		}
	}
}

void EmitDispatch(const Shadow& sh, bool indirect, std::array<uint32_t, 3> counts, uint32_t initiator,
                  uint64_t args) {
	const auto address = (uint64_t {sh.Or(Pm4::COMPUTE_PGM_LO)} << 8u) |
	                     (uint64_t {sh.Or(Pm4::COMPUTE_PGM_LO + 1u) & 0xffu} << 40u);
	if (address == 0) {
		++g.census.skipped;
		ReportOnce("skipping a dispatch without a program address");
		return;
	}
	const auto* program = Program(address);
	if (program == nullptr) {
		++g.census.skipped;
		ReportOnce(fmt::format("skipping dispatch: program at {:#x} is not a registered guest shader", address));
		return;
	}
	const auto rsrc1 = sh.Or(Pm4::COMPUTE_PGM_RSRC1);
	const auto rsrc2 = sh.Or(Pm4::COMPUTE_PGM_RSRC1 + 1u);
	const std::array<uint32_t, 3> threads {sh.Or(Pm4::COMPUTE_NUM_THREAD_X, 1), sh.Or(Pm4::COMPUTE_NUM_THREAD_X + 1u, 1),
	                                       sh.Or(Pm4::COMPUTE_NUM_THREAD_X + 2u, 1)};
	if (g.describe) {
		g.last_op = fmt::format(
		    "dispatch {:016x} at {:#x} rsrc {:#x}/{:#x} threads {}x{}x{} {} {}x{}x{} initiator {:#x} args {:#x}",
		    program->hash, address, rsrc1, rsrc2, threads[0], threads[1], threads[2],
		    indirect ? "indirect" : "direct", counts[0], counts[1], counts[2], initiator, args);
		if (g.log_ops) {
			Log("{}", g.last_op);
		}
		Record(g.last_op);
		if (Tracing()) {
			auto line = g.last_op + " user";
			for (uint32_t slot = 0; slot < 12; ++slot) {
				line += fmt::format(" {:x}", sh.Or(Pm4::COMPUTE_USER_DATA_0 + slot));
			}
			Trace(line);
			TraceTables(sh, Pm4::COMPUTE_USER_DATA_0, 12);
			DumpTraced(program);
		}
	}
	if (!Driving()) {
		return;
	}
	if (program->scratch_size_dwords != 0 && (sh.Or(Pm4::COMPUTE_TMPRING_SIZE) >> 12u) == 0) {
		ReportOnce(fmt::format("compute program {:016x} asks for {} scratch DWORDs, and the guest laid out none",
		                       program->hash, program->scratch_size_dwords));
	}
	if (program->scratch_size_dwords != 0 && g.prove) {
		ReportOnce(fmt::format("compute program {:016x} asks for {} scratch DWORDs; the guest's scratch layout is {:#x}",
		                       program->hash, program->scratch_size_dwords, sh.Or(Pm4::COMPUTE_TMPRING_SIZE)));
	}
	std::array<NeoDirectReg, 16> user {};
	size_t                       user_count = 0;
	for (uint32_t slot = 0; slot < 16; ++slot) {
		if (const auto value = sh.Get(Pm4::COMPUTE_USER_DATA_0 + slot)) {
			user[user_count++] = {slot, *value};
		}
	}
	// COMPUTE_START_X, _Y and _Z directly precede the thread counts.
	const uint32_t    start = Pm4::COMPUTE_NUM_THREAD_X - 3u;
	NeoDirectDispatch native {
	    .program    = {Pm4::COMPUTE_PGM_LO, (initiator & (1u << 15u)) != 0 ? 1u : 0u, address, program->hash,
	                   program->words.data(), program->words.size()},
	    .rsrc1      = rsrc1,
	    .rsrc2      = rsrc2,
	    .threads    = {threads[0], threads[1], threads[2]},
	    .start      = {sh.Or(start), sh.Or(start + 1u), sh.Or(start + 2u)},
	    .user       = user.data(),
	    .user_count = user_count,
	    .launch     = indirect ? 1u : 0u,
	    .counts     = {counts[0], counts[1], counts[2]},
	    .initiator  = initiator,
	    .args_va    = args,
	};
	const bool            prove = ProveBefore(program->hash);
	g.last_user.fill(0);
	for (size_t index = 0; index < user_count; ++index) {
		g.last_user[user[index].offset] = user[index].value;
	}
	if (g.launched.size() >= 4) {
		g.launched.erase(g.launched.begin());
	}
	g.launched.push_back({program->hash, counts, g.last_user});
	if (std::ranges::find(g.watched, program->hash) != g.watched.end() && g.packets_total < 6000) {
		g.packets_left = 40;
		Log("packets: dispatch {:016x} {}x{}x{} initiator {:#x}", program->hash, counts[0], counts[1], counts[2],
		    initiator);
	}
	if (g.flush_each) {
		for (size_t index = 0; index < user_count; ++index) {
			g.last_op += fmt::format(" user{}={:#x}", user[index].offset, user[index].value);
		}
	}
	if (prove) {
		DumpProgram(*program);
		// The work before has run, so launch arguments that it computed can be read now.
		std::array<uint32_t, 3> counted {};
		if (indirect && LibKernel::Memory::TryCopyGuestMemory(args, counted.data(), sizeof(counted))) {
			g.last_op += fmt::format(" (arguments now {}x{}x{})", counted[0], counted[1], counted[2]);
		}
		if (!g.flush_each) {
			for (size_t index = 0; index < user_count; ++index) {
				g.last_op += fmt::format(" user{}={:#x}", user[index].offset, user[index].value);
			}
		}
		Log("on trial: {}", g.last_op);
	}
	std::array<char, 512> error {};
	const auto status = neo_direct_dispatch(g.direct, &native, error.data(), error.size());
	if (status == 2) {
		++g.census.skipped;
		ReportOnce(fmt::format("skipping dispatches with {}", error.data()));
		return;
	}
	Check(status, error, "dispatch");
	const auto listed = [&](const std::vector<uint64_t>& list) {
		return std::ranges::find(list, program->hash) != list.end();
	};
	if ((listed(g.watched) || listed(g.alone) || listed(g.ordered)) && g.dumped.insert(program->hash).second) {
		DumpProgram(*program);
	}
	if (Driving() && listed(g.ordered)) {
		neo_direct_barrier(g.direct);
	}
	AfterLaunch(prove || listed(g.alone));
}

void WritePpm(const std::string& path, const uint8_t* rgba, uint32_t width, uint32_t height, uint32_t step) {
	std::FILE* file = std::fopen(path.c_str(), "wb");
	if (file == nullptr) {
		return;
	}
	const auto out_width  = width / step;
	const auto out_height = height / step;
	std::fprintf(file, "P6\n%u %u\n255\n", out_width, out_height);
	std::vector<uint8_t> row(size_t {out_width} * 3u);
	for (uint32_t y = 0; y < out_height; ++y) {
		const auto* source = rgba + size_t {y} * step * width * 4u;
		for (uint32_t x = 0; x < out_width; ++x) {
			std::memcpy(&row[size_t {x} * 3u], source + size_t {x} * step * 4u, 3);
		}
		std::fwrite(row.data(), 1, row.size(), file);
	}
	std::fclose(file);
}

float DecodeSmallFloat(uint32_t bits, uint32_t mantissa_bits) {
	const auto exponent = bits >> mantissa_bits;
	const auto mantissa = bits & ((1u << mantissa_bits) - 1u);
	const auto scale    = static_cast<float>(1u << mantissa_bits);
	if (exponent == 0) {
		return std::ldexp(static_cast<float>(mantissa) / scale, -14);
	}
	if (exponent == 31) {
		return 65504.0f;
	}
	return std::ldexp(1.0f + static_cast<float>(mantissa) / scale, static_cast<int>(exponent) - 15);
}

uint8_t ToneByte(float value) {
	// Reinhard and a 2.2 gamma: enough to look at a linear HDR target.
	value = std::max(value, 0.0f);
	value = value / (1.0f + value);
	return static_cast<uint8_t>(std::lround(std::pow(value, 1.0f / 2.2f) * 255.0f));
}

// CB_COLOR_INFO FORMAT numbers of the 32-bit formats.
constexpr uint32_t Color32Float   = 0x08;
constexpr uint32_t Color2_10_10_10 = 0x09;
constexpr uint32_t Color8_8_8_8   = 0x0a;
constexpr uint32_t Color10_11_11  = 0x06;
constexpr uint32_t Color16_16     = 0x05;

bool Is32BitFormat(uint32_t format) {
	return format == Color32Float || format == Color2_10_10_10 || format == Color8_8_8_8 ||
	       format == Color10_11_11 || format == Color16_16;
}

void ConvertRows(const std::vector<uint32_t>& raw, uint32_t format, uint32_t swap, std::vector<uint8_t>& rgba) {
	rgba.resize(raw.size() * 4u);
	for (size_t i = 0; i < raw.size(); ++i) {
		const auto value = raw[i];
		uint8_t    r     = 0;
		uint8_t    gr    = 0;
		uint8_t    b     = 0;
		switch (format) {
			case Color2_10_10_10:
				r  = static_cast<uint8_t>((value & 0x3ffu) >> 2u);
				gr = static_cast<uint8_t>(((value >> 10u) & 0x3ffu) >> 2u);
				b  = static_cast<uint8_t>(((value >> 20u) & 0x3ffu) >> 2u);
				break;
			case Color10_11_11:
				r  = ToneByte(DecodeSmallFloat(value & 0x7ffu, 6));
				gr = ToneByte(DecodeSmallFloat((value >> 11u) & 0x7ffu, 6));
				b  = ToneByte(DecodeSmallFloat(value >> 22u, 5));
				break;
			case Color32Float: {
				float depth;
				std::memcpy(&depth, &value, sizeof(depth));
				r = gr = b = static_cast<uint8_t>(std::clamp(depth, 0.0f, 1.0f) * 255.0f);
				break;
			}
			case Color16_16:
				r  = static_cast<uint8_t>((value & 0xffffu) >> 8u);
				gr = static_cast<uint8_t>(value >> 24u);
				break;
			default:
				r  = static_cast<uint8_t>(value);
				gr = static_cast<uint8_t>(value >> 8u);
				b  = static_cast<uint8_t>(value >> 16u);
				break;
		}
		if (swap == 1u) {
			std::swap(r, b);
		}
		rgba[i * 4u]      = r;
		rgba[i * 4u + 1u] = gr;
		rgba[i * 4u + 2u] = b;
		rgba[i * 4u + 3u] = 0xffu;
	}
}

bool ReadSurface(uint64_t address, uint32_t width, uint32_t height, uint32_t sw_mode, uint64_t meta,
                 uint32_t meta_bits, std::vector<uint32_t>& raw) {
	raw.assign(size_t {width} * height, 0);
	const Activity        activity("reading a frame back");
	std::array<char, 512> error {};
	if (neo_direct_read_surface(g.direct, address, width, height, sw_mode, meta, meta_bits, raw.data(), error.data(),
	                            error.size()) !=
	    0) {
		g.error = fmt::format("reading the surface at {:#x}: {}", address, error.data());
		return false;
	}
	// The readback ran behind everything recorded before it.
	AfterFlush();
	return true;
}

void DumpTargets(const std::string& stage) {
	uint32_t written = 0;
	for (const auto& [address, target]: g.targets) {
		if (target.frame + 1 < g.frames ||
		    (!g.watch_only.empty() && std::ranges::find(g.watch_only, address) == g.watch_only.end())) {
			continue;
		}
		const auto format = (target.info >> 2u) & 0x1fu;
		const auto width  = ((target.attrib2 >> 14u) & 0x3fffu) + 1u;
		const auto height = (target.attrib2 & 0x3fffu) + 1u;
		const auto mode   = (target.attrib3 >> 14u) & 0x1fu;
		const bool wide = format == 0x0c;
		if ((!Is32BitFormat(format) && !wide) || width < 64 || height < 64 || written >= 40) {
			if (Verbose()) {
				Log("target {:#x}: {}x{} format {:#x} mode {:#x} info {:#x} (not dumped)", address, width, height,
				    format, mode, target.info);
			}
			continue;
		}
		std::vector<uint32_t> raw;
		if (!ReadSurface(address, width, height, mode, target.Meta(), target.MetaBits(), raw)) {
			Log("{}", g.error);
			g.error.clear();
			return;
		}
		std::vector<uint8_t> rgba;
		if (wide) {
			// Four 16-bit floats: read a channel at a time as 32-bit floats and tone mapped for viewing.
			rgba.assign(raw.size() * 4u, 0xffu);
			for (uint32_t channel = 0; channel < 3; ++channel) {
				if (!ReadSurface(address, width, height, mode | (0x47u << 8u) | ((4u + channel) << 20u), target.Meta(),
				                 target.MetaBits(), raw)) {
					Log("{}", g.error);
					g.error.clear();
					return;
				}
				for (size_t i = 0; i < raw.size(); ++i) {
					float value = 0;
					std::memcpy(&value, &raw[i], sizeof(value));
					value                  = value > 0 ? value / (1.0f + value) : 0.0f;
					rgba[i * 4u + channel] = static_cast<uint8_t>(std::sqrt(value) * 255.0f);
				}
			}
		} else {
			ConvertRows(raw, format, (target.info >> 11u) & 3u, rgba);
		}
		const auto nonzero = std::ranges::count_if(raw, [](uint32_t value) { return value != 0; });
		const auto path    = fmt::format("{}/target-{:05}{}-{:x}-{}x{}-f{:x}-m{:x}.ppm", g.dump_dir, g.frames, stage,
		                                 address, width, height, format, mode);
		WritePpm(path, rgba.data(), width, height, 2);
		Log("target {:#x}: {}x{} format {:#x} mode {:#x} info {:#x} meta {:#x}, {} of {} elements nonzero -> {}", address,
		    width, height, format, mode, target.info, target.Meta(), nonzero, raw.size(), path);
		++written;
		// KYTY_NEO_DIRECT_DUMP_TARGETS=raw: the same memory read without its compression metadata as
		// well, to tell a surface that is empty from one whose metadata is read wrongly.
		static const bool both = [] {
			const char* text = std::getenv("KYTY_NEO_DIRECT_DUMP_TARGETS");
			return text != nullptr && std::string_view(text) == "raw";
		}();
		if (both && target.Meta() != 0) {
			if (!ReadSurface(address, width, height, mode, 0, 0, raw)) {
				Log("{}", g.error);
				g.error.clear();
				return;
			}
			ConvertRows(raw, format, (target.info >> 11u) & 3u, rgba);
			WritePpm(fmt::format("{}/target-{:05}-{:x}-{}x{}-f{:x}-m{:x}-raw.ppm", g.dump_dir, g.frames, address, width,
			                     height, format, mode),
			         rgba.data(), width, height, 2);
			Log("target {:#x} without metadata: {} of {} elements nonzero", address,
			    std::ranges::count_if(raw, [](uint32_t value) { return value != 0; }), raw.size());
		}
	}
}

// KYTY_NEO_DIRECT_PEEK=<address>:<bytes>: writes that guest memory to the dump directory at every
// 16th flip, to look at what a surface's neighbours hold.
void PeekMemory() {
	static const std::pair<uint64_t, uint64_t> range = [] {
		std::pair<uint64_t, uint64_t> out {};
		if (const char* text = std::getenv("KYTY_NEO_DIRECT_PEEK")) {
			char* end = nullptr;
			out.first = std::strtoull(text, &end, 0);
			if (end != nullptr && *end == ':') {
				out.second = std::strtoull(end + 1, nullptr, 0);
			}
		}
		return out;
	}();
	if (range.second == 0 || g.dump_dir.empty() || g.frames % 16u != 0) {
		return;
	}
	std::vector<uint8_t> bytes(range.second);
	if (!LibKernel::Memory::TryCopyGuestMemory(range.first, bytes.data(), bytes.size())) {
		return;
	}
	if (FILE* file = std::fopen(fmt::format("{}/peek-{:05}-{:x}.bin", g.dump_dir, g.frames, range.first).c_str(), "wb")) {
		std::fwrite(bytes.data(), 1, bytes.size(), file);
		std::fclose(file);
	}
}

bool DoFlip(const NeoQueue::Flip& flip) {
	if (!Driving()) {
		Flush("a flip");
	}
	const auto info = VideoOut::VideoOutDescribeNeoBuffer(flip.handle, flip.index);
	if (!info) {
		g.error = fmt::format("flip names VideoOut handle {} buffer {}, which is not registered", flip.handle,
		                      flip.index);
		return false;
	}
	SnapMemory();
	++g.frames;
	std::vector<uint8_t> rgba(size_t {info->width} * info->height * 4u);
	uint64_t             nonzero = 0;
	std::string          source  = "dry run";
	if (Driving()) {
		// KYTY_NEO_DIRECT_DUMP_EVERY=<n> keeps the targets of every n-th frame only.
		static const uint64_t every = [] {
			const char* text = std::getenv("KYTY_NEO_DIRECT_DUMP_EVERY");
			return std::max<uint64_t>(text != nullptr ? std::strtoull(text, nullptr, 0) : 1, 1);
		}();
		if (!g.dump_dir.empty() && g.dump_targets && g.frames % every == 0) {
			DumpTargets();
		}
		const auto target = g.targets.find(info->address);
		uint32_t   mode   = info->tiling_mode == 0 ? 0x1bu : 0u;
		uint32_t   format = Color2_10_10_10;
		uint32_t   swap   = 0;
		uint64_t   meta      = 0;
		uint32_t   meta_bits = 0;
		if (target != g.targets.end()) {
			meta      = target->second.Meta();
			meta_bits = target->second.MetaBits();
			mode   = (target->second.attrib3 >> 14u) & 0x1fu;
			format = (target->second.info >> 2u) & 0x1fu;
			swap   = (target->second.info >> 11u) & 3u;
			source = fmt::format("drawn target, format {:#x}, mode {:#x}, last drawn in frame {}", format, mode,
			                     target->second.frame);
		} else {
			source = fmt::format("no draw named it as a target; assuming format {:#x}, mode {:#x}", format, mode);
		}
		std::vector<uint32_t> raw;
		if (!ReadSurface(info->address, info->width, info->height, mode, meta, meta_bits, raw)) {
			return false;
		}
		nonzero = static_cast<uint64_t>(std::ranges::count_if(raw, [](uint32_t value) { return value != 0; }));
		ConvertRows(raw, Is32BitFormat(format) ? format : Color8_8_8_8, swap, rgba);
		if (nonzero == 0 && Verbose()) {
			// Tells a target nothing was drawn into from one that was read back wrongly.
			std::vector<uint32_t> memory(size_t {info->width} * info->height);
			if (LibKernel::Memory::TryCopyGuestMemory(info->address, memory.data(), memory.size() * sizeof(uint32_t))) {
				source += fmt::format("; {} nonzero words in its memory",
				                      std::ranges::count_if(memory, [](uint32_t value) { return value != 0; }));
			} else {
				source += "; its memory is not readable";
			}
		}
		if (!g.dump_dir.empty()) {
			WritePpm(fmt::format("{}/flip-latest.ppm", g.dump_dir), rgba.data(), info->width, info->height, 2);
			// KYTY_NEO_DIRECT_FLIP_EVERY=<n>: how often a flip is kept, every 20th unless given.
			static const uint64_t every = [] {
				const char* text = std::getenv("KYTY_NEO_DIRECT_FLIP_EVERY");
				return std::max<uint64_t>(1, text != nullptr ? std::strtoull(text, nullptr, 0) : 20);
			}();
			if (g.frames % every == 1u % every) {
				WritePpm(fmt::format("{}/flip-{:05}.ppm", g.dump_dir, g.frames), rgba.data(), info->width,
				         info->height, 4);
			}
		}
	}
	const auto status = VideoOut::VideoOutSubmitNeoDirectFrame(flip.handle, flip.index, flip.mode, flip.argument,
	                                                           std::move(rgba));
	if (status != OK) {
		g.error = fmt::format("VideoOut rejected the frame ({:#010x})", static_cast<uint32_t>(status));
		return false;
	}
	g.flip = NeoQueue::WaitForFlip {flip.label, flip.index};
	PeekMemory();

	NeoDirectStats stats {};
	if (Driving()) {
		neo_direct_stats(g.direct, &stats);
	}
	const auto now  = Clock::now();
	const auto& c   = g.census;
	const auto& p   = g.frame_census;
	Log("frame {}: buffer {:#x} {}x{} ({}); {} of {} pixels nonzero; {} draws, {} indirect, {} indexed indirect, "
	    "{} dispatches, {} indirect dispatches, {} skipped, {} flushes, {} releases, {} CPU writes, "
	    "{} submissions, {} ACE, {} counter dumps; GPU {:.1f} ms in {} submits, {} programs, memory {}+{} MiB; {:.1f} ms since the last "
	    "frame",
	    g.frames, info->address, info->width, info->height, source, nonzero, uint64_t {info->width} * info->height,
	    c.draws - p.draws, c.indirect_draws - p.indirect_draws, c.indexed_indirect - p.indexed_indirect,
	    c.dispatches - p.dispatches, c.indirect_dispatch - p.indirect_dispatch, c.skipped - p.skipped,
	    c.flushes - p.flushes, c.releases - p.releases, c.cpu_writes - p.cpu_writes, c.submissions - p.submissions,
	    c.ace - p.ace, c.counter_dumps - p.counter_dumps, static_cast<double>(stats.gpu_ns - g.frame_stats.gpu_ns) / 1e6,
	    stats.submits - g.frame_stats.submits, stats.lowered, stats.backing_bytes >> 20u, stats.guest_bytes >> 20u,
	    std::chrono::duration<double, std::milli>(now - g.frame_start).count());
	if (g.frames % 64u == 0) {
		std::string reasons;
		for (const auto& [why, count]: g.flush_reasons) {
			reasons += fmt::format("{}{} for {}", reasons.empty() ? "" : ", ", count, why);
		}
		Log("frame {}: flushed {}", g.frames, reasons);
	}
	g.flush_reasons.clear();
	g.frame_census = g.census;
	g.frame_stats  = stats;
	g.frame_start  = now;
	return true;
}

// A value the guest CPU or a later packet reads. Writes that are recorded and not yet run are seen
// in command order, as the command processor would see them.
bool LoadOrdered(uint64_t address, uint32_t bytes, uint64_t& value) {
	value = 0;
	for (uint32_t offset = 0; offset < bytes; offset += sizeof(uint32_t)) {
		uint32_t   word  = 0;
		const auto found = g.overlay.find(address + offset);
		if (found != g.overlay.end()) {
			word = found->second;
		} else if (!LibKernel::Memory::TryLoadGuestMemoryWord(address + offset, &word, sizeof(word))) {
			return false;
		}
		value |= uint64_t {word} << (offset * 8u);
	}
	return true;
}

void Interrupt(uint32_t event, uint32_t context) {
	if (Driving() && g.pending) {
		g.interrupts.emplace_back(event, context);
		return;
	}
	if (!AgcDriver::TriggerNeoGraphicsEop(event, context)) {
		ReportOnce(fmt::format("the guest takes no interrupt for event {:#x} context {:#x}", event, context));
	}
}

int DisplayIndex(uint32_t field) {
	const auto value = static_cast<int>(field & 0x1fu);
	return value >= 16 ? value - 32 : value;
}

uint64_t Address(uint32_t low, uint32_t high) {
	return low | (uint64_t {high} << 32u);
}

// Executes one guest command stream packet by packet, in order, as the command processor would.
class Interpreter {
public:
	enum class Outcome { Done, Blocked };

	Interpreter(bool compute, uint32_t queue, uint64_t address, std::vector<uint32_t> commands)
	    : m_compute(compute),
	      m_describe(fmt::format("{} queue {:#x}, {} DWORDs at {:#x}", compute ? "compute" : "graphics", queue,
	                             commands.size(), address)) {
		if (compute) {
			auto& state = g_compute[queue];
			if (!state) {
				state = std::make_unique<QueueState>();
			}
			m_state = state.get();
		} else {
			m_state = &g_graphics;
		}
		m_stack.push_back({address, std::move(commands), 0});
	}

	[[nodiscard]] const std::string& Describe() const { return m_describe; }

	Outcome Step() {
		for (;;) {
			if (!ResolveWait()) {
				return Outcome::Blocked;
			}
			if (m_stack.empty()) {
				return Outcome::Done;
			}
			if (m_stack.back().offset >= m_stack.back().words.size()) {
				m_stack.pop_back();
				continue;
			}
			Execute();
		}
	}

	[[nodiscard]] std::string DescribeWait() const {
		if (const auto* wait = std::get_if<MemoryWait>(&m_wait)) {
			uint64_t value = 0;
			(void)LoadOrdered(wait->address, wait->bytes, value);
			return fmt::format("{:#x} & {:#x} (function {}) {:#x}, now {:#x}", wait->address, wait->mask,
			                   wait->function, wait->reference, value);
		}
		if (const auto* wait = std::get_if<FlipWait>(&m_wait)) {
			return fmt::format("the flip of buffer {} (label {:#x})", wait->index, wait->label);
		}
		if (const auto* wait = std::get_if<RewindWait>(&m_wait)) {
			return fmt::format("the REWIND control word at {:#x}", wait->control);
		}
		return "nothing";
	}

private:
	struct Frame {
		uint64_t              base;
		std::vector<uint32_t> words;
		size_t                offset;
	};
	struct MemoryWait {
		uint64_t address;
		uint64_t reference;
		uint64_t mask;
		uint32_t bytes;
		uint32_t function;
	};
	struct FlipWait {
		uint64_t label;
		int      index;
	};
	struct RewindWait {
		uint64_t control;
	};

	static bool Compare(uint32_t function, uint64_t value, uint64_t reference) {
		switch (function) {
			case 1: return value < reference;
			case 2: return value <= reference;
			case 3: return value == reference;
			case 4: return value != reference;
			case 5: return value >= reference;
			case 6: return value > reference;
			default: return true;
		}
	}

	bool ResolveWait() {
		if (const auto* wait = std::get_if<MemoryWait>(&m_wait)) {
			for (int attempt = 0; attempt < 2; ++attempt) {
				uint64_t value = 0;
				if (!LoadOrdered(wait->address, wait->bytes, value)) {
					ReportOnce(fmt::format("{} waits on unmapped memory at {:#x}; the wait is skipped", m_describe,
					                       wait->address));
					break;
				}
				if (Compare(wait->function, value & wait->mask, wait->reference)) {
					break;
				}
				static const bool patient = std::getenv("KYTY_NEO_DIRECT_EAGER_WAITS") == nullptr;
				if (attempt == 1 || !g.pending || patient) {
					// Another queue usually writes the value; if none does within the grace period,
					// the owner of this queue runs the recorded work, which may be what writes it.
					return false;
				}
				Flush("a blocked wait");
			}
			m_wait = {};
		} else if (const auto* flip = std::get_if<FlipWait>(&m_wait)) {
			if (VideoOut::VideoOutCheckNeoLabel(flip->label, flip->index) == VideoOut::NeoLabelStatus::Pending) {
				return false;
			}
			m_wait = {};
		} else if (const auto* rewind = std::get_if<RewindWait>(&m_wait)) {
			uint32_t control = 0;
			if (!LibKernel::Memory::TryLoadGuestMemoryWord(rewind->control, &control, sizeof(control))) {
				StopNeoGuest(fmt::format("{} lost the REWIND control word at {:#x}", m_describe, rewind->control));
			}
			if ((control & 0x80000000u) == 0) {
				return false;
			}
			// The ready bit publishes what follows, so it is read afresh.
			auto& frame = m_stack.back();
			if (!LibKernel::Memory::TryCopyGuestMemory(frame.base, frame.words.data(),
			                                           frame.words.size() * sizeof(uint32_t))) {
				StopNeoGuest(fmt::format("{} lost its commands at {:#x} after a REWIND", m_describe, frame.base));
			}
			m_wait = {};
		}
		return true;
	}

	// The guest's context state operations: 0 clears the context registers, 1 sets them aside,
	// 2 puts the set-aside ones back, 3 sets them aside and clears. A pass that needs unusual
	// state (a depth expand, say) brackets itself with these instead of writing the registers back.
	void ContextState(uint32_t operation) {
		auto& state = *m_state;
		if (operation > 3u) {
			ReportOnce(fmt::format("context state operation {} is unknown and is skipped", operation));
			return;
		}
		if (operation == 1u || operation == 3u) {
			state.saved_context.push_back(state.context);
		}
		if (operation == 1u) {
			return;
		}
		if (operation == 2u) {
			if (state.saved_context.empty()) {
				ReportOnce("a context state pop without a push is skipped");
				return;
			}
			state.context = std::move(state.saved_context.back());
			state.saved_context.pop_back();
		} else {
			state.context.Clear();
		}
		if (!Driving()) {
			return;
		}
		std::vector<uint32_t> offsets;
		std::vector<uint32_t> values;
		state.context.Present(offsets, values);
		std::array<char, 512> error {};
		Check(neo_direct_reset_context(g.direct, offsets.data(), values.data(), offsets.size(), error.data(),
		                               error.size()),
		      error, "context state");
	}

	void Registers(uint32_t bank, uint32_t start, std::span<const uint32_t> values) {
		auto& state = *m_state;
		if (bank == BankContext) {
			size_t run = 0;
			for (size_t index = 0; index <= values.size(); ++index) {
				const auto offset = start + static_cast<uint32_t>(index);
				const bool pass   = index < values.size() && offset < Pm4::CX_NUM && offset != Pm4::CX_NOP;
				if (pass) {
					state.context.Set(offset, values[index]);
					continue;
				}
				NativeSet(BankContext, start + static_cast<uint32_t>(run), values.subspan(run, index - run));
				run = index + 1;
			}
			return;
		}
		if (bank == BankShader) {
			size_t run = 0;
			for (size_t index = 0; index <= values.size(); ++index) {
				const auto offset = start + static_cast<uint32_t>(index);
				bool       pass   = false;
				if (index < values.size() && offset < Pm4::SH_NUM) {
					state.shader.Set(offset, values[index]);
					pass = IsPassedShaderRegister(offset) && !IsDeferredShaderRegister(offset);
					if (!pass && offset < 0x200u && !IsDeferredShaderRegister(offset) && offset != Pm4::SH_NOP) {
						ReportOnce(fmt::format("SH register {:#x} is this GPU's own and is not passed through",
						                       offset));
					}
				}
				if (pass) {
					continue;
				}
				NativeSet(BankShader, start + static_cast<uint32_t>(run), values.subspan(run, index - run));
				run = index + 1;
			}
			return;
		}
		for (size_t index = 0; index < values.size(); ++index) {
			Uconfig(start + static_cast<uint32_t>(index), values[index]);
		}
	}

	void Uconfig(uint32_t offset, uint32_t value) {
		if (offset >= Pm4::UC_NUM || offset == Pm4::UC_NOP) {
			return;
		}
		m_state->uconfig.Set(offset, value);
		if (offset == Pm4::VGT_PRIMITIVE_TYPE || offset == Pm4::VGT_INDEX_TYPE) {
			// The host takes these two only in their indexed form.
			const uint32_t index = offset == Pm4::VGT_PRIMITIVE_TYPE ? 1u : 2u;
			const std::array packet {KYTY_PM4(3, Pm4::IT_SET_UCONFIG_REG_INDEX, 0u), offset | (index << 28u), value};
			NativePacket(packet, 2, (Pm4::IT_SET_UCONFIG_REG_INDEX << 16u) | offset);
			return;
		}
		if (offset >= 0x240u && offset < 0x280u) {
			NativeSet(BankUconfig, offset, std::array {value});
			return;
		}
		ReportOnce(fmt::format("uconfig register {:#x} is not passed through", offset));
	}

	void RegisterTable(uint32_t bank, std::span<const uint32_t> body) {
		if (body.size() != 4 || body[3] == 0 || body[3] > 0x3fffu) {
			return;
		}
		const auto            address = Address(body[0] & ~3u, body[1]);
		std::vector<uint32_t> words(size_t {body[3]} * 2u);
		if (!LibKernel::Memory::TryCopyGuestMemory(address, words.data(), words.size() * sizeof(uint32_t))) {
			ReportOnce(fmt::format("{} names an unreadable register table at {:#x}", m_describe, address));
			return;
		}
		for (size_t index = 0; index < words.size(); index += 2) {
			const auto encoded = words[index];
			if (encoded == 0xffffffffu) {
				continue;
			}
			Registers(bank, bank == BankShader ? encoded : encoded & ~0x70000000u, std::span(&words[index + 1], 1));
		}
	}

	void TraceDraw(const QueueState& state, std::span<const uint32_t> packet, bool bound) {
		const auto& cx   = state.context;
		auto        line = fmt::format("{}{} |", g.last_op, bound ? "" : " (skipped)");
		for (const auto& program: state.bound) {
			line += program.valid ? fmt::format(" {:016x}", program.hash) : std::string(" -");
		}
		line += " | words";
		for (size_t index = 1; index < packet.size() && index < 7; ++index) {
			line += fmt::format(" {:#x}", packet[index]);
		}
		const auto mask = cx.Or(Pm4::CB_TARGET_MASK);
		line += fmt::format(" | cb mask {:#x}/{:#x} ctl {:#x}", mask, cx.Or(Pm4::CB_SHADER_MASK),
		                    cx.Or(Pm4::CB_COLOR_CONTROL));
		for (uint32_t slot = 0; slot < 8; ++slot) {
			if (((mask >> (slot * 4u)) & 0xfu) != 0) {
				line += fmt::format(" {}:{:#x}", slot,
				                    (uint64_t {cx.Or(Pm4::CB_COLOR0_BASE + slot * 15u)} << 8u) |
				                        (uint64_t {cx.Or(Pm4::CB_COLOR0_BASE_EXT + slot) & 0xffu} << 40u));
			}
		}
		line += fmt::format(
		    " | db z {:#x} info {:#x} stencil {:#x} htile {:#x} depth {:#x} render {:#x} override {:#x} shader {:#x} "
		    "stencil {:#x} ref {:#x} size {:#x}",
		    (uint64_t {cx.Or(Pm4::DB_Z_WRITE_BASE)} << 8u) | (uint64_t {cx.Or(Pm4::DB_Z_WRITE_BASE_HI) & 0xffu} << 40u),
		    cx.Or(Pm4::DB_Z_INFO), cx.Or(Pm4::DB_STENCIL_INFO),
		    (uint64_t {cx.Or(Pm4::DB_HTILE_DATA_BASE)} << 8u) |
		        (uint64_t {cx.Or(Pm4::DB_HTILE_DATA_BASE_HI) & 0xffu} << 40u),
		    cx.Or(Pm4::DB_DEPTH_CONTROL), cx.Or(Pm4::DB_RENDER_CONTROL), cx.Or(Pm4::DB_RENDER_OVERRIDE),
		    cx.Or(Pm4::DB_SHADER_CONTROL), cx.Or(Pm4::DB_STENCIL_CONTROL), cx.Or(Pm4::DB_STENCILREFMASK),
		    cx.Or(Pm4::DB_DEPTH_SIZE_XY));
		line += fmt::format(" | vp {:#x} {:#x} su {:#x}", cx.Or(Pm4::PA_CL_VPORT_XSCALE),
		                    cx.Or(Pm4::PA_CL_VPORT_YSCALE), cx.Or(Pm4::PA_SU_SC_MODE_CNTL));
		// What tells one object's draw from another's: the user data of the pixel and geometry
		// stages, and the arguments of an indirect draw as the guest memory holds them now.
		for (const auto low: {uint32_t {Pm4::SPI_SHADER_PGM_LO_PS}, uint32_t {Pm4::SPI_SHADER_PGM_LO_GS}}) {
			line += fmt::format(" | ud {:#x}", low);
			for (uint32_t slot = 0; slot < 16; ++slot) {
				line += fmt::format(" {:x}", state.shader.Or(low + 4u + slot));
			}
		}
		const auto opcode = (packet[0] >> 8u) & 0xffu;
		if ((opcode == Pm4::IT_DRAW_INDIRECT || opcode == Pm4::IT_DRAW_INDEX_INDIRECT) && packet.size() > 1) {
			std::array<uint32_t, 5> args {};
			const auto              address = state.draw_base + packet[1];
			line += fmt::format(" | args {:#x}", address);
			if (LibKernel::Memory::TryCopyGuestMemory(address, args.data(), sizeof(args))) {
				for (const auto word: args) {
					line += fmt::format(" {:x}", word);
				}
			}
		}
		Trace(line);
		TraceTables(state.shader, Pm4::SPI_SHADER_PGM_LO_GS + 4u, 16);
	}

	void Draw(std::span<const uint32_t> packet) {
		auto& state = *m_state;
		TrackTargets(state.context);
		if (g.describe) {
			g.last_op = fmt::format("draw {:#010x} at {:#x}+{:#x} prim {:#x} stages {:#x}", packet[0],
			                        m_stack.back().base, m_stack.back().offset,
			                        state.uconfig.Or(Pm4::VGT_PRIMITIVE_TYPE),
			                        state.context.Or(Pm4::VGT_SHADER_STAGES_EN));
		}
		const bool bound = BindPrograms(state);
		DumpState(state, packet);
		if (g.log_ops) {
			Log("{}{}", g.last_op, bound ? "" : " (skipped)");
		}
		if (g.describe && bound) {
			Record(g.last_op);
		}
		if (Tracing()) {
			TraceDraw(state, packet, bound);
			for (const auto& program: state.bound) {
				if (program.valid) {
					DumpTraced(Program(program.address));
				}
			}
		}
		if (!bound) {
			++g.census.skipped;
			return;
		}
		uint64_t key = 0;
		for (const auto& program: state.bound) {
			key = key * 0x9e3779b97f4a7c15ull + program.hash;
		}
		const bool prove = ProveBefore(key);
		if (prove) {
			for (const auto& bound_program: state.bound) {
				if (const auto* program = bound_program.valid ? Program(bound_program.address) : nullptr) {
					DumpProgram(*program);
				}
			}
			Log("on trial: {}", g.last_op);
		}
		NativePacket(packet, 1);
		AfterLaunch(prove);
	}

	void Release(std::span<const uint32_t> body) {
		if (body.size() < 7) {
			return;
		}
		++g.census.releases;
		const auto selector  = (body[1] >> 24u) & 7u;
		const auto data_code = body[1] >> 29u;
		const auto address   = Address(body[2], body[3]);
		// Everything earlier completes on the GPU before the label or the interrupt.
		if (Driving() && g.pending) {
			Record("barrier");
			neo_direct_barrier(g.direct);
		}
		if (address != 0 && selector != 1u && selector != 4u) {
			if (data_code == 1u) {
				StoreWords(address, std::array {body[4]});
			} else if (data_code == 2u) {
				StoreWords(address, std::array {body[4], body[5]});
			} else if (data_code == 3u) {
				const auto clock = Sync::ReadReferenceClock();
				StoreWords(address, std::array {static_cast<uint32_t>(clock), static_cast<uint32_t>(clock >> 32u)});
			}
		}
		if (selector != 0u && selector != 3u) {
			Interrupt(m_compute ? 0x20u : 0u, body[6]);
		}
	}

	// PIXEL_PIPE_STAT_DUMP: the depth blocks write their counters of passed samples to memory, which
	// is how the guest asks whether something it drew is visible (it dumps before and after and its
	// CPU subtracts). A PS5 result has a counter for each of 16 depth blocks, bit 63 marking one as
	// written. This GPU has fewer blocks and names the event ZPASS_DONE, so the blocks it lacks are
	// given a written count of zero first and the hardware then overwrites its own.
	void CounterDump(uint32_t index, uint64_t address) {
		++g.census.counter_dumps;
		if (address == 0 || (address & 7u) != 0) {
			return;
		}
		if (!Driving()) {
			// A dry run has no depth blocks: every dump counts one more passed sample than the one
			// before, so whatever the guest tests reads as visible.
			static uint64_t passed = 0;
			++passed;
			for (uint64_t block = 0; block < 16; ++block) {
				const uint64_t value = (uint64_t {1} << 63u) | passed;
				LibKernel::Memory::TryCopyToGuestMemory(address + block * 16u, &value, sizeof(value));
			}
			return;
		}
		static bool told = false;
		if (!told && m_state != nullptr) {
			told = true;
			Log("the guest dumps depth sample counters (first at {:#x}, index {}, DB_COUNT_CONTROL {:#x})", address,
			    index, m_state->context.Or(Pm4::DB_COUNT_CONTROL));
		}
		for (uint64_t block = 0; block < 16; ++block) {
			StoreWords(address + block * 16u, std::array {0u, 0x80000000u});
		}
		NativePacket(std::array {0xc0024600u, 0x15u | (index << 8u), static_cast<uint32_t>(address),
		                         static_cast<uint32_t>(address >> 32u)},
		             3);
	}

	void StoreWords(uint64_t address, std::span<const uint32_t> words) {
		if (Driving() && g.pending && (address & 3u) == 0) {
			std::array<char, 512> error {};
			if (g.describe) {
				Record(fmt::format("write {} words at {:#x}, first {:#x}", words.size(), address, words[0]));
			}
			Check(neo_direct_write(g.direct, address, words.data(), words.size(), error.data(), error.size()), error,
			      "ordered write");
			for (size_t index = 0; index < words.size(); ++index) {
				g.overlay[address + index * sizeof(uint32_t)] = words[index];
			}
			return;
		}
		Flush("an unaligned write");
		if (!LibKernel::Memory::TryCopyToGuestMemory(address, words.data(), words.size_bytes())) {
			ReportOnce(fmt::format("{} writes to unmapped memory at {:#x}", m_describe, address));
		}
	}

	void Copy(uint64_t source, uint64_t target, uint64_t bytes) {
		++g.census.cpu_writes;
		if (Driving() && g.pending) {
			std::array<char, 512> error {};
			if (g.describe) {
				Record(fmt::format("copy {} bytes from {:#x} to {:#x}", bytes, source, target));
			}
			Check(neo_direct_copy(g.direct, source, target, bytes, error.data(), error.size()), error, "ordered copy");
			return;
		}
		std::vector<uint8_t> data(bytes);
		if (!LibKernel::Memory::TryCopyGuestMemory(source, data.data(), data.size()) ||
		    !LibKernel::Memory::TryCopyToGuestMemory(target, data.data(), data.size())) {
			ReportOnce(fmt::format("{} copies {} bytes from {:#x} to {:#x} outside mapped memory", m_describe, bytes,
			                       source, target));
		}
	}

	// A tag written to SQ_THREAD_TRACE_USERDATA_2. Returns the DWORDs its block occupies.
	size_t Tagged(std::span<const uint32_t> words, size_t size) {
		const auto tag = words[2];
		if (m_compute) {
			return size;
		}
		switch (tag & 0xff000000u) {
			case Pm4::USERDATA_TAG_FLIP: {
				if (words.size() < Pm4::FLIP_PACKET_DW) {
					break;
				}
				const NeoQueue::Flip flip {
				    {},
				    static_cast<int>(words[17]),
				    static_cast<int>(words[3]),
				    DisplayIndex(words[2] >> 3u),
				    static_cast<int>((words[2] >> 8u) & 0xfu),
				    static_cast<int64_t>(Address(words[8], words[9])),
				    Address(words[13], words[14]),
				};
				if (flip.index >= 0) {
					if (!DoFlip(flip)) {
						StopNeoGuest(fmt::format("{}: {}", m_describe, g.error));
					}
				} else {
					ReportOnce(fmt::format("{} flips to blank buffer index {}", m_describe, flip.index));
				}
				return Pm4::FLIP_PACKET_DW;
			}
			case Pm4::USERDATA_TAG_WAIT_FLIP_DONE: {
				if (words.size() < Pm4::WAIT_FLIP_DONE_PACKET_DW) {
					break;
				}
				const auto index = DisplayIndex(words[2]);
				if (index >= 0) {
					m_wait = FlipWait {Address(words[5], words[6]), index};
				}
				return Pm4::WAIT_FLIP_DONE_PACKET_DW;
			}
			case Pm4::USERDATA_TAG_RESET_QUEUE:
				// The companion packets that follow restore the instance count, index state and bases.
				m_state->context.Clear();
				m_state->saved_context.clear();
				m_state->shader.Clear();
				m_state->uconfig.Clear();
				m_state->compute_base = 0;
				m_state->bound        = {};
				if (Driving()) {
					neo_direct_reset_state(g.direct);
				}
				break;
			default: break;
		}
		return size;
	}

	void Execute() {
		const auto base   = m_stack.back().base;
		const auto start  = m_stack.back().offset;
		const auto words  = std::span<const uint32_t>(m_stack.back().words).subspan(start);
		const auto header = words[0];
		if (header == 0x80000000u) {
			++m_stack.back().offset;
			return;
		}
		const size_t size = (header >> 30u) == 3u ? Pm4::PacketSizeDw(header) : 0;
		if (size == 0 || size > words.size()) {
			ReportOnce(fmt::format("{}: {:#010x} at {:#x}+{:#x} is not a complete type 3 packet; the rest of this "
			                       "buffer is dropped",
			                       m_describe, header, base, start));
			m_stack.pop_back();
			return;
		}
		const auto body    = words.subspan(1, size - 1);
		const auto opcode  = (header >> 8u) & 0xffu;
		const auto flags   = header & 0xffu;
		size_t     advance = size;
		if (g.packets_left > 0 && opcode != Pm4::IT_DISPATCH_DIRECT) {
			--g.packets_left;
			++g.packets_total;
			std::string line = fmt::format("packets: {:#04x} flags {:#x} at {:#x}+{:#x}:", opcode, flags, base, start);
			for (size_t index = 0; index < std::min<size_t>(body.size(), 8); ++index) {
				line += fmt::format(" {:08x}", body[index]);
			}
			Log("{}", line);
		}
		switch (opcode) {
			case Pm4::IT_NOP:
				if (KYTY_PM4_R(header) == Pm4::R_CONTEXT_STATE && !body.empty()) {
					ContextState(body[0]);
				}
				break;
			case Pm4::IT_CONTEXT_CONTROL:
			case Pm4::IT_CLEAR_STATE: break;
			case Pm4::IT_SET_CONTEXT_REG:
				if (body.size() >= 2) {
					Registers(BankContext, body[0] & 0xffffu, body.subspan(1));
				}
				break;
			case Pm4::IT_SET_SH_REG:
			case 0x9b: // SET_SH_REG_INDEX
				if (body.size() >= 2) {
					Registers(BankShader, body[0] & 0xffffu, body.subspan(1));
				}
				break;
			case Pm4::IT_SET_UCONFIG_REG:
			case Pm4::IT_SET_UCONFIG_REG_INDEX:
				if (body.size() >= 2 && body[0] == Pm4::SQ_THREAD_TRACE_USERDATA_2 &&
				    opcode == Pm4::IT_SET_UCONFIG_REG) {
					advance = Tagged(words, size);
				} else if (body.size() >= 2) {
					Registers(BankUconfig, body[0] & 0xffffu, body.subspan(1));
				}
				break;
			case Pm4::IT_SET_CONTEXT_REG_INDIRECT: RegisterTable(BankContext, body); break;
			case Pm4::IT_SET_SH_REG_INDIRECT: RegisterTable(BankShader, body); break;
			case Pm4::IT_SET_UCONFIG_REG_INDIRECT: RegisterTable(BankUconfig, body); break;
			case Pm4::IT_NUM_INSTANCES:
			case Pm4::IT_INDEX_BASE:
			case Pm4::IT_INDEX_BUFFER_SIZE:
			case Pm4::IT_INDEX_TYPE: NativePacket(words.first(size), 2, opcode << 16u); break;
			case Pm4::IT_SET_BASE:
				if (body.size() == 3) {
					if ((flags & 2u) != 0 || m_compute) {
						m_state->compute_base = Address(body[1], body[2]);
					} else {
						m_state->draw_base = Address(body[1], body[2]);
						NativePacket(words.first(size), 2, (opcode << 16u) | (body[0] & 0xfu));
					}
				}
				break;
			case Pm4::IT_DRAW_INDIRECT:
			case Pm4::IT_DRAW_INDEX_INDIRECT:
			case Pm4::IT_DRAW_INDEX_2:
			case Pm4::IT_DRAW_INDIRECT_MULTI:
			case Pm4::IT_DRAW_INDEX_AUTO:
			case Pm4::IT_DRAW_INDEX_OFFSET_2:
			case Pm4::IT_DRAW_INDEX_INDIRECT_MULTI:
			case Pm4::IT_DRAW_INDEX_MULTI_INST:
				if (opcode == Pm4::IT_DRAW_INDIRECT || opcode == Pm4::IT_DRAW_INDIRECT_MULTI) {
					++g.census.indirect_draws;
				} else if (opcode == Pm4::IT_DRAW_INDEX_INDIRECT || opcode == Pm4::IT_DRAW_INDEX_INDIRECT_MULTI) {
					++g.census.indexed_indirect;
				} else {
					++g.census.draws;
				}
				Draw(words.first(size));
				break;
			case Pm4::IT_DISPATCH_DIRECT:
				if (body.size() == 4) {
					++g.census.dispatches;
					EmitDispatch(m_state->shader, false, {body[0], body[1], body[2]}, body[3], 0);
				}
				break;
			case Pm4::IT_DISPATCH_INDIRECT:
				++g.census.indirect_dispatch;
				if (body.size() == 3) {
					EmitDispatch(m_state->shader, true, {0, 0, 0}, body[2], Address(body[0], body[1]));
				} else if (body.size() == 2) {
					EmitDispatch(m_state->shader, true, {0, 0, 0}, body[1], m_state->compute_base + body[0]);
				}
				break;
			case Pm4::IT_EVENT_WRITE:
				if (!body.empty() && (body[0] & 0x3fu) == 0x39u && body.size() == 3) {
					CounterDump((body[0] >> 8u) & 7u, Address(body[1], body[2]));
					break;
				}
				[[fallthrough]];
			case Pm4::IT_ACQUIRE_MEM:
			case Pm4::IT_PFP_SYNC_ME:
			case Pm4::IT_SURFACE_SYNC:
				if (Driving() && g.pending) {
					Record("barrier");
					neo_direct_barrier(g.direct);
				}
				break;
			case Pm4::IT_RELEASE_MEM: Release(body); break;
			case Pm4::IT_WAIT_REG_MEM:
				if (body.size() == 6 && (body[0] & 0x10u) != 0) {
					m_wait = MemoryWait {Address(body[1], body[2]), body[3], body[4], sizeof(uint32_t), body[0] & 7u};
				}
				break;
			case Pm4::IT_WAIT_REG_MEM_64:
				if (body.size() == 8 && (body[0] & 0x10u) != 0) {
					m_wait = MemoryWait {Address(body[1], body[2]), Address(body[3], body[4]),
					                     Address(body[5], body[6]), sizeof(uint64_t), body[0] & 7u};
				}
				break;
			case Pm4::IT_COPY_DATA:
				if (body.size() == 5) {
					const auto source = body[0] & 0xfu;
					const auto target = (body[0] >> 8u) & 0xfu;
					const bool wide   = (body[0] & (1u << 16u)) != 0;
					const auto to     = Address(body[3], body[4]);
					if (target != 1u && target != 2u && target != 5u) {
						ReportOnce(fmt::format("COPY_DATA {:#010x} does not write memory and is skipped", body[0]));
					} else if (source == 9u) {
						const auto clock = Sync::ReadReferenceClock();
						++g.census.releases;
						StoreWords(to, std::array {static_cast<uint32_t>(clock), static_cast<uint32_t>(clock >> 32u)});
					} else if (source == 5u) {
						StoreWords(to, wide ? std::span<const uint32_t>(body.subspan(1, 2)) : body.subspan(1, 1));
					} else if (source == 1u || source == 2u) {
						Copy(Address(body[1], body[2]), to, wide ? 8 : 4);
					} else {
						ReportOnce(fmt::format("COPY_DATA {:#010x} has an unknown source and is skipped", body[0]));
					}
				}
				break;
			case Pm4::IT_WRITE_DATA:
				if (body.size() >= 4) {
					const auto target = (body[0] >> 8u) & 0xfu;
					if (target == 1u || target == 2u || target == 5u) {
						++g.census.cpu_writes;
						StoreWords(Address(body[1], body[2]), body.subspan(3));
					}
				}
				break;
			case Pm4::IT_DMA_DATA:
				if (body.size() == 6) {
					const auto source = (body[0] >> 29u) & 3u;
					const auto target = (body[0] >> 20u) & 3u;
					const auto bytes  = body[5] & 0x03ffffffu;
					const auto to     = Address(body[3], body[4]);
					if (bytes == 0 || (target != 0u && target != 3u)) {
						break;
					}
					if (source == 0u || source == 3u) {
						Copy(Address(body[1], body[2]), to, bytes);
					} else if (source == 2u && (bytes & 3u) == 0) {
						++g.census.cpu_writes;
						const std::vector<uint32_t> fill(bytes / sizeof(uint32_t), body[1]);
						StoreWords(to, fill);
					} else {
						ReportOnce(fmt::format("DMA_DATA {:#010x} has an unknown source and is skipped", body[0]));
					}
				}
				break;
			case Pm4::IT_COND_EXEC:
				if (body.size() == 4) {
					uint64_t value = 0;
					Flush("a conditional");
					if (LoadOrdered(Address(body[0], body[1]), sizeof(uint32_t), value) && value == 0) {
						advance += std::min<size_t>(body[3] & 0x3fffu, words.size() - size);
					}
				}
				break;
			case Pm4::IT_REWIND:
				// The control word directly follows the header in guest memory.
				m_wait = RewindWait {base + (start + 1u) * sizeof(uint32_t)};
				break;
			case Pm4::IT_INDIRECT_BUFFER: {
				m_stack.back().offset += size;
				if (body.size() != 3) {
					return;
				}
				const auto count = body[2] & 0xfffffu;
				if (count == 0) {
					return;
				}
				const auto            target = Address(body[0] & ~3u, body[1]);
				std::vector<uint32_t> called(count);
				if (!LibKernel::Memory::TryCopyGuestMemory(target, called.data(), called.size() * sizeof(uint32_t))) {
					ReportOnce(fmt::format("{} calls unreadable commands at {:#x}", m_describe, target));
					return;
				}
				if ((body[2] & (1u << 20u)) != 0) {
					// A chain replaces this buffer; only a call returns to it.
					m_stack.pop_back();
				} else if (m_stack.size() >= 16) {
					ReportOnce(fmt::format("{} nests command buffers too deeply at {:#x}", m_describe, target));
					return;
				}
				m_stack.push_back({target, std::move(called), 0});
				return;
			}
			default:
				ReportOnce(fmt::format("{} packet opcode {:#04x} (header {:#010x}) is not interpreted and is skipped",
				                       m_compute ? "compute" : "graphics", opcode, header));
				break;
		}
		m_stack.back().offset += advance;
	}

	bool                                                       m_compute;
	std::string                                                m_describe;
	QueueState*                                                m_state = nullptr;
	std::vector<Frame>                                         m_stack;
	std::variant<std::monostate, MemoryWait, FlipWait, RewindWait> m_wait;
};

// How long a queue stays blocked before the work recorded so far is run for the guest to see.
constexpr auto BlockedGrace = std::chrono::milliseconds(3);

class AceTask {
public:
	AceTask(uint32_t queue, uint64_t address, std::vector<uint32_t> commands)
	    : m_queue(queue), m_address(address), m_commands(std::move(commands)) {}

	bool Step(std::stop_token stop) {
		if (stop.stop_requested()) {
			return true;
		}
		EnsureOpen();
		if (!m_interpreter) {
			++g.census.ace;
			g.programs.clear();
			m_interpreter.emplace(true, m_queue, m_address, std::move(m_commands));
			m_blocked_since = Clock::now();
		}
		if (m_interpreter->Step() == Interpreter::Outcome::Blocked) {
			const auto waited = Clock::now() - m_blocked_since;
			if (g.pending && waited > BlockedGrace) {
				// The guest may be holding this queue until recorded work reaches it.
				Flush("a blocked queue");
			}
			if (!m_noticed && waited > std::chrono::seconds(10)) {
				m_noticed = true;
				Log("{} has been blocked for 10 s on {}", m_interpreter->Describe(), m_interpreter->DescribeWait());
			}
			return false;
		}
		if (!g.in_graphics) {
			// No graphics submission is running whose end would complete this work.
			Flush("the end of a compute submission");
		}
		return true;
	}

private:
	uint32_t                   m_queue;
	uint64_t                   m_address;
	std::vector<uint32_t>      m_commands;
	std::optional<Interpreter> m_interpreter;
	Clock::time_point          m_blocked_since {};
	bool                       m_noticed = false;
};

} // namespace

Mode GetMode() {
	static const Mode mode = [] {
		// The guest's own commands and shaders drive the GPU unless the run asks for the older
		// planner (KYTY_NEO_DIRECT=0), which only knows the draws it was taught.
		const char*            value = std::getenv("KYTY_NEO_DIRECT");
		const std::string_view text  = value != nullptr ? value : "";
		if (text == "0" || text == "off") {
			return Mode::Off;
		}
		return text == "dry" ? Mode::Dry : Mode::Gpu;
	}();
	return mode;
}

void SubmitGraphics(std::stop_token stop, const QueuedGraphics& submitted, NeoEngineQueue& engine) {
	EnsureOpen();
	// A frame can take this path longer than the game lets its render thread go quiet.
	const Common::HostStall::Scope busy(Common::HostStall::g_gpu_busy);
	const Activity                 activity("running a graphics submission");
	++g.census.submissions;
	g.programs.clear();
	std::vector<uint32_t> commands(submitted.dword_count);
	if (!LibKernel::Memory::TryCopyGuestMemory(submitted.guest_address, commands.data(),
	                                           commands.size() * sizeof(uint32_t))) {
		StopNeoGuest(fmt::format("graphics queue {:#x}, {} DWORDs at {:#x} could not be read from committed guest "
		                         "memory",
		                         submitted.queue, submitted.dword_count, submitted.guest_address));
	}
	g.flip.reset();
	g.in_graphics = true;
	Interpreter interpreter(false, submitted.queue, submitted.guest_address, std::move(commands));
	auto        blocked_since = Clock::now();
	bool        blocked       = false;
	bool        noticed       = false;
	while (!stop.stop_requested()) {
		g_activity = "running a graphics submission";
		if (interpreter.Step() == Interpreter::Outcome::Done) {
			break;
		}
		g_activity = "holding a graphics submission that the guest has blocked";
		const auto now = Clock::now();
		if (!blocked) {
			++g_progress;
			blocked       = true;
			noticed       = false;
			blocked_since = now;
		}
		if (g.pending && now - blocked_since > BlockedGrace) {
			// The guest may be holding this queue (a REWIND it has not published, a flip it has not
			// seen) until labels and interrupts of recorded work reach it.
			Flush("a blocked queue");
		}
		if (!noticed && now - blocked_since > std::chrono::seconds(10)) {
			noticed = true;
			Log("{} has been blocked for 10 s on {}", interpreter.Describe(), interpreter.DescribeWait());
		}
		if (engine.PumpCompute(stop)) {
			blocked = false;
		} else {
			std::this_thread::sleep_for(std::chrono::microseconds(200));
		}
	}
	g.in_graphics = false;
	if (stop.stop_requested()) {
		return;
	}
	// Later CPU work may reuse the memory these commands name.
	Flush("the end of a submission");
	if (g.flip) {
		const auto flip     = *g.flip;
		const auto deadline = Clock::now() + std::chrono::seconds(10);
		while (!stop.stop_requested()) {
			const auto status = VideoOut::VideoOutCheckNeoLabel(flip.label, flip.index);
			if (status == VideoOut::NeoLabelStatus::Complete) {
				break;
			}
			if (status != VideoOut::NeoLabelStatus::Pending || Clock::now() >= deadline) {
				Log("{} could not confirm the vblank handoff of buffer {}", interpreter.Describe(), flip.index);
				break;
			}
			if (!engine.PumpCompute(stop)) {
				std::this_thread::sleep_for(std::chrono::microseconds(200));
			}
		}
	}
}

NeoEngineQueue::SubmitResult SubmitCompute(NeoEngineQueue& engine, uint32_t queue, uint64_t address,
                                           std::vector<uint32_t> commands) {
	auto task = std::make_shared<AceTask>(queue, address, std::move(commands));
	return engine.SubmitCompute(
	    [task = std::move(task)](std::stop_token stop, std::span<const NeoQueue::SnapshotRange>) {
		    return task->Step(stop);
	    });
}

void Shutdown() {
	if (g.direct != nullptr) {
		neo_direct_close(g.direct);
		g.direct = nullptr;
	}
}

} // namespace Libs::Graphics::NeoDirectDrive

#else

namespace Libs::Graphics::NeoDirectDrive {

Mode GetMode() {
	return Mode::Off;
}

void SubmitGraphics(std::stop_token, const QueuedGraphics&, NeoEngineQueue&) {}

NeoEngineQueue::SubmitResult SubmitCompute(NeoEngineQueue&, uint32_t, uint64_t, std::vector<uint32_t>) {
	return NeoEngineQueue::SubmitResult::Stopped;
}

void Shutdown() {}

} // namespace Libs::Graphics::NeoDirectDrive

#endif
