#include "kernel/ioTrace.h"

#include "common/stringUtils.h"
#include "kernel/fileSystem.h"
#include "loader/systemContent.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

#define XXH_INLINE_ALL
#include <xxhash.h>

namespace Libs::LibKernel::IoTrace {

namespace {

constexpr size_t   MaxPending       = size_t {1} << 18; // ~22 MB of records between flushes.
constexpr auto     FlushInterval    = std::chrono::milliseconds(500);
constexpr uint64_t StatsIntervalNs  = 5'000'000'000ull;
constexpr int      TraceVersion     = 1;

const char* PathName(ReadPath path) {
	switch (path) {
		case ReadPath::Read: return "read";
		case ReadPath::Pread: return "pread";
		case ReadPath::Preadv: return "preadv";
		case ReadPath::AprRead: return "apr";
		case ReadPath::AprGather: return "apr_gather";
		case ReadPath::AprScatter: return "apr_scatter";
		case ReadPath::AprGatherScatter: return "apr_gs";
		case ReadPath::Open: return "open";
		default: return "?";
	}
}

bool IsApr(ReadPath path) {
	return path == ReadPath::AprRead || path == ReadPath::AprGather || path == ReadPath::AprScatter ||
	       path == ReadPath::AprGatherScatter;
}

const auto g_start = std::chrono::steady_clock::now();

struct Stats {
	uint64_t count[static_cast<size_t>(ReadPath::Count)] {};
	uint64_t bytes[static_cast<size_t>(ReadPath::Count)] {};
	uint64_t busy_ns[static_cast<size_t>(ReadPath::Count)] {};
};

struct ProcIo {
	uint64_t rchar      = 0;
	uint64_t read_bytes = 0; // Bytes the block layer actually fetched for this process.
};

ProcIo ReadProcIo() {
	ProcIo io;
	if (FILE* f = std::fopen("/proc/self/io", "r"); f != nullptr) {
		char               key[64];
		unsigned long long value = 0;
		while (std::fscanf(f, "%63[^:]: %llu\n", key, &value) == 2) {
			if (std::strcmp(key, "rchar") == 0) {
				io.rchar = value;
			} else if (std::strcmp(key, "read_bytes") == 0) {
				io.read_bytes = value;
			}
		}
		std::fclose(f);
	}
	return io;
}

class Tracer {
public:
	Tracer() {
		const char* path = std::getenv("KYTY_IO_TRACE");
		if (path == nullptr || *path == '\0') {
			return;
		}
		m_out = std::fopen(path, "w");
		if (m_out == nullptr) {
			std::fprintf(stderr, "[iotrace] cannot open %s\n", path);
			return;
		}
		const char* hash = std::getenv("KYTY_IO_TRACE_HASH");
		m_hash           = hash != nullptr && *hash != '\0' && *hash != '0';
		const char* quiet = std::getenv("KYTY_IO_TRACE_QUIET");
		m_quiet           = quiet != nullptr && *quiet != '\0' && *quiet != '0';
		std::fprintf(m_out, "#kyty-io-trace,%d\n", TraceVersion);
		std::fprintf(m_out,
		             "#columns,r,path,file,start_ns,dur_ns,queue_ns,open_ns,offset,requested,"
		             "returned,result,iovcnt,tid,hash\n");
		std::fprintf(m_out, "#columns,file,id,size,mtime_ns,dev,ino,path\n");
		std::fprintf(m_out, "#columns,stats,t_ns,rchar,read_bytes,dropped\n");
		std::fflush(m_out);
		m_pending.reserve(4096);
		m_last_io = ReadProcIo();
		m_enabled.store(true, std::memory_order_release);
		m_thread = std::thread([this] { Run(); });
		m_thread.detach();
		std::fprintf(stderr, "[iotrace] tracing reads to %s%s\n", path,
		             m_hash ? " (with content hashes)" : "");
	}

	[[nodiscard]] bool Enabled() const { return m_enabled.load(std::memory_order_acquire); }
	[[nodiscard]] bool HashEnabled() const { return m_hash; }

	uint32_t FileId(const std::filesystem::path& host_path) {
		std::string key = Common::PathToString(host_path);
		{
			std::scoped_lock lock(m_mutex);
			if (auto it = m_files.find(key); it != m_files.end()) {
				return it->second;
			}
		}
		struct stat st {};
		const bool  ok = ::stat(key.c_str(), &st) == 0;
		std::scoped_lock lock(m_mutex);
		if (auto it = m_files.find(key); it != m_files.end()) {
			return it->second;
		}
		const auto id = static_cast<uint32_t>(m_files.size() + 1);
		m_files.emplace(key, id);
		const uint64_t mtime_ns =
		    ok ? static_cast<uint64_t>(st.st_mtim.tv_sec) * 1'000'000'000ull +
		             static_cast<uint64_t>(st.st_mtim.tv_nsec)
		       : 0;
		char line[128];
		std::snprintf(line, sizeof(line), "file,%u,%lld,%llu,%llu,%llu,", id,
		              ok ? static_cast<long long>(st.st_size) : -1LL,
		              static_cast<unsigned long long>(mtime_ns),
		              static_cast<unsigned long long>(ok ? st.st_dev : 0),
		              static_cast<unsigned long long>(ok ? st.st_ino : 0));
		m_file_lines.push_back(std::string(line) + key);
		return id;
	}

	void Add(const Record& record) {
		const auto tid = static_cast<uint32_t>(::syscall(SYS_gettid));
		std::scoped_lock lock(m_mutex);
		const auto       index = static_cast<size_t>(record.path);
		m_stats.count[index]++;
		m_stats.bytes[index] += record.returned;
		m_stats.busy_ns[index] += record.dur_ns;
		if (m_pending.size() >= MaxPending) {
			m_dropped++;
			return;
		}
		m_pending.push_back({record, tid});
	}

	void Flush() {
		if (!Enabled()) {
			return;
		}
		std::scoped_lock write_lock(m_write_mutex);
		std::vector<std::pair<Record, uint32_t>> records;
		std::vector<std::string>                 files;
		uint64_t                                 dropped = 0;
		{
			std::scoped_lock lock(m_mutex);
			records.swap(m_pending);
			files.swap(m_file_lines);
			dropped = m_dropped;
			m_pending.reserve(4096);
		}
		if (!m_meta_written) {
			WriteMeta();
		}
		for (const auto& line: files) {
			std::fprintf(m_out, "%s\n", line.c_str());
		}
		for (const auto& [r, tid]: records) {
			std::fprintf(m_out, "r,%s,%u,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%d,%u,%u,%016llx\n",
			             PathName(r.path), r.file, static_cast<unsigned long long>(r.start_ns),
			             static_cast<unsigned long long>(r.dur_ns),
			             static_cast<unsigned long long>(r.queue_ns),
			             static_cast<unsigned long long>(r.open_ns),
			             static_cast<unsigned long long>(r.offset),
			             static_cast<unsigned long long>(r.requested),
			             static_cast<unsigned long long>(r.returned), r.result, r.iovcnt, tid,
			             static_cast<unsigned long long>(r.hash));
		}
		const uint64_t now = NowNs();
		if (now - m_last_stats_ns >= StatsIntervalNs) {
			WriteStats(now, dropped);
		}
		std::fflush(m_out);
	}

private:
	void WriteMeta() {
		std::string title_id;
		std::string app_ver;
		Loader::SystemContentParamSfoGetString("TITLE_ID", &title_id);
		Loader::SystemContentParamSfoGetString("APP_VER", &app_ver);
		const auto root = Common::PathToString(FileSystem::GetRealFilename("/app0"));
		const auto unix_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
		                         std::chrono::system_clock::now().time_since_epoch())
		                         .count();
		std::fprintf(m_out, "#meta,title_id=%s,app_ver=%s,root=%s,start_unix_ns=%lld\n",
		             title_id.c_str(), app_ver.c_str(), root.c_str(),
		             static_cast<long long>(unix_ns));
		m_meta_written = true;
	}

	void WriteStats(uint64_t now, uint64_t dropped) {
		Stats stats;
		{
			std::scoped_lock lock(m_mutex);
			stats = m_stats;
		}
		const auto io = ReadProcIo();
		std::fprintf(m_out, "stats,%llu,%llu,%llu,%llu\n", static_cast<unsigned long long>(now),
		             static_cast<unsigned long long>(io.rchar),
		             static_cast<unsigned long long>(io.read_bytes),
		             static_cast<unsigned long long>(dropped));
		if (!m_quiet) {
			uint64_t fs_n = 0, fs_b = 0, fs_t = 0, apr_n = 0, apr_b = 0, apr_t = 0;
			for (size_t i = 0; i < static_cast<size_t>(ReadPath::Count); i++) {
				const auto path = static_cast<ReadPath>(i);
				if (path == ReadPath::Open) {
					continue;
				}
				const uint64_t n = stats.count[i] - m_last_stats.count[i];
				const uint64_t b = stats.bytes[i] - m_last_stats.bytes[i];
				const uint64_t t = stats.busy_ns[i] - m_last_stats.busy_ns[i];
				if (IsApr(path)) {
					apr_n += n, apr_b += b, apr_t += t;
				} else {
					fs_n += n, fs_b += b, fs_t += t;
				}
			}
			std::fprintf(stderr,
			             "[iotrace %6.1fs] fs %llu reads %.1f MB busy %.2fs | apr %llu reads %.1f MB "
			             "busy %.2fs | disk %.1f MB (rchar %.1f MB) dropped %llu\n",
			             static_cast<double>(now) / 1e9, static_cast<unsigned long long>(fs_n),
			             static_cast<double>(fs_b) / 1e6, static_cast<double>(fs_t) / 1e9,
			             static_cast<unsigned long long>(apr_n), static_cast<double>(apr_b) / 1e6,
			             static_cast<double>(apr_t) / 1e9,
			             static_cast<double>(io.read_bytes - m_last_io.read_bytes) / 1e6,
			             static_cast<double>(io.rchar - m_last_io.rchar) / 1e6,
			             static_cast<unsigned long long>(dropped));
		}
		m_last_stats    = stats;
		m_last_io       = io;
		m_last_stats_ns = now;
	}

	void Run() {
		for (;;) {
			std::this_thread::sleep_for(FlushInterval);
			Flush();
		}
	}

	std::atomic<bool> m_enabled {false};
	bool              m_hash         = false;
	bool              m_quiet        = false;
	bool              m_meta_written = false;
	FILE*             m_out          = nullptr;
	std::thread       m_thread;

	std::mutex                                 m_mutex;
	std::mutex                                 m_write_mutex;
	std::vector<std::pair<Record, uint32_t>>   m_pending;
	std::vector<std::string>                   m_file_lines;
	std::unordered_map<std::string, uint32_t>  m_files;
	uint64_t                                   m_dropped = 0;
	Stats                                      m_stats;
	Stats                                      m_last_stats;
	ProcIo                                     m_last_io;
	uint64_t                                   m_last_stats_ns = 0;
};

Tracer& Instance() {
	// Leaked on purpose: guest threads may still read during quick_exit.
	static auto* tracer = new Tracer();
	return *tracer;
}

} // namespace

bool Enabled() {
	return Instance().Enabled();
}

bool HashEnabled() {
	return Instance().HashEnabled();
}

uint64_t NowNs() {
	return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
	                                 std::chrono::steady_clock::now() - g_start)
	                                 .count());
}

uint32_t FileId(const std::filesystem::path& host_path) {
	auto& tracer = Instance();
	return tracer.Enabled() ? tracer.FileId(host_path) : 0;
}

void Add(const Record& record) {
	auto& tracer = Instance();
	if (tracer.Enabled()) {
		tracer.Add(record);
	}
}

void Flush() {
	Instance().Flush();
}

Hasher::Hasher() {
	auto* state = XXH3_createState();
	XXH3_64bits_reset(state);
	m_state = state;
}

Hasher::~Hasher() {
	XXH3_freeState(static_cast<XXH3_state_t*>(m_state));
}

void Hasher::Update(const void* data, size_t size) {
	XXH3_64bits_update(static_cast<XXH3_state_t*>(m_state), data, size);
}

uint64_t Hasher::Digest() const {
	return XXH3_64bits_digest(static_cast<const XXH3_state_t*>(m_state));
}

} // namespace Libs::LibKernel::IoTrace
