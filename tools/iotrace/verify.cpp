// Checks a KYTY_IO_TRACE file recorded with KYTY_IO_TRACE_HASH=1: re-reads every traced range
// from the source file and compares byte counts and XXH3 hashes with what the guest received.
//
//   c++ -O2 -std=c++20 -I3rdparty/xxHash tools/iotrace/verify.cpp -o /tmp/iotrace_verify
//   /tmp/iotrace_verify trace.csv [max_records]
#define XXH_INLINE_ALL
#include <xxhash.h>

#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

struct FileInfo {
	std::string path;
	int64_t     size = -1;
};

struct PathStats {
	uint64_t records = 0, bytes = 0, ok = 0, hash_bad = 0, count_bad = 0, unhashed = 0;
};

static std::vector<std::string> Split(const std::string& line, size_t max_fields) {
	std::vector<std::string> out;
	size_t                   start = 0;
	while (out.size() + 1 < max_fields) {
		const auto comma = line.find(',', start);
		if (comma == std::string::npos) {
			break;
		}
		out.push_back(line.substr(start, comma - start));
		start = comma + 1;
	}
	out.push_back(line.substr(start));
	return out;
}

int main(int argc, char** argv) {
	if (argc < 2) {
		std::fprintf(stderr, "usage: %s trace.csv [max_records]\n", argv[0]);
		return 2;
	}
	const uint64_t max_records = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : UINT64_MAX;
	FILE*          in          = std::fopen(argv[1], "r");
	if (in == nullptr) {
		std::perror(argv[1]);
		return 2;
	}
	std::map<uint32_t, FileInfo>    files;
	std::map<std::string, PathStats> stats;
	std::map<uint32_t, int>          fds;
	std::vector<char>                buffer(size_t {8} << 20);
	char*                            raw = nullptr;
	size_t                           cap = 0;
	uint64_t                         checked = 0, failures = 0;
	while (getline(&raw, &cap, in) > 0) {
		std::string line(raw);
		if (!line.empty() && line.back() == '\n') {
			line.pop_back();
		}
		if (line.rfind("file,", 0) == 0) {
			auto f = Split(line, 7);
			if (f.size() == 7) {
				files[std::stoul(f[1])] = {f[6], std::stoll(f[2])};
			}
			continue;
		}
		if (line.rfind("r,", 0) != 0 || checked >= max_records) {
			continue;
		}
		auto f = Split(line, 14);
		if (f.size() != 14 || f[1] == "open") {
			continue;
		}
		const auto     id        = static_cast<uint32_t>(std::stoul(f[2]));
		const uint64_t offset    = std::stoull(f[7]);
		const uint64_t requested = std::stoull(f[8]);
		const uint64_t returned  = std::stoull(f[9]);
		const int64_t  result    = std::stoll(f[10]);
		const uint64_t hash      = std::stoull(f[13], nullptr, 16);
		auto&          s         = stats[f[1]];
		s.records++;
		s.bytes += returned;
		if (result < 0) {
			continue;
		}
		const auto& info = files[id];
		// A regular file read returns min(requested, size - offset).
		const uint64_t expect =
		    info.size < 0 ? returned
		                  : (offset >= static_cast<uint64_t>(info.size)
		                         ? 0
		                         : std::min<uint64_t>(requested, info.size - offset));
		if (expect != returned) {
			s.count_bad++;
			if (failures++ < 20) {
				std::printf("COUNT %s file=%u off=%" PRIu64 " req=%" PRIu64 " got=%" PRIu64
				            " expect=%" PRIu64 " %s\n",
				            f[1].c_str(), id, offset, requested, returned, expect,
				            info.path.c_str());
			}
			continue;
		}
		if (hash == 0 || returned == 0) {
			s.unhashed++;
			continue;
		}
		int fd = -1;
		if (auto it = fds.find(id); it != fds.end()) {
			fd = it->second;
		} else {
			fd      = ::open(info.path.c_str(), O_RDONLY);
			fds[id] = fd;
		}
		if (fd < 0) {
			std::printf("OPEN %s\n", info.path.c_str());
			failures++;
			continue;
		}
		XXH3_state_t* state = XXH3_createState();
		XXH3_64bits_reset(state);
		uint64_t done = 0;
		while (done < returned) {
			const auto    n = std::min<uint64_t>(buffer.size(), returned - done);
			const ssize_t r = ::pread(fd, buffer.data(), n, static_cast<off_t>(offset + done));
			if (r <= 0) {
				break;
			}
			XXH3_64bits_update(state, buffer.data(), static_cast<size_t>(r));
			done += static_cast<uint64_t>(r);
		}
		const uint64_t digest = XXH3_64bits_digest(state);
		XXH3_freeState(state);
		checked++;
		if (done != returned || digest != hash) {
			s.hash_bad++;
			if (failures++ < 20) {
				std::printf("HASH %s file=%u off=%" PRIu64 " len=%" PRIu64 " %s\n", f[1].c_str(),
				            id, offset, returned, info.path.c_str());
			}
		} else {
			s.ok++;
		}
	}
	std::printf("%-12s %10s %12s %10s %8s %8s %8s\n", "path", "records", "MB", "hash_ok",
	            "hash_bad", "cnt_bad", "unhashed");
	for (const auto& [name, s]: stats) {
		std::printf("%-12s %10" PRIu64 " %12.1f %10" PRIu64 " %8" PRIu64 " %8" PRIu64 " %8" PRIu64
		            "\n",
		            name.c_str(), s.records, static_cast<double>(s.bytes) / 1e6, s.ok, s.hash_bad,
		            s.count_bad, s.unhashed);
	}
	std::printf("checked %" PRIu64 " ranges, %" PRIu64 " failures\n", checked, failures);
	return failures == 0 ? 0 : 1;
}
