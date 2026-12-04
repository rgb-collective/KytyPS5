#include "common/neoTrace.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <string_view>
#include <unistd.h>

namespace Common::NeoTrace {
namespace {

struct TraceState {
	std::mutex mutex;
	std::FILE* kyty  = nullptr;
	bool       initialized = false;
};

TraceState& State() {
	static TraceState state;
	return state;
}

void WriteJsonString(std::FILE* file, std::string_view text) {
	std::fputc('"', file);
	for (const char ch: text) {
		switch (ch) {
			case '"': std::fputs("\\\"", file); break;
			case '\\': std::fputs("\\\\", file); break;
			case '\b': std::fputs("\\b", file); break;
			case '\f': std::fputs("\\f", file); break;
			case '\n': std::fputs("\\n", file); break;
			case '\r': std::fputs("\\r", file); break;
			case '\t': std::fputs("\\t", file); break;
			default:
				if (static_cast<unsigned char>(ch) < 0x20u) {
					std::fprintf(file, "\\u%04x", static_cast<unsigned>(ch));
				} else {
					std::fputc(ch, file);
				}
		}
	}
	std::fputc('"', file);
}

std::FILE* OpenStream(std::string_view suffix) {
	const char* base = std::getenv("KYTY_NEO_TRACE");
	if (base == nullptr || *base == '\0') {
		return nullptr;
	}
	std::string path(base);
	if (path.ends_with(".jsonl")) {
		path.resize(path.size() - 6);
	}
	path += suffix;
	return std::fopen(path.c_str(), "w");
}

} // namespace

void Initialize() {
	auto& state = State();
	std::scoped_lock lock(state.mutex);
	if (state.initialized) {
		return;
	}
	state.initialized = true;
	state.kyty        = OpenStream(".kyty.jsonl");
}

void Shutdown() {
	auto& state = State();
	std::scoped_lock lock(state.mutex);
	if (state.kyty != nullptr) {
		std::fclose(state.kyty);
		state.kyty = nullptr;
	}
}

bool Enabled() {
	auto& state = State();
	std::scoped_lock lock(state.mutex);
	if (!state.initialized) {
		state.initialized = true;
		state.kyty        = OpenStream(".kyty.jsonl");
	}
	return state.kyty != nullptr;
}

uint64_t NextFrameId() {
	static std::atomic<uint64_t> next {1};
	if (!Enabled()) {
		return 0;
	}
	return next.fetch_add(1, std::memory_order_relaxed);
}

void Event(std::string_view stream, uint64_t frame_id, std::string_view event,
           std::string_view fields) {
	auto& state = State();
	std::scoped_lock lock(state.mutex);
	if (!state.initialized) {
		state.initialized = true;
		state.kyty        = OpenStream(".kyty.jsonl");
	}
	auto* file = state.kyty;
	if (file == nullptr) {
		return;
	}
	const auto now = static_cast<uint64_t>(
	    std::chrono::nanoseconds(std::chrono::steady_clock::now().time_since_epoch()).count());
	std::fputs("{\"ts_ns\":", file);
	std::fprintf(file, "%llu", static_cast<unsigned long long>(now));
	std::fputs(",\"pid\":", file);
	std::fprintf(file, "%llu", static_cast<unsigned long long>(::getpid()));
	std::fputs(",\"stream\":", file);
	WriteJsonString(file, stream);
	std::fputs(",\"frame_id\":", file);
	std::fprintf(file, "%llu", static_cast<unsigned long long>(frame_id));
	std::fputs(",\"event\":", file);
	WriteJsonString(file, event);
	if (fields.size() > 2 && fields.front() == '{' && fields.back() == '}') {
		fields.remove_prefix(1);
		fields.remove_suffix(1);
		std::fputc(',', file);
		std::fwrite(fields.data(), 1, fields.size(), file);
	}
	std::fputs("}\n", file);
	std::fflush(file);
}

} // namespace Common::NeoTrace
