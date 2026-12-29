#include "core/parse.h"

#include "seppia/sampling.h"

#include <random>

namespace seppia::parse {

bool check_json_depth(std::string_view raw, int max_depth) noexcept {
    if (max_depth < 0) return false;
    int depth = 0;
    bool in_string = false;
    bool escaped = false;
    for (const char ch : raw) {
        if (in_string) {
            if (escaped) {
                escaped = false;
            } else if (ch == '\\') {
                escaped = true;
            } else if (ch == '"') {
                in_string = false;
            }
            continue;
        }
        if (ch == '"') {
            in_string = true;
        } else if (ch == '{' || ch == '[') {
            ++depth;
            if (depth > max_depth) return false;
        } else if (ch == '}' || ch == ']') {
            if (depth > 0) --depth;
        }
    }
    return true;
}

}  // namespace seppia::parse

namespace seppia {

uint64_t resolve_seed(std::optional<uint64_t> seed) {
    if (seed.has_value()) return *seed;
    thread_local std::mt19937_64 rng([] {
        std::random_device rd;
        std::seed_seq seq{rd(), rd(), rd(), rd()};
        return std::mt19937_64(seq);
    }());
    return rng();
}

}  // namespace seppia
