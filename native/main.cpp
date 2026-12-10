#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

namespace {
using Id = std::uint64_t;

Id read_id() {
    std::string token;
    if (!(std::cin >> token)) throw std::runtime_error("missing integer");
    Id value = 0;
    const auto result = std::from_chars(token.data(), token.data() + token.size(), value);
    if (result.ec != std::errc{} || result.ptr != token.data() + token.size()) {
        throw std::runtime_error("invalid unsigned integer");
    }
    return value;
}

struct Version {
    Id effective;
    Id seen;
    Id id;
};

void lookup(std::size_t versions, std::size_t queries) {
    std::map<Id, std::vector<Version>> index;
    for (std::size_t i = 0; i < versions; ++i) {
        const Id entity = read_id();
        index[entity].push_back({read_id(), read_id(), read_id()});
    }
    for (auto& [entity, history] : index) {
        std::sort(history.begin(), history.end(), [](const Version& a, const Version& b) {
            return std::tie(a.effective, a.seen, a.id) < std::tie(b.effective, b.seen, b.id);
        });
    }
    for (std::size_t i = 0; i < queries; ++i) {
        const Id entity = read_id();
        const Id effective = read_id();
        const auto history = index.find(entity);
        if (history == index.end()) {
            std::cout << "-\n";
            continue;
        }
        const auto& values = history->second;
        const auto position = std::upper_bound(values.begin(), values.end(), effective,
            [](Id time, const Version& version) { return time < version.effective; });
        if (position == values.begin()) std::cout << "-\n";
        else std::cout << (position - 1)->id << '\n';
    }
}

struct Candidate {
    Id id;
    double score;
};

void rank(std::size_t count, std::size_t limit) {
    std::vector<Candidate> candidates;
    candidates.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        const auto id = read_id();
        double score = 0;
        if (!(std::cin >> score) || !std::isfinite(score)) {
            throw std::runtime_error("invalid score");
        }
        candidates.push_back({id, score});
    }
    std::stable_sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
        return a.score > b.score;
    });
    for (std::size_t i = 0; i < std::min(count, limit); ++i) {
        std::cout << candidates[i].id << '\n';
    }
}
} // namespace

int main(int argc, char** argv) {
    std::ios_base::sync_with_stdio(false);
    std::cin.tie(nullptr);
    if (argc != 2) {
        std::cerr << "feedback-native lookup|rank\n";
        return 2;
    }
    try {
        const std::string_view mode = argv[1];
        const Id count = read_id();
        const Id limit = read_id();
        if (mode == "lookup") lookup(count,limit);
        else if (mode == "rank") rank(count,limit);
        else throw std::runtime_error("unknown command");
        std::string extra;
        if (std::cin >> extra) throw std::runtime_error("unexpected trailing token");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 2;
    }
}
