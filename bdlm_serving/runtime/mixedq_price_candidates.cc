// Native candidate generation for the finite-menu Mixed-Q price search.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace {
constexpr int kLanes = 5;
constexpr int kMaxRequests = 512;
constexpr int kMaxFlag = 3;
constexpr std::size_t kMaxVectors = 4 * (14 + 3);

struct Action {
    double gain;
    std::int32_t rows;
    std::int32_t flags;
};

static_assert(sizeof(Action) == 16);
static_assert(offsetof(Action, rows) == 8 && offsetof(Action, flags) == 12);
using Menu = std::array<Action, kLanes>;

struct Pick {
    std::array<std::uint8_t, kMaxRequests> lanes{};
    std::int64_t rows = 0;
};

struct MenuGroups {
    std::vector<Menu> menus;
    std::vector<int> group_of_request;
    std::vector<int> multiplicity;
};

MenuGroups group_equivalent_menus(const std::vector<Menu>& menus) {
    MenuGroups groups;
    groups.group_of_request.reserve(menus.size());
    std::unordered_map<std::string_view, int> unique;
    unique.reserve(menus.size());
    for (const auto& menu : menus) {
        const std::string_view key(reinterpret_cast<const char*>(menu.data()), sizeof(Menu));
        const auto [it, inserted] = unique.try_emplace(key, static_cast<int>(groups.menus.size()));
        if (inserted) {
            groups.menus.push_back(menu);
            groups.multiplicity.push_back(0);
        }
        groups.group_of_request.push_back(it->second);
        ++groups.multiplicity[it->second];
    }
    return groups;
}

Pick choose(const std::vector<Menu>& menus, int flags, double price, const MenuGroups* groups) {
    Pick result;
    Pick group_pick;
    auto& selected = groups ? group_pick : result;
    const auto& distinct = groups ? groups->menus : menus;
    for (std::size_t i = 0; i < distinct.size(); ++i) {
        const auto& menu = distinct[i];
        auto best = -std::numeric_limits<double>::infinity();
        int winner = -1;
        for (int j = 0; j < kLanes && menu[j].rows; ++j) {
            const auto& action = menu[j];
            if (action.flags & ~flags) {
                continue;
            }
            const double score = action.gain - price * (action.rows - menu[0].rows);
            if (score > best) {
                winner = j;
                best = score;
            }
        }
        if (winner < 0) {
            result.rows = -1;
            return result;
        }
        selected.lanes[i] = static_cast<std::uint8_t>(winner);
        result.rows += menu[winner].rows * (groups ? groups->multiplicity[i] : 1);
    }
    if (groups) {
        for (std::size_t i = 0; i < menus.size(); ++i) {
            result.lanes[i] = selected.lanes[groups->group_of_request[i]];
        }
    }
    return result;
}

class Output {
  public:
    Output(std::uint8_t* lanes, std::size_t capacity, std::size_t requests, bool unique)
        : lanes_(lanes), capacity_(capacity / requests), requests_(requests), unique_(unique) {}

    void append(const Pick& pick) {
        std::size_t hash = 0;
        if (unique_) {
            const std::string_view bytes(reinterpret_cast<const char*>(pick.lanes.data()), requests_);
            hash = std::hash<std::string_view>{}(bytes);
            for (std::size_t i = 0; i < std::min({count_, capacity_, kMaxVectors}); ++i) {
                if (hashes_[i] == hash && std::memcmp(lanes_ + i * requests_, pick.lanes.data(), requests_) == 0) {
                    return;
                }
            }
        }
        if (count_ < capacity_) {
            std::memcpy(lanes_ + count_ * requests_, pick.lanes.data(), requests_);
            if (unique_ && count_ < kMaxVectors) {
                hashes_[count_] = hash;
            }
        }
        ++count_;
    }

    int count() const {
        return count_ <= capacity_ ? static_cast<int>(count_) : -3;
    }

  private:
    std::uint8_t* lanes_;
    std::size_t capacity_;
    std::size_t requests_;
    bool unique_;
    std::size_t count_ = 0;
    std::array<std::size_t, kMaxVectors> hashes_{};
};

void search_mask(const std::vector<Menu>& menus, const std::vector<double>& prices,
                 const std::vector<int>& probes, int flags, std::int64_t row_limit, Output& output,
                 const MenuGroups* groups) {
    int low = -1;
    int high = -1;
    Pick over;
    Pick under;
    for (int probe : probes) {
        const auto pick = choose(menus, flags, prices[probe], groups);
        if (pick.rows < 0) {
            return;
        }
        if (pick.rows <= row_limit) {
            output.append(pick);
            if (high < 0) {
                high = probe;
                under = pick;
            }
        } else {
            low = probe;
            over = pick;
        }
    }
    if (low < 0 || high < 0) {
        return;
    }
    while (high - low > 1) {
        const int mid = (low + high) / 2;
        const auto pick = choose(menus, flags, prices[mid], groups);
        if (pick.rows > row_limit) {
            low = mid;
            over = pick;
        } else {
            high = mid;
            under = pick;
        }
    }
    output.append(under);
    const auto room = row_limit - under.rows;
    struct Upgrade {
        std::size_t request;
        int extra;
        double gain_per_row;
    };
    std::vector<Upgrade> upgrades;
    for (std::size_t i = 0; i < menus.size(); ++i) {
        const auto& from = menus[i][under.lanes[i]];
        const auto& to = menus[i][over.lanes[i]];
        const int extra = to.rows - from.rows;
        if (extra > 0 && extra <= room) {
            upgrades.push_back({i, extra, (to.gain - from.gain) / extra});
        }
    }
    std::stable_sort(upgrades.begin(), upgrades.end(), [](const Upgrade& a, const Upgrade& b) {
        if (a.gain_per_row != b.gain_per_row) {
            return a.gain_per_row > b.gain_per_row;
        }
        return a.extra < b.extra;
    });
    Pick repaired = under;
    auto last = upgrades.begin();
    for (; last != upgrades.end() && repaired.rows + last->extra <= row_limit; ++last) {
        repaired.lanes[last->request] = over.lanes[last->request];
        repaired.rows += last->extra;
    }
    if (last != upgrades.begin()) {
        output.append(repaired);
        --last;
        if (last != upgrades.begin()) {
            repaired.lanes[last->request] = under.lanes[last->request];
            repaired.rows -= last->extra;
            output.append(repaired);
        }
    }
}
int price_candidates(const void* input, std::size_t input_bytes, int requests,
                     std::int64_t row_limit, std::uint8_t* lanes, std::size_t lane_bytes,
                     bool use_groups, bool unique_output, int probe_count = 13) noexcept {
    if (!input || !lanes || requests < 1 || requests > kMaxRequests
        || row_limit < 1 || input_bytes != static_cast<std::size_t>(requests) * sizeof(Menu)) {
        return -1;
    }
    try {
        std::vector<Menu> menus(requests);
        std::memcpy(menus.data(), input, input_bytes);
        std::array<bool, kMaxFlag + 1> masks{};
        int full_flags = 0;
        double scale = 1.;
        std::int64_t minimum = 0;
        for (const auto& menu : menus) {
            if (menu[0].rows < 1) {
                return -1;
            }
            minimum += menu[0].rows;
            int previous = 0;
            for (const auto& action : menu) {
                if (!action.rows) {
                    previous = std::numeric_limits<int>::max();
                    masks[0] = true;
                    continue;
                }
                if (action.rows < previous || action.rows > 64 || action.flags < 0 || action.flags > kMaxFlag
                    || !std::isfinite(action.gain) || action.gain < 0.) {
                    return -1;
                }
                previous = action.rows;
                scale = std::max(scale, action.gain);
                masks[action.flags] = true;
                full_flags |= action.flags;
            }
        }
        if (minimum > row_limit) {
            return -2;
        }
        masks[full_flags] = true;
        for (auto& menu : menus) {
            for (auto& action : menu) {
                action.gain /= scale;
            }
        }
        auto groups = use_groups ? group_equivalent_menus(menus) : MenuGroups{};
        const auto* grouped = !groups.menus.empty() && groups.menus.size() < menus.size() ? &groups : nullptr;
        const auto& slope_menus = grouped ? grouped->menus : menus;
        std::vector<double> prices{-2., 0., 2.};
        prices.reserve(slope_menus.size() * 10 + 3);
        for (const auto& menu : slope_menus) {
            for (int right = 1; right < kLanes && menu[right].rows; ++right) {
                for (int left = 0; left < right; ++left) {
                    const auto rows = menu[right].rows - menu[left].rows;
                    if (rows > 0) {
                        prices.push_back((menu[right].gain - menu[left].gain) / rows);
                    }
                }
            }
        }
        std::sort(prices.begin(), prices.end());
        prices.erase(std::unique(prices.begin(), prices.end()), prices.end());
        const int last = static_cast<int>(prices.size()) - 1;
        const int samples = std::min(last + 1, probe_count);
        const double step = static_cast<double>(last) / (samples - 1);
        std::vector<int> probes;
        for (int i = 0; i < samples - 1; ++i) {
            probes.push_back(static_cast<int>(i * step));
        }
        probes.push_back(last);
        probes.push_back(static_cast<int>(std::lower_bound(prices.begin(), prices.end(), 0.) - prices.begin()));
        std::sort(probes.begin(), probes.end());
        probes.erase(std::unique(probes.begin(), probes.end()), probes.end());
        Output output(lanes, lane_bytes, menus.size(), unique_output);
        for (int flags = 0; flags <= kMaxFlag; ++flags) {
            if (masks[flags]) {
                search_mask(menus, prices, probes, flags, row_limit, output, grouped);
            }
        }
        return output.count();
    } catch (...) {
        return -4;
    }
}
}  // namespace

extern "C" int bdlm_price_candidate_abi() noexcept {
    return 1;
}

extern "C" int bdlm_price_candidates(const void* input, std::size_t input_bytes, int requests,
                                     std::int64_t row_limit, std::uint8_t* lanes,
                                     std::size_t lane_bytes) noexcept {
    return price_candidates(input, input_bytes, requests, row_limit, lanes, lane_bytes, false, false);
}

extern "C" int bdlm_price_grouped_candidates(const void* input, std::size_t input_bytes, int requests,
                                             std::int64_t row_limit, std::uint8_t* lanes,
                                             std::size_t lane_bytes) noexcept {
    return price_candidates(input, input_bytes, requests, row_limit, lanes, lane_bytes, true, false);
}

extern "C" int bdlm_price_unique_candidates(const void* input, std::size_t input_bytes, int requests,
                                            std::int64_t row_limit, std::uint8_t* lanes,
                                            std::size_t lane_bytes) noexcept {
    return price_candidates(input, input_bytes, requests, row_limit, lanes, lane_bytes, false, true);
}

extern "C" int bdlm_price_bracket_candidates(const void* input, std::size_t input_bytes, int requests,
                                            std::int64_t row_limit, std::uint8_t* lanes,
                                            std::size_t lane_bytes) noexcept {
    // Keep both ends, the median and the zero-price probe; the existing exact
    // bisection and repair still handle the legal row-cap boundary.
    return price_candidates(input, input_bytes, requests, row_limit, lanes, lane_bytes, false, false, 3);
}
