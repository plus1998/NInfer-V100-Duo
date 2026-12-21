#include "serve/system_monitor.h"

#include <nlohmann/json.hpp>
#include <chrono>
#include <mutex>
#include <vector>

namespace ninfer::serve {

nlohmann::json webui_hardware(const std::vector<int>& devices) {
    static std::mutex mutex;
    static SystemMonitor monitor;
    static std::chrono::steady_clock::time_point sampled_at;
    static std::vector<int> cached_devices;
    static nlohmann::json cached;
    const std::scoped_lock lock(mutex);
    const auto now = std::chrono::steady_clock::now();
    if (!cached.is_null() && devices == cached_devices &&
        now - sampled_at < std::chrono::milliseconds(750)) {
        return cached;
    }
    using nlohmann::json;
    const auto sample = monitor.sample(devices);
    const auto& facts = monitor.host();
    json gpus = json::array();
    for (const auto& g : sample.gpus) {
        gpus.push_back({
            {"index", g.index}, {"name", g.name}, {"available", g.available},
            {"mem_total", g.available && g.mem_total ? json(g.mem_total) : json(nullptr)},
            {"mem_used", g.available && g.mem_total ? json(g.mem_used) : json(nullptr)},
            {"util", g.available ? json(g.util) : json(nullptr)},
            {"temp", g.available ? json(g.temp) : json(nullptr)},
            {"power", g.power_available ? json(g.power_mw / 1000.0) : json(nullptr)},
            {"power_limit", g.power_limit_mw ? json(g.power_limit_mw / 1000.0) : json(nullptr)},
        });
    }
    const auto& h = sample.host;
    cached = {
        {"hardware", {
            {"gpus", std::move(gpus)},
            {"cpu_util", h.cpu_util_available ? json(h.cpu_util) : json(nullptr)},
            {"cpu_temp", h.cpu_temp_available ? json(h.cpu_temp) : json(nullptr)},
            {"ram_total", h.ram_total ? json(h.ram_total) : json(nullptr)},
            {"ram_used", h.ram_total ? json(h.ram_used) : json(nullptr)},
        }},
        {"hardware_static", {
            {"nvml_available", facts.nvml_available},
            {"gpu_name", facts.gpu_name}, {"cpu_name", facts.cpu_name}, {"threads", facts.threads},
            {"cpu_temp_source", facts.cpu_temp_source},
        }},
    };
    cached_devices = devices;
    sampled_at = now;
    return cached;
}

} // namespace ninfer::serve
