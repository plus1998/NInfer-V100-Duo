#include "serve/http_server.h"
#include "serve/model_registry.h"
#include <spdlog/sinks/null_sink.h>
#include <spdlog/logger.h>
#include <stdexcept>

int main() {
    using namespace ninfer::serve;
    ServeOptions opts;
    opts.host = "127.0.0.1";
    opts.port = 18089;
    opts.api_key = "webui-probe-only";
    opts.enable_webui = true;
    opts.log_stats_interval_ms = 0;
    // Link the exact production HTTP and assets. The probe has no weights, will not
    // load anything even on request, and never creates a Model or CUDA context.
    ModelDefinition model;
    model.id = "native-offline-probe";
    model.options = opts;
    RegistryPolicy policy;
    policy.autoload = false;
    ModelRegistry registry({std::move(model)}, policy,
        [](const ModelDefinition&) -> std::unique_ptr<ModelService> {
            throw std::logic_error("This test process has no GPU model");
        }, true);
    auto log = std::make_shared<spdlog::logger>("offline", std::make_shared<spdlog::sinks::null_sink_mt>());
    HttpServer http(opts, std::move(log));
    if (!http.bind()) return 1;
    http.attach(registry);
    return http.listen() ? 0 : 2;
}
