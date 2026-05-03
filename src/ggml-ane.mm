#import <IOSurface/IOSurface.h>

#include "ggml-ane.h"

#include "ane_layout.h"
#include "ane_mil.h"
#include "ane_runtime.h"

#include "ggml-backend-impl.h"
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-function"
#endif
#include "ggml-impl.h"
#if defined(__clang__)
#pragma clang diagnostic pop
#endif

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <list>
#include <memory>
#include <new>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

constexpr const char * k_backend_name = "ANE";
constexpr const char * k_device_description = "Apple Neural Engine";
constexpr const char * k_set_threads_proc = "ggml_backend_set_n_threads";
constexpr const char * k_get_features_proc = "ggml_backend_get_features";
constexpr int k_default_cache_cap = 64;

int env_positive_int(const char * name, int fallback) {
    const char * value = std::getenv(name);
    if (!value || !value[0]) {
        return fallback;
    }

    const int parsed = std::atoi(value);
    return parsed > 0 ? parsed : fallback;
}

bool env_enabled(const char * name) {
    const char * value = std::getenv(name);
    return value && std::strcmp(value, "0") != 0;
}

class AneDriver {
public:
    AneDriver()
        : cache_cap_(env_positive_int("ANE_CACHE_CAP", k_default_cache_cap)) {}

    ~AneDriver() {
        for (auto & item : cache_) {
            ane::free_program(item.second.program);
        }
    }

    bool compute(const ggml_cgraph * cgraph) {
        const Key key = make_key(cgraph);
        CacheEntry * entry = find_or_compile(key, cgraph);
        if (!entry) {
            return false;
        }

        ane::Program * program = entry->program;
        for (size_t i = 0; i < entry->inputs.size(); ++i) {
            const ggml_tensor * tensor = entry->inputs[i];
            ane::IoBinding & binding = program->inputs[i];

            ane::pack_2d_to_nchw(
                static_cast<const float *>(tensor->data),
                binding.scratch.data(),
                binding.k,
                binding.m);

            IOSurfaceLock(binding.surface, 0, nullptr);
            std::memcpy(
                IOSurfaceGetBaseAddress(binding.surface),
                binding.scratch.data(),
                binding.bytes);
            IOSurfaceUnlock(binding.surface, 0, nullptr);
        }

        if (!ane::evaluate_program(program)) {
            return false;
        }

        for (size_t i = 0; i < entry->outputs.size(); ++i) {
            const ggml_tensor * tensor = entry->outputs[i];
            ane::IoBinding & binding = program->outputs[i];

            IOSurfaceLock(binding.surface, kIOSurfaceLockReadOnly, nullptr);
            std::memcpy(
                binding.scratch.data(),
                IOSurfaceGetBaseAddress(binding.surface),
                binding.bytes);
            IOSurfaceUnlock(binding.surface, kIOSurfaceLockReadOnly, nullptr);

            ane::unpack_nchw_to_2d(
                binding.scratch.data(),
                static_cast<float *>(tensor->data),
                binding.k,
                binding.m);
        }

        return true;
    }

private:
    using Key = std::string;

    struct CacheEntry {
        ane::Program * program = nullptr;
        std::vector<const ggml_tensor *> inputs;
        std::vector<const ggml_tensor *> outputs;
        std::list<Key>::iterator lru_pos;
    };

    CacheEntry * find_or_compile(const Key & key, const ggml_cgraph * cgraph) {
        auto found = cache_.find(key);
        if (found != cache_.end()) {
            touch(found->second.lru_pos);
            return &found->second;
        }

        ane::GraphPlan plan;
        if (!ane::build_graph_plan(cgraph, &plan)) {
            std::fprintf(stderr, "ane: failed to build MIL plan\n");
            return nullptr;
        }

        while (static_cast<int>(cache_.size()) >= cache_cap_) {
            evict_one();
        }

        ane::Program * program = ane::compile_program(plan.program);
        if (!program) {
            return nullptr;
        }

        lru_.push_front(key);
        CacheEntry entry;
        entry.program = program;
        entry.inputs = std::move(plan.inputs);
        entry.outputs = std::move(plan.outputs);
        entry.lru_pos = lru_.begin();

        auto inserted = cache_.insert({key, std::move(entry)});
        return &inserted.first->second;
    }

    Key make_key(const ggml_cgraph * cgraph) const {
        std::string key;
        key.reserve(256);

        char buffer[128];
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            const ggml_tensor * node = cgraph->nodes[i];
            std::snprintf(
                buffer,
                sizeof(buffer),
                "%d:%lld,%lld,%lld,%lld;",
                static_cast<int>(node->op),
                static_cast<long long>(node->ne[0]),
                static_cast<long long>(node->ne[1]),
                static_cast<long long>(node->ne[2]),
                static_cast<long long>(node->ne[3]));
            key.append(buffer);

            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                std::snprintf(buffer, sizeof(buffer), "%p,", static_cast<const void *>(node->src[j]));
                key.append(buffer);
            }

            key.push_back('|');
        }

        return key;
    }

    void touch(std::list<Key>::iterator pos) {
        if (pos != lru_.begin()) {
            lru_.splice(lru_.begin(), lru_, pos);
        }
    }

    void evict_one() {
        if (lru_.empty()) {
            return;
        }

        const Key victim = lru_.back();
        lru_.pop_back();

        auto found = cache_.find(victim);
        if (found == cache_.end()) {
            return;
        }

        ane::free_program(found->second.program);
        cache_.erase(found);
    }

    std::list<Key> lru_;
    std::unordered_map<Key, CacheEntry> cache_;
    int cache_cap_ = k_default_cache_cap;
};

struct BackendContext {
    int n_threads = GGML_DEFAULT_N_THREADS;
    uint64_t graph_count = 0;
    uint64_t subgraph_count = 0;
    uint64_t node_count = 0;
    int trace_limit = 0;
    AneDriver driver;
};

int trace_limit_from_env() {
    return env_enabled("ANE_TRACE_MATMUL")
        ? env_positive_int("ANE_TRACE_LIMIT", 16)
        : 0;
}

bool graph_has_compute(const ggml_cgraph * cgraph) {
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        if (!ane::is_metadata_op(cgraph->nodes[i]->op)) {
            return true;
        }
    }
    return false;
}

void trace_subgraph(const BackendContext & context, const ggml_cgraph * cgraph) {
    if (context.trace_limit <= 0 ||
        static_cast<int>(context.subgraph_count) > context.trace_limit) {
        return;
    }

    std::fprintf(
        stderr,
        "ane: subgraph #%llu (%d nodes):\n",
        static_cast<unsigned long long>(context.subgraph_count),
        cgraph->n_nodes);

    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        std::fprintf(
            stderr,
            "  [%d] %-20s op=%-10s shape=[%lld,%lld,%lld,%lld] type=%s\n",
            i,
            node->name,
            ggml_op_desc(node),
            static_cast<long long>(node->ne[0]),
            static_cast<long long>(node->ne[1]),
            static_cast<long long>(node->ne[2]),
            static_cast<long long>(node->ne[3]),
            ggml_type_name(node->type));
    }
}

enum ggml_status compute_graph(ggml_backend_t backend, ggml_cgraph * cgraph) {
    auto * context = static_cast<BackendContext *>(backend->context);
    ++context->graph_count;

    if (!graph_has_compute(cgraph)) {
        return GGML_STATUS_SUCCESS;
    }

    ++context->subgraph_count;
    context->node_count += cgraph->n_nodes;
    trace_subgraph(*context, cgraph);

    return context->driver.compute(cgraph)
        ? GGML_STATUS_SUCCESS
        : GGML_STATUS_FAILED;
}

const char * backend_get_name(ggml_backend_t /*backend*/) {
    return k_backend_name;
}

void backend_free(ggml_backend_t backend) {
    auto * context = static_cast<BackendContext *>(backend->context);
    if (context && context->trace_limit > 0) {
        GGML_LOG_INFO(
            "ane: %llu graph(s), %llu subgraph(s), %llu node(s)\n",
            static_cast<unsigned long long>(context->graph_count),
            static_cast<unsigned long long>(context->subgraph_count),
            static_cast<unsigned long long>(context->node_count));
    }

    delete context;
    delete backend;
}

const ggml_backend_i backend_i = {
    /* .get_name           = */ backend_get_name,
    /* .free               = */ backend_free,
    /* .set_tensor_async   = */ nullptr,
    /* .get_tensor_async   = */ nullptr,
    /* .set_tensor_2d_async= */ nullptr,
    /* .get_tensor_2d_async= */ nullptr,
    /* .cpy_tensor_async   = */ nullptr,
    /* .synchronize        = */ nullptr,
    /* .graph_plan_create  = */ nullptr,
    /* .graph_plan_free    = */ nullptr,
    /* .graph_plan_update  = */ nullptr,
    /* .graph_plan_compute = */ nullptr,
    /* .graph_compute      = */ compute_graph,
    /* .event_record       = */ nullptr,
    /* .event_wait         = */ nullptr,
    /* .graph_optimize     = */ nullptr,
};

ggml_guid_t backend_guid() {
    static ggml_guid guid = {
        0x61, 0x6e, 0x65, 0x2d, 0x74, 0x74, 0x70, 0x75,
        0x2d, 0x6d, 0x75, 0x6c, 0x6d, 0x61, 0x74, 0x31,
    };
    return &guid;
}

ggml_backend_t init_backend() {
    std::unique_ptr<BackendContext> context(new (std::nothrow) BackendContext);
    if (!context) {
        return nullptr;
    }
    context->trace_limit = trace_limit_from_env();

    ggml_backend_t backend = new (std::nothrow) ggml_backend{
        /* .guid    = */ backend_guid(),
        /* .iface   = */ backend_i,
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_ane_reg(), 0),
        /* .context = */ context.get(),
    };
    if (!backend) {
        return nullptr;
    }

    context.release();
    return backend;
}

void set_n_threads(ggml_backend_t backend, int n_threads) {
    GGML_ASSERT(backend && ggml_guid_matches(backend->guid, backend_guid()));
    static_cast<BackendContext *>(backend->context)->n_threads = n_threads;
}

const char * device_get_name(ggml_backend_dev_t /*dev*/) {
    return k_backend_name;
}

const char * device_get_description(ggml_backend_dev_t /*dev*/) {
    return k_device_description;
}

void device_get_memory(ggml_backend_dev_t /*dev*/, size_t * free, size_t * total) {
    *free = 0;
    *total = 0;
}

enum ggml_backend_dev_type device_get_type(ggml_backend_dev_t /*dev*/) {
    return GGML_BACKEND_DEVICE_TYPE_ACCEL;
}

void device_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    props->name = device_get_name(dev);
    props->description = device_get_description(dev);
    props->type = device_get_type(dev);
    props->device_id = nullptr;
    device_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps = {
        /* .async                = */ false,
        /* .host_buffer          = */ false,
        /* .buffer_from_host_ptr = */ true,
        /* .events               = */ false,
    };
}

ggml_backend_t device_init_backend(ggml_backend_dev_t /*dev*/, const char * /*params*/) {
    return init_backend();
}

ggml_backend_buffer_type_t device_get_buffer_type(ggml_backend_dev_t /*dev*/) {
    return ggml_backend_cpu_buffer_type();
}

ggml_backend_buffer_t device_buffer_from_host_ptr(
        ggml_backend_dev_t /*dev*/, void * ptr, size_t size, size_t /*max_tensor_size*/) {
    return ggml_backend_cpu_buffer_from_ptr(ptr, size);
}

bool device_supports_op(ggml_backend_dev_t /*dev*/, const ggml_tensor * op) {
    return ane::supports_op(op);
}

bool device_supports_buft(ggml_backend_dev_t /*dev*/, ggml_backend_buffer_type_t buft) {
    return ggml_backend_buft_is_host(buft);
}

bool device_offload_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    return op->op == GGML_OP_MUL_MAT && device_supports_op(dev, op);
}

const ggml_backend_device_i device_i = {
    /* .get_name             = */ device_get_name,
    /* .get_description      = */ device_get_description,
    /* .get_memory           = */ device_get_memory,
    /* .get_type             = */ device_get_type,
    /* .get_props            = */ device_get_props,
    /* .init_backend         = */ device_init_backend,
    /* .get_buffer_type      = */ device_get_buffer_type,
    /* .get_host_buffer_type = */ nullptr,
    /* .buffer_from_host_ptr = */ device_buffer_from_host_ptr,
    /* .supports_op          = */ device_supports_op,
    /* .supports_buft        = */ device_supports_buft,
    /* .offload_op           = */ device_offload_op,
    /* .event_new            = */ nullptr,
    /* .event_free           = */ nullptr,
    /* .event_synchronize    = */ nullptr,
};

const char * reg_get_name(ggml_backend_reg_t /*reg*/) {
    return k_backend_name;
}

size_t reg_get_device_count(ggml_backend_reg_t /*reg*/) {
    return 1;
}

ggml_backend_dev_t reg_get_device(ggml_backend_reg_t reg, size_t index) {
    GGML_ASSERT(index == 0);

    static ggml_backend_device device = {
        /* .iface   = */ device_i,
        /* .reg     = */ reg,
        /* .context = */ nullptr,
    };
    return &device;
}

ggml_backend_feature g_features[] = {
    { "op", "mul_mat_as_conv1x1" },
    { "buffer", "host" },
    { nullptr, nullptr },
};

ggml_backend_feature * get_features(ggml_backend_reg_t /*reg*/) {
    return g_features;
}

void * reg_get_proc_address(ggml_backend_reg_t /*reg*/, const char * name) {
    if (std::strcmp(name, k_set_threads_proc) == 0) {
        return reinterpret_cast<void *>(set_n_threads);
    }
    if (std::strcmp(name, k_get_features_proc) == 0) {
        return reinterpret_cast<void *>(get_features);
    }
    return nullptr;
}

const ggml_backend_reg_i reg_i = {
    /* .get_name         = */ reg_get_name,
    /* .get_device_count = */ reg_get_device_count,
    /* .get_device       = */ reg_get_device,
    /* .get_proc_address = */ reg_get_proc_address,
};

}  // namespace

ggml_backend_reg_t ggml_backend_ane_reg(void) {
    static ggml_backend_reg reg = {
        /* .api_version = */ GGML_BACKEND_API_VERSION,
        /* .iface       = */ reg_i,
        /* .context     = */ nullptr,
    };
    return &reg;
}

GGML_BACKEND_DL_IMPL(ggml_backend_ane_reg)
