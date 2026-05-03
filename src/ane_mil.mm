#include "ane_mil.h"

#include "ane_blob.h"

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
#include <initializer_list>
#include <string>
#include <unordered_map>
#include <unordered_set>

namespace ane {
namespace {

constexpr int k_m_alignment = 16;
constexpr int k_min_k = 256;

bool env_enabled(const char * name) {
    const char * value = std::getenv(name);
    return value && std::strcmp(value, "0") != 0;
}

bool type_can_convert_to_float(ggml_type type) {
    if (type == GGML_TYPE_F32) {
        return true;
    }

    const ggml_type_traits * traits = ggml_get_type_traits(type);
    return traits && traits->to_float;
}

bool is_2d_activation(const ggml_tensor * tensor) {
    if (!tensor) {
        return false;
    }

    if (tensor->ne[2] != 1 || tensor->ne[3] != 1) {
        return false;
    }

    const int k = static_cast<int>(tensor->ne[0]);
    const int m = static_cast<int>(tensor->ne[1]);
    if (k < k_min_k || m < k_m_alignment || (m % k_m_alignment) != 0) {
        return false;
    }

    if (tensor->type == GGML_TYPE_F32) {
        if (tensor->nb[0] != sizeof(float)) {
            return false;
        }
        if (tensor->nb[1] != static_cast<size_t>(k) * sizeof(float)) {
            return false;
        }
    }

    return true;
}

bool is_const_leaf(const ggml_tensor * tensor) {
    return tensor && tensor->op == GGML_OP_NONE && tensor->data != nullptr;
}

bool supports_mul_mat(const ggml_tensor * dst) {
    const ggml_tensor * weight = dst->src[0];
    const ggml_tensor * input = dst->src[1];
    if (!weight || !input) {
        return false;
    }

    if (!type_can_convert_to_float(weight->type) ||
        !type_can_convert_to_float(input->type) ||
        dst->type != GGML_TYPE_F32) {
        return false;
    }

    if (weight->ne[0] != input->ne[0]) {
        return false;
    }
    if (dst->ne[0] != weight->ne[1] || dst->ne[1] != input->ne[1]) {
        return false;
    }
    if (weight->ne[2] != 1 || weight->ne[3] != 1 ||
        input->ne[2] != 1 || input->ne[3] != 1 ||
        dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }

    if (weight->ne[0] % ggml_blck_size(weight->type) != 0 ||
        input->ne[0] % ggml_blck_size(input->type) != 0) {
        return false;
    }

    if (weight->nb[0] != ggml_type_size(weight->type) ||
        input->nb[0] != ggml_type_size(input->type) ||
        dst->nb[0] != sizeof(float)) {
        return false;
    }

    return is_const_leaf(weight) && is_2d_activation(input) && is_2d_activation(dst);
}

class MilBuilder {
public:
    MilBuilder()
        : body_([NSMutableString string]),
          weight_dict_([NSMutableDictionary dictionary]),
          weight_files_([NSMutableDictionary dictionary]) {}

    bool build(const ggml_cgraph * cgraph, GraphPlan * plan);

private:
    NSMutableString * body_ = nil;
    NSMutableDictionary * weight_dict_ = nil;
    NSMutableDictionary * weight_files_ = nil;
    std::unordered_map<const ggml_tensor *, std::string> names_;
    std::unordered_set<std::string> emitted_consts_;
    int next_name_ = 0;
    int next_weight_ = 0;

    std::string fresh(const char * prefix) {
        char name[32];
        std::snprintf(name, sizeof(name), "%s%d", prefix, next_name_++);
        return name;
    }

    void emit_const_string(const std::string & name, const char * value) {
        if (!emitted_consts_.insert(name).second) {
            return;
        }
        [body_ appendFormat:
            @"    string %s = const()[name=string(\"%s\"), val=string(\"%s\")];\n",
            name.c_str(), name.c_str(), value];
    }

    void emit_const_int(const std::string & name, int value) {
        if (!emitted_consts_.insert(name).second) {
            return;
        }
        [body_ appendFormat:
            @"    int32 %s = const()[name=string(\"%s\"), val=int32(%d)];\n",
            name.c_str(), name.c_str(), value];
    }

    void emit_const_int_array(const std::string & name, std::initializer_list<int> values) {
        if (!emitted_consts_.insert(name).second) {
            return;
        }

        NSMutableString * literal = [NSMutableString stringWithString:@"["];
        bool first = true;
        for (int value : values) {
            if (!first) {
                [literal appendString:@","];
            }
            [literal appendFormat:@"%d", value];
            first = false;
        }
        [literal appendString:@"]"];

        [body_ appendFormat:
            @"    tensor<int32, [%lu]> %s = const()[name=string(\"%s\"), "
             "val=tensor<int32, [%lu]>(%@)];\n",
            static_cast<unsigned long>(values.size()),
            name.c_str(),
            name.c_str(),
            static_cast<unsigned long>(values.size()),
            literal];
    }

    std::string emit_blob_weight(const ggml_tensor * tensor, int n, int k) {
        const NSUInteger elem_count = static_cast<NSUInteger>(n) * k;
        std::vector<float> fp32(elem_count);
        if (tensor->type == GGML_TYPE_F32) {
            std::memcpy(fp32.data(), tensor->data, elem_count * sizeof(float));
        } else {
            ggml_get_type_traits(tensor->type)->to_float(
                tensor->data,
                fp32.data(),
                static_cast<int64_t>(elem_count));
        }

        NSData * blob = build_weight_blob_from_fp32(fp32.data(), elem_count);

        char path[64];
        std::snprintf(path, sizeof(path), "@model_path/weights/w%d.bin", next_weight_++);
        NSString * path_string = [NSString stringWithUTF8String:path];
        weight_dict_[path_string] = @{@"offset": @0, @"data": blob};
        weight_files_[path_string] = blob;

        const std::string name = fresh("W");
        [body_ appendFormat:
            @"    tensor<fp16, [%d, %d, 1, 1]> %s = const()[name=string(\"%s\"), "
             "val=tensor<fp16, [%d, %d, 1, 1]>(BLOBFILE(path=string(\"%s\"), offset=uint64(64)))];\n",
            n, k, name.c_str(), name.c_str(), n, k, path];
        return name;
    }

    bool emit_mul_mat(const ggml_tensor * node) {
        const ggml_tensor * weight = node->src[0];
        const ggml_tensor * input = node->src[1];
        const int k = static_cast<int>(weight->ne[0]);
        const int n = static_cast<int>(weight->ne[1]);
        const int m = static_cast<int>(input->ne[1]);

        auto input_name = names_.find(input);
        if (input_name == names_.end()) {
            return false;
        }

        const std::string weight_name = emit_blob_weight(weight, n, k);
        emit_const_string("conv_pad_type", "valid");
        emit_const_int_array("conv_strides", {1, 1});
        emit_const_int_array("conv_pad", {0, 0, 0, 0});
        emit_const_int_array("conv_dilations", {1, 1});
        emit_const_int("conv_groups", 1);

        const std::string out = fresh("v");
        [body_ appendFormat:
            @"    tensor<fp16, [1, %d, 1, %d]> %s = conv("
             "dilations=conv_dilations, groups=conv_groups, pad=conv_pad, "
             "pad_type=conv_pad_type, strides=conv_strides, weight=%s, x=%s)"
             "[name=string(\"%s\")];\n",
            n,
            m,
            out.c_str(),
            weight_name.c_str(),
            input_name->second.c_str(),
            out.c_str()];
        names_[node] = out;
        return true;
    }
};

}  // namespace

bool is_metadata_op(ggml_op op) {
    switch (op) {
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            return true;
        default:
            return false;
    }
}

bool supports_op(const ggml_tensor * op) {
    if (!op) {
        return false;
    }

    if (is_metadata_op(op->op)) {
        return true;
    }

    return op->op == GGML_OP_MUL_MAT && supports_mul_mat(op);
}

bool MilBuilder::build(const ggml_cgraph * cgraph, GraphPlan * plan) {
    std::vector<const ggml_tensor *> compute_nodes;
    std::unordered_set<const ggml_tensor *> in_subgraph;

    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (is_metadata_op(node->op)) {
            continue;
        }
        if (!supports_op(node)) {
            return false;
        }
        in_subgraph.insert(node);
        compute_nodes.push_back(node);
    }

    if (compute_nodes.empty()) {
        return false;
    }

    std::unordered_set<const ggml_tensor *> seen_inputs;
    for (const ggml_tensor * node : compute_nodes) {
        for (int i = 0; i < GGML_MAX_SRC; ++i) {
            const ggml_tensor * src = node->src[i];
            if (!src || in_subgraph.count(src) || is_const_leaf(src)) {
                continue;
            }
            if (!seen_inputs.insert(src).second) {
                continue;
            }
            if (!is_2d_activation(src) || src->type != GGML_TYPE_F32) {
                return false;
            }
            plan->inputs.push_back(src);
        }
    }

    plan->outputs.assign(compute_nodes.begin(), compute_nodes.end());

    NSMutableString * header = [NSMutableString string];
    [header appendString:@"program(1.3)\n"];
    [header appendString:@"[buildInfo = dict<string, string>({})]\n"];
    [header appendString:@"{\n"];
    [header appendString:@"  func main<ios18>("];
    for (size_t i = 0; i < plan->inputs.size(); ++i) {
        const int k = static_cast<int>(plan->inputs[i]->ne[0]);
        const int m = static_cast<int>(plan->inputs[i]->ne[1]);
        if (i > 0) {
            [header appendString:@", "];
        }
        [header appendFormat:@"tensor<fp32, [1, %d, 1, %d]> in%zu", k, m, i];
    }
    [header appendString:@") {\n"];

    for (size_t i = 0; i < plan->inputs.size(); ++i) {
        const int k = static_cast<int>(plan->inputs[i]->ne[0]);
        const int m = static_cast<int>(plan->inputs[i]->ne[1]);
        const std::string name = fresh("v");
        emit_const_string("to_fp16", "fp16");
        [body_ appendFormat:
            @"    tensor<fp16, [1, %d, 1, %d]> %s = cast(dtype=to_fp16, x=in%zu)[name=string(\"in_cast%zu\")];\n",
            k, m, name.c_str(), i, i];
        names_[plan->inputs[i]] = name;
    }

    for (const ggml_tensor * node : compute_nodes) {
        if (!emit_mul_mat(node)) {
            return false;
        }
    }

    NSMutableString * cast_back = [NSMutableString string];
    NSMutableString * return_list = [NSMutableString string];
    for (size_t i = 0; i < plan->outputs.size(); ++i) {
        const ggml_tensor * output = plan->outputs[i];
        const int k = static_cast<int>(output->ne[0]);
        const int m = static_cast<int>(output->ne[1]);
        const std::string & name = names_[output];

        emit_const_string("to_fp32", "fp32");
        [cast_back appendFormat:
            @"    tensor<fp32, [1, %d, 1, %d]> out%zu = cast(dtype=to_fp32, x=%s)[name=string(\"out_cast%zu\")];\n",
            k, m, i, name.c_str(), i];

        if (i > 0) {
            [return_list appendString:@", "];
        }
        [return_list appendFormat:@"out%zu", i];
    }

    NSMutableString * mil = [NSMutableString stringWithString:header];
    [mil appendString:body_];
    [mil appendString:cast_back];
    [mil appendFormat:@"  } -> (%@);\n}\n", return_list];

    if (env_enabled("ANE_DUMP_MIL")) {
        std::fprintf(stderr, "==== ANE MIL dump ====\n%s====\n", [mil UTF8String]);
    }

    plan->program.mil = [mil dataUsingEncoding:NSUTF8StringEncoding];
    plan->program.weight_dict = weight_dict_;
    plan->program.weight_files = weight_files_;

    for (const ggml_tensor * input : plan->inputs) {
        const int k = static_cast<int>(input->ne[0]);
        const int m = static_cast<int>(input->ne[1]);
        plan->program.input_bytes.push_back(static_cast<size_t>(k) * m * sizeof(float));
        plan->program.input_k.push_back(k);
        plan->program.input_m.push_back(m);
    }

    for (const ggml_tensor * output : plan->outputs) {
        const int k = static_cast<int>(output->ne[0]);
        const int m = static_cast<int>(output->ne[1]);
        plan->program.output_bytes.push_back(static_cast<size_t>(k) * m * sizeof(float));
        plan->program.output_k.push_back(k);
        plan->program.output_m.push_back(m);
    }

    return true;
}

bool build_graph_plan(const ggml_cgraph * cgraph, GraphPlan * plan) {
    MilBuilder builder;
    return builder.build(cgraph, plan);
}

}  // namespace ane
