#pragma once

#include "ane_runtime.h"

#include "ggml.h"

#include <vector>

namespace ane {

struct GraphPlan {
    ProgramSpec program;
    std::vector<const ggml_tensor *> inputs;
    std::vector<const ggml_tensor *> outputs;
};

bool is_metadata_op(ggml_op op);
bool supports_op(const ggml_tensor * op);
bool build_graph_plan(const ggml_cgraph * cgraph, GraphPlan * plan);

}  // namespace ane
