#pragma once

namespace ane {

void pack_2d_to_nchw(const float * ggml_mem, float * mil_mem, int k, int m);
void unpack_nchw_to_2d(const float * mil_mem, float * ggml_mem, int k, int m);

}  // namespace ane
