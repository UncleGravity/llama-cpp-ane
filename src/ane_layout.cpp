#include "ane_layout.h"

namespace ane {

void pack_2d_to_nchw(const float * ggml_mem, float * mil_mem, int k, int m) {
    for (int c = 0; c < k; ++c) {
        for (int x = 0; x < m; ++x) {
            mil_mem[c * m + x] = ggml_mem[c + x * k];
        }
    }
}

void unpack_nchw_to_2d(const float * mil_mem, float * ggml_mem, int k, int m) {
    for (int c = 0; c < k; ++c) {
        for (int x = 0; x < m; ++x) {
            ggml_mem[c + x * k] = mil_mem[c * m + x];
        }
    }
}

}  // namespace ane
