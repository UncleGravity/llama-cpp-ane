#include "ane_blob.h"

#include <cstdlib>
#include <cstdint>

namespace ane {

using fp16_t = __fp16;

NSData * build_weight_blob_from_fp32(const float * src, NSUInteger n_elem) {
    const NSUInteger weight_bytes = n_elem * sizeof(fp16_t);
    const NSUInteger total_bytes = 128 + weight_bytes;
    uint8_t * bytes = static_cast<uint8_t *>(std::calloc(total_bytes, 1));

    bytes[0] = 0x01;
    bytes[4] = 0x02;

    uint8_t * chunk = bytes + 64;
    chunk[0] = 0xEF;
    chunk[1] = 0xBE;
    chunk[2] = 0xAD;
    chunk[3] = 0xDE;
    chunk[4] = 0x01;
    *reinterpret_cast<uint32_t *>(chunk + 8) = static_cast<uint32_t>(weight_bytes);
    *reinterpret_cast<uint32_t *>(chunk + 16) = 128;

    auto * weights = reinterpret_cast<fp16_t *>(bytes + 128);
    for (NSUInteger i = 0; i < n_elem; ++i) {
        weights[i] = static_cast<fp16_t>(src[i]);
    }

    return [NSData dataWithBytesNoCopy:bytes length:total_bytes freeWhenDone:YES];
}

}  // namespace ane
