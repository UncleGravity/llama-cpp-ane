#pragma once

#import <Foundation/Foundation.h>

namespace ane {

NSData * build_weight_blob_from_fp32(const float * src, NSUInteger n_elem);

}  // namespace ane
