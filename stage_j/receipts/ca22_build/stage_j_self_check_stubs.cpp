// SPDX-License-Identifier: Apache-2.0
// Link-only stubs for the host-only Stage J runtime self-check binary. The prebuilt
// build/mi50 kernel objects predate two IK scorer symbols referenced by the full runtime
// object; the self-check never calls them (it exercises only encoder-wave planning, the
// batch arena/radix chain, and the KDL drafter). Any accidental call aborts loudly.
#include "dsv41_mi50_kernels.hpp"

#include <cstdlib>

namespace dsv41 {

void launch_ik_score_pages_32h(const uint16_t*, const uint8_t*, const uint8_t*, const uint16_t*,
                               const int32_t*, const int32_t*, float*, int, int, int, bool,
                               hipStream_t, const uint32_t*, const float*,
                               const dsv41::batch::BatchDecodeSlotDesc*, int,
                               const uint16_t*, uint32_t) {
    std::abort();
}

void launch_ik_direct_tp3_score_and_topk(const uint32_t*, const float*, const uint8_t*,
                                        const uint8_t*, const uint16_t*, float*, uint32_t*,
                                        float*, int32_t*, float*, int32_t*, int32_t*, int, int,
                                        int, int, int, int, int, int, TreeAncMask256, uint64_t,
                                        int, hipStream_t,
                                        const dsv41::batch::BatchDecodeSlotDesc*,
                                        const uint16_t*, uint32_t) {
    std::abort();
}

}  // namespace dsv41
