#ifndef GGML_SYCL_MOE_MV_ESIMD_HPP
#define GGML_SYCL_MOE_MV_ESIMD_HPP

#include "common.hpp"

// Routed-expert mat-vec of one token, with the f32 activation as input.
struct ggml_sycl_moe_mv {
    ggml_type       type;
    bool            reordered;
    const void *    w;       // expert weights, the gate for the GLU kernels
    const void *    w_up;    // GLU kernels only
    const float *   y;       // one activation row, or one per routed expert
    const int32_t * ids;
    float *         dst;
    int             ncols;
    int             nrows;
    int             n_used;  // routed experts
    int             n_y;     // activation rows: 1 or n_used
    size_t          expert_stride;
    size_t          dst_stride;
};

// dst = w * y for each routed expert. False if the type, layout or shape is not covered, nothing is launched then.
bool ggml_sycl_moe_mv_esimd(const ggml_sycl_moe_mv & mv, dpct::queue_ptr stream);

// dst = swiglu(w * y, w_up * y) for each routed expert.
bool ggml_sycl_moe_mv_glu_esimd(const ggml_sycl_moe_mv & mv, dpct::queue_ptr stream);

// true if ggml_sycl_moe_mv_glu_esimd() takes the type and shape once the weights are reordered
bool ggml_sycl_moe_mv_glu_esimd_supported(const ggml_sycl_moe_mv & mv);

#endif // GGML_SYCL_MOE_MV_ESIMD_HPP
