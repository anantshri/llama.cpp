#include "moe-mv-esimd.hpp"

#include <algorithm>

#ifdef GGML_SYCL_DMMV_HAS_ESIMD
#include <sycl/ext/intel/esimd.hpp>
#endif

#ifdef GGML_SYCL_DMMV_HAS_ESIMD

#ifndef ESIMD_INLINE
#define ESIMD_INLINE inline __attribute__((always_inline))
#endif

using namespace sycl::ext::intel::esimd;

static constexpr int MOE_MV_WG    = 32;
static constexpr int MOE_MV_MAX_Y = 16384; // activation values that fit the SLM of the int8 kernels

// SLM of the int8 kernels: [grid] [activation scale per 32 values] [sum of the int8 values per 32] [int8 activation]
template <int GRID_WORDS> struct moe_mv_slm {
    static constexpr uint32_t yd   = GRID_WORDS * sizeof(uint32_t);
    static constexpr uint32_t ys   = yd + MOE_MV_MAX_Y / 32 * sizeof(float);
    static constexpr uint32_t yq   = ys + MOE_MV_MAX_Y / 32 * sizeof(int32_t);
    static constexpr uint32_t size = yq + MOE_MV_MAX_Y;
};

template <typename SLM> ESIMD_INLINE void moe_mv_quantize_y(const float * y, const int n, const int tid) {
    for (int j = tid; j < n / 32; j += MOE_MV_WG) {
        simd<float, 32>   v    = block_load<float, 32>(y + j * 32);
        const float       amax = hmax<float>(abs(v));
        const float       id   = amax > 0.0f ? 127.0f / amax : 0.0f;
        simd<int32_t, 32> q    = convert<int32_t>(rnde<float, 32>(v * id));
        slm_block_store<int8_t, 32>(SLM::yq + j * 32, convert<int8_t>(q));
        slm_scalar_store<float>(SLM::yd + j * sizeof(float), amax / 127.0f);
        slm_scalar_store<int32_t>(SLM::ys + j * sizeof(int32_t), reduce<int32_t>(q, std::plus<>{}));
    }
}

ESIMD_INLINE void moe_mv_stage_grid(const uint32_t * grid, const int n_words, const int tid) {
    for (int i = tid * 16; i < n_words; i += MOE_MV_WG * 16) {
        slm_block_store<uint32_t, 16>(i * sizeof(uint32_t), block_load<uint32_t, 16>(grid + i));
    }
}

template <int N, int NG>
ESIMD_INLINE simd<int32_t, NG> moe_mv_dp4a_sums(simd<int32_t, N> yq, simd<uint32_t, N> w) {
    simd<int32_t, N> p = dp4a<int32_t, int32_t, int32_t, int32_t, N>(simd<int32_t, N>(0), yq, w.template bit_cast_view<int32_t>());
    simd<int32_t, N / 2> p2 = p.template select<N / 2, 2>(0) + p.template select<N / 2, 2>(1);
    simd<int32_t, N / 4> p4 = p2.template select<N / 4, 2>(0) + p2.template select<N / 4, 2>(1);
    if constexpr (N / 4 == NG) {
        return p4;
    } else {
        static_assert(N / 8 == NG);
        return p4.template select<NG, 2>(0) + p4.template select<NG, 2>(1);
    }
}

template <int NG> ESIMD_INLINE float moe_mv_sum(simd<float, NG> v) {
    return reduce<float>(v, std::plus<>{});
}

// negate the bytes of each 4-byte lane whose bit is set in sgn (4 bits per lane), the bytes are 1..127
template <int N> ESIMD_INLINE simd<uint32_t, N> moe_mv_apply_signs(simd<uint32_t, N> grid, simd<uint32_t, N> sgn) {
    simd<uint32_t, N> m = (sgn * 0x00204081u) & 0x01010101u;
    return (grid ^ (m * 0xffu)) + m;
}

// iq4_nl code to value: a polynomial fit, exact after rounding
template <int N> ESIMD_INLINE simd<float, N> moe_mv_iq4_values(simd<uint16_t, N> n) {
    using h = sycl::half;
    simd<h, N> x = n;
    x -= h(7.5f);
    simd<h, N> p = h(1.447913936e-04f);
    p = p * x + h(1.084357675e-03f);
    p = p * x + h(6.978526453e-02f);
    p = p * x + h(-1.134981564e-01f);
    p = p * x + h(1.161644985e+01f);
    p = p * x + h(-4.417674999e+00f);
    simd<float, N> pf = p;
    return rnde<float, N>(pf);
}

// Walks the (expert, R rows) units of one token with one thread per hardware thread slot: each thread takes every
// n_threads-th unit, so there is one launch wave and no barrier in the main loop.
template <typename K> static void moe_mv_launch(const ggml_sycl_moe_mv & mv, dpct::queue_ptr stream) {
    // 8 thread slots per compute unit
    const int n_wg = std::max(1, (int) stream->get_device().get_info<sycl::info::device::max_compute_units>() * 8 / MOE_MV_WG);

    stream->parallel_for(
        sycl::nd_range<1>((size_t) n_wg * MOE_MV_WG, MOE_MV_WG),
        [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
            if constexpr (K::slm_size > 0) {
                slm_init<K::slm_size>();
                K::prologue(mv, it.get_local_id(0));
                barrier();
            }
            constexpr int R         = K::R;
            const int     n_units   = (mv.nrows + R - 1) / R;
            const int     total     = mv.n_used * n_units;
            const int     n_threads = it.get_global_range(0);
            for (int u = it.get_global_id(0); u < total; u += n_threads) {
                const int     e    = u / n_units;
                const int     row0 = (u - e * n_units) * R;
                const int32_t id   = mv.ids[e];
                float *       dst  = (float *) ((char *) mv.dst + (size_t) e * mv.dst_stride) + row0;
                const int     n    = std::min(R, mv.nrows - row0);
                for (int r = 0; r < n; ++r) {
                    // negative id: skipped slot
                    dst[r] = id < 0 ? 0.0f : K::row(mv, (size_t) id * mv.expert_stride, mv.n_y == 1 ? 0 : e, row0 + r);
                }
            }
        });
}

// iq4_nl, canonical blocks, N: 32-value groups in one step
struct moe_mv_iq4_nl {
    static constexpr int R        = 2;
    static constexpr int slm_size = 0;

    template <int N> static ESIMD_INLINE void step(const uint8_t * p, const float * y, simd<float, 16> & acc) {
        constexpr int BS = sizeof(block_iq4_nl);
        simd<uint32_t, N * BS / 4> raw = block_load<uint32_t, N * BS / 4>((const uint32_t *) p, element_aligned_tag{});
        simd<float, 32 * N>        yv  = block_load<float, 32 * N>(y);
        auto rb = raw.template bit_cast_view<uint8_t>();
        auto rh = raw.template bit_cast_view<sycl::half>();
        simd<uint16_t, 16 * N> q;
        simd<sycl::half, N>    dh = rh.template select<N, BS / 2>(0);
        simd<float, N>         d  = dh;
#pragma unroll
        for (int s = 0; s < N; ++s) {
            q.template select<16, 1>(16 * s) = rb.template select<16, 1>(s * BS + 2);
        }
        simd<float, 16 * N> lo = moe_mv_iq4_values<16 * N>(q & 0xF);
        simd<float, 16 * N> hi = moe_mv_iq4_values<16 * N>(q >> 4);
#pragma unroll
        for (int s = 0; s < N; ++s) {
            simd<float, 16> t = yv.template select<16, 1>(32 * s) * lo.template select<16, 1>(16 * s) +
                                yv.template select<16, 1>(32 * s + 16) * hi.template select<16, 1>(16 * s);
            const float ds = d[s];
            acc += t * ds;
        }
    }

    static ESIMD_INLINE float row(const ggml_sycl_moe_mv & mv, size_t w_off, int iy, int row) {
        const int       n = mv.ncols / 32;
        const uint8_t * p = (const uint8_t *) mv.w + w_off + (size_t) row * n * sizeof(block_iq4_nl);
        const float *   y = mv.y + (size_t) iy * mv.ncols;
        simd<float, 16> acc = 0.0f;
        int b = 0;
        for (; b + 20 <= n; b += 20) {
            step<20>(p + b * sizeof(block_iq4_nl), y + b * 32, acc);
        }
        for (; b + 8 <= n; b += 8) {
            step<8>(p + b * sizeof(block_iq4_nl), y + b * 32, acc);
        }
        for (; b < n; b += 4) {
            step<4>(p + b * sizeof(block_iq4_nl), y + b * 32, acc);
        }
        return moe_mv_sum<16>(acc);
    }
};

// q5_0 and q2_0, canonical blocks, int8 activation. The offsets of the formats come off through the activation sums.
template <ggml_type TYPE> struct moe_mv_offset_dp4a {
    static constexpr int R        = 4;
    using SLM                     = moe_mv_slm<0>;
    static constexpr int slm_size = SLM::size;
    static constexpr int   row_bytes_128 = TYPE == GGML_TYPE_Q5_0 ? 4 * sizeof(block_q5_0) : 2 * sizeof(block_q2_0);
    static constexpr float offset        = TYPE == GGML_TYPE_Q5_0 ? 16.0f : 1.0f;

    static ESIMD_INLINE void prologue(const ggml_sycl_moe_mv & mv, int tid) {
        moe_mv_quantize_y<SLM>(mv.y, mv.n_y * mv.ncols, tid);
    }

    // N groups of 32 values: 8 lanes of 4 values and one scale each
    template <int N> static ESIMD_INLINE void decode(const uint8_t * p, simd<uint32_t, 8 * N> & w, simd<float, N> & d) {
        constexpr int NW = row_bytes_128 * N / 4 / 4;
        simd<uint32_t, NW> raw = block_load<uint32_t, NW>((const uint32_t *) p, element_aligned_tag{});
        auto rb = raw.template bit_cast_view<uint8_t>();
        auto rh = raw.template bit_cast_view<sycl::half>();
        if constexpr (TYPE == GGML_TYPE_Q5_0) {
            constexpr int BS = sizeof(block_q5_0);
            simd<uint8_t, 16 * N> qs;
            simd<uint8_t, 4 * N>  qh;
#pragma unroll
            for (int s = 0; s < N; ++s) {
                qh.template select<4, 1>(4 * s)   = rb.template select<4, 1>(s * BS + 2);
                qs.template select<16, 1>(16 * s) = rb.template select<16, 1>(s * BS + 6);
            }
            simd<sycl::half, N> dh = rh.template select<N, BS / 2>(0);
            d = dh;
            auto w2 = w.template bit_cast_view<uint32_t, N, 8>();
            auto q2 = qs.template bit_cast_view<uint32_t, N, 4>();
            w2.template select<N, 1, 4, 1>(0, 0) = q2 & 0x0f0f0f0fu;
            w2.template select<N, 1, 4, 1>(0, 4) = (q2 >> 4) & 0x0f0f0f0fu;
            const simd<uint32_t, 8 * N> lane(0, 1);
            simd<uint32_t, N>           hw = qh.template bit_cast_view<uint32_t>();
            simd<uint32_t, 8 * N>       h  = hw.template replicate_vs_w_hs<N, 1, 8, 0>(0);
            h = (((h >> ((lane & 7) * 4)) & 0xfu) * 0x00204081u) & 0x01010101u;
            w |= h << 4;
        } else {
            constexpr int BS = sizeof(block_q2_0);
            simd<uint32_t, 8 * N> x;
#pragma unroll
            for (int s = 0; s < N / 2; ++s) {
                x.template select<16, 1>(16 * s) = rb.template select<16, 1>(s * BS + 2);
                const sycl::half ds = rh[s * BS / 2];
                const float      df = ds;
                d.template select<2, 1>(2 * s) = df;
            }
            w = (x | (x << 6) | (x << 12) | (x << 18)) & 0x03030303u;
        }
    }

    template <int N> static ESIMD_INLINE float step(const uint8_t * p, int g) {
        simd<uint32_t, 8 * N> w;
        simd<float, N>        d;
        decode<N>(p, w, d);
        simd<int32_t, 8 * N> yq = slm_block_load<int32_t, 8 * N>(SLM::yq + g * 32);
        simd<float, N>       yd = slm_block_load<float, N>(SLM::yd + g * sizeof(float));
        simd<int32_t, N>     ys = slm_block_load<int32_t, N>(SLM::ys + g * sizeof(int32_t));
        simd<int32_t, N>     s  = moe_mv_dp4a_sums<8 * N, N>(yq, w);
        return moe_mv_sum<N>((convert<float>(s) - convert<float>(ys) * offset) * d * yd);
    }

    static ESIMD_INLINE float row(const ggml_sycl_moe_mv & mv, size_t w_off, int iy, int row) {
        const int       n   = mv.ncols / 32;
        const uint8_t * p   = (const uint8_t *) mv.w + w_off + (size_t) row * (n / 4) * row_bytes_128;
        float           sum = 0.0f;
        int b = 0;
        for (; b + 20 <= n; b += 20) {
            sum += step<20>(p + b / 4 * row_bytes_128, iy * n + b);
        }
        for (; b + 8 <= n; b += 8) {
            sum += step<8>(p + b / 4 * row_bytes_128, iy * n + b);
        }
        for (; b < n; b += 4) {
            sum += step<4>(p + b / 4 * row_bytes_128, iy * n + b);
        }
        return sum;
    }
};

// The grid formats, reordered, int8 activation. decode() gives the 64 lanes of 4 signed weights of each block and the
// scale of each group of 32 (iq3) or 16 (iq2_s) values.

// [qs 64] [qh 8] [signs 32] [d, scales 6] per block
struct moe_mv_iq3_s {
    static constexpr int grid_words = 512;
    static constexpr int n_scales   = 8;
    static const uint32_t * grid() { return iq3s_grid; }

    template <int NB> static ESIMD_INLINE void decode(const uint8_t * p, size_t nb, size_t ib, simd<uint32_t, 64 * NB> & w, simd<float, 8 * NB> & sc) {
        simd<uint8_t, 64 * NB> qs   = block_load<uint8_t, 64 * NB>(p + ib * 64);
        simd<uint8_t, 8 * NB>  qh   = block_load<uint8_t, 8 * NB>(p + nb * 64 + ib * 8);
        simd<uint8_t, 32 * NB> sg   = block_load<uint8_t, 32 * NB>(p + nb * 72 + ib * 32);
        simd<uint16_t, 3 * NB> meta = block_load<uint16_t, 3 * NB>((const uint16_t *) (p + nb * 104 + ib * 6), element_aligned_tag{});
        const simd<uint32_t, 64> lane(0, 1);
#pragma unroll
        for (int k = 0; k < NB; ++k) {
            simd<uint32_t, 64> qh64 = qh.template replicate_vs_w_hs<8, 1, 8, 0>(8 * k);
            simd<uint32_t, 64> idx  = qs.template select<64, 1>(64 * k);
            idx |= ((qh64 >> (lane & 7)) & 1u) << 8;
            simd<uint32_t, 64> off  = idx * (uint32_t) sizeof(uint32_t);
            simd<uint32_t, 64> sgn  = sg.template replicate_vs_w_hs<32, 1, 2, 0>(32 * k);
            sgn = (sgn >> ((lane & 1) * 4)) & 0xfu;
            w.template select<64, 1>(64 * k) = moe_mv_apply_signs<64>(slm_gather<uint32_t, 64>(off), sgn);

            const sycl::half dh = meta.template bit_cast_view<sycl::half>()[3 * k];
            const float      d  = dh;
            simd<uint16_t, 2> s16 = meta.template select<2, 1>(3 * k + 1);
            simd<uint32_t, 4> s4  = s16.template bit_cast_view<uint8_t>();
            simd<float, 4>    lo  = s4 & 0xfu;
            simd<float, 4>    hi  = s4 >> 4;
            sc.template select<4, 2>(8 * k)     = (lo * 2.0f + 1.0f) * d;
            sc.template select<4, 2>(8 * k + 1) = (hi * 2.0f + 1.0f) * d;
        }
    }
};

// [qs 64, scales and signs 32] [d 2] per block, the 8th sign of a group is the parity of its 7 bits
struct moe_mv_iq3_xxs {
    static constexpr int grid_words = 256;
    static constexpr int n_scales   = 8;
    static const uint32_t * grid() { return iq3xxs_grid; }

    template <int NB> static ESIMD_INLINE void decode(const uint8_t * p, size_t nb, size_t ib, simd<uint32_t, 64 * NB> & w, simd<float, 8 * NB> & sc) {
        simd<uint8_t, 96 * NB> q  = block_load<uint8_t, 96 * NB>(p + ib * 96);
        simd<sycl::half, NB>   dh = block_load<sycl::half, NB>((const sycl::half *) (p + nb * 96) + ib, element_aligned_tag{});
        simd<float, NB>        d  = dh;
        const simd<uint32_t, 64> lane(0, 1);
        const simd<uint32_t, 64> shift7 = ((lane & 7) >> 1) * 7;
#pragma unroll
        for (int k = 0; k < NB; ++k) {
            simd<uint32_t, 64> idx = q.template select<64, 1>(96 * k);
            simd<uint32_t, 64> off = idx * (uint32_t) sizeof(uint32_t);
            simd<uint8_t, 32>  sb  = q.template select<32, 1>(96 * k + 64);
            simd<uint32_t, 8>  aux = sb.template bit_cast_view<uint32_t>();
            simd<uint32_t, 8>  s4  = aux >> 28;
            simd<float, 8>     s4f = s4;
            const float        dk  = d[k];
            sc.template select<8, 1>(8 * k) = (s4f + 0.5f) * (0.5f * dk);

            simd<uint32_t, 64> aux64 = aux.template replicate_vs_w_hs<8, 1, 8, 0>(0);
            simd<uint32_t, 64> s7    = (aux64 >> shift7) & 127u;
            simd<uint32_t, 64> s8    = s7 | ((cbit(s7) & 1u) << 7);
            simd<uint32_t, 64> sgn   = (s8 >> ((lane & 1) * 4)) & 0xfu;
            w.template select<64, 1>(64 * k) = moe_mv_apply_signs<64>(slm_gather<uint32_t, 64>(off), sgn);
        }
    }
};

// [qs 32, signs 32] [qh 8] [scales 8] [d 2] per block, a grid entry is 8 values
struct moe_mv_iq2_s {
    static constexpr int grid_words = 2048;
    static constexpr int n_scales   = 16;
    static const uint32_t * grid() { return (const uint32_t *) iq2s_grid; }

    template <int NB> static ESIMD_INLINE void decode(const uint8_t * p, size_t nb, size_t ib, simd<uint32_t, 64 * NB> & w, simd<float, 16 * NB> & sc) {
        simd<uint8_t, 64 * NB> qs = block_load<uint8_t, 64 * NB>(p + ib * 64);
        simd<uint8_t, 8 * NB>  qh = block_load<uint8_t, 8 * NB>(p + nb * 64 + ib * 8);
        simd<uint8_t, 8 * NB>  sb = block_load<uint8_t, 8 * NB>(p + nb * 72 + ib * 8);
        simd<sycl::half, NB>   dh = block_load<sycl::half, NB>((const sycl::half *) (p + nb * 80) + ib, element_aligned_tag{});
        simd<float, NB>        d  = dh;
        const simd<uint32_t, 64> lane(0, 1);
        const simd<uint32_t, 64> half4 = (lane & 1) * 4;
#pragma unroll
        for (int k = 0; k < NB; ++k) {
            simd<uint32_t, 64> lo   = qs.template replicate_vs_w_hs<32, 1, 2, 0>(64 * k);
            simd<uint32_t, 64> qh64 = qh.template replicate_vs_w_hs<8, 1, 8, 0>(8 * k);
            simd<uint32_t, 64> idx  = lo | (((qh64 >> (((lane >> 1) & 3) * 2)) & 3u) << 8);
            simd<uint32_t, 64> off  = idx * (uint32_t) sizeof(uint64_t) + half4;
            simd<uint32_t, 64> sgn  = qs.template replicate_vs_w_hs<32, 1, 2, 0>(64 * k + 32);
            sgn = (sgn >> half4) & 0xfu;
            w.template select<64, 1>(64 * k) = moe_mv_apply_signs<64>(slm_gather<uint32_t, 64>(off), sgn);

            simd<uint32_t, 8> s8 = sb.template select<8, 1>(8 * k);
            simd<float, 8>    lf = s8 & 0xfu;
            simd<float, 8>    hf = s8 >> 4;
            const float       dk = d[k];
            sc.template select<8, 2>(16 * k)     = (lf + 0.5f) * (0.25f * dk);
            sc.template select<8, 2>(16 * k + 1) = (hf + 0.5f) * (0.25f * dk);
        }
    }
};

ESIMD_INLINE float moe_mv_swiglu(const float g, const float u) {
    return g / (1.0f + sycl::exp(-g)) * u;
}

// N: blocks in one step
template <typename F> struct moe_mv_grid_glu {
    static constexpr int R        = 1;
    using SLM                     = moe_mv_slm<F::grid_words>;
    static constexpr int slm_size = SLM::size;

    static ESIMD_INLINE void prologue(const ggml_sycl_moe_mv & mv, int tid) {
        moe_mv_stage_grid(F::grid(), F::grid_words, tid);
        moe_mv_quantize_y<SLM>(mv.y, mv.n_y * mv.ncols, tid);
    }

    template <int N>
    static ESIMD_INLINE float dot(const uint8_t * p, size_t nb, size_t ib, simd<int32_t, 64 * N> yq, simd<float, F::n_scales * N> yd) {
        constexpr int NS = F::n_scales * N;
        simd<uint32_t, 64 * N> w;
        simd<float, NS>        sc;
        F::template decode<N>(p, nb, ib, w, sc);
        simd<int32_t, NS> s = moe_mv_dp4a_sums<64 * N, NS>(yq, w);
        return moe_mv_sum<NS>(convert<float>(s) * sc * yd);
    }

    template <int N>
    static ESIMD_INLINE void step(const uint8_t * pg, const uint8_t * pu, size_t nb, size_t ib, int b, int yb, float & g, float & u) {
        simd<int32_t, 64 * N> yq = slm_block_load<int32_t, 64 * N>(SLM::yq + (yb + b) * QK_K);
        simd<float, 8 * N>    y8 = slm_block_load<float, 8 * N>(SLM::yd + (yb + b) * 8 * sizeof(float));
        simd<float, F::n_scales * N> yd = y8.template replicate_vs_w_hs<8 * N, 1, F::n_scales / 8, 0>(0);
        g += dot<N>(pg, nb, ib + b, yq, yd);
        u += dot<N>(pu, nb, ib + b, yq, yd);
    }

    static ESIMD_INLINE float row(const ggml_sycl_moe_mv & mv, size_t w_off, int iy, int row) {
        const int       n  = mv.ncols / QK_K;
        const size_t    nb = (size_t) mv.nrows * n;
        const size_t    ib = (size_t) row * n;
        const uint8_t * pg = (const uint8_t *) mv.w + w_off;
        const uint8_t * pu = (const uint8_t *) mv.w_up + w_off;
        float g = 0.0f;
        float u = 0.0f;
        int b = 0;
        for (; b + 4 <= n; b += 4) {
            step<4>(pg, pu, nb, ib, b, iy * n, g, u);
        }
        for (; b + 2 <= n; b += 2) {
            step<2>(pg, pu, nb, ib, b, iy * n, g, u);
        }
        if (b < n) {
            step<1>(pg, pu, nb, ib, b, iy * n, g, u);
        }
        return moe_mv_swiglu(g, u);
    }
};

// iq4_xs, reordered: [qs 128] [d, scales_h, scales_l 8] per block, f32 activation
struct moe_mv_iq4_xs_glu {
    static constexpr int R        = 1;
    static constexpr int slm_size = 0;
    static constexpr int max_blocks = 16;

    struct meta {
        simd<uint32_t, max_blocks> dh; // d | scales_h << 16
        simd<uint32_t, max_blocks> sl;
    };

    // all block records of the row in one round
    static ESIMD_INLINE meta load_meta(const uint8_t * rec, const int n) {
        const simd<uint32_t, max_blocks> lane(0, 1);
        const simd_mask<max_blocks>      in_row = lane < (uint32_t) n;
        meta m;
        m.dh = gather<uint32_t, max_blocks>((const uint32_t *) rec, simd<uint32_t, max_blocks>(lane * 8u), in_row);
        m.sl = gather<uint32_t, max_blocks>((const uint32_t *) rec, simd<uint32_t, max_blocks>(lane * 8u + 4u), in_row);
        return m;
    }

    static ESIMD_INLINE void block(const uint8_t * qs, const meta & m, const int b, simd<float, 256> & y, simd<float, 16> & acc) {
        const simd<uint32_t, 8> sub(0, 1);
        simd<uint16_t, 128> q  = block_load<uint8_t, 128>(qs);
        simd<float, 128>    lo = moe_mv_iq4_values<128>(q & 0xF);
        simd<float, 128>    hi = moe_mv_iq4_values<128>(q >> 4);
        simd<uint32_t, 1>   dh = m.dh[b];
        const uint32_t      sl = m.sl[b];
        const uint32_t      sh = dh[0] >> 16;
        const sycl::half    d  = dh.template bit_cast_view<sycl::half>()[0];
        const float         df = d;
        simd<uint32_t, 8>   ls = ((sl >> (sub * 4u)) & 0xFu) | (((sh >> (sub * 2u)) & 3u) << 4);
        simd<float, 8>      sc = (convert<float>(ls) - 32.0f) * df;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            simd<float, 16> t = y.template select<16, 1>(32 * s) * lo.template select<16, 1>(16 * s) +
                                y.template select<16, 1>(32 * s + 16) * hi.template select<16, 1>(16 * s);
            const float ss = sc[s];
            acc += t * ss;
        }
    }

    static ESIMD_INLINE float row(const ggml_sycl_moe_mv & mv, size_t w_off, int iy, int row) {
        const int       n   = mv.ncols / QK_K;
        const size_t    nb  = (size_t) mv.nrows * n;
        const size_t    ib  = (size_t) row * n;
        const uint8_t * pg  = (const uint8_t *) mv.w + w_off;
        const uint8_t * pu  = (const uint8_t *) mv.w_up + w_off;
        const float *   y   = mv.y + (size_t) iy * mv.ncols;
        const meta      mg  = load_meta(pg + nb * 128 + ib * 8, n);
        const meta      mu  = load_meta(pu + nb * 128 + ib * 8, n);
        simd<float, 16> g   = 0.0f;
        simd<float, 16> u   = 0.0f;
        for (int b = 0; b < n; ++b) {
            simd<float, 256> yv = block_load<float, 256>(y + b * QK_K);
            block(pg + (ib + b) * 128, mg, b, yv, g);
            block(pu + (ib + b) * 128, mu, b, yv, u);
        }
        return moe_mv_swiglu(moe_mv_sum<16>(g), moe_mv_sum<16>(u));
    }
};

bool ggml_sycl_moe_mv_esimd(const ggml_sycl_moe_mv & mv, dpct::queue_ptr stream) {
    // steps of 128 values keep every load on a 4-byte boundary
    if (mv.ncols % 128 != 0 || (uintptr_t) mv.w % 4 != 0 || mv.expert_stride % 4 != 0) {
        return false;
    }
    const bool y_fits_slm = mv.n_y * mv.ncols <= MOE_MV_MAX_Y;
    if (mv.type == GGML_TYPE_IQ4_NL && !mv.reordered) {
        moe_mv_launch<moe_mv_iq4_nl>(mv, stream);
    } else if (mv.type == GGML_TYPE_Q5_0 && !mv.reordered && y_fits_slm) {
        moe_mv_launch<moe_mv_offset_dp4a<GGML_TYPE_Q5_0>>(mv, stream);
    } else if (mv.type == GGML_TYPE_Q2_0 && !mv.reordered && y_fits_slm) {
        moe_mv_launch<moe_mv_offset_dp4a<GGML_TYPE_Q2_0>>(mv, stream);
    } else {
        return false;
    }
    return true;
}

bool ggml_sycl_moe_mv_glu_esimd_supported(const ggml_sycl_moe_mv & mv) {
    if (mv.ncols % QK_K != 0 || (uintptr_t) mv.w % 4 != 0 || (uintptr_t) mv.w_up % 4 != 0 || mv.expert_stride % 4 != 0) {
        return false;
    }
    switch (mv.type) {
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ2_S:
            return mv.n_y * mv.ncols <= MOE_MV_MAX_Y;
        case GGML_TYPE_IQ4_XS:
            return mv.ncols <= moe_mv_iq4_xs_glu::max_blocks * QK_K;
        default:
            return false;
    }
}

bool ggml_sycl_moe_mv_glu_esimd(const ggml_sycl_moe_mv & mv, dpct::queue_ptr stream) {
    if (!mv.reordered || !ggml_sycl_moe_mv_glu_esimd_supported(mv)) {
        return false;
    }
    switch (mv.type) {
        case GGML_TYPE_IQ3_S:   moe_mv_launch<moe_mv_grid_glu<moe_mv_iq3_s>>(mv, stream); return true;
        case GGML_TYPE_IQ3_XXS: moe_mv_launch<moe_mv_grid_glu<moe_mv_iq3_xxs>>(mv, stream); return true;
        case GGML_TYPE_IQ2_S:   moe_mv_launch<moe_mv_grid_glu<moe_mv_iq2_s>>(mv, stream); return true;
        case GGML_TYPE_IQ4_XS:  moe_mv_launch<moe_mv_iq4_xs_glu>(mv, stream);       return true;
        default:                return false;
    }
}

#else

bool ggml_sycl_moe_mv_esimd(const ggml_sycl_moe_mv &, dpct::queue_ptr) {
    return false;
}

bool ggml_sycl_moe_mv_glu_esimd(const ggml_sycl_moe_mv &, dpct::queue_ptr) {
    return false;
}

bool ggml_sycl_moe_mv_glu_esimd_supported(const ggml_sycl_moe_mv &) {
    return false;
}

#endif // GGML_SYCL_DMMV_HAS_ESIMD
