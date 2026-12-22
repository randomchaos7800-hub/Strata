// SPDX-License-Identifier: MIT
// sm_61-only SMEM-staged, register-tiled (R=2 rows/warp, WPB=8 => 16 rows/CTA)
// wide-NC (NC=2,4,8) Q8_1 DP4A GEMM for Pascal wide verify (T=2..16).
// Included from nc_kquant_kernels.cu inside namespace strata::nemochonk::detail.
#pragma once

template <NcQuantType QT>
__host__ __device__ constexpr bool sm61_smem_wide_supported() {
    return QT == NcQuantType::IQ2_S || QT == NcQuantType::IQ2_XS || QT == NcQuantType::IQ2_XXS ||
           QT == NcQuantType::IQ3_XXS || QT == NcQuantType::IQ3_S || QT == NcQuantType::IQ1_M ||
           QT == NcQuantType::IQ1_S || QT == NcQuantType::Q2_0 || QT == NcQuantType::Q2_K || QT == NcQuantType::Q3_K;
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 610)
__device__ __forceinline__ int sm61_dp4a_4(const int* w, int2 a01, int2 a23) {
    int s = GLIMMER_DP4A(w[1], a01.y, GLIMMER_DP4A(w[0], a01.x, 0));
    return GLIMMER_DP4A(w[3], a23.y, GLIMMER_DP4A(w[2], a23.x, s));
}
__device__ __forceinline__ int sm61_dp4a_8(const int* w, int2 a01, int2 a23, int2 a45, int2 a67) {
    int s = GLIMMER_DP4A(w[5], a45.y, GLIMMER_DP4A(w[4], a45.x, sm61_dp4a_4(w, a01, a23)));
    return GLIMMER_DP4A(w[7], a67.y, GLIMMER_DP4A(w[6], a67.x, s));
}

__device__ __forceinline__ int sm61_sum_i2(int2 a) {
    return GLIMMER_DP4A(0x01010101, a.y, GLIMMER_DP4A(0x01010101, a.x, 0));
}
__device__ __forceinline__ float sm61_shfl_f16(const uint8_t* p, bool cond, int grp0) {
    return __shfl_sync(0xFFFFFFFFu, cond ? pdl::ld_cs_f16_f32(p) : 0.0f, grp0);
}

template <int NC, int NTHREADS>
__device__ __forceinline__ void sm61_stage_act32_i2(
    const Q81Block* __restrict__ X, int nb32, int T, int blk0, int tid,
    int2 (&s_qs)[NC][4][32], float (&s_da)[NC][32]) {
    for (int idx = tid; idx < NC * 32; idx += NTHREADS) {
        const int j = idx >> 5, l = idx & 31, gblk = blk0 + l;
        const bool v = (j < T && gblk < nb32);
        const Q81Block* xb = v ? (X + static_cast<size_t>(j) * nb32 + gblk) : nullptr;
        const int* q32 = v ? reinterpret_cast<const int*>(xb->qs) : nullptr;
        s_da[j][l] = v ? __low2float(__ldg(&xb->ds)) : 0.0f;
        for (int k = 0; k < 4; ++k) s_qs[j][k][l] = v ? make_int2(__ldg(q32 + 2 * k), __ldg(q32 + 2 * k + 1)) : make_int2(0, 0);
    }
}
template <int NC, int NBLK, int NTHREADS>
__device__ __forceinline__ void sm61_stage_act_i32(
    const Q81Block* __restrict__ X, int nb32, int T, int blk0, int tid,
    int (&s_qs)[NC][8][NBLK], float (&s_da)[NC][NBLK]) {
    for (int idx = tid; idx < NC * NBLK; idx += NTHREADS) {
        const int j = idx >> ((NBLK == 32) ? 5 : 4), l = idx & (NBLK - 1), gblk = blk0 + l;
        const bool v = (j < T && gblk < nb32);
        const Q81Block* xb = v ? (X + static_cast<size_t>(j) * nb32 + gblk) : nullptr;
        const int* q32 = v ? reinterpret_cast<const int*>(xb->qs) : nullptr;
        s_da[j][l] = v ? __low2float(__ldg(&xb->ds)) : 0.0f;
        for (int k = 0; k < 8; ++k) s_qs[j][k][l] = v ? __ldg(q32 + k) : 0;
    }
}

template <int NC, int R>
__device__ __forceinline__ void sm61_acc_8(
    const int2 (&s_qs)[NC][4][32], const float (&s_da)[NC][32], int lane,
    const int (&w)[R][8], const float (&db)[R], float (&acc)[R][NC]) {
    #pragma unroll
    for (int j = 0; j < NC; ++j) {
        const int2 a01 = s_qs[j][0][lane], a23 = s_qs[j][1][lane], a45 = s_qs[j][2][lane], a67 = s_qs[j][3][lane];
        const float da = s_da[j][lane];
        for (int r = 0; r < R; ++r)
            acc[r][j] = fmaf(q81_i32_to_f32(sm61_dp4a_8(w[r], a01, a23, a45, a67)), db[r] * da, acc[r][j]);
    }
}

template <int NC, int R>
__device__ __forceinline__ void sm61_acc_2x4(
    const int2 (&s_qs)[NC][4][32], const float (&s_da)[NC][32], int lane,
    const int (&w)[R][8], const float (&d4)[R], const float (&sc0)[R], const float (&sc1)[R],
    float (&acc)[R][NC]) {
    #pragma unroll
    for (int j = 0; j < NC; ++j) {
        const int2 a01 = s_qs[j][0][lane], a23 = s_qs[j][1][lane], a45 = s_qs[j][2][lane], a67 = s_qs[j][3][lane];
        const float da = s_da[j][lane];
        for (int r = 0; r < R; ++r) {
            const int i0 = sm61_dp4a_4(w[r], a01, a23), i1 = sm61_dp4a_4(w[r] + 4, a45, a67);
            acc[r][j] = fmaf(d4[r] * da, fmaf(q81_i32_to_f32(i0), sc0[r], q81_i32_to_f32(i1) * sc1[r]), acc[r][j]);
        }
    }
}
#endif

template <NcQuantType QT, int NC, int R, int WPB = 8>
__global__ void __launch_bounds__(WPB * 32, 2)
k_glimmer_gemv_q8_1_smem_sm61(const uint8_t* __restrict__ W, const Q81Block* __restrict__ X,
                              float* __restrict__ Y, int T, int N, int K) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 610)
    const int tid = static_cast<int>(threadIdx.x), warp_id = tid >> 5, lane = tid & 31;
    const int row0 = (static_cast<int>(blockIdx.x) * WPB + warp_id) * R;
    const bool warp_active = (row0 < N);
    const size_t rb = kq_row_bytes_ct<QT>(K);
    const uint8_t* wr[R];
    for (int r = 0; r < R; ++r) wr[r] = W + static_cast<size_t>((row0 + r < N) ? (row0 + r) : (N - 1)) * rb;
    float acc[R][NC];
    for (int r = 0; r < R; ++r)
        #pragma unroll
        for (int j = 0; j < NC; ++j) acc[r][j] = 0.0f;
    const int nb32 = K >> 5;
    if constexpr (QT == NcQuantType::IQ2_S || QT == NcQuantType::IQ2_XS ||
                  QT == NcQuantType::IQ2_XXS || QT == NcQuantType::IQ3_XXS ||
                  QT == NcQuantType::IQ3_S || QT == NcQuantType::IQ1_M ||
                  QT == NcQuantType::IQ1_S || QT == NcQuantType::Q2_0) {
        __shared__ IqSmemLayout<QT> s_iq;
        __shared__ int2  s_qs[NC][4][32];
        __shared__ float s_da[NC][32];
        iq_stage_smem<QT>(s_iq, tid, WPB * 32);
        const int sbl = lane >> 3, ib32 = lane & 7, grp0 = sbl << 3, nsb = K >> 8;
        #pragma unroll 1
        for (int sb0 = 0; sb0 < nsb; sb0 += 4) {
            sm61_stage_act32_i2<NC, WPB * 32>(X, nb32, T, sb0 << 3, tid, s_qs, s_da);
            __syncthreads();
            const int sb = sb0 + sbl;
            const bool ok = warp_active && (sb < nsb);
            if constexpr (QT == NcQuantType::IQ2_S) {
                int w[R][8]; float d4[R], sc0[R], sc1[R];
                for (int r = 0; r < R; ++r) {
                    const uint8_t* p = wr[r] + static_cast<size_t>(82u) * (ok ? sb : 0);
                    d4[r] = sm61_shfl_f16(p, ok && ib32 == 0, grp0) * 0.25f;
                    if (ok) {
                        const uint32_t qr = pdl::ld_cs_u32_a2(p + 2u + static_cast<size_t>(ib32) * 4u);
                        const uint32_t sr = pdl::ld_cs_u32_a2(p + 34u + static_cast<size_t>(ib32) * 4u);
                        const uint32_t qhr = pdl::ld_cs_u8(p + 66u + static_cast<size_t>(ib32));
                        const uint8_t scb = pdl::ld_cs_u8(p + 74u + static_cast<size_t>(ib32));
                        sc0[r] = 0.5f + static_cast<float>(scb & 0xFu); sc1[r] = 0.5f + static_cast<float>(scb >> 4);
                        for (int l = 0; l < 4; ++l) {
                            const uint2 gv = s_iq.grid[((qr >> (8 * l)) & 0xFFu) | (((qhr >> (2 * l)) & 3u) << 8)];
                            const uint2 nm = s_iq.sign8[(sr >> (8 * l)) & 0xFFu];
                            w[r][2 * l] = sm61_apply_nm_nonzero(gv.x, nm.x); w[r][2 * l + 1] = sm61_apply_nm_nonzero(gv.y, nm.y);
                        }
                    }
                }
                if (ok) sm61_acc_2x4<NC, R>(s_qs, s_da, lane, w, d4, sc0, sc1, acc);
            } else if constexpr (QT == NcQuantType::IQ2_XS) {
                int w[R][8]; float d4[R], sc0[R], sc1[R];
                for (int r = 0; r < R; ++r) {
                    const uint8_t* p = wr[r] + static_cast<size_t>(74u) * (ok ? sb : 0);
                    d4[r] = sm61_shfl_f16(p, ok && ib32 == 0, grp0) * 0.25f;
                    if (ok) {
                        const uint32_t q01 = pdl::ld_cs_u32_a2(p + 2u + static_cast<size_t>(ib32) * 8u);
                        const uint32_t q23 = pdl::ld_cs_u32_a2(p + 6u + static_cast<size_t>(ib32) * 8u);
                        const uint8_t scb = pdl::ld_cs_u8(p + 66u + static_cast<size_t>(ib32));
                        sc0[r] = 0.5f + static_cast<float>(scb & 0xFu); sc1[r] = 0.5f + static_cast<float>(scb >> 4);
                        for (int l = 0; l < 4; ++l) {
                            const uint32_t q16 = ((l < 2) ? (q01 >> (16 * l)) : (q23 >> (16 * (l - 2)))) & 0xFFFFu;
                            const uint2 gv = s_iq.grid[q16 & 511u], nm = s_iq.sign_xs[q16 >> 9];
                            w[r][2 * l] = sm61_apply_nm_nonzero(gv.x, nm.x); w[r][2 * l + 1] = sm61_apply_nm_nonzero(gv.y, nm.y);
                        }
                    }
                }
                if (ok) sm61_acc_2x4<NC, R>(s_qs, s_da, lane, w, d4, sc0, sc1, acc);
            } else if constexpr (QT == NcQuantType::IQ2_XXS) {
                int w[R][8]; float db[R];
                for (int r = 0; r < R; ++r) {
                    const uint8_t* p = wr[r] + static_cast<size_t>(66u) * (ok ? sb : 0);
                    const float dr = sm61_shfl_f16(p, ok && ib32 == 0, grp0);
                    if (ok) {
                        const uint32_t aux0 = pdl::ld_cs_u32_a2(p + 2u + static_cast<size_t>(ib32) * 8u);
                        const uint32_t aux1 = pdl::ld_cs_u32_a2(p + 6u + static_cast<size_t>(ib32) * 8u);
                        db[r] = dr * (0.5f + static_cast<float>(aux1 >> 28)) * 0.25f;
                        for (int l = 0; l < 4; ++l) {
                            const uint32_t idx = (aux0 >> (8 * l)) & 0xFFu;
                            const uint2 nm = s_iq.sign_xs[(aux1 >> (7 * l)) & 127u];
                            w[r][2 * l] = sm61_apply_nm_nonzero(s_iq.lo[idx], nm.x); w[r][2 * l + 1] = sm61_apply_nm_nonzero(s_iq.hi[idx], nm.y);
                        }
                    }
                }
                if (ok) sm61_acc_8<NC, R>(s_qs, s_da, lane, w, db, acc);
            } else if constexpr (QT == NcQuantType::IQ3_XXS) {
                int w[R][8]; float db[R];
                for (int r = 0; r < R; ++r) {
                    const uint8_t* p = wr[r] + static_cast<size_t>(98u) * (ok ? sb : 0);
                    const float dr = sm61_shfl_f16(p, ok && ib32 == 0, grp0);
                    if (ok) {
                        const uint32_t q03 = pdl::ld_cs_u32_a2(p + 2u + static_cast<size_t>(ib32) * 8u);
                        const uint32_t q47 = pdl::ld_cs_u32_a2(p + 6u + static_cast<size_t>(ib32) * 8u);
                        const uint32_t aux1 = pdl::ld_cs_u32_a2(p + 66u + static_cast<size_t>(ib32) * 4u);
                        db[r] = dr * (0.5f + static_cast<float>(aux1 >> 28)) * 0.5f;
                        for (int l = 0; l < 4; ++l) {
                            const uint32_t qp = (l < 2) ? (q03 >> (16 * l)) : (q47 >> (16 * (l - 2)));
                            const uint2 nm = s_iq.sign_xs[(aux1 >> (7 * l)) & 127u];
                            w[r][2 * l] = sm61_apply_nm_nonzero(s_iq.g[qp & 0xFFu], nm.x); w[r][2 * l + 1] = sm61_apply_nm_nonzero(s_iq.g[(qp >> 8) & 0xFFu], nm.y);
                        }
                    }
                }
                if (ok) sm61_acc_8<NC, R>(s_qs, s_da, lane, w, db, acc);
            } else if constexpr (QT == NcQuantType::IQ3_S) {
                int w[R][8]; float db[R];
                for (int r = 0; r < R; ++r) {
                    const uint8_t* p = wr[r] + static_cast<size_t>(110u) * (ok ? sb : 0);
                    const float dr = sm61_shfl_f16(p, ok && ib32 == 0, grp0);
                    if (ok) {
                        const uint32_t q03 = pdl::ld_cs_u32_a2(p + 2u + static_cast<size_t>(ib32) * 8u);
                        const uint32_t q47 = pdl::ld_cs_u32_a2(p + 6u + static_cast<size_t>(ib32) * 8u);
                        const uint8_t qhr = pdl::ld_cs_u8(p + 66u + static_cast<size_t>(ib32));
                        const uint32_t sr = pdl::ld_cs_u32_a2(p + 74u + static_cast<size_t>(ib32) * 4u);
                        const uint8_t scb = pdl::ld_cs_u8(p + 106u + static_cast<size_t>(ib32 >> 1));
                        db[r] = dr * static_cast<float>(1u + 2u * ((ib32 & 1) ? (scb >> 4) : (scb & 0xFu)));
                        for (int l = 0; l < 4; ++l) {
                            const uint32_t qp = (l < 2) ? (q03 >> (16 * l)) : (q47 >> (16 * (l - 2)));
                            const uint2 nm = s_iq.sign8[(sr >> (8 * l)) & 0xFFu];
                            w[r][2 * l] = sm61_apply_nm_nonzero(s_iq.g[(qp & 0xFFu) | (((qhr >> (2 * l)) & 1u) << 8)], nm.x);
                            w[r][2 * l + 1] = sm61_apply_nm_nonzero(s_iq.g[((qp >> 8) & 0xFFu) | (((qhr >> (2 * l + 1)) & 1u) << 8)], nm.y);
                        }
                    }
                }
                if (ok) sm61_acc_8<NC, R>(s_qs, s_da, lane, w, db, acc);
            } else if constexpr (QT == NcQuantType::IQ1_S) {
                int w[R][8]; float dl[R], delta[R];
                for (int r = 0; r < R; ++r) {
                    const uint8_t* p = wr[r] + static_cast<size_t>(50u) * (ok ? sb : 0);
                    const float dr = sm61_shfl_f16(p, ok && ib32 == 0, grp0);
                    if (ok) {
                        const uint32_t qr = pdl::ld_cs_u32_a2(p + 2u + static_cast<size_t>(ib32) * 4u);
                        const uint16_t qhv = pdl::ld_cs_u16(p + 34u + static_cast<size_t>(ib32) * 2u);
                        dl[r] = dr * static_cast<float>(2 * static_cast<int>((qhv >> 12) & 7u) + 1);
                        delta[r] = (qhv & 0x8000u) ? -0.125f : 0.125f;
                        for (int l = 0; l < 4; ++l) {
                            const uint2 gv = iq::c_iq1s_grid.load_u2(((qr >> (8 * l)) & 0xFFu) | (((qhv >> (3 * l)) & 7u) << 8));
                            w[r][2 * l] = static_cast<int>(gv.x); w[r][2 * l + 1] = static_cast<int>(gv.y);
                        }
                    }
                }
                if (ok) {
                    #pragma unroll
                    for (int j = 0; j < NC; ++j) {
                        const int2 a01 = s_qs[j][0][lane], a23 = s_qs[j][1][lane], a45 = s_qs[j][2][lane], a67 = s_qs[j][3][lane];
                        const float da = s_da[j][lane];
                        const float sa_f = q81_i32_to_f32(sm61_sum_i2(a01) + sm61_sum_i2(a23) + sm61_sum_i2(a45) + sm61_sum_i2(a67));
                        for (int r = 0; r < R; ++r)
                            acc[r][j] = fmaf(dl[r] * da, fmaf(delta[r], sa_f, q81_i32_to_f32(sm61_dp4a_8(w[r], a01, a23, a45, a67))), acc[r][j]);
                    }
                }
            } else if constexpr (QT == NcQuantType::IQ1_M) {
                int w[R][8]; float dl0[R], dl1[R]; uint8_t dmask[R];
                for (int r = 0; r < R; ++r) {
                    const uint8_t* p = wr[r] + static_cast<size_t>(56u) * (ok ? sb : 0);
                    const uint32_t s01 = __shfl_sync(0xFFFFFFFFu, (ok && ib32 == 0) ? pdl::ld_cs_u32(p + 48u) : 0u, grp0);
                    const uint32_t s23 = __shfl_sync(0xFFFFFFFFu, (ok && ib32 == 0) ? pdl::ld_cs_u32(p + 52u) : 0u, grp0);
                    if (ok) {
                        const uint16_t sc0w = s01 & 0xFFFFu, sc1w = s01 >> 16, sc2w = s23 & 0xFFFFu, sc3w = s23 >> 16;
                        const uint16_t dh = static_cast<uint16_t>(((sc0w >> 12) & 0xFu) | (((sc1w >> 12) & 0xFu) << 4) |
                                                                  (((sc2w >> 12) & 0xFu) << 8) | (((sc3w >> 12) & 0xFu) << 12));
                        const float dr = __half2float(__ushort_as_half(dh));
                        const uint16_t sw = (ib32 < 2) ? sc0w : ((ib32 < 4) ? sc1w : ((ib32 < 6) ? sc2w : sc3w));
                        const uint32_t sh = (ib32 & 1) ? 6u : 0u;
                        dl0[r] = dr * static_cast<float>(2 * static_cast<int>((sw >> sh) & 7u) + 1);
                        dl1[r] = dr * static_cast<float>(2 * static_cast<int>((sw >> (sh + 3u)) & 7u) + 1);
                        const uint32_t qr = pdl::ld_cs_u32(p + static_cast<size_t>(ib32) * 4u);
                        const uint16_t qh2 = pdl::ld_cs_u16(p + 32u + static_cast<size_t>(ib32) * 2u);
                        uint8_t dm = 0;
                        for (int l = 0; l < 4; ++l) {
                            if ((qh2 >> (4 * l + 3)) & 1u) dm |= static_cast<uint8_t>(1u << l);
                            const uint2 gv = iq::c_iq1s_grid.load_u2(((qr >> (8 * l)) & 0xFFu) | (((qh2 >> (4 * l)) & 7u) << 8));
                            w[r][2 * l] = static_cast<int>(gv.x); w[r][2 * l + 1] = static_cast<int>(gv.y);
                        }
                        dmask[r] = dm;
                    }
                }
                if (ok) {
                    #pragma unroll
                    for (int j = 0; j < NC; ++j) {
                        const int2 a01 = s_qs[j][0][lane], a23 = s_qs[j][1][lane], a45 = s_qs[j][2][lane], a67 = s_qs[j][3][lane];
                        const float da = s_da[j][lane];
                        const float sa0 = q81_i32_to_f32(sm61_sum_i2(a01)), sa1 = q81_i32_to_f32(sm61_sum_i2(a23));
                        const float sa2 = q81_i32_to_f32(sm61_sum_i2(a45)), sa3 = q81_i32_to_f32(sm61_sum_i2(a67));
                        for (int r = 0; r < R; ++r) {
                            const uint8_t dm = dmask[r];
                            const int i0 = sm61_dp4a_4(w[r], a01, a23), i1 = sm61_dp4a_4(w[r] + 4, a45, a67);
                            const float t0 = dl0[r] * (q81_i32_to_f32(i0) + ((dm & 1u) ? -0.125f : 0.125f) * sa0 + ((dm & 2u) ? -0.125f : 0.125f) * sa1);
                            const float t1 = dl1[r] * (q81_i32_to_f32(i1) + ((dm & 4u) ? -0.125f : 0.125f) * sa2 + ((dm & 8u) ? -0.125f : 0.125f) * sa3);
                            acc[r][j] = fmaf(da, t0 + t1, acc[r][j]);
                        }
                    }
                }
            } else if constexpr (QT == NcQuantType::Q2_0) {
                const int bl = lane >> 1, hf = lane & 1, b = (sb0 << 2) + bl;
                const bool ok_q20 = warp_active && (b < (K >> 6));
                int w[R][8]; float dw[R];
                for (int r = 0; r < R; ++r) {
                    const uint8_t* p = wr[r] + static_cast<size_t>(18u) * (ok_q20 ? b : 0);
                    dw[r] = sm61_shfl_f16(p, ok_q20 && hf == 0, bl << 1);
                    if (ok_q20) {
                        const uint32_t r0 = pdl::ld_cs_u32_a2(p + 2u + static_cast<size_t>(hf) * 8u);
                        const uint32_t r1 = pdl::ld_cs_u32_a2(p + 6u + static_cast<size_t>(hf) * 8u);
                        for (int k = 0; k < 4; ++k) {
                            w[r][k] = static_cast<int>(kq_unpack_q2_0_4(static_cast<uint8_t>((r0 >> (8 * k)) & 0xFFu)));
                            w[r][4 + k] = static_cast<int>(kq_unpack_q2_0_4(static_cast<uint8_t>((r1 >> (8 * k)) & 0xFFu)));
                        }
                    }
                }
                if (ok_q20) sm61_acc_8<NC, R>(s_qs, s_da, lane, w, dw, acc);
            }
            __syncthreads();
        }
    } else if constexpr (QT == NcQuantType::Q2_K) {
        __shared__ int s_qs[NC][8][32]; __shared__ float s_da[NC][32];
        const int sbl = lane >> 3, ib32 = lane & 7, n = (lane >> 2) & 1, q4 = lane & 3;
        const int grp0 = sbl << 3, ngrp = grp0 + (n << 2), nsb = K >> 8;
        #pragma unroll 1
        for (int sb0 = 0; sb0 < nsb; sb0 += 4) {
            sm61_stage_act_i32<NC, 32, WPB * 32>(X, nb32, T, sb0 << 3, tid, s_qs, s_da);
            __syncthreads();
            const int sb = sb0 + sbl;
            const bool ok = warp_active && (sb < nsb);
            uint32_t qs_lo[R], qs_hi[R], sc_s[R][4]; float d[R], dmin[R];
            for (int r = 0; r < R; ++r) {
                const uint8_t* p = wr[r] + static_cast<size_t>(84u) * (ok ? sb : 0);
                const uint32_t dm_u = __shfl_sync(0xFFFFFFFFu, (ok && ib32 == 0) ? pdl::ld_cs_u32(p + 80u) : 0u, grp0);
                d[r] = __half2float(__ushort_as_half(static_cast<uint16_t>(dm_u & 0xFFFFu)));
                dmin[r] = __half2float(__ushort_as_half(static_cast<uint16_t>(dm_u >> 16)));
                const uint32_t sc_pair = ok ? static_cast<uint32_t>(pdl::ld_cs_u16(p + static_cast<size_t>(ib32) * 2u)) : 0u;
                for (int s = 0; s < 4; ++s) sc_s[r][s] = __shfl_sync(0xFFFFFFFFu, sc_pair, ngrp + s);
                qs_lo[r] = ok ? pdl::ld_cs_u32(p + 16u + static_cast<size_t>(32 * n + 4 * q4)) : 0u;
                qs_hi[r] = ok ? pdl::ld_cs_u32(p + 32u + static_cast<size_t>(32 * n + 4 * q4)) : 0u;
            }
            if (ok) {
                for (int s = 0; s < 4; ++s) {
                    const int lblk = (sbl << 3) + 4 * n + s;
                    const uint32_t sh = static_cast<uint32_t>(2 * s);
                    #pragma unroll
                    for (int j = 0; j < NC; ++j) {
                        const float da = s_da[j][lblk];
                        const int a_lo = s_qs[j][q4][lblk], a_hi = s_qs[j][4 + q4][lblk];
                        const int sa_lo = GLIMMER_DP4A(0x01010101, a_lo, 0), sa_hi = GLIMMER_DP4A(0x01010101, a_hi, 0);
                        for (int r = 0; r < R; ++r) {
                            const int i_lo = GLIMMER_DP4A(static_cast<int>((qs_lo[r] >> sh) & 0x03030303u), a_lo, 0);
                            const int i_hi = GLIMMER_DP4A(static_cast<int>((qs_hi[r] >> sh) & 0x03030303u), a_hi, 0);
                            const uint32_t scp = sc_s[r][s];
                            const float term = d[r] * q81_i32_to_f32(static_cast<int>(scp & 0xFu) * i_lo + static_cast<int>((scp >> 8) & 0xFu) * i_hi) -
                                               dmin[r] * q81_i32_to_f32(static_cast<int>((scp >> 4) & 0xFu) * sa_lo + static_cast<int>((scp >> 12) & 0xFu) * sa_hi);
                            acc[r][j] = fmaf(da, term, acc[r][j]);
                        }
                    }
                }
            }
            __syncthreads();
        }
    } else if constexpr (QT == NcQuantType::Q3_K) {
        __shared__ int s_qs[NC][8][16]; __shared__ float s_da[NC][16];
        const int h = lane >> 4, u = lane & 15, n = u >> 3, up = u & 7, sub = up >> 2, nsb = K >> 8;
        #pragma unroll 1
        for (int sb0 = 0; sb0 < nsb; sb0 += 2) {
            sm61_stage_act_i32<NC, 16, WPB * 32>(X, nb32, T, sb0 << 3, tid, s_qs, s_da);
            __syncthreads();
            const int sb = sb0 + h;
            if (warp_active && sb < nsb) {
                int qv[R][4], sc[R][4]; float d[R];
                for (int r = 0; r < R; ++r) {
                    const uint8_t* p = wr[r] + static_cast<size_t>(110u) * sb;
                    const uint32_t hmw = pdl::ld_cs_u32_a2(p + 4 * up), qsw = pdl::ld_cs_u32_a2(p + 32 + 32 * n + 4 * up);
                    d[r] = pdl::ld_cs_f16_f32(p + 108);
                    for (int k = 0; k < 4; ++k) {
                        const uint32_t lo2 = (qsw >> (2 * k)) & 0x03030303u, hb = (hmw >> (4 * n + k)) & 0x01010101u;
                        qv[r][k] = static_cast<int>(lo2 | (((~hb) & 0x01010101u) * 0xFCu));
                        const int t = 8 * n + 2 * k + sub;
                        const uint8_t sb_lo = pdl::ld_cs_u8(p + 96 + (t & 7)), sb_hi = pdl::ld_cs_u8(p + 104 + (t & 3));
                        sc[r][k] = (((t < 8) ? (sb_lo & 15) : (sb_lo >> 4)) | (((sb_hi >> (2 * (t >> 2))) & 3) << 4)) - 32;
                    }
                }
                const int lblk0 = 8 * h + 4 * n;
                #pragma unroll
                for (int j = 0; j < NC; ++j) {
                    for (int r = 0; r < R; ++r) {
                        float a = acc[r][j];
                        for (int k = 0; k < 4; ++k)
                            a = fmaf(q81_i32_to_f32(sc[r][k] * GLIMMER_DP4A(qv[r][k], s_qs[j][up][lblk0 + k], 0)),
                                     d[r] * s_da[j][lblk0 + k], a);
                        acc[r][j] = a;
                    }
                }
            }
            __syncthreads();
        }
    }
    if (!warp_active) return;
    for (int r = 0; r < R; ++r) if (row0 + r < N) {
        #pragma unroll
        for (int j = 0; j < NC; ++j) if (j < T) {
            const float sum = kq_warp_sum(acc[r][j]);
            if (lane == 0) Y[static_cast<int64_t>(j) * N + row0 + r] = sum;
        }
    }
#else
    (void)W; (void)X; (void)Y; (void)T; (void)N; (void)K;
#endif
}
