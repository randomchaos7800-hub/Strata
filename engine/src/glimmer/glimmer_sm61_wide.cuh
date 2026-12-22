// SPDX-License-Identifier: MIT
// sm_61-only SMEM-staged, register-tiled (R=2 rows/warp, WPB=8 => 16 rows/CTA)
// wide-NC (NC=2,4,8,16) Q8_1 DP4A GEMM for Pascal wide verify (T=2..16).
// Included from nc_kquant_kernels.cu inside namespace strata::nemochonk::detail.
#pragma once

template <NcQuantType QT>
__host__ __device__ constexpr bool sm61_smem_wide_supported() {
    return QT == NcQuantType::IQ2_S ||
           QT == NcQuantType::IQ2_XS ||
           QT == NcQuantType::IQ2_XXS ||
           QT == NcQuantType::IQ3_XXS ||
           QT == NcQuantType::IQ3_S ||
           QT == NcQuantType::IQ1_M ||
           QT == NcQuantType::IQ1_S ||
           QT == NcQuantType::Q2_0 ||
           QT == NcQuantType::Q2_K ||
           QT == NcQuantType::Q3_K;
}

// Helper: stage 32 consecutive Q81Blocks [blk0 .. blk0+31] for T <= NC tokens into
// bank-conflict-free SMEM: s_qs[j][k][l] (int2 = 2x int32 = 8x int8) and s_da[j][l].
// Zero-pads j >= T and blk0 + l >= nb32 so the inner dot loop has zero branches.
template <int NC, int NTHREADS>
__device__ __forceinline__ void sm61_stage_act32_i2(
    const Q81Block* __restrict__ X, int nb32, int T, int blk0, int tid,
    int2 (&s_qs)[NC][4][32], float (&s_da)[NC][32]) {
    #pragma unroll
    for (int idx = tid; idx < NC * 32; idx += NTHREADS) {
        const int j = idx >> 5;
        const int l = idx & 31;
        const int gblk = blk0 + l;
        if (j < T && gblk < nb32) {
            const Q81Block* xb = X + static_cast<size_t>(j) * nb32 + gblk;
            s_da[j][l] = __low2float(__ldg(&xb->ds));
            const int* q32 = reinterpret_cast<const int*>(xb->qs);
            s_qs[j][0][l] = make_int2(__ldg(q32 + 0), __ldg(q32 + 1));
            s_qs[j][1][l] = make_int2(__ldg(q32 + 2), __ldg(q32 + 3));
            s_qs[j][2][l] = make_int2(__ldg(q32 + 4), __ldg(q32 + 5));
            s_qs[j][3][l] = make_int2(__ldg(q32 + 6), __ldg(q32 + 7));
        } else {
            s_da[j][l] = 0.0f;
            s_qs[j][0][l] = make_int2(0, 0);
            s_qs[j][1][l] = make_int2(0, 0);
            s_qs[j][2][l] = make_int2(0, 0);
            s_qs[j][3][l] = make_int2(0, 0);
        }
    }
}

// Helper: stage NBLK consecutive Q81Blocks [blk0 .. blk0+NBLK-1] into 32-bit bank-free
// layout s_qs[j][k][l] (k=0..7) + s_da[j][l] for Q2_K (NBLK=32) and Q3_K (NBLK=16).
template <int NC, int NBLK, int NTHREADS>
__device__ __forceinline__ void sm61_stage_act_i32(
    const Q81Block* __restrict__ X, int nb32, int T, int blk0, int tid,
    int (&s_qs)[NC][8][NBLK], float (&s_da)[NC][NBLK]) {
    constexpr int SHIFT = (NBLK == 32) ? 5 : 4;
    constexpr int MASK  = NBLK - 1;
    #pragma unroll
    for (int idx = tid; idx < NC * NBLK; idx += NTHREADS) {
        const int j = idx >> SHIFT;
        const int l = idx & MASK;
        const int gblk = blk0 + l;
        if (j < T && gblk < nb32) {
            const Q81Block* xb = X + static_cast<size_t>(j) * nb32 + gblk;
            s_da[j][l] = __low2float(__ldg(&xb->ds));
            const int* q32 = reinterpret_cast<const int*>(xb->qs);
            #pragma unroll
            for (int k = 0; k < 8; ++k) s_qs[j][k][l] = __ldg(q32 + k);
        } else {
            s_da[j][l] = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) s_qs[j][k][l] = 0;
        }
    }
}

// Main SMEM-tiled wide-NC DP4A kernel for sm_61:
// WPB=8 warps (256 threads), R rows/warp => WPB*R rows/CTA sharing one cooperative X tile.
template <NcQuantType QT, int NC, int R, int WPB = 8>
__global__ void __launch_bounds__(WPB * 32, 2)
k_glimmer_gemv_q8_1_smem_sm61(const uint8_t* __restrict__ W,
                              const Q81Block* __restrict__ X,
                              float* __restrict__ Y,
                              int T, int N, int K) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 610)
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int row0    = (static_cast<int>(blockIdx.x) * WPB + warp_id) * R;
    const bool warp_active = (row0 < N);

    const size_t rb = kq_row_bytes_ct<QT>(K);
    const uint8_t* wr[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const int rr = (row0 + r < N) ? (row0 + r) : (N - 1);
        wr[r] = W + static_cast<size_t>(rr) * rb;
    }

    float acc[R][NC];
    #pragma unroll
    for (int r = 0; r < R; ++r)
        #pragma unroll
        for (int j = 0; j < NC; ++j) acc[r][j] = 0.0f;

    const int nb32 = K >> 5;

    // --- Group A: 1 lane = 1 Q81Block (32 elems = int w[8]), 4 superblocks = 32 blocks/iter ---
    if constexpr (QT == NcQuantType::IQ2_S || QT == NcQuantType::IQ2_XS ||
                  QT == NcQuantType::IQ2_XXS || QT == NcQuantType::IQ3_XXS ||
                  QT == NcQuantType::IQ3_S || QT == NcQuantType::IQ1_M ||
                  QT == NcQuantType::IQ1_S || QT == NcQuantType::Q2_0) {
        __shared__ IqSmemLayout<QT> s_iq;
        __shared__ int2  s_qs[NC][4][32];
        __shared__ float s_da[NC][32];
        iq_stage_smem<QT>(s_iq, tid, WPB * 32);

        const int sbl  = lane >> 3;
        const int ib32 = lane & 7;
        const int grp0 = sbl << 3;
        const int nsb  = K >> 8;

        #pragma unroll 1
        for (int sb0 = 0; sb0 < nsb; sb0 += 4) {
            sm61_stage_act32_i2<NC, WPB * 32>(X, nb32, T, sb0 << 3, tid, s_qs, s_da);
            __syncthreads();

            const int sb = sb0 + sbl;
            const bool ok = warp_active && (sb < nsb);

            if constexpr (QT == NcQuantType::IQ2_S) {
                int w[R][8];
                float d4[R], sc0[R], sc1[R];
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint8_t* p = wr[r] + static_cast<size_t>(82u) * (ok ? sb : 0);
                    const float d_src = (ok && ib32 == 0) ? pdl::ld_cs_f16_f32(p) : 0.0f;
                    d4[r] = __shfl_sync(0xFFFFFFFFu, d_src, grp0) * 0.25f;
                    if (ok) {
                        const uint32_t qr  = pdl::ld_cs_u32_a2(p + 2u + static_cast<size_t>(ib32) * 4u);
                        const uint32_t sr  = pdl::ld_cs_u32_a2(p + 34u + static_cast<size_t>(ib32) * 4u);
                        const uint32_t qhr = pdl::ld_cs_u8(p + 66u + static_cast<size_t>(ib32));
                        const uint8_t scb  = pdl::ld_cs_u8(p + 74u + static_cast<size_t>(ib32));
                        sc0[r] = 0.5f + static_cast<float>(scb & 0xFu);
                        sc1[r] = 0.5f + static_cast<float>(scb >> 4);
                        #pragma unroll
                        for (int l = 0; l < 4; ++l) {
                            const uint32_t idx = ((qr >> (8 * l)) & 0xFFu) | (((qhr >> (2 * l)) & 3u) << 8);
                            const uint32_t sb8 = (sr >> (8 * l)) & 0xFFu;
                            const uint2 gv = s_iq.grid[idx];
                            const uint2 nm = s_iq.sign8[sb8];
                            w[r][2 * l + 0] = sm61_apply_nm_nonzero(gv.x, nm.x);
                            w[r][2 * l + 1] = sm61_apply_nm_nonzero(gv.y, nm.y);
                        }
                    }
                }
                if (ok) {
                    #pragma unroll
                    for (int j = 0; j < NC; ++j) {
                        const int2 a01 = s_qs[j][0][lane];
                        const int2 a23 = s_qs[j][1][lane];
                        const int2 a45 = s_qs[j][2][lane];
                        const int2 a67 = s_qs[j][3][lane];
                        const float da = s_da[j][lane];
                        #pragma unroll
                        for (int r = 0; r < R; ++r) {
                            int i0 = GLIMMER_DP4A(w[r][0], a01.x, 0);
                            i0 = GLIMMER_DP4A(w[r][1], a01.y, i0);
                            i0 = GLIMMER_DP4A(w[r][2], a23.x, i0);
                            i0 = GLIMMER_DP4A(w[r][3], a23.y, i0);
                            int i1 = GLIMMER_DP4A(w[r][4], a45.x, 0);
                            i1 = GLIMMER_DP4A(w[r][5], a45.y, i1);
                            i1 = GLIMMER_DP4A(w[r][6], a67.x, i1);
                            i1 = GLIMMER_DP4A(w[r][7], a67.y, i1);
                            acc[r][j] = fmaf(d4[r] * da, fmaf(q81_i32_to_f32(i0), sc0[r], q81_i32_to_f32(i1) * sc1[r]), acc[r][j]);
                        }
                    }
                }
            } else if constexpr (QT == NcQuantType::IQ2_XS) {
                int w[R][8];
                float d4[R], sc0[R], sc1[R];
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint8_t* p = wr[r] + static_cast<size_t>(74u) * (ok ? sb : 0);
                    const float d_src = (ok && ib32 == 0) ? pdl::ld_cs_f16_f32(p) : 0.0f;
                    d4[r] = __shfl_sync(0xFFFFFFFFu, d_src, grp0) * 0.25f;
                    if (ok) {
                        const uint32_t q01 = pdl::ld_cs_u32_a2(p + 2u + static_cast<size_t>(ib32) * 8u);
                        const uint32_t q23 = pdl::ld_cs_u32_a2(p + 6u + static_cast<size_t>(ib32) * 8u);
                        const uint8_t scb  = pdl::ld_cs_u8(p + 66u + static_cast<size_t>(ib32));
                        sc0[r] = 0.5f + static_cast<float>(scb & 0xFu);
                        sc1[r] = 0.5f + static_cast<float>(scb >> 4);
                        #pragma unroll
                        for (int l = 0; l < 4; ++l) {
                            const uint32_t q16 = ((l < 2) ? (q01 >> (16 * l)) : (q23 >> (16 * (l - 2)))) & 0xFFFFu;
                            const uint32_t idx = q16 & 511u;
                            const uint2 gv = s_iq.grid[idx];
                            const uint2 nm = s_iq.sign_xs[q16 >> 9];
                            w[r][2 * l + 0] = sm61_apply_nm_nonzero(gv.x, nm.x);
                            w[r][2 * l + 1] = sm61_apply_nm_nonzero(gv.y, nm.y);
                        }
                    }
                }
                if (ok) {
                    #pragma unroll
                    for (int j = 0; j < NC; ++j) {
                        const int2 a01 = s_qs[j][0][lane];
                        const int2 a23 = s_qs[j][1][lane];
                        const int2 a45 = s_qs[j][2][lane];
                        const int2 a67 = s_qs[j][3][lane];
                        const float da = s_da[j][lane];
                        #pragma unroll
                        for (int r = 0; r < R; ++r) {
                            int i0 = GLIMMER_DP4A(w[r][0], a01.x, 0);
                            i0 = GLIMMER_DP4A(w[r][1], a01.y, i0);
                            i0 = GLIMMER_DP4A(w[r][2], a23.x, i0);
                            i0 = GLIMMER_DP4A(w[r][3], a23.y, i0);
                            int i1 = GLIMMER_DP4A(w[r][4], a45.x, 0);
                            i1 = GLIMMER_DP4A(w[r][5], a45.y, i1);
                            i1 = GLIMMER_DP4A(w[r][6], a67.x, i1);
                            i1 = GLIMMER_DP4A(w[r][7], a67.y, i1);
                            acc[r][j] = fmaf(d4[r] * da, fmaf(q81_i32_to_f32(i0), sc0[r], q81_i32_to_f32(i1) * sc1[r]), acc[r][j]);
                        }
                    }
                }
            } else if constexpr (QT == NcQuantType::IQ2_XXS) {
                int w[R][8];
                float db[R];
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint8_t* p = wr[r] + static_cast<size_t>(66u) * (ok ? sb : 0);
                    const float d_src = (ok && ib32 == 0) ? pdl::ld_cs_f16_f32(p) : 0.0f;
                    const float dr = __shfl_sync(0xFFFFFFFFu, d_src, grp0);
                    if (ok) {
                        const uint32_t aux0 = pdl::ld_cs_u32_a2(p + 2u + static_cast<size_t>(ib32) * 8u);
                        const uint32_t aux1 = pdl::ld_cs_u32_a2(p + 6u + static_cast<size_t>(ib32) * 8u);
                        db[r] = dr * (0.5f + static_cast<float>(aux1 >> 28)) * 0.25f;
                        #pragma unroll
                        for (int l = 0; l < 4; ++l) {
                            const uint32_t idx = (aux0 >> (8 * l)) & 0xFFu;
                            const uint2 nm = s_iq.sign_xs[(aux1 >> (7 * l)) & 127u];
                            w[r][2 * l + 0] = sm61_apply_nm_nonzero(s_iq.lo[idx], nm.x);
                            w[r][2 * l + 1] = sm61_apply_nm_nonzero(s_iq.hi[idx], nm.y);
                        }
                    }
                }
                if (ok) {
                    #pragma unroll
                    for (int j = 0; j < NC; ++j) {
                        const int2 a01 = s_qs[j][0][lane];
                        const int2 a23 = s_qs[j][1][lane];
                        const int2 a45 = s_qs[j][2][lane];
                        const int2 a67 = s_qs[j][3][lane];
                        const float da = s_da[j][lane];
                        #pragma unroll
                        for (int r = 0; r < R; ++r) {
                            int isum = GLIMMER_DP4A(w[r][0], a01.x, 0);
                            isum = GLIMMER_DP4A(w[r][1], a01.y, isum);
                            isum = GLIMMER_DP4A(w[r][2], a23.x, isum);
                            isum = GLIMMER_DP4A(w[r][3], a23.y, isum);
                            isum = GLIMMER_DP4A(w[r][4], a45.x, isum);
                            isum = GLIMMER_DP4A(w[r][5], a45.y, isum);
                            isum = GLIMMER_DP4A(w[r][6], a67.x, isum);
                            isum = GLIMMER_DP4A(w[r][7], a67.y, isum);
                            acc[r][j] = fmaf(q81_i32_to_f32(isum), db[r] * da, acc[r][j]);
                        }
                    }
                }
            } else if constexpr (QT == NcQuantType::IQ3_XXS) {
                int w[R][8];
                float db[R];
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint8_t* p = wr[r] + static_cast<size_t>(98u) * (ok ? sb : 0);
                    const float d_src = (ok && ib32 == 0) ? pdl::ld_cs_f16_f32(p) : 0.0f;
                    const float dr = __shfl_sync(0xFFFFFFFFu, d_src, grp0);
                    if (ok) {
                        const uint32_t q03  = pdl::ld_cs_u32_a2(p + 2u + static_cast<size_t>(ib32) * 8u);
                        const uint32_t q47  = pdl::ld_cs_u32_a2(p + 6u + static_cast<size_t>(ib32) * 8u);
                        const uint32_t aux1 = pdl::ld_cs_u32_a2(p + 66u + static_cast<size_t>(ib32) * 4u);
                        db[r] = dr * (0.5f + static_cast<float>(aux1 >> 28)) * 0.5f;
                        #pragma unroll
                        for (int l = 0; l < 4; ++l) {
                            const uint32_t qp = (l < 2) ? (q03 >> (16 * l)) : (q47 >> (16 * (l - 2)));
                            const uint2 nm = s_iq.sign_xs[(aux1 >> (7 * l)) & 127u];
                            w[r][2 * l + 0] = sm61_apply_nm_nonzero(s_iq.g[qp & 0xFFu], nm.x);
                            w[r][2 * l + 1] = sm61_apply_nm_nonzero(s_iq.g[(qp >> 8) & 0xFFu], nm.y);
                        }
                    }
                }
                if (ok) {
                    #pragma unroll
                    for (int j = 0; j < NC; ++j) {
                        const int2 a01 = s_qs[j][0][lane];
                        const int2 a23 = s_qs[j][1][lane];
                        const int2 a45 = s_qs[j][2][lane];
                        const int2 a67 = s_qs[j][3][lane];
                        const float da = s_da[j][lane];
                        #pragma unroll
                        for (int r = 0; r < R; ++r) {
                            int isum = GLIMMER_DP4A(w[r][0], a01.x, 0);
                            isum = GLIMMER_DP4A(w[r][1], a01.y, isum);
                            isum = GLIMMER_DP4A(w[r][2], a23.x, isum);
                            isum = GLIMMER_DP4A(w[r][3], a23.y, isum);
                            isum = GLIMMER_DP4A(w[r][4], a45.x, isum);
                            isum = GLIMMER_DP4A(w[r][5], a45.y, isum);
                            isum = GLIMMER_DP4A(w[r][6], a67.x, isum);
                            isum = GLIMMER_DP4A(w[r][7], a67.y, isum);
                            acc[r][j] = fmaf(q81_i32_to_f32(isum), db[r] * da, acc[r][j]);
                        }
                    }
                }
            } else if constexpr (QT == NcQuantType::IQ3_S) {
                int w[R][8];
                float db[R];
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint8_t* p = wr[r] + static_cast<size_t>(110u) * (ok ? sb : 0);
                    const float d_src = (ok && ib32 == 0) ? pdl::ld_cs_f16_f32(p) : 0.0f;
                    const float dr = __shfl_sync(0xFFFFFFFFu, d_src, grp0);
                    if (ok) {
                        const uint32_t q03 = pdl::ld_cs_u32_a2(p + 2u + static_cast<size_t>(ib32) * 8u);
                        const uint32_t q47 = pdl::ld_cs_u32_a2(p + 6u + static_cast<size_t>(ib32) * 8u);
                        const uint8_t qhr  = pdl::ld_cs_u8(p + 66u + static_cast<size_t>(ib32));
                        const uint32_t sr  = pdl::ld_cs_u32_a2(p + 74u + static_cast<size_t>(ib32) * 4u);
                        const uint8_t scb  = pdl::ld_cs_u8(p + 106u + static_cast<size_t>(ib32 >> 1));
                        const uint32_t sc4 = (ib32 & 1) ? (scb >> 4) : (scb & 0xFu);
                        db[r] = dr * static_cast<float>(1u + 2u * sc4);
                        #pragma unroll
                        for (int l = 0; l < 4; ++l) {
                            const uint32_t qp = (l < 2) ? (q03 >> (16 * l)) : (q47 >> (16 * (l - 2)));
                            const uint32_t i0 = (qp & 0xFFu) | (((qhr >> (2 * l)) & 1u) << 8);
                            const uint32_t i1 = ((qp >> 8) & 0xFFu) | (((qhr >> (2 * l + 1)) & 1u) << 8);
                            const uint32_t sb8 = (sr >> (8 * l)) & 0xFFu;
                            const uint2 nm = s_iq.sign8[sb8];
                            w[r][2 * l + 0] = sm61_apply_nm_nonzero(s_iq.g[i0], nm.x);
                            w[r][2 * l + 1] = sm61_apply_nm_nonzero(s_iq.g[i1], nm.y);
                        }
                    }
                }
                if (ok) {
                    #pragma unroll
                    for (int j = 0; j < NC; ++j) {
                        const int2 a01 = s_qs[j][0][lane];
                        const int2 a23 = s_qs[j][1][lane];
                        const int2 a45 = s_qs[j][2][lane];
                        const int2 a67 = s_qs[j][3][lane];
                        const float da = s_da[j][lane];
                        #pragma unroll
                        for (int r = 0; r < R; ++r) {
                            int isum = GLIMMER_DP4A(w[r][0], a01.x, 0);
                            isum = GLIMMER_DP4A(w[r][1], a01.y, isum);
                            isum = GLIMMER_DP4A(w[r][2], a23.x, isum);
                            isum = GLIMMER_DP4A(w[r][3], a23.y, isum);
                            isum = GLIMMER_DP4A(w[r][4], a45.x, isum);
                            isum = GLIMMER_DP4A(w[r][5], a45.y, isum);
                            isum = GLIMMER_DP4A(w[r][6], a67.x, isum);
                            isum = GLIMMER_DP4A(w[r][7], a67.y, isum);
                            acc[r][j] = fmaf(q81_i32_to_f32(isum), db[r] * da, acc[r][j]);
                        }
                    }
                }
            } else if constexpr (QT == NcQuantType::IQ1_S) {
                int w[R][8];
                float dl[R], delta[R];
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint8_t* p = wr[r] + static_cast<size_t>(50u) * (ok ? sb : 0);
                    const float d_src = (ok && ib32 == 0) ? pdl::ld_cs_f16_f32(p) : 0.0f;
                    const float dr = __shfl_sync(0xFFFFFFFFu, d_src, grp0);
                    if (ok) {
                        const uint32_t qr  = pdl::ld_cs_u32_a2(p + 2u + static_cast<size_t>(ib32) * 4u);
                        const uint16_t qhv = pdl::ld_cs_u16(p + 34u + static_cast<size_t>(ib32) * 2u);
                        dl[r]    = dr * static_cast<float>(2 * static_cast<int>((qhv >> 12) & 7u) + 1);
                        delta[r] = (qhv & 0x8000u) ? -0.125f : 0.125f;
                        #pragma unroll
                        for (int l = 0; l < 4; ++l) {
                            const uint32_t gidx = ((qr >> (8 * l)) & 0xFFu) | (((qhv >> (3 * l)) & 7u) << 8);
                            const uint2 gv = iq::c_iq1s_grid.load_u2(gidx);
                            w[r][2 * l + 0] = static_cast<int>(gv.x);
                            w[r][2 * l + 1] = static_cast<int>(gv.y);
                        }
                    }
                }
                if (ok) {
                    #pragma unroll
                    for (int j = 0; j < NC; ++j) {
                        const int2 a01 = s_qs[j][0][lane];
                        const int2 a23 = s_qs[j][1][lane];
                        const int2 a45 = s_qs[j][2][lane];
                        const int2 a67 = s_qs[j][3][lane];
                        const float da = s_da[j][lane];
                        int sa = GLIMMER_DP4A(0x01010101, a01.x, 0);
                        sa = GLIMMER_DP4A(0x01010101, a01.y, sa);
                        sa = GLIMMER_DP4A(0x01010101, a23.x, sa);
                        sa = GLIMMER_DP4A(0x01010101, a23.y, sa);
                        sa = GLIMMER_DP4A(0x01010101, a45.x, sa);
                        sa = GLIMMER_DP4A(0x01010101, a45.y, sa);
                        sa = GLIMMER_DP4A(0x01010101, a67.x, sa);
                        sa = GLIMMER_DP4A(0x01010101, a67.y, sa);
                        const float sa_f = q81_i32_to_f32(sa);
                        #pragma unroll
                        for (int r = 0; r < R; ++r) {
                            int isum = GLIMMER_DP4A(w[r][0], a01.x, 0);
                            isum = GLIMMER_DP4A(w[r][1], a01.y, isum);
                            isum = GLIMMER_DP4A(w[r][2], a23.x, isum);
                            isum = GLIMMER_DP4A(w[r][3], a23.y, isum);
                            isum = GLIMMER_DP4A(w[r][4], a45.x, isum);
                            isum = GLIMMER_DP4A(w[r][5], a45.y, isum);
                            isum = GLIMMER_DP4A(w[r][6], a67.x, isum);
                            isum = GLIMMER_DP4A(w[r][7], a67.y, isum);
                            acc[r][j] = fmaf(dl[r] * da, fmaf(delta[r], sa_f, q81_i32_to_f32(isum)), acc[r][j]);
                        }
                    }
                }
            } else if constexpr (QT == NcQuantType::IQ1_M) {
                int w[R][8];
                float dl0[R], dl1[R];
                uint8_t dmask[R];
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint8_t* p = wr[r] + static_cast<size_t>(56u) * (ok ? sb : 0);
                    const uint32_t s01_src = (ok && ib32 == 0) ? pdl::ld_cs_u32(p + 48u) : 0u;
                    const uint32_t s23_src = (ok && ib32 == 0) ? pdl::ld_cs_u32(p + 52u) : 0u;
                    const uint32_t s01 = __shfl_sync(0xFFFFFFFFu, s01_src, grp0);
                    const uint32_t s23 = __shfl_sync(0xFFFFFFFFu, s23_src, grp0);
                    if (ok) {
                        const uint16_t sc0w = static_cast<uint16_t>(s01 & 0xFFFFu);
                        const uint16_t sc1w = static_cast<uint16_t>(s01 >> 16);
                        const uint16_t sc2w = static_cast<uint16_t>(s23 & 0xFFFFu);
                        const uint16_t sc3w = static_cast<uint16_t>(s23 >> 16);
                        const uint16_t dh = static_cast<uint16_t>(
                            ((sc0w >> 12) & 0xFu) | (((sc1w >> 12) & 0xFu) << 4) |
                            (((sc2w >> 12) & 0xFu) << 8) | (((sc3w >> 12) & 0xFu) << 12));
                        const float dr = __half2float(__ushort_as_half(dh));
                        const uint16_t sw = (ib32 < 2) ? sc0w : ((ib32 < 4) ? sc1w : ((ib32 < 6) ? sc2w : sc3w));
                        const uint32_t sh = (ib32 & 1) ? 6u : 0u;
                        dl0[r] = dr * static_cast<float>(2 * static_cast<int>((sw >> sh) & 7u) + 1);
                        dl1[r] = dr * static_cast<float>(2 * static_cast<int>((sw >> (sh + 3u)) & 7u) + 1);
                        const uint32_t qr  = pdl::ld_cs_u32(p + static_cast<size_t>(ib32) * 4u);
                        const uint16_t qh2 = pdl::ld_cs_u16(p + 32u + static_cast<size_t>(ib32) * 2u);
                        uint8_t dm = 0;
                        #pragma unroll
                        for (int l = 0; l < 4; ++l) {
                            const uint32_t gidx = ((qr >> (8 * l)) & 0xFFu) | (((qh2 >> (4 * l)) & 7u) << 8);
                            if ((qh2 >> (4 * l + 3)) & 1u) dm |= static_cast<uint8_t>(1u << l);
                            const uint2 gv = iq::c_iq1s_grid.load_u2(gidx);
                            w[r][2 * l + 0] = static_cast<int>(gv.x);
                            w[r][2 * l + 1] = static_cast<int>(gv.y);
                        }
                        dmask[r] = dm;
                    }
                }
                if (ok) {
                    #pragma unroll
                    for (int j = 0; j < NC; ++j) {
                        const int2 a01 = s_qs[j][0][lane];
                        const int2 a23 = s_qs[j][1][lane];
                        const int2 a45 = s_qs[j][2][lane];
                        const int2 a67 = s_qs[j][3][lane];
                        const float da = s_da[j][lane];
                        const float sa0 = q81_i32_to_f32(GLIMMER_DP4A(0x01010101, a01.y, GLIMMER_DP4A(0x01010101, a01.x, 0)));
                        const float sa1 = q81_i32_to_f32(GLIMMER_DP4A(0x01010101, a23.y, GLIMMER_DP4A(0x01010101, a23.x, 0)));
                        const float sa2 = q81_i32_to_f32(GLIMMER_DP4A(0x01010101, a45.y, GLIMMER_DP4A(0x01010101, a45.x, 0)));
                        const float sa3 = q81_i32_to_f32(GLIMMER_DP4A(0x01010101, a67.y, GLIMMER_DP4A(0x01010101, a67.x, 0)));
                        #pragma unroll
                        for (int r = 0; r < R; ++r) {
                            const uint8_t dm = dmask[r];
                            int i0 = GLIMMER_DP4A(w[r][0], a01.x, 0);
                            i0 = GLIMMER_DP4A(w[r][1], a01.y, i0);
                            i0 = GLIMMER_DP4A(w[r][2], a23.x, i0);
                            i0 = GLIMMER_DP4A(w[r][3], a23.y, i0);
                            int i1 = GLIMMER_DP4A(w[r][4], a45.x, 0);
                            i1 = GLIMMER_DP4A(w[r][5], a45.y, i1);
                            i1 = GLIMMER_DP4A(w[r][6], a67.x, i1);
                            i1 = GLIMMER_DP4A(w[r][7], a67.y, i1);
                            const float d0a = (dm & 1u) ? -0.125f : 0.125f;
                            const float d0b = (dm & 2u) ? -0.125f : 0.125f;
                            const float d1a = (dm & 4u) ? -0.125f : 0.125f;
                            const float d1b = (dm & 8u) ? -0.125f : 0.125f;
                            const float t0 = dl0[r] * (q81_i32_to_f32(i0) + d0a * sa0 + d0b * sa1);
                            const float t1 = dl1[r] * (q81_i32_to_f32(i1) + d1a * sa2 + d1b * sa3);
                            acc[r][j] = fmaf(da, t0 + t1, acc[r][j]);
                        }
                    }
                }
            } else if constexpr (QT == NcQuantType::Q2_0) {
                const int bl = lane >> 1;
                const int hf = lane & 1;
                const int src_lane = bl << 1;
                const int b = (sb0 << 2) + bl;
                const int nb64 = K >> 6;
                const bool ok_q20 = warp_active && (b < nb64);
                int w[R][8];
                float dw[R];
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint8_t* p = wr[r] + static_cast<size_t>(18u) * (ok_q20 ? b : 0);
                    const float d_src = (ok_q20 && hf == 0) ? pdl::ld_cs_f16_f32(p) : 0.0f;
                    dw[r] = __shfl_sync(0xFFFFFFFFu, d_src, src_lane);
                    if (ok_q20) {
                        const uint32_t r0 = pdl::ld_cs_u32_a2(p + 2u + static_cast<size_t>(hf) * 8u);
                        const uint32_t r1 = pdl::ld_cs_u32_a2(p + 6u + static_cast<size_t>(hf) * 8u);
                        w[r][0] = static_cast<int>(kq_unpack_q2_0_4(static_cast<uint8_t>(r0 & 0xFFu)));
                        w[r][1] = static_cast<int>(kq_unpack_q2_0_4(static_cast<uint8_t>((r0 >> 8) & 0xFFu)));
                        w[r][2] = static_cast<int>(kq_unpack_q2_0_4(static_cast<uint8_t>((r0 >> 16) & 0xFFu)));
                        w[r][3] = static_cast<int>(kq_unpack_q2_0_4(static_cast<uint8_t>(r0 >> 24)));
                        w[r][4] = static_cast<int>(kq_unpack_q2_0_4(static_cast<uint8_t>(r1 & 0xFFu)));
                        w[r][5] = static_cast<int>(kq_unpack_q2_0_4(static_cast<uint8_t>((r1 >> 8) & 0xFFu)));
                        w[r][6] = static_cast<int>(kq_unpack_q2_0_4(static_cast<uint8_t>((r1 >> 16) & 0xFFu)));
                        w[r][7] = static_cast<int>(kq_unpack_q2_0_4(static_cast<uint8_t>(r1 >> 24)));
                    }
                }
                if (ok_q20) {
                    #pragma unroll
                    for (int j = 0; j < NC; ++j) {
                        const int2 a01 = s_qs[j][0][lane];
                        const int2 a23 = s_qs[j][1][lane];
                        const int2 a45 = s_qs[j][2][lane];
                        const int2 a67 = s_qs[j][3][lane];
                        const float da = s_da[j][lane];
                        #pragma unroll
                        for (int r = 0; r < R; ++r) {
                            int isum = GLIMMER_DP4A(w[r][0], a01.x, 0);
                            isum = GLIMMER_DP4A(w[r][1], a01.y, isum);
                            isum = GLIMMER_DP4A(w[r][2], a23.x, isum);
                            isum = GLIMMER_DP4A(w[r][3], a23.y, isum);
                            isum = GLIMMER_DP4A(w[r][4], a45.x, isum);
                            isum = GLIMMER_DP4A(w[r][5], a45.y, isum);
                            isum = GLIMMER_DP4A(w[r][6], a67.x, isum);
                            isum = GLIMMER_DP4A(w[r][7], a67.y, isum);
                            acc[r][j] = fmaf(q81_i32_to_f32(isum), dw[r] * da, acc[r][j]);
                        }
                    }
                }
            }
            __syncthreads();
        }
    } else if constexpr (QT == NcQuantType::Q2_K) {
        __shared__ int   s_qs[NC][8][32];
        __shared__ float s_da[NC][32];
        const int sbl  = lane >> 3;
        const int ib32 = lane & 7;
        const int n    = (lane >> 2) & 1;
        const int q4   = lane & 3;
        const int grp0 = sbl << 3;
        const int ngrp = grp0 + (n << 2);
        const int nsb  = K >> 8;

        #pragma unroll 1
        for (int sb0 = 0; sb0 < nsb; sb0 += 4) {
            sm61_stage_act_i32<NC, 32, WPB * 32>(X, nb32, T, sb0 << 3, tid, s_qs, s_da);
            __syncthreads();

            const int sb = sb0 + sbl;
            const bool ok = warp_active && (sb < nsb);
            uint32_t qs_lo[R], qs_hi[R], sc_s[R][4];
            float d[R], dmin[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint8_t* p = wr[r] + static_cast<size_t>(84u) * (ok ? sb : 0);
                const uint32_t dm_src = (ok && ib32 == 0) ? pdl::ld_cs_u32(p + 80u) : 0u;
                const uint32_t dm_u = __shfl_sync(0xFFFFFFFFu, dm_src, grp0);
                d[r]    = __half2float(__ushort_as_half(static_cast<uint16_t>(dm_u & 0xFFFFu)));
                dmin[r] = __half2float(__ushort_as_half(static_cast<uint16_t>(dm_u >> 16)));
                const uint32_t sc_pair = ok ? static_cast<uint32_t>(pdl::ld_cs_u16(p + static_cast<size_t>(ib32) * 2u)) : 0u;
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    sc_s[r][s] = __shfl_sync(0xFFFFFFFFu, sc_pair, ngrp + s);
                }
                qs_lo[r] = ok ? pdl::ld_cs_u32(p + 16u + static_cast<size_t>(32 * n + 4 * q4)) : 0u;
                qs_hi[r] = ok ? pdl::ld_cs_u32(p + 32u + static_cast<size_t>(32 * n + 4 * q4)) : 0u;
            }
            if (ok) {
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const int lblk = (sbl << 3) + 4 * n + s;
                    const uint32_t sh = static_cast<uint32_t>(2 * s);
                    #pragma unroll
                    for (int j = 0; j < NC; ++j) {
                        const float da = s_da[j][lblk];
                        const int a_lo = s_qs[j][q4][lblk];
                        const int a_hi = s_qs[j][4 + q4][lblk];
                        const int sa_lo = GLIMMER_DP4A(0x01010101, a_lo, 0);
                        const int sa_hi = GLIMMER_DP4A(0x01010101, a_hi, 0);
                        #pragma unroll
                        for (int r = 0; r < R; ++r) {
                            const int i_lo = GLIMMER_DP4A(static_cast<int>((qs_lo[r] >> sh) & 0x03030303u), a_lo, 0);
                            const int i_hi = GLIMMER_DP4A(static_cast<int>((qs_hi[r] >> sh) & 0x03030303u), a_hi, 0);
                            const uint32_t scp = sc_s[r][s];
                            const int sc0 = static_cast<int>(scp & 0xFu);
                            const int m0  = static_cast<int>((scp >> 4) & 0xFu);
                            const int sc1 = static_cast<int>((scp >> 8) & 0xFu);
                            const int m1  = static_cast<int>((scp >> 12) & 0xFu);
                            const float term = d[r] * q81_i32_to_f32(sc0 * i_lo + sc1 * i_hi) -
                                               dmin[r] * q81_i32_to_f32(m0 * sa_lo + m1 * sa_hi);
                            acc[r][j] = fmaf(da, term, acc[r][j]);
                        }
                    }
                }
            }
            __syncthreads();
        }
    } else if constexpr (QT == NcQuantType::Q3_K) {
        __shared__ int   s_qs[NC][8][16];
        __shared__ float s_da[NC][16];
        const int h   = lane >> 4;
        const int u   = lane & 15;
        const int n   = u >> 3;
        const int up  = u & 7;
        const int sub = up >> 2;
        const int nsb = K >> 8;

        #pragma unroll 1
        for (int sb0 = 0; sb0 < nsb; sb0 += 2) {
            sm61_stage_act_i32<NC, 16, WPB * 32>(X, nb32, T, sb0 << 3, tid, s_qs, s_da);
            __syncthreads();

            const int sb = sb0 + h;
            if (warp_active && sb < nsb) {
                int qv[R][4], sc[R][4];
                float d[R];
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint8_t* p = wr[r] + static_cast<size_t>(110u) * sb;
                    const uint32_t hmw = pdl::ld_cs_u32_a2(p + 4 * up);
                    const uint32_t qsw = pdl::ld_cs_u32_a2(p + 32 + 32 * n + 4 * up);
                    d[r] = pdl::ld_cs_f16_f32(p + 108);
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const uint32_t lo2 = (qsw >> (2 * k)) & 0x03030303u;
                        const uint32_t hb  = (hmw >> (4 * n + k)) & 0x01010101u;
                        qv[r][k] = static_cast<int>(lo2 | (((~hb) & 0x01010101u) * 0xFCu));
                        const int t = 8 * n + 2 * k + sub;
                        const uint8_t sb_lo = pdl::ld_cs_u8(p + 96 + (t & 7));
                        const uint8_t sb_hi = pdl::ld_cs_u8(p + 104 + (t & 3));
                        const int lo4 = (t < 8) ? (sb_lo & 15) : (sb_lo >> 4);
                        const int hi2 = (sb_hi >> (2 * (t >> 2))) & 3;
                        sc[r][k] = (lo4 | (hi2 << 4)) - 32;
                    }
                }
                const int lblk0 = 8 * h + 4 * n;
                #pragma unroll
                for (int j = 0; j < NC; ++j) {
                    const float d0 = s_da[j][lblk0 + 0];
                    const float d1 = s_da[j][lblk0 + 1];
                    const float d2 = s_da[j][lblk0 + 2];
                    const float d3 = s_da[j][lblk0 + 3];
                    const int aq0  = s_qs[j][up][lblk0 + 0];
                    const int aq1  = s_qs[j][up][lblk0 + 1];
                    const int aq2  = s_qs[j][up][lblk0 + 2];
                    const int aq3  = s_qs[j][up][lblk0 + 3];
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        float a = acc[r][j];
                        a = fmaf(q81_i32_to_f32(sc[r][0] * GLIMMER_DP4A(qv[r][0], aq0, 0)), d[r] * d0, a);
                        a = fmaf(q81_i32_to_f32(sc[r][1] * GLIMMER_DP4A(qv[r][1], aq1, 0)), d[r] * d1, a);
                        a = fmaf(q81_i32_to_f32(sc[r][2] * GLIMMER_DP4A(qv[r][2], aq2, 0)), d[r] * d2, a);
                        a = fmaf(q81_i32_to_f32(sc[r][3] * GLIMMER_DP4A(qv[r][3], aq3, 0)), d[r] * d3, a);
                        acc[r][j] = a;
                    }
                }
            }
            __syncthreads();
        }
    }

    if (!warp_active) return;

    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = row0 + r;
        if (row < N) {
            #pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < T) {
                    const float sum = kq_warp_sum(acc[r][j]);
                    if (lane == 0) Y[static_cast<int64_t>(j) * N + row] = sum;
                }
            }
        }
    }
#else
    (void)W; (void)X; (void)Y; (void)T; (void)N; (void)K;
#endif
}
