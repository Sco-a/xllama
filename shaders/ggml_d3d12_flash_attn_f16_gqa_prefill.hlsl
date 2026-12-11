// GQA-shared prefill FLASH_ATTN (PerfGPU2 H2, candidate 0006):
// N > 1, F16 K/V + F32 Q/Out, ratio exactly 4 (32Q/8KV Ministral).
// One workgroup per (KV head, 8-token tile) serves all RATIO=4 Q heads
// of the group: K/V tiles are loaded once per workgroup instead of
// once per Q head. The logical KV chunk stays 16 (online softmax
// rescale points and PV accumulation order identical to the generic
// kernel); the LDS tiles are staged in two substeps of 8 KV positions
// so the workgroup fits the shared-memory budget.
//
// b0: c[0]=n_kv c[1]=N c[2]=n_head c[3]=n_head_kv c[4]=dk c[5]=scale bits
//     c[6]=q_nb1 c[7]=q_nb2 c[8]=k_nb1 c[9]=k_nb2 c[10]=v_nb1 c[11]=v_nb2
//     c[12]=mask_nb1 c[13]=has_mask c[14]=kv_step_pad c[15]=flags
// Dispatch(n_head_kv, ceil(N/8), 1). 256 threads.
// Thread maps: QK row = tid>>3 (32 rows = 4 heads x 8 tokens),
// kvloc = tid&7; PV output o = tid + j*NUM_THREADS over 32*DIM outputs
// (H3 remap pattern). F16 is a load format only; compute stays F32.

#ifndef NUM_THREADS
#define NUM_THREADS 256
#endif
#ifndef DIM
#define DIM 64
#endif

cbuffer Params : register(b0) {
    uint n_kv;
    uint N;
    uint n_head;
    uint n_head_kv;
    uint dk;
    uint scale_bits;
    uint q_nb1;
    uint q_nb2;
    uint k_nb1;
    uint k_nb2;
    uint v_nb1;
    uint v_nb2;
    uint m_nb1;
    uint has_mask;
    uint kv_step_pad;
    uint flags;
};

ByteAddressBuffer Q : register(t1);
ByteAddressBuffer K : register(t2);
ByteAddressBuffer V : register(t3);
ByteAddressBuffer Mask : register(t4);
RWStructuredBuffer<float> Y : register(u0);

#define QT 8u
#define RATIO 4u
#define ROWS 32u
#define KVSTEP 16u
#define KVSUB 8u

groupshared float qLds[ROWS][DIM];
groupshared float kTile[DIM][KVSUB + 1u];
groupshared float vTile[KVSUB][DIM + 4u];
groupshared float p[ROWS][KVSTEP + 1u];
groupshared float mrow[ROWS];
groupshared float lrow[ROWS];
groupshared float alpha[ROWS];
groupshared uint tile_any;

float ldf16_byte(ByteAddressBuffer B, uint byte_off) {
    const uint w = B.Load(byte_off & ~3u);
    const uint h = (byte_off & 2u) != 0u ? (w >> 16) : (w & 0xffffu);
    return f16tof32(h);
}

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    const uint kv_head = gid.x;
    const uint tile = gid.y;
    const float scale = asfloat(scale_bits);
    const uint row = tid >> 3;
    const uint kvloc = tid & 7u;
    const uint token = tile * QT + (row & 7u);
    const uint qhead = kv_head * RATIO + (row >> 3);

    // Q tile: ROWS rows (4 heads x QT tokens) x DIM dims in LDS.
    // Thread (row, sub=kvloc) owns DIM/8 consecutive dims of its row.
    {
        const uint dchunk = DIM / 8u;
        const uint subq = tid & 7u;
        const uint q_base = qhead * q_nb2 + min(token, N - 1u) * q_nb1;
        [unroll]
        for (uint v = 0u; v < DIM / 32u; ++v) {
            const uint4 qv = token < N ? Q.Load4(q_base + (subq * dchunk + v * 4u) * 4u)
                                       : uint4(0u, 0u, 0u, 0u);
            qLds[row][subq * dchunk + v * 4u + 0u] = asfloat(qv.x);
            qLds[row][subq * dchunk + v * 4u + 1u] = asfloat(qv.y);
            qLds[row][subq * dchunk + v * 4u + 2u] = asfloat(qv.z);
            qLds[row][subq * dchunk + v * 4u + 3u] = asfloat(qv.w);
        }
    }
    if (kvloc == 0u) {
        mrow[row] = -1.0e30f;
        lrow[row] = 0.0f;
        alpha[row] = 1.0f;
    }
    GroupMemoryBarrierWithGroupSync();

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
#if DIM == 128
    float acc8 = 0.0f, acc9 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;
    float acc12 = 0.0f, acc13 = 0.0f, acc14 = 0.0f, acc15 = 0.0f;
#endif
    const uint orow0 = tid / DIM;
    const uint odim = tid - orow0 * DIM;

    const uint last_token = min(tile * QT + QT - 1u, N - 1u);

    for (uint kv0 = 0u; kv0 < n_kv; kv0 += KVSTEP) {
        if (has_mask != 0u) {
            if (tid == 0u) {
                uint any = 0u;
                [unroll]
                for (uint s = 0u; s < KVSTEP; ++s) {
                    if ((kv0 + s) < n_kv &&
                        ldf16_byte(Mask, last_token * m_nb1 + (kv0 + s) * 2u) > -60000.0f)
                        any = 1u;
                }
                tile_any = any;
            }
            GroupMemoryBarrierWithGroupSync();
            if (tile_any == 0u)
                break;
        }

        // QK in two substeps of 8 KV positions (K tile staged per
        // substep; logical chunk remains KVSTEP for softmax/PV).
        [unroll]
        for (uint sb = 0u; sb < 2u; ++sb) {
        const uint e0 = tid * (DIM / 32u);
        const uint kvp = e0 / DIM;
        const uint dim0 = e0 - kvp * DIM;
        const uint gkv = kv0 + sb * 8u + kvp;
        const bool valid = gkv < n_kv;
        const uint skv = valid ? gkv : (n_kv - 1u);
        const uint off = kv_head * K_nb2 + skv * K_nb1 + dim0 * 2u;
#if DIM == 128
        const uint2 pair = K.Load2(off);
        kTile[dim0 + 0u][kvp] = valid ? f16tof32(pair.x & 0xffffu) : 0.0f;
        kTile[dim0 + 1u][kvp] = valid ? f16tof32(pair.x >> 16) : 0.0f;
        kTile[dim0 + 2u][kvp] = valid ? f16tof32(pair.y & 0xffffu) : 0.0f;
        kTile[dim0 + 3u][kvp] = valid ? f16tof32(pair.y >> 16) : 0.0f;
#else
        const uint pair = K.Load(off);
        kTile[dim0 + 0u][kvp] = valid ? f16tof32(pair.x & 0xffffu) : 0.0f;
        kTile[dim0 + 1u][kvp] = valid ? f16tof32(pair.x >> 16) : 0.0f;
#endif
            GroupMemoryBarrierWithGroupSync();

            const uint gkvq = kv0 + sb * 8u + kvloc;
            const uint safe_tok = min(token, N - 1u);
            const float mv = (has_mask != 0u)
                                 ? ((token < N && gkvq < n_kv)
                                        ? ldf16_byte(Mask, safe_tok * m_nb1 +
                                                               min(gkvq, n_kv - 1u) * 2u)
                                        : -65504.0f)
                                 : ((token < N && gkvq < n_kv) ? 0.0f : -65504.0f);

            float dot_qk = 0.0f;
            if (token < N && gkvq < n_kv && mv > -60000.0f) {
                [unroll]
                for (uint i = 0u; i < DIM; i += 4u) {
                    dot_qk += qLds[row][i + 0u] * kTile[i + 0u][kvloc] +
                              qLds[row][i + 1u] * kTile[i + 1u][kvloc] +
                              qLds[row][i + 2u] * kTile[i + 2u][kvloc] +
                              qLds[row][i + 3u] * kTile[i + 3u][kvloc];
                }
                dot_qk = dot_qk * scale + mv;
            } else {
                dot_qk = -1.0e30f;
            }
            p[row][sb * 8u + kvloc] = dot_qk;
            GroupMemoryBarrierWithGroupSync();
        }

        // Online softmax over the full 16-wide chunk, one thread per
        // row; identical sequence to the generic kernel.
        if (kvloc == 0u) {
            float rmax = mrow[row];
            [loop]
            for (uint s = 0u; s < KVSTEP; ++s) {
                if ((kv0 + s) < n_kv)
                    rmax = max(rmax, p[row][s]);
            }
            const float corr = (mrow[row] > -1.0e29f) ? exp(mrow[row] - rmax) : 0.0f;
            float lsum = lrow[row] * corr;
            [loop]
            for (uint s2 = 0u; s2 < KVSTEP; ++s2) {
                float w = 0.0f;
                if ((kv0 + s2) < n_kv && p[row][s2] > -1.0e29f)
                    w = exp(p[row][s2] - rmax);
                p[row][s2] = w;
                lsum += w;
            }
            alpha[row] = corr;
            mrow[row] = rmax;
            lrow[row] = lsum;
        }
        GroupMemoryBarrierWithGroupSync();

        acc0 *= alpha[orow0];
        acc1 *= alpha[orow0 + 1u * (NUM_THREADS / DIM)];
        acc2 *= alpha[orow0 + 2u * (NUM_THREADS / DIM)];
        acc3 *= alpha[orow0 + 3u * (NUM_THREADS / DIM)];
        acc4 *= alpha[orow0 + 4u * (NUM_THREADS / DIM)];
        acc5 *= alpha[orow0 + 5u * (NUM_THREADS / DIM)];
        acc6 *= alpha[orow0 + 6u * (NUM_THREADS / DIM)];
        acc7 *= alpha[orow0 + 7u * (NUM_THREADS / DIM)];
#if DIM == 128
        acc8 *= alpha[orow0 + 8u * (NUM_THREADS / DIM)];
        acc9 *= alpha[orow0 + 9u * (NUM_THREADS / DIM)];
        acc10 *= alpha[orow0 + 10u * (NUM_THREADS / DIM)];
        acc11 *= alpha[orow0 + 11u * (NUM_THREADS / DIM)];
        acc12 *= alpha[orow0 + 12u * (NUM_THREADS / DIM)];
        acc13 *= alpha[orow0 + 13u * (NUM_THREADS / DIM)];
        acc14 *= alpha[orow0 + 14u * (NUM_THREADS / DIM)];
        acc15 *= alpha[orow0 + 15u * (NUM_THREADS / DIM)];
#endif
        // PV in two substeps of 8 (V tile staged per substep during
        // PV; each V element is still loaded exactly once).
        [unroll]
        for (uint psb = 0u; psb < 2u; ++psb) {
        const uint e0 = tid * (DIM / 32u);
        const uint kvp = e0 / DIM;
        const uint dim0 = e0 - kvp * DIM;
        const uint gkv = kv0 + psb * 8u + kvp;
        const bool valid = gkv < n_kv;
        const uint skv = valid ? gkv : (n_kv - 1u);
        const uint off = kv_head * V_nb2 + skv * V_nb1 + dim0 * 2u;
#if DIM == 128
        const uint2 pair = V.Load2(off);
        vTile[kvp][dim0 + 0u] = valid ? f16tof32(pair.x & 0xffffu) : 0.0f;
        vTile[kvp][dim0 + 1u] = valid ? f16tof32(pair.x >> 16) : 0.0f;
        vTile[kvp][dim0 + 2u] = valid ? f16tof32(pair.y & 0xffffu) : 0.0f;
        vTile[kvp][dim0 + 3u] = valid ? f16tof32(pair.y >> 16) : 0.0f;
#else
        const uint pair = V.Load(off);
        vTile[kvp][dim0 + 0u] = valid ? f16tof32(pair.x & 0xffffu) : 0.0f;
        vTile[kvp][dim0 + 1u] = valid ? f16tof32(pair.x >> 16) : 0.0f;
#endif
            GroupMemoryBarrierWithGroupSync();
            [unroll]
            for (uint sl = 0u; sl < 8u; ++sl) {
                const float vf = vTile[sl][odim];
            acc0 += p[orow0][psb * 8u + sl] * vf;
            acc1 += p[orow0 + 1u * (NUM_THREADS / DIM)][psb * 8u + sl] * vf;
            acc2 += p[orow0 + 2u * (NUM_THREADS / DIM)][psb * 8u + sl] * vf;
            acc3 += p[orow0 + 3u * (NUM_THREADS / DIM)][psb * 8u + sl] * vf;
            acc4 += p[orow0 + 4u * (NUM_THREADS / DIM)][psb * 8u + sl] * vf;
            acc5 += p[orow0 + 5u * (NUM_THREADS / DIM)][psb * 8u + sl] * vf;
            acc6 += p[orow0 + 6u * (NUM_THREADS / DIM)][psb * 8u + sl] * vf;
            acc7 += p[orow0 + 7u * (NUM_THREADS / DIM)][psb * 8u + sl] * vf;
#if DIM == 128
            acc8 += p[orow0 + 8u * (NUM_THREADS / DIM)][psb * 8u + sl] * vf;
            acc9 += p[orow0 + 9u * (NUM_THREADS / DIM)][psb * 8u + sl] * vf;
            acc10 += p[orow0 + 10u * (NUM_THREADS / DIM)][psb * 8u + sl] * vf;
            acc11 += p[orow0 + 11u * (NUM_THREADS / DIM)][psb * 8u + sl] * vf;
            acc12 += p[orow0 + 12u * (NUM_THREADS / DIM)][psb * 8u + sl] * vf;
            acc13 += p[orow0 + 13u * (NUM_THREADS / DIM)][psb * 8u + sl] * vf;
            acc14 += p[orow0 + 14u * (NUM_THREADS / DIM)][psb * 8u + sl] * vf;
            acc15 += p[orow0 + 15u * (NUM_THREADS / DIM)][psb * 8u + sl] * vf;
#endif
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }

    {
        const uint r = orow0;
        const uint ot = tile * QT + (r & 7u);
        if (ot < N) {
            const uint oh = kv_head * RATIO + (r >> 3);
            const float inv = lrow[r] > 0.0f ? (1.0f / lrow[r]) : 0.0f;
            Y[((ot * n_head) + oh) * DIM + odim] = acc0 * inv;
        }
    }
    {
        const uint r = orow0 + 1u * (NUM_THREADS / DIM);
        const uint ot = tile * QT + (r & 7u);
        if (ot < N) {
            const uint oh = kv_head * RATIO + (r >> 3);
            const float inv = lrow[r] > 0.0f ? (1.0f / lrow[r]) : 0.0f;
            Y[((ot * n_head) + oh) * DIM + odim] = acc1 * inv;
        }
    }
    {
        const uint r = orow0 + 2u * (NUM_THREADS / DIM);
        const uint ot = tile * QT + (r & 7u);
        if (ot < N) {
            const uint oh = kv_head * RATIO + (r >> 3);
            const float inv = lrow[r] > 0.0f ? (1.0f / lrow[r]) : 0.0f;
            Y[((ot * n_head) + oh) * DIM + odim] = acc2 * inv;
        }
    }
    {
        const uint r = orow0 + 3u * (NUM_THREADS / DIM);
        const uint ot = tile * QT + (r & 7u);
        if (ot < N) {
            const uint oh = kv_head * RATIO + (r >> 3);
            const float inv = lrow[r] > 0.0f ? (1.0f / lrow[r]) : 0.0f;
            Y[((ot * n_head) + oh) * DIM + odim] = acc3 * inv;
        }
    }
    {
        const uint r = orow0 + 4u * (NUM_THREADS / DIM);
        const uint ot = tile * QT + (r & 7u);
        if (ot < N) {
            const uint oh = kv_head * RATIO + (r >> 3);
            const float inv = lrow[r] > 0.0f ? (1.0f / lrow[r]) : 0.0f;
            Y[((ot * n_head) + oh) * DIM + odim] = acc4 * inv;
        }
    }
    {
        const uint r = orow0 + 5u * (NUM_THREADS / DIM);
        const uint ot = tile * QT + (r & 7u);
        if (ot < N) {
            const uint oh = kv_head * RATIO + (r >> 3);
            const float inv = lrow[r] > 0.0f ? (1.0f / lrow[r]) : 0.0f;
            Y[((ot * n_head) + oh) * DIM + odim] = acc5 * inv;
        }
    }
    {
        const uint r = orow0 + 6u * (NUM_THREADS / DIM);
        const uint ot = tile * QT + (r & 7u);
        if (ot < N) {
            const uint oh = kv_head * RATIO + (r >> 3);
            const float inv = lrow[r] > 0.0f ? (1.0f / lrow[r]) : 0.0f;
            Y[((ot * n_head) + oh) * DIM + odim] = acc6 * inv;
        }
    }
    {
        const uint r = orow0 + 7u * (NUM_THREADS / DIM);
        const uint ot = tile * QT + (r & 7u);
        if (ot < N) {
            const uint oh = kv_head * RATIO + (r >> 3);
            const float inv = lrow[r] > 0.0f ? (1.0f / lrow[r]) : 0.0f;
            Y[((ot * n_head) + oh) * DIM + odim] = acc7 * inv;
        }
    }
#if DIM == 128
    {
        const uint r = orow0 + 8u * (NUM_THREADS / DIM);
        const uint ot = tile * QT + (r & 7u);
        if (ot < N) {
            const uint oh = kv_head * RATIO + (r >> 3);
            const float inv = lrow[r] > 0.0f ? (1.0f / lrow[r]) : 0.0f;
            Y[((ot * n_head) + oh) * DIM + odim] = acc8 * inv;
        }
    }
    {
        const uint r = orow0 + 9u * (NUM_THREADS / DIM);
        const uint ot = tile * QT + (r & 7u);
        if (ot < N) {
            const uint oh = kv_head * RATIO + (r >> 3);
            const float inv = lrow[r] > 0.0f ? (1.0f / lrow[r]) : 0.0f;
            Y[((ot * n_head) + oh) * DIM + odim] = acc9 * inv;
        }
    }
    {
        const uint r = orow0 + 10u * (NUM_THREADS / DIM);
        const uint ot = tile * QT + (r & 7u);
        if (ot < N) {
            const uint oh = kv_head * RATIO + (r >> 3);
            const float inv = lrow[r] > 0.0f ? (1.0f / lrow[r]) : 0.0f;
            Y[((ot * n_head) + oh) * DIM + odim] = acc10 * inv;
        }
    }
    {
        const uint r = orow0 + 11u * (NUM_THREADS / DIM);
        const uint ot = tile * QT + (r & 7u);
        if (ot < N) {
            const uint oh = kv_head * RATIO + (r >> 3);
            const float inv = lrow[r] > 0.0f ? (1.0f / lrow[r]) : 0.0f;
            Y[((ot * n_head) + oh) * DIM + odim] = acc11 * inv;
        }
    }
    {
        const uint r = orow0 + 12u * (NUM_THREADS / DIM);
        const uint ot = tile * QT + (r & 7u);
        if (ot < N) {
            const uint oh = kv_head * RATIO + (r >> 3);
            const float inv = lrow[r] > 0.0f ? (1.0f / lrow[r]) : 0.0f;
            Y[((ot * n_head) + oh) * DIM + odim] = acc12 * inv;
        }
    }
    {
        const uint r = orow0 + 13u * (NUM_THREADS / DIM);
        const uint ot = tile * QT + (r & 7u);
        if (ot < N) {
            const uint oh = kv_head * RATIO + (r >> 3);
            const float inv = lrow[r] > 0.0f ? (1.0f / lrow[r]) : 0.0f;
            Y[((ot * n_head) + oh) * DIM + odim] = acc13 * inv;
        }
    }
    {
        const uint r = orow0 + 14u * (NUM_THREADS / DIM);
        const uint ot = tile * QT + (r & 7u);
        if (ot < N) {
            const uint oh = kv_head * RATIO + (r >> 3);
            const float inv = lrow[r] > 0.0f ? (1.0f / lrow[r]) : 0.0f;
            Y[((ot * n_head) + oh) * DIM + odim] = acc14 * inv;
        }
    }
    {
        const uint r = orow0 + 15u * (NUM_THREADS / DIM);
        const uint ot = tile * QT + (r & 7u);
        if (ot < N) {
            const uint oh = kv_head * RATIO + (r >> 3);
            const float inv = lrow[r] > 0.0f ? (1.0f / lrow[r]) : 0.0f;
            Y[((ot * n_head) + oh) * DIM + odim] = acc15 * inv;
        }
    }
#endif
}
