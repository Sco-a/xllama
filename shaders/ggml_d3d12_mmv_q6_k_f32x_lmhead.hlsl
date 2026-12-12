// Dedicated lm_head decode variant of ggml_d3d12_mmv_q6_k_f32x.hlsl:
// ncols=1 with an extreme row count (Ministral vocab 131072 x K 3072).
// Compiled with NUM_ROWS=16, NUM_THREADS=64 (see compile-gpugemv-fxc.ps1).
//
// Why: at NUM_ROWS=4 the shape launches 32768 groups, and every group
// re-loads the same 12 KiB F32 activation row from X (one full pass).
// 16 rows/group amortises those X loads and the reduce_store barriers
// over 4x the weight rows (8192 groups), at the cost of 16 accumulators.
// Wave quantization is NOT the problem at this shape (32768 waves is
// >=68 full-GPU rounds at any plausible occupancy); per-group overhead
// is. The matmul arithmetic and k-order are identical to the t64 blob.
//
// Epilogue argmax partial (greedy only, side output): after the logits
// are stored exactly as the baseline kernel stores them, the group picks
// its first maximum (strict >, NaN never wins, -1e38 sentinel as in
// ggml_d3d12_argmax_f32.hlsl) and writes {value-bits, row} to Partial
// (u3) at gid.x. Logits Y are untouched, so non-greedy sampling is
// unaffected; ggml_d3d12_argmax_partial_f32.hlsl reduces the partials.
// The row values are re-read from Y after a group barrier, so the
// partials describe the exact stored logits in both FXC branches.

#include "ggml_d3d12_common.hlsli"

RWStructuredBuffer<uint2> Partial : register(u3);

groupshared float pval[NUM_ROWS];
groupshared uint pidx[NUM_ROWS];

// Four 6-bit values (0..63) packed one per byte.
uint q6pack(uint ql, uint qh, uint ql_shift, uint qh_shift) {
    return ((ql >> ql_shift) & 0x0F0F0F0Fu) | (((qh >> qh_shift) & 0x03030303u) << 4);
}

int sbyte(uint word, uint i) {
    return asint(((word >> (8u * i)) & 0xffu) << 24) >> 24;
}

float dot4f(uint q, float x0, float x1, float x2, float x3) {
    return (float)(q & 0xFFu) * x0 + (float)((q >> 8) & 0xFFu) * x1 +
           (float)((q >> 16) & 0xFFu) * x2 + (float)((q >> 24) & 0xFFu) * x3;
}

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    const uint row0 = gid.x * NUM_ROWS;
    const uint col = gid.y;
    const uint ix = tid >> 4;
    const uint itid = tid & 15u;
    const uint v = itid >> 3;
    const uint l0 = 4u * (itid & 7u);
    const uint is = l0 >> 4;
    const uint e = 128u * v + l0;

    float acc[NUM_ROWS];
    [unroll]
    for (uint r = 0; r < NUM_ROWS; ++r)
        acc[r] = 0.0;

    // 210 for GGUF weights, 212 when the upload repacked (210 + 2B pad).
    const uint bstride = w_row_bytes / nchunk;
    for (uint blk = ix; blk < nchunk; blk += IN_FLIGHT) {
        const uint xb = col * x_stride + (blk * 256u + e) * 4u;
        float x1[4], x2[4], x3[4], x4[4];
        [unroll]
        for (uint i = 0u; i < 4u; ++i) {
            x1[i] = asfloat(X.Load(xb + i * 4u));
            x2[i] = asfloat(X.Load(xb + 128u + i * 4u));
            x3[i] = asfloat(X.Load(xb + 256u + i * 4u));
            x4[i] = asfloat(X.Load(xb + 384u + i * 4u));
        }
        const float sx1 = x1[0] + x1[1] + x1[2] + x1[3];
        const float sx2 = x2[0] + x2[1] + x2[2] + x2[3];
        const float sx3 = x3[0] + x3[1] + x3[2] + x3[3];
        const float sx4 = x4[0] + x4[1] + x4[2] + x4[3];

        [unroll]
        for (uint r = 0; r < NUM_ROWS; ++r) {
            const uint row = min(row0 + r, n - 1u);
            const uint bb = row * w_row_bytes + blk * bstride;
            const uint ql_a = ld32(bb + 64u * v + l0);
            const uint ql_b = ld32(bb + 64u * v + 32u + l0);
            const uint qh = ld32(bb + 128u + 32u * v + l0);
            const uint sc0 = ld32(bb + 192u + 8u * v);      // sc[8v+0..3]
            const uint sc1 = ld32(bb + 192u + 8u * v + 4u); // sc[8v+4..7]
            const float d = f16tof32(ld16(bb + 208u));
            const float t1 = dot4f(q6pack(ql_a, qh, 0u, 0u), x1[0], x1[1], x1[2], x1[3]) -
                             32.0f * sx1;
            const float t2 = dot4f(q6pack(ql_b, qh, 0u, 2u), x2[0], x2[1], x2[2], x2[3]) -
                             32.0f * sx2;
            const float t3 = dot4f(q6pack(ql_a, qh, 4u, 4u), x3[0], x3[1], x3[2], x3[3]) -
                             32.0f * sx3;
            const float t4 = dot4f(q6pack(ql_b, qh, 4u, 6u), x4[0], x4[1], x4[2], x4[3]) -
                             32.0f * sx4;
            const float t = (float)sbyte(sc0, is) * t1 + (float)sbyte(sc0, is + 2u) * t2 +
                            (float)sbyte(sc1, is) * t3 + (float)sbyte(sc1, is + 2u) * t4;
            acc[r] += d * t;
        }
    }
    reduce_store(acc, tid, row0, col);

    // First maximum over this group's stored logits. Values at or below
    // the -1e38 sentinel (including NaN, whose comparisons are false)
    // never win, mirroring ggml_d3d12_argmax_f32.hlsl exactly: an
    // all-sentinel group reports its lowest row, and the global first
    // maximum wins ties in the partial reduction.
    GroupMemoryBarrierWithGroupSync();
    if (tid < NUM_ROWS) {
        const uint row = row0 + tid;
        float pv = (row < n) ? Y[col * y_stride + row] : -1.0e38f;
        if (!(pv > -1.0e38f))
            pv = -1.0e38f;
        pval[tid] = pv;
        pidx[tid] = row;
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint s = NUM_ROWS / 2u; s > 0u; s >>= 1) {
        if (tid < s) {
            const float v2 = pval[tid + s];
            const uint i2 = pidx[tid + s];
            const float v1 = pval[tid];
            const uint i1 = pidx[tid];
            if (v2 > v1 || (v2 == v1 && i2 < i1)) {
                pval[tid] = v2;
                pidx[tid] = i2;
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (tid == 0u)
        Partial[gid.x] = uint2(asuint(pval[0]), pidx[0]);
}
