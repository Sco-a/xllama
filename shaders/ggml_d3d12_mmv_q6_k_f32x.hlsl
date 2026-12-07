// Q6_K x F32 matmul: the Q6_K dequant of ggml_d3d12_mmv_q6_k.hlsl with the
// activation read as raw F32 from X (u1, host-visible).  No CPU q8_K
// quantization and no dependency flush: the 3B's 27 Q6_K matmuls per token
// stay in the same submission.  block_q6_K = 210 B; X stride is BYTES.

#include "ggml_d3d12_common.hlsli"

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
        // Four 16 B activation loads instead of sixteen scalar ones; xb is
        // 16 B aligned because K is a multiple of 256 and e is a multiple of 4.
        const uint4 xa = X.Load4(xb);
        const uint4 xb4 = X.Load4(xb + 128u);
        const uint4 xc = X.Load4(xb + 256u);
        const uint4 xd = X.Load4(xb + 384u);
        const float x1[4] = {asfloat(xa.x), asfloat(xa.y), asfloat(xa.z), asfloat(xa.w)};
        const float x2[4] = {asfloat(xb4.x), asfloat(xb4.y), asfloat(xb4.z), asfloat(xb4.w)};
        const float x3[4] = {asfloat(xc.x), asfloat(xc.y), asfloat(xc.z), asfloat(xc.w)};
        const float x4[4] = {asfloat(xd.x), asfloat(xd.y), asfloat(xd.z), asfloat(xd.w)};
        const float sx1 = x1[0] + x1[1] + x1[2] + x1[3];
        const float sx2 = x2[0] + x2[1] + x2[2] + x2[3];
        const float sx3 = x3[0] + x3[1] + x3[2] + x3[3];
        const float sx4 = x4[0] + x4[1] + x4[2] + x4[3];

        // Issue every row's raw weight loads before any dependent blend: at
        // /Od each ld32 blend consumes its load immediately, which pinned the
        // weight MLP to one request per wavefront. The blends below reproduce
        // ld32/ld16 exactly.
        uint2 wqla[NUM_ROWS], wqlb[NUM_ROWS], wqh[NUM_ROWS], wsc0[NUM_ROWS],
            wsc1[NUM_ROWS];
        uint wd[NUM_ROWS];
        uint oa[NUM_ROWS], ob[NUM_ROWS], oh[NUM_ROWS], os0[NUM_ROWS], os1[NUM_ROWS];
        uint od[NUM_ROWS];
        [unroll]
        for (uint r = 0; r < NUM_ROWS; ++r) {
            const uint row = min(row0 + r, n - 1u);
            const uint bb = row * w_row_bytes + blk * bstride;
            oa[r] = bb + 64u * v + l0;
            ob[r] = bb + 64u * v + 32u + l0;
            oh[r] = bb + 128u + 32u * v + l0;
            os0[r] = bb + 192u + 8u * v;
            os1[r] = bb + 192u + 8u * v + 4u;
            od[r] = bb + 208u;
            wqla[r] = W.Load2(oa[r] & ~3u);
            wqlb[r] = W.Load2(ob[r] & ~3u);
            wqh[r] = W.Load2(oh[r] & ~3u);
            wsc0[r] = W.Load2(os0[r] & ~3u);
            wsc1[r] = W.Load2(os1[r] & ~3u);
            wd[r] = W.Load(od[r] & ~3u);
        }

        [unroll]
        for (uint r = 0; r < NUM_ROWS; ++r) {
            const uint sha = (oa[r] & 3u) * 8u;
            const uint shb = (ob[r] & 3u) * 8u;
            const uint shh = (oh[r] & 3u) * 8u;
            const uint shs0 = (os0[r] & 3u) * 8u;
            const uint shs1 = (os1[r] & 3u) * 8u;
            const uint ql_a = (wqla[r].x >> sha) | ((wqla[r].y << ((32u - sha) & 31u)) &
                                                     (0u - (uint)(sha != 0u)));
            const uint ql_b = (wqlb[r].x >> shb) | ((wqlb[r].y << ((32u - shb) & 31u)) &
                                                     (0u - (uint)(shb != 0u)));
            const uint qh = (wqh[r].x >> shh) | ((wqh[r].y << ((32u - shh) & 31u)) &
                                                 (0u - (uint)(shh != 0u)));
            const uint sc0 = (wsc0[r].x >> shs0) | ((wsc0[r].y << ((32u - shs0) & 31u)) &
                                                    (0u - (uint)(shs0 != 0u)));
            const uint sc1 = (wsc1[r].x >> shs1) | ((wsc1[r].y << ((32u - shs1) & 31u)) &
                                                    (0u - (uint)(shs1 != 0u)));
            const float d = f16tof32((wd[r] >> ((od[r] & 2u) * 8u)) & 0xffffu);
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
}
