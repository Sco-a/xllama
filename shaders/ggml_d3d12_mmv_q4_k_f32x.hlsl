// Q4_K x F32 matmul: same thread layout as ggml_d3d12_mmv_q4_k.hlsl, but the
// activation is read as raw F32 from X (u1, host-visible) instead of q8_K.
// c[4] = x_stride is now BYTES (K*4). No CPU q8_K quantization/fence needed.
// Weight dequant is the same ggml q4_K path: sc/m from get_scale_min_k4 and
// w = d*sc*nibble - dmin*m, multiplied directly by the F32 activation.

#include "ggml_d3d12_common.hlsli"

uint scale_byte(uint i, uint4 hdr) {
    uint w = (i < 4u) ? hdr.y : ((i < 8u) ? hdr.z : hdr.w);
    return (w >> ((i & 3u) * 8u)) & 0xffu;
}

void get_scale_min_k4(uint j, uint4 hdr, out uint d, out uint m) {
    if (j < 4u) {
        d = scale_byte(j, hdr) & 63u;
        m = scale_byte(j + 4u, hdr) & 63u;
    } else {
        uint a = scale_byte(j + 4u, hdr);
        uint b = scale_byte(j - 4u, hdr);
        uint c = scale_byte(j, hdr);
        d = (a & 0xFu) | ((b >> 6) << 4);
        m = (a >> 4) | ((c >> 6) << 4);
    }
}

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    const uint row0 = gid.x * NUM_ROWS;
    const uint col = gid.y;
    const uint ix = tid >> 4;
    const uint itid = tid & 15u;
    const uint il = itid >> 2;
    const uint ir = itid & 3u;
    const uint qs_byte = 16u + il * 32u + ir * 8u;
    const uint e_lo = il * 64u + ir * 8u;
    const uint e_hi = e_lo + 32u;

    float acc[NUM_ROWS];
    [unroll]
    for (uint r = 0; r < NUM_ROWS; ++r)
        acc[r] = 0.0;

    for (uint blk = ix; blk < nchunk; blk += IN_FLIGHT) {
        const uint xb = col * x_stride + (blk * 256u + e_lo) * 4u;
        float xl[8], xh[8];
        [unroll]
        for (uint i = 0u; i < 8u; ++i) {
            xl[i] = asfloat(X.Load(xb + i * 4u));
            xh[i] = asfloat(X.Load(xb + 128u + i * 4u));
        }

        [unroll]
        for (uint r = 0; r < NUM_ROWS; ++r) {
            const uint row = min(row0 + r, n - 1u);
            const uint bb = row * w_row_bytes + blk * 144u;
            const uint4 hdr = W.Load4(bb);
            const uint2 q = W.Load2(bb + qs_byte);
            const float d = f16tof32(hdr.x & 0xffffu);
            const float dmin = f16tof32(hdr.x >> 16);
            uint sc1, m1, sc2, m2;
            get_scale_min_k4(2u * il, hdr, sc1, m1);
            get_scale_min_k4(2u * il + 1u, hdr, sc2, m2);
            const float d1 = d * (float)sc1;
            const float m1f = dmin * (float)m1;
            const float d2 = d * (float)sc2;
            const float m2f = dmin * (float)m2;
            [unroll]
            for (uint i = 0u; i < 8u; ++i) {
                const uint wd = i < 4u ? q.x : q.y;
                const uint byte = (wd >> ((i & 3u) * 8u)) & 0xffu;
                acc[r] += (d1 * (float)(byte & 0xFu) - m1f) * xl[i];
                acc[r] += (d2 * (float)(byte >> 4) - m2f) * xh[i];
            }
        }
    }
    reduce_store(acc, tid, row0, col);
}
