// Optional 2-column variant of ggml_d3d12_mmv_q4_k.hlsl. Requires the backend
// to dispatch groups_y = ceil(ncols/2) and pass ncols in pad0. Weights (header
// and q bytes) are loaded once per row and reused for both columns.

#include "ggml_d3d12_common.hlsli"

#define MMV_COLS 2
groupshared float red2[NUM_ROWS][MMV_COLS][NUM_THREADS];

uint scale_byte2(uint i, uint4 hdr) {
    uint w = (i < 4u) ? hdr.y : ((i < 8u) ? hdr.z : hdr.w);
    return (w >> ((i & 3u) * 8u)) & 0xffu;
}

void get_scale_min_k4_2(uint j, uint4 hdr, out uint d, out uint m) {
    if (j < 4u) {
        d = scale_byte2(j, hdr) & 63u;
        m = scale_byte2(j + 4u, hdr) & 63u;
    } else {
        uint a = scale_byte2(j + 4u, hdr);
        uint b = scale_byte2(j - 4u, hdr);
        uint c = scale_byte2(j, hdr);
        d = (a & 0xFu) | ((b >> 6) << 4);
        m = (a >> 4) | ((c >> 6) << 4);
    }
}

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    const uint row0 = gid.x * NUM_ROWS;
    const uint col0 = gid.y * MMV_COLS;
    const uint ncols = pad0;
    const uint ix = tid >> 4;
    const uint itid = tid & 15u;
    const uint il = itid >> 2;
    const uint ir = itid & 3u;
    const uint qs_byte = 16u + il * 32u + ir * 8u;
    const uint e_lo = il * 64u + ir * 8u;
    const uint e_hi = e_lo + 32u;

    float acc[NUM_ROWS][MMV_COLS];
    [unroll]
    for (uint r = 0; r < NUM_ROWS; ++r) {
        [unroll]
        for (uint c = 0; c < MMV_COLS; ++c)
            acc[r][c] = 0.0;
    }

    for (uint blk = ix; blk < nchunk; blk += IN_FLIGHT) {
        float dy[MMV_COLS];
        uint2 xl[MMV_COLS], xh[MMV_COLS];
        int sl[MMV_COLS], sh[MMV_COLS];
        [unroll]
        for (uint c = 0; c < MMV_COLS; ++c) {
            const uint xb = (col0 + c) * x_stride + blk * 292u;
            dy[c] = asfloat(X.Load(xb));
            xl[c] = X.Load2(xb + 4u + e_lo);
            xh[c] = X.Load2(xb + 4u + e_hi);
            sl[c] = sum4(xl[c].x) + sum4(xl[c].y);
            sh[c] = sum4(xh[c].x) + sum4(xh[c].y);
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
            get_scale_min_k4_2(2u * il, hdr, sc1, m1);
            get_scale_min_k4_2(2u * il + 1u, hdr, sc2, m2);
            const int lo0 = dot4(q.x & 0x0F0F0F0Fu, xl[0].x) + dot4(q.y & 0x0F0F0F0Fu, xl[0].y);
            const int hi0 = dot4((q.x >> 4) & 0x0F0F0F0Fu, xh[0].x) + dot4((q.y >> 4) & 0x0F0F0F0Fu, xh[0].y);
            const int lo1 = dot4(q.x & 0x0F0F0F0Fu, xl[1].x) + dot4(q.y & 0x0F0F0F0Fu, xl[1].y);
            const int hi1 = dot4((q.x >> 4) & 0x0F0F0F0Fu, xh[1].x) + dot4((q.y >> 4) & 0x0F0F0F0Fu, xh[1].y);
            acc[r][0] += (d * dy[0]) * (float)((int)sc1 * lo0 + (int)sc2 * hi0) -
                         (dmin * dy[0]) * (float)((int)m1 * sl[0] + (int)m2 * sh[0]);
            acc[r][1] += (d * dy[1]) * (float)((int)sc1 * lo1 + (int)sc2 * hi1) -
                         (dmin * dy[1]) * (float)((int)m1 * sl[1] + (int)m2 * sh[1]);
        }
    }

    [unroll]
    for (uint r = 0; r < NUM_ROWS; ++r) {
        [unroll]
        for (uint c = 0; c < MMV_COLS; ++c)
            red2[r][c][tid] = acc[r][c];
    }
    GroupMemoryBarrierWithGroupSync();
    if (tid < NUM_ROWS * MMV_COLS) {
        const uint r = tid >> 1;
        const uint c = tid & 1u;
        float sum = 0.0;
        [loop]
        for (uint i = 0; i < NUM_THREADS; ++i)
            sum += red2[r][c][i];
        const uint col = col0 + c;
        if (col < ncols && row0 + r < n)
            Y[col * y_stride + row0 + r] = sum;
    }
}
