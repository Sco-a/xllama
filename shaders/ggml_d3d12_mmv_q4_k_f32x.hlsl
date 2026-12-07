// Q4_K x F32 matmul: same thread layout as ggml_d3d12_mmv_q4_k.hlsl, but the
// activation is read as raw F32 from X (u1, host-visible) instead of q8_K.
// c[4] = x_stride is now BYTES (K*4). No CPU q8_K quantization/fence needed.
// Weight dequant is the same ggml q4_K path: sc/m from get_scale_min_k4 and
// w = d*sc*nibble - dmin*m, multiplied directly by the F32 activation.

#include "ggml_d3d12_common.hlsli"

// Constant shifts only: fxc /O2 miscompiles this unpack when the byte index is
// a variable (2*il+1 was folded to a literal offset).
void get_scale_min_k4_il(uint il, uint4 hdr,
                         out uint sc1, out uint m1,
                         out uint sc2, out uint m2) {
    const uint sc_word = (il & 2u) != 0u
        ? ((hdr.w & 0x0F0F0F0Fu) | ((hdr.y >> 2) & 0x30303030u))
        : (hdr.y & 0x3F3F3F3Fu);
    const uint m_word = (il & 2u) != 0u
        ? (((hdr.w >> 4) & 0x0F0F0F0Fu) | ((hdr.z >> 2) & 0x30303030u))
        : (hdr.z & 0x3F3F3F3Fu);
    const uint sc_pair = (il & 1u) != 0u ? (sc_word >> 16) : sc_word;
    const uint m_pair  = (il & 1u) != 0u ? (m_word  >> 16) : m_word;
    sc1 = sc_pair & 0xFFu;
    sc2 = (sc_pair >> 8) & 0xFFu;
    m1  = m_pair  & 0xFFu;
    m2  = (m_pair  >> 8) & 0xFFu;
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

    // Double-buffered weight loads: /Od does not software-pipeline, so the
    // next block's header and quants are issued before the current block's
    // dequant/FMA chain, keeping a block of memory latency in flight.
    uint blk = ix;
    uint4 hdr[NUM_ROWS];
    uint2 qs[NUM_ROWS];
    if (blk < nchunk) {
        [unroll]
        for (uint r = 0; r < NUM_ROWS; ++r) {
            const uint row = min(row0 + r, n - 1u);
            const uint bb = row * w_row_bytes + blk * 144u;
            hdr[r] = W.Load4(bb);
            qs[r] = W.Load2(bb + qs_byte);
        }
    }
    for (; blk < nchunk; blk += IN_FLIGHT) {
        const uint xb = col * x_stride + (blk * 256u + e_lo) * 4u;
        float xl[8], xh[8];
        [unroll]
        for (uint i = 0u; i < 8u; ++i) {
            xl[i] = asfloat(X.Load(xb + i * 4u));
            xh[i] = asfloat(X.Load(xb + 128u + i * 4u));
        }

        const uint nblk = blk + IN_FLIGHT;
        uint4 nhdr[NUM_ROWS];
        uint2 nqs[NUM_ROWS];
        if (nblk < nchunk) {
            [unroll]
            for (uint r = 0; r < NUM_ROWS; ++r) {
                const uint row = min(row0 + r, n - 1u);
                const uint bb = row * w_row_bytes + nblk * 144u;
                nhdr[r] = W.Load4(bb);
                nqs[r] = W.Load2(bb + qs_byte);
            }
        }

        [unroll]
        for (uint r = 0; r < NUM_ROWS; ++r) {
            const uint4 h = hdr[r];
            const uint2 q = qs[r];
            hdr[r] = nhdr[r];
            qs[r] = nqs[r];
            const float d = f16tof32(h.x & 0xffffu);
            const float dmin = f16tof32(h.x >> 16);
            uint sc1, m1, sc2, m2;
            get_scale_min_k4_il(il, h, sc1, m1, sc2, m2);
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
