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

    // The row clamp does not depend on blk: hoist it out of the block loop.
    // Indexed only by the unrolled r below, like acc.
    uint rr[NUM_ROWS];
    [unroll]
    for (uint r = 0; r < NUM_ROWS; ++r)
        rr[r] = min(row0 + r, n - 1u);

    for (uint blk = ix; blk < nchunk; blk += IN_FLIGHT) {
        const uint xb = col * x_stride + (blk * 256u + e_lo) * 4u;
        // xb is 32 B aligned (K is a multiple of 256), so the activation is
        // read as four 16 B loads instead of sixteen scalar ones; /Od does not
        // coalesce them for us.
        const uint4 xl4a = X.Load4(xb);
        const uint4 xl4b = X.Load4(xb + 16u);
        const uint4 xh4a = X.Load4(xb + 128u);
        const uint4 xh4b = X.Load4(xb + 144u);
        // Scalars, not arrays: dynamically indexed arrays spill to private
        // (local) memory under /Od; the terms below are fully unrolled with
        // constant shifts, same order and rounding as the old i loop.
        const float xl0 = asfloat(xl4a.x), xl1 = asfloat(xl4a.y);
        const float xl2 = asfloat(xl4a.z), xl3 = asfloat(xl4a.w);
        const float xl4 = asfloat(xl4b.x), xl5 = asfloat(xl4b.y);
        const float xl6 = asfloat(xl4b.z), xl7 = asfloat(xl4b.w);
        const float xh0 = asfloat(xh4a.x), xh1 = asfloat(xh4a.y);
        const float xh2 = asfloat(xh4a.z), xh3 = asfloat(xh4a.w);
        const float xh4 = asfloat(xh4b.x), xh5 = asfloat(xh4b.y);
        const float xh6 = asfloat(xh4b.z), xh7 = asfloat(xh4b.w);

        [unroll]
        for (uint r = 0; r < NUM_ROWS; ++r) {
            const uint row = rr[r];
            const uint bb = row * w_row_bytes + blk * 144u;
            const uint4 hdr = W.Load4(bb);
            const uint2 q = W.Load2(bb + qs_byte);
            const float d = f16tof32(hdr.x & 0xffffu);
            const float dmin = f16tof32(hdr.x >> 16);
            uint sc1, m1, sc2, m2;
            get_scale_min_k4_il(il, hdr, sc1, m1, sc2, m2);
            const float d1 = d * (float)sc1;
            const float m1f = dmin * (float)m1;
            const float d2 = d * (float)sc2;
            const float m2f = dmin * (float)m2;
            // Old i=0..7 order, constant shifts (fxc miscompiles variable
            // byte indexing under /O2; see get_scale_min_k4_il comment).
            const uint b0 = q.x & 0xffu;
            const uint b1 = (q.x >> 8) & 0xffu;
            const uint b2 = (q.x >> 16) & 0xffu;
            const uint b3 = (q.x >> 24) & 0xffu;
            const uint b4 = q.y & 0xffu;
            const uint b5 = (q.y >> 8) & 0xffu;
            const uint b6 = (q.y >> 16) & 0xffu;
            const uint b7 = (q.y >> 24) & 0xffu;
            acc[r] += (d1 * (float)(b0 & 0xFu) - m1f) * xl0;
            acc[r] += (d2 * (float)(b0 >> 4) - m2f) * xh0;
            acc[r] += (d1 * (float)(b1 & 0xFu) - m1f) * xl1;
            acc[r] += (d2 * (float)(b1 >> 4) - m2f) * xh1;
            acc[r] += (d1 * (float)(b2 & 0xFu) - m1f) * xl2;
            acc[r] += (d2 * (float)(b2 >> 4) - m2f) * xh2;
            acc[r] += (d1 * (float)(b3 & 0xFu) - m1f) * xl3;
            acc[r] += (d2 * (float)(b3 >> 4) - m2f) * xh3;
            acc[r] += (d1 * (float)(b4 & 0xFu) - m1f) * xl4;
            acc[r] += (d2 * (float)(b4 >> 4) - m2f) * xh4;
            acc[r] += (d1 * (float)(b5 & 0xFu) - m1f) * xl5;
            acc[r] += (d2 * (float)(b5 >> 4) - m2f) * xh5;
            acc[r] += (d1 * (float)(b6 & 0xFu) - m1f) * xl6;
            acc[r] += (d2 * (float)(b6 >> 4) - m2f) * xh6;
            acc[r] += (d1 * (float)(b7 & 0xFu) - m1f) * xl7;
            acc[r] += (d2 * (float)(b7 >> 4) - m2f) * xh7;
        }
    }
    reduce_store(acc, tid, row0, col);
}
