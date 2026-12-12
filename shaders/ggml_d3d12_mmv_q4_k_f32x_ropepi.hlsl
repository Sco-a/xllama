// A6 rope-epilogue MMV variant (PerfGPU3, knob d3d12-rope-epilogue.txt).
// Decode-only (ncols==1, gated host-side): the MMV accumulation loop and
// its order are byte-identical to the shipping f32x kernel; only the
// epilogue changes. epi_mode 1 (Q): rotated F32 to Y (the ROPE node's
// output tensor). epi_mode 2 (K): rotated pair packed RNE to the F16 KV
// cache dword at (slot, head, dim). No GEMM variant: ncols==1 only.
// Compiled WITHOUT FastMath like the shipping MMV f32x (compile scripts
// mirror Compile-Mmv); bit-exactness rests on `precise` (see epilogue),
// not on flags. QKV single-dispatch fusion is stage 2 (r3 F1b), not here.

#ifndef NUM_THREADS
#define NUM_THREADS 64
#endif
#define NUM_ROWS 4
#define IN_FLIGHT (NUM_THREADS / 16)

cbuffer Params : register(b0) {
    uint n;
    uint k_dim;
    uint nchunk;
    uint w_row_bytes;
    uint x_stride;
    uint y_stride;
    uint epi_mode; // 1 = Q rotate->Y, 2 = KV rotate+RNE->cache
    uint epi_dk;
    uint kv_tok_b;
    uint kv_head_b;
    uint kv_slot;
    uint pad0;
    uint pad1;
    uint pad2;
    uint pad3;
};

ByteAddressBuffer W : register(t0);
StructuredBuffer<float> TAB : register(t1);
RWStructuredBuffer<float> Y : register(u0);
RWByteAddressBuffer X : register(u1);
RWByteAddressBuffer KV : register(u2);

groupshared float red[NUM_ROWS][NUM_THREADS];

uint f32_to_h16_rne(float x) {
    const uint u = asuint(x);
    const uint sign = (u >> 16) & 0x8000u;
    const uint exp = (u >> 23) & 0xffu;
    uint mant = u & 0x7fffffu;
    if (exp == 0u)
        return sign; // zero/subnormal F32 rounds to a signed half zero
    const int e = int(exp) - 127 + 15;
    if (e >= 31)
        return sign | 0x7c00u;
    uint h;
    if (e <= 0) {
        if (e < -10)
            return sign;
        mant |= 0x800000u;
        // Shift the implicit bit into place; the shift is always in [1,11].
        const uint v = mant >> uint(1 - e);
        h = v >> 13;
        const uint r = v & 0x1fffu;
        if (r > 0x1000u || (r == 0x1000u && (h & 1u) != 0u))
            ++h;
        return sign | h;
    }
    h = (uint(e) << 10) | (mant >> 13);
    const uint r = mant & 0x1fffu;
    if (r > 0x1000u || (r == 0x1000u && (h & 1u) != 0u))
        ++h;
    return sign | h;
}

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

    for (uint blk = ix; blk < nchunk; blk += IN_FLIGHT) {
        const uint xb = col * x_stride + (blk * 256u + e_lo) * 4u;
        // xb is 32 B aligned (K is a multiple of 256), so the activation is
        // read as four 16 B loads instead of sixteen scalar ones; /Od does not
        // coalesce them for us.
        const uint4 xl4a = X.Load4(xb);
        const uint4 xl4b = X.Load4(xb + 16u);
        const uint4 xh4a = X.Load4(xb + 128u);
        const uint4 xh4b = X.Load4(xb + 144u);
        const float xl[8] = {asfloat(xl4a.x), asfloat(xl4a.y), asfloat(xl4a.z), asfloat(xl4a.w),
                            asfloat(xl4b.x), asfloat(xl4b.y), asfloat(xl4b.z), asfloat(xl4b.w)};
        const float xh[8] = {asfloat(xh4a.x), asfloat(xh4a.y), asfloat(xh4a.z), asfloat(xh4a.w),
                            asfloat(xh4b.x), asfloat(xh4b.y), asfloat(xh4b.z), asfloat(xh4b.w)};

        [unroll]
        for (uint r = 0; r < NUM_ROWS; ++r) {
            const uint row = min(row0 + r, n - 1u);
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
            [unroll]
            for (uint i = 0u; i < 8u; ++i) {
                const uint wd = i < 4u ? q.x : q.y;
                const uint byte = (wd >> ((i & 3u) * 8u)) & 0xffu;
                acc[r] += (d1 * (float)(byte & 0xFu) - m1f) * xl[i];
                acc[r] += (d2 * (float)(byte >> 4) - m2f) * xh[i];
            }
        }
    }

    // A6 epilogue. Tree reduction copied verbatim from reduce_store's /Od
    // branch (ggml_d3d12_common.hlsli:145-154): same stride order, same
    // barriers, values land in red[r][0] for tid=r<4. Pairs (2p, 2p+1) of
    // this group (dims 4g..4g+3 of one head, dk%4==0 gated host-side) are
    // then held by threads pr=0 and pr=2 in LDS, so the rotation below
    // needs no cross-group exchange. The rotate lines are copied from
    // ggml_d3d12_rope_f32.hlsl:45-50 (precise products: two roundings per
    // product, no FMA contraction, independent of this blob's /Od flags).
    // Table layout is rope_f32's: T[token][n_dims] float2 per pair (:38).
    [unroll]
    for (uint r = 0; r < NUM_ROWS; ++r)
        red[r][tid] = acc[r];
    GroupMemoryBarrierWithGroupSync();
    for (uint stride = NUM_THREADS / 2u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            [unroll]
            for (uint r = 0; r < NUM_ROWS; ++r)
                red[r][tid] += red[r][tid + stride];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (tid < NUM_ROWS) {
        const uint pr = tid & ~1u;
        if (row0 + pr < n) {
            const float x0 = red[pr][0];
            const float x1 = row0 + pr + 1u < n ? red[pr + 1u][0] : 0.0f;
            const uint dim = (row0 + pr) % epi_dk;
            const uint j = dim >> 1;
            const float c = TAB[col * epi_dk + 2u * j];
            const float s = TAB[col * epi_dk + 2u * j + 1u];
            precise float a = x0 * c;
            precise float b = x1 * s;
            precise float d = x0 * s;
            precise float e = x1 * c;
            precise float r0 = a - b;
            precise float r1 = d + e;
            if (epi_mode == 1u) {
                Y[col * y_stride + row0 + pr] = r0;
                if (row0 + pr + 1u < n)
                    Y[col * y_stride + row0 + pr + 1u] = r1;
            } else {
                // KV mode: one aligned dword per pair, byte offset
                // slot*kv_tok_b + head*kv_head_b + dim*2 -- the exact
                // address SET_ROWS writes (set_rows_f32_f16.hlsl:71 with
                // dst_row = cache nb[1]/4, collector ggml_d3d12.cpp
                // SET_ROWS branch) and FA reads (flash_attn_f16.hlsl:190
                // via collector fa_c[8..9] after the permute in
                // llama-graph.cpp build_attn_mha). RNE copy:
                // set_rows_f32_f16.hlsl:30-58 + pack at :70.
                const uint head = (row0 + pr) / epi_dk;
                const uint boff = kv_slot * kv_tok_b + head * kv_head_b + dim * 2u;
                KV.Store(boff, f32_to_h16_rne(r0) | (f32_to_h16_rne(r1) << 16));
            }
        }
    }
}
