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

uint ld32(uint a) {
    const uint b = a & ~3u;
    const uint2 v = W.Load2(b);
    if ((a & 3u) == 0u)
        return v.x;
    return (v.x >> 16) | (v.y << 16);
}

uint ld16(uint a) {
    const uint v = W.Load(a & ~3u);
    return (a & 2u) != 0u ? (v >> 16) : (v & 0xffffu);
}

// X reads: block_q8_0 is 34 B, so q8_0 columns sit on 2-byte boundaries too.
uint xld32(uint a) {
    const uint b = a & ~3u;
    const uint lo = X.Load(b);
    if ((a & 3u) == 0u)
        return lo;
    return (lo >> 16) | (X.Load(b + 4u) << 16);
}

uint xld16(uint a) {
    const uint v = X.Load(a & ~3u);
    return (a & 2u) != 0u ? (v >> 16) : (v & 0xffffu);
}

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
