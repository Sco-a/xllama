// gate+up fused Q4_K x F32 matvec with the SwiGLU epilogue (R8/F1, A5).
// Same thread layout, chunk walk and tree reduction as
// ggml_d3d12_mmv_q4_k_f32x.hlsl, applied twice (gate W at t0, up W2 at t1)
// over the same activation loads. The thread that owns a row after the
// reduction computes y = silu(gate) * up.
//
// EPILOGUE REGIMES (A5): the unfused epilogue is the separate elem
// kernel ggml_d3d12_swiglu_f32.hlsl, compiled -FastMath (/O2 /Gfp).
// This shader compiles /Od like every decode MMV, where native exp()
// and division lower differently, so swiglu_epilogue_od below spells
// out the FastMath primitives (exp2 + rcp) explicitly. The GEMM
// sibling keeps the native expression because it compiles -FastMath
// too. The decode sub-knob stays OFF until console gate G1 bit-
// compares fused vs unfused (the emulation is a hypothesis until then).
// Constants: identical to mmv_q4_k_f32x (c[3] w_row_bytes is asserted equal
// for both weights by the planner). Dispatch geometry identical.

#include "ggml_d3d12_common.hlsli"

ByteAddressBuffer W2 : register(t1);

groupshared float redU[NUM_ROWS][NUM_THREADS];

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

// A5 MMV-regime epilogue: reproduce the /Gfp lowering of
// (x / (1 + exp(-x))) * g -- exp2(-x*log2(e)) and rcp(1+e) are
// intrinsics that lower to the same native exp/rcp instructions at
// /Od and at /O2 /Gfp, unlike exp()/div which FastMath rewrites.
// Parenthesization mirrors the unfused expression: (g * rcp) * u.
float swiglu_epilogue_od(float g, float u) {
    const float e = exp2(-g * 1.4426950408889634f);
    return (g * rcp(1.0f + e)) * u;
}

// Same tree/order as reduce_store in ggml_d3d12_common.hlsli:130-154 (the
// /Od branch), carried for both accumulators in lockstep.
void reduce_store_gateup(float accG[NUM_ROWS], float accU[NUM_ROWS], uint tid,
                         uint row0, uint col) {
    [unroll]
    for (uint r = 0; r < NUM_ROWS; ++r) {
        red[r][tid] = accG[r];
        redU[r][tid] = accU[r];
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint stride = NUM_THREADS / 2u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            [unroll]
            for (uint r = 0; r < NUM_ROWS; ++r) {
                red[r][tid] += red[r][tid + stride];
                redU[r][tid] += redU[r][tid + stride];
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (tid < NUM_ROWS && row0 + tid < n) {
        const float g = red[tid][0];
        const float u = redU[tid][0];
        Y[col * y_stride + row0 + tid] = swiglu_epilogue_od(g, u);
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

    float accG[NUM_ROWS];
    float accU[NUM_ROWS];
    [unroll]
    for (uint r = 0; r < NUM_ROWS; ++r) {
        accG[r] = 0.0;
        accU[r] = 0.0;
    }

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
            // gate (W, t0)
            {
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
                    accG[r] += (d1 * (float)(byte & 0xFu) - m1f) * xl[i];
                    accG[r] += (d2 * (float)(byte >> 4) - m2f) * xh[i];
                }
            }
            // up (W2, t1) -- identical walk, second accumulator
            {
                const uint4 hdr = W2.Load4(bb);
                const uint2 q = W2.Load2(bb + qs_byte);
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
                    accU[r] += (d1 * (float)(byte & 0xFu) - m1f) * xl[i];
                    accU[r] += (d2 * (float)(byte >> 4) - m2f) * xh[i];
                }
            }
            (void)e_hi;
        }
    }
    reduce_store_gateup(accG, accU, tid, row0, col);
}
