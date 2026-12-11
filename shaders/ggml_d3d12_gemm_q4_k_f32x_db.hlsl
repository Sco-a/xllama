// CANDIDATE (R2/H2, Fase B): double-buffered variant of
// shaders/ggml_d3d12_gemm_q4_k_f32x.hlsl. NOT compiled, NOT wired into the
// build. Same root constants, same dequant math (constant shifts), same
// k-ascending accumulation order as the shipping shader -> bit-identical
// results by construction (to be proven by the selftest bit-compare, A8).
//
// Difference: two LDS stages. The next K tile is loaded into the idle stage
// before the current tile computes, and a single barrier per tile replaces
// the current two (load->barrier->compute->barrier). Loop runs over tile
// PAIRS with literal stage names so no dynamically-indexed groupshared
// access appears. k_dim is a multiple of 256 (host gate), hence of 64, so
// pairs are always complete; the load of tile k0+32 is unconditional and
// the load of k0+64 is guarded by k0+64 < k_dim.
//
// Cost/risk: LDS per workgroup doubles (~33.8 KB), so occupancy may drop
// from 3 to 1-2 WG/CU. Measure on the selftest GEMM cases before any
// prompt bench. Kinship note: register-prefetch (e50246f) was reverted
// 2026-12-07 under /O2; this variant differs by (a) no extra VGPR lifetime
// (values land in LDS immediately) and (b) 2->1 barriers per tile.
//
// Integration sketch (orchestrator, serial):
//  1. Compile-One line in scripts/compile-gpugemv-fxc.ps1 next to line 178
//     with -FastMath (same flags as the f32x GEMM it mirrors).
//  2. New knob d3d12-gemm-db.txt; when set, raw_f32x_pso Q4_K idx for the
//     64-column GEMM (currently 4, ggml_d3d12.cpp:4210) points at this blob.

#ifndef NUM_THREADS
#define NUM_THREADS 256
#endif

cbuffer Params : register(b0) {
    uint n;
    uint k_dim;
    uint ncols;
    uint w_row_bytes;
    uint x_stride;
    uint y_stride;
    uint nchunk;
    uint pad0;
};

ByteAddressBuffer W : register(t0);
RWByteAddressBuffer X : register(u1);
RWStructuredBuffer<float> Y : register(u0);

#define TILE 64u
#define K_TILE 32u
#define LDS_STRIDE 33u

groupshared float sW0[TILE][LDS_STRIDE];
groupshared float sX0[TILE][LDS_STRIDE];
groupshared float sW1[TILE][LDS_STRIDE];
groupshared float sX1[TILE][LDS_STRIDE];

int sb8(uint v, uint shift) {
    int x = int((v >> shift) & 0xffu);
    return x >= 128 ? x - 256 : x;
}

// Constant shifts only: fxc /O2 miscompiles this unpack when the byte index is
// a variable. (Copied verbatim from ggml_d3d12_gemm_q4_k_f32x.hlsl.)
void get_scale_min_k4_sub(uint sub, uint4 hdr, out uint sc, out uint m) {
    const uint sc_word = (sub & 4u) != 0u
        ? ((hdr.w & 0x0F0F0F0Fu) | ((hdr.y >> 2) & 0x30303030u))
        : (hdr.y & 0x3F3F3F3Fu);
    const uint m_word = (sub & 4u) != 0u
        ? (((hdr.w >> 4) & 0x0F0F0F0Fu) | ((hdr.z >> 2) & 0x30303030u))
        : (hdr.z & 0x3F3F3F3Fu);
    const uint sc16 = (sub & 2u) != 0u ? (sc_word >> 16) : sc_word;
    const uint m16  = (sub & 2u) != 0u ? (m_word  >> 16) : m_word;
    sc = ((sub & 1u) != 0u ? (sc16 >> 8) : sc16) & 0xFFu;
    m  = ((sub & 1u) != 0u ? (m16  >> 8) : m16)  & 0xFFu;
}

// Load the 32-wide K tile starting at K0 (a compile-time-shaped expression in
// k0) into the named LDS stages. Body copied from the shipping shader's load
// phase; row_l/qi/klocal are recomputed from tid exactly as there.
#define LOAD_TILE(K0, SW, SX)                                                        \
    {                                                                                \
        const uint blk_##SW = (K0) >> 8;                                             \
        const uint sub_##SW = ((K0) & 255u) >> 5;                                    \
        const uint chunk_##SW = sub_##SW >> 1;                                       \
        const uint high_##SW = sub_##SW & 1u;                                        \
        const uint row_l_##SW = tid >> 2;                                            \
        const uint qi_##SW = tid & 3u;                                               \
        const uint klocal_##SW = qi_##SW * 8u;                                       \
        {                                                                            \
            const uint row = min(row0 + row_l_##SW, n - 1u);                         \
            const uint bb = row * w_row_bytes + blk_##SW * 144u;                     \
            const uint4 hdr = W.Load4(bb);                                           \
            const float d = f16tof32(hdr.x & 0xffffu);                               \
            const float dmin = f16tof32(hdr.x >> 16);                                \
            uint sc, m;                                                              \
            get_scale_min_k4_sub(sub_##SW, hdr, sc, m);                              \
            const float d1 = d * (float)sc;                                          \
            const float m1 = dmin * (float)m;                                        \
            const uint qs_off = 16u + chunk_##SW * 32u + qi_##SW * 8u;               \
            const uint q0 = W.Load(bb + qs_off);                                     \
            const uint q1 = W.Load(bb + qs_off + 4u);                                \
            [unroll]                                                                 \
            for (uint i = 0u; i < 8u; ++i) {                                         \
                const uint wd = i < 4u ? q0 : q1;                                    \
                const uint nib = (wd >> ((i & 3u) * 8u + (high_##SW ? 4u : 0u))) & 0xFu; \
                SW[row_l_##SW][klocal_##SW + i] = d1 * (float)nib - m1;              \
            }                                                                        \
        }                                                                            \
        {                                                                            \
            const uint col = min(col0 + row_l_##SW, ncols - 1u);                     \
            const uint xb = col * x_stride + ((K0) + klocal_##SW) * 4u;              \
            [unroll]                                                                 \
            for (uint i = 0u; i < 8u; ++i)                                           \
                SX[row_l_##SW][klocal_##SW + i] = asfloat(X.Load(xb + i * 4u));      \
        }                                                                            \
    }

// Compute one 32-wide tile from the named stages into acc (k ascending).
#define COMPUTE_TILE(SW, SX)                                                         \
    {                                                                                \
        [unroll]                                                                     \
        for (uint k = 0u; k < K_TILE; ++k) {                                         \
            float wr[4];                                                             \
            float xc[4];                                                             \
            [unroll]                                                                 \
            for (uint lr = 0; lr < 4u; ++lr)                                         \
                wr[lr] = SW[wr0 + lr][k];                                            \
            [unroll]                                                                 \
            for (uint lc = 0; lc < 4u; ++lc)                                         \
                xc[lc] = SX[xc0 + 16u * lc][k];                                      \
            [unroll]                                                                 \
            for (uint ar = 0; ar < 4u; ++ar) {                                       \
                [unroll]                                                             \
                for (uint ac = 0; ac < 4u; ++ac)                                     \
                    acc[ar][ac] += wr[ar] * xc[ac];                                  \
            }                                                                        \
        }                                                                            \
    }

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    const uint tx = tid & 15u;
    const uint ty = tid >> 4;
    const uint row0 = gid.x * TILE;
    const uint col0 = gid.y * TILE;

    float acc[4][4];
    [unroll]
    for (uint ai = 0; ai < 4u; ++ai) {
        [unroll]
        for (uint aj = 0; aj < 4u; ++aj)
            acc[ai][aj] = 0.0f;
    }

    // Hoisted lane indices (same as the shipping f32x shader, acd66b1).
    const uint wr0 = ty * 4u;
    const uint xc0 = tx;

    if (k_dim == 0u)
        return;

    // Prologue: tile 0 -> stage 0.
    LOAD_TILE(0u, sW0, sX0)
    GroupMemoryBarrierWithGroupSync();

    // Tile pairs. k_dim % 64 == 0 (multiple of 256), so k0+32 is always a
    // valid tile inside the loop; k0+64 is guarded for the final pair.
    for (uint k0 = 0u; k0 < k_dim; k0 += 64u) {
        LOAD_TILE(k0 + 32u, sW1, sX1)
        COMPUTE_TILE(sW0, sX0)
        GroupMemoryBarrierWithGroupSync();
        if (k0 + 64u < k_dim)
            LOAD_TILE(k0 + 64u, sW0, sX0)
        COMPUTE_TILE(sW1, sX1)
        GroupMemoryBarrierWithGroupSync();
    }

    [unroll]
    for (uint sr = 0; sr < 4u; ++sr) {
        [unroll]
        for (uint sc = 0; sc < 4u; ++sc) {
            const uint row = row0 + ty * 4u + sr;
            const uint col = col0 + tx + 16u * sc; // matches the interleaved read
            if (row < n && col < ncols)
                Y[col * y_stride + row] = acc[sr][sc];
        }
    }
}
