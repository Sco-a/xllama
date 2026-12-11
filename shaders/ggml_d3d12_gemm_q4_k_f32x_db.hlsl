// Double-buffered Q4_K x F32 GEMM for prefill (R2/H2), 48-row tile variant
// replacing 0003 wholesale. Two LDS stages; next K tile loads into the idle
// stage while the current computes (1 barrier per tile instead of 2). Root
// constants, dequant math (constant shifts) and k-ascending accumulation
// are identical to ggml_d3d12_gemm_q4_k_f32x.hlsl -> bit-identical results
// by construction (A8 proves it on the selftest). Selected only by
// d3d12-gemm-db.txt (raw F32X PSO idx 6, 64-column tile only); knob absent
// or blob absent = shipping kernel. -FastMath (/O2 /Gfp + FXC_O2_SAFE=1),
// same level as the sibling f32x GEMM in compile-gpugemv-fxc.ps1.
//
// LDS accounting (ALL groupshared declarations in this file; no others):
//   sW0/sW1: 2 stages x 48 rows x 33 stride x 4 B = 12,672 B
//   sX0/sX1: 2 stages x 64 cols x 33 stride x 4 B = 16,896 B
//   TOTAL = 29,568 B  (cs_5_1 limit 32,768 B; slack 3,200 B = 9.8%)
// For contrast: the 0003/Q11 shape (64-row tile, 2 stages) is
// 2 x (8,448 + 8,448) x 2 = 33,792 B and FXC refused it with X4586 in CI.
// Occupancy at 64 KB LDS/CU: 2 WG/CU here vs 3 WG/CU shipping (16,896 B).
// Sub-tile is 3 rows x 4 cols (acc[3][4]): 7 LDS loads per 12 FMA per k
// (0.583 LDS/FMA vs 0.5 shipping) -- the price of fitting; the selftest
// gate in the patch header decides if the barrier saving pays it back.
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
#define ROWS_TILE 48u
#define K_TILE 32u
#define LDS_STRIDE 33u

groupshared float sW0[ROWS_TILE][LDS_STRIDE];
groupshared float sX0[TILE][LDS_STRIDE];
groupshared float sW1[ROWS_TILE][LDS_STRIDE];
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
        if (row_l_##SW < ROWS_TILE) {                                                                            \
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
            float wr[3];                                                             \
            float xc[4];                                                             \
            [unroll]                                                                 \
            for (uint lr = 0; lr < 3u; ++lr)                                         \
                wr[lr] = SW[wr0 + lr][k];                                            \
            [unroll]                                                                 \
            for (uint lc = 0; lc < 4u; ++lc)                                         \
                xc[lc] = SX[xc0 + 16u * lc][k];                                      \
            [unroll]                                                                 \
            for (uint ar = 0; ar < 3u; ++ar) {                                       \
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
    const uint row0 = gid.x * ROWS_TILE;
    const uint col0 = gid.y * TILE;

    float acc[3][4];
    [unroll]
    for (uint ai = 0; ai < 3u; ++ai) {
        [unroll]
        for (uint aj = 0; aj < 4u; ++aj)
            acc[ai][aj] = 0.0f;
    }

    // Hoisted lane indices (same as the shipping f32x shader, acd66b1).
    const uint wr0 = ty * 3u;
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
    for (uint sr = 0; sr < 3u; ++sr) {
        [unroll]
        for (uint sc = 0; sc < 4u; ++sc) {
            const uint row = row0 + ty * 3u + sr;
            const uint col = col0 + tx + 16u * sc; // matches the interleaved read
            if (row < n && col < ncols)
                Y[col * y_stride + row] = acc[sr][sc];
        }
    }
}
