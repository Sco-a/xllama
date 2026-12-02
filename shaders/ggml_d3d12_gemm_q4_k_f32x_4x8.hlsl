// Tiled Q4_K x F32 GEMM, 4x8 register tile (A/B variant).
//
// Same 64-row x 64-column output block as ggml_d3d12_gemm_q4_k_f32x.hlsl,
// but 128 threads and each thread owns a 4-row x 8-column sub-tile: per K
// step it reads 4 sW + 8 sX floats for 32 FMAs (0.375 LDS/FMA instead of
// 0.5). Half the threads also means half the redundant 16 B header reads.
// The dot order per output is k ascending, identical to the 4x4 kernel.
//
// One group: 64 rows x 64 columns, 128 threads, tx = tid&7 (column group),
// ty = tid>>3 (row group). Dispatch(ceil(n/64), ceil(ncols/64), 1).
//
// b0: c[0]=n, c[1]=k_dim, c[2]=ncols, c[3]=w_row_bytes, c[4]=x_stride (bytes),
//     c[5]=y_stride (floats), c[6]=nchunk=k_dim/256, c[7]=0.

#ifndef NUM_THREADS
#define NUM_THREADS 128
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

groupshared float sW[TILE][LDS_STRIDE];
groupshared float sX[TILE][LDS_STRIDE];

// Constant shifts only: fxc /O2 miscompiles the unpack with a dynamic index.
void get_scale_min_k4_sub(uint sub, uint4 hdr, out uint sc, out uint m) {
    const uint sc_word = (sub & 4u) != 0u
        ? ((hdr.w & 0x0F0F0F0Fu) | ((hdr.y >> 2) & 0x30303030u))
        : (hdr.y & 0x3F3F3F3Fu);
    const uint m_word = (sub & 4u) != 0u
        ? (((hdr.w >> 4) & 0x0F0F0F0Fu) | ((hdr.z >> 2) & 0x30303030u))
        : (hdr.z & 0x3F3F3F3Fu);
    const uint sc16 = (sub & 2u) != 0u ? (sc_word >> 16) : sc_word;
    const uint m16 = (sub & 2u) != 0u ? (m_word >> 16) : m_word;
    sc = ((sub & 1u) != 0u ? (sc16 >> 8) : sc16) & 0xFFu;
    m = ((sub & 1u) != 0u ? (m16 >> 8) : m16) & 0xFFu;
}

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    const uint tx = tid & 7u;  // 8 column groups of 8
    const uint ty = tid >> 3;  // 16 row groups of 4
    const uint row0 = gid.x * TILE;
    const uint col0 = gid.y * TILE;

    float acc[4][8];
    [unroll]
    for (uint ai = 0u; ai < 4u; ++ai) {
        [unroll]
        for (uint aj = 0u; aj < 8u; ++aj)
            acc[ai][aj] = 0.0f;
    }

    // 128 threads cover 64 rows x 32 K: two threads per row, 16 K each.
    const uint row_l = tid >> 1;
    const uint qi = tid & 1u;
    const uint klocal = qi * 16u;

    for (uint k0 = 0u; k0 < k_dim; k0 += K_TILE) {
        const uint blk = k0 >> 8;
        const uint sub = (k0 & 255u) >> 5;
        const uint chunk = sub >> 1;
        const uint high = sub & 1u;

        // --- W: 16 dequantized weights for this row/quarter ---------------
        {
            const uint row = min(row0 + row_l, n - 1u);
            const uint bb = row * w_row_bytes + blk * 144u;
            const uint4 hdr = W.Load4(bb);
            const float d = f16tof32(hdr.x & 0xffffu);
            const float dmin = f16tof32(hdr.x >> 16);
            uint sc, m;
            get_scale_min_k4_sub(sub, hdr, sc, m);
            const float d1 = d * (float)sc;
            const float m1 = dmin * (float)m;
            const uint4 q = W.Load4(bb + 16u + chunk * 32u + qi * 16u);
            [unroll]
            for (uint i = 0u; i < 16u; ++i) {
                const uint wd = i < 4u ? q.x : i < 8u ? q.y : i < 12u ? q.z : q.w;
                const uint nib = (wd >> (((i & 3u) * 8u) + (high ? 4u : 0u))) & 0xFu;
                sW[row_l][klocal + i] = d1 * (float)nib - m1;
            }
        }

        // --- X: 16 raw F32 activations for this column/quarter -------------
        {
            const uint col = min(col0 + row_l, ncols - 1u);
            const uint xb = col * x_stride + (k0 + klocal) * 4u;
            const uint4 a = X.Load4(xb);
            const uint4 b = X.Load4(xb + 16u);
            const uint4 c = X.Load4(xb + 32u);
            const uint4 e = X.Load4(xb + 48u);
            sX[row_l][klocal + 0u] = asfloat(a.x);
            sX[row_l][klocal + 1u] = asfloat(a.y);
            sX[row_l][klocal + 2u] = asfloat(a.z);
            sX[row_l][klocal + 3u] = asfloat(a.w);
            sX[row_l][klocal + 4u] = asfloat(b.x);
            sX[row_l][klocal + 5u] = asfloat(b.y);
            sX[row_l][klocal + 6u] = asfloat(b.z);
            sX[row_l][klocal + 7u] = asfloat(b.w);
            sX[row_l][klocal + 8u] = asfloat(c.x);
            sX[row_l][klocal + 9u] = asfloat(c.y);
            sX[row_l][klocal + 10u] = asfloat(c.z);
            sX[row_l][klocal + 11u] = asfloat(c.w);
            sX[row_l][klocal + 12u] = asfloat(e.x);
            sX[row_l][klocal + 13u] = asfloat(e.y);
            sX[row_l][klocal + 14u] = asfloat(e.z);
            sX[row_l][klocal + 15u] = asfloat(e.w);
        }

        GroupMemoryBarrierWithGroupSync();

        [unroll]
        for (uint k = 0u; k < K_TILE; ++k) {
            float wr[4];
            float xc[8];
            [unroll]
            for (uint lr = 0u; lr < 4u; ++lr)
                wr[lr] = sW[min(ty * 4u + lr, TILE - 1u)][k];
            [unroll]
            for (uint lc = 0u; lc < 8u; ++lc)
                xc[lc] = sX[min(tx * 8u + lc, TILE - 1u)][k];
            [unroll]
            for (uint ar = 0u; ar < 4u; ++ar) {
                [unroll]
                for (uint ac = 0u; ac < 8u; ++ac)
                    acc[ar][ac] += wr[ar] * xc[ac];
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    [unroll]
    for (uint sr = 0u; sr < 4u; ++sr) {
        [unroll]
        for (uint sc = 0u; sc < 8u; ++sc) {
            const uint row = row0 + ty * 4u + sr;
            const uint col = col0 + tx * 8u + sc;
            if (row < n && col < ncols)
                Y[col * y_stride + row] = acc[sr][sc];
        }
    }
}
