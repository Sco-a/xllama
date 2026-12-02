// Narrow tiled Q4_K x F32 GEMM for speculative verify and short prefill.
// 4x4 micro-tile per thread: each thread owns four rows and four columns, so
// every k step costs 8 LDS reads for 16 FMAs (2:1) instead of the previous
// one-column layout (4 sW + 1 sX for 4 FMAs). The 8-column variant uses 32
// threads (2 col groups x 16 row groups); the 16-column variant 64 threads.
//
// b0: c[0]=n, c[1]=k_dim, c[2]=ncols, c[3]=w_row_bytes, c[4]=x_stride (bytes),
//     c[5]=y_stride (floats), c[6]=nchunk=k_dim/256, c[7]=0.
// Dispatch(ceil(n/64), ceil(ncols/COLS_TILE), 1).

#ifndef COLS_TILE
#define COLS_TILE 16
#endif
#if COLS_TILE == 8
#define NUM_THREADS 32
#define TX_GROUPS 2
#elif COLS_TILE == 16
#define NUM_THREADS 64
#define TX_GROUPS 4
#else
#error unsupported COLS_TILE
#endif
#define ROW_GROUPS (NUM_THREADS / 4u) // rows loaded per pass
#define RPASS (64u / ROW_GROUPS)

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
groupshared float sX[COLS_TILE][LDS_STRIDE];

// Constant shifts only: fxc /O2 miscompiles the unpack with a dynamic index.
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

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    const uint tx = tid % TX_GROUPS;
    const uint ty = tid / TX_GROUPS;
    const uint row0 = gid.x * TILE;
    const uint col0 = gid.y * COLS_TILE;

    float acc[4][4];
    [unroll]
    for (uint ai = 0u; ai < 4u; ++ai) {
        [unroll]
        for (uint aj = 0u; aj < 4u; ++aj)
            acc[ai][aj] = 0.0f;
    }

    const uint row_l = tid >> 2;   // ROW_GROUPS rows per pass
    const uint qi = tid & 3u;
    const uint klocal = qi * 8u;
    const uint xcol = tid >> 2;    // one column per four threads
    const uint xk = (tid & 3u) * 8u;

    for (uint k0 = 0u; k0 < k_dim; k0 += K_TILE) {
        const uint blk = k0 >> 8;
        const uint sub = (k0 & 255u) >> 5;
        const uint high = sub & 1u;

        [unroll]
        for (uint rp = 0u; rp < RPASS; ++rp) {
            const uint rl = row_l + rp * ROW_GROUPS;
            const uint row = min(row0 + rl, n - 1u);
            const uint bb = row * w_row_bytes + blk * 144u;
            const uint4 hdr = W.Load4(bb);
            const float d = f16tof32(hdr.x & 0xffffu);
            const float dmin = f16tof32(hdr.x >> 16);
            uint sc, m;
            get_scale_min_k4_sub(sub, hdr, sc, m);
            const float d1 = d * (float)sc;
            const float m1 = dmin * (float)m;
            const uint qs_off = 16u + (sub >> 1) * 32u + klocal;
            const uint q0 = W.Load(bb + qs_off);
            const uint q1 = W.Load(bb + qs_off + 4u);
            [unroll]
            for (uint i = 0u; i < 8u; ++i) {
                const uint wd = i < 4u ? q0 : q1;
                const uint nib = (wd >> ((i & 3u) * 8u + (high ? 4u : 0u))) & 0xFu;
                sW[rl][klocal + i] = d1 * (float)nib - m1;
            }
        }

        {
            const uint col = min(col0 + xcol, ncols - 1u);
            const uint xb = col * x_stride + (k0 + xk) * 4u;
            [unroll]
            for (uint i = 0u; i < 8u; ++i)
                sX[xcol][xk + i] = asfloat(X.Load(xb + i * 4u));
        }

        GroupMemoryBarrierWithGroupSync();

        [unroll]
        for (uint k = 0u; k < K_TILE; ++k) {
            float wr[4];
            float xc[4];
            [unroll]
            for (uint r = 0u; r < 4u; ++r)
                wr[r] = sW[ty * 4u + r][k];
            [unroll]
            for (uint c = 0u; c < 4u; ++c)
                xc[c] = sX[tx * 4u + c][k];
            [unroll]
            for (uint ar = 0u; ar < 4u; ++ar) {
                [unroll]
                for (uint ac = 0u; ac < 4u; ++ac)
                    acc[ar][ac] += wr[ar] * xc[ac];
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    [unroll]
    for (uint sr = 0u; sr < 4u; ++sr) {
        [unroll]
        for (uint sc2 = 0u; sc2 < 4u; ++sc2) {
            const uint row = row0 + ty * 4u + sr;
            const uint col = col0 + tx * 4u + sc2;
            if (row < n && col < ncols)
                Y[col * y_stride + row] = acc[sr][sc2];
        }
    }
}
