// Narrow tiled Q8_0 x F32 GEMM (8/16 columns) with a 4x4 micro-tile per
// thread for SmolVLM prefill and speculative verify. 34 B block: half d +
// int8 qs[32], one block per K_TILE.
//
// b0: c[0]=n, c[1]=k_dim (multiple of 32), c[2]=ncols, c[3]=w_row_bytes,
//     c[4]=x_stride (bytes), c[5]=y_stride (floats), c[6]=unused, c[7]=0.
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
#define ROW_GROUPS (NUM_THREADS / 4u)
#define RPASS (64u / ROW_GROUPS)

cbuffer Params : register(b0) {
    uint n;
    uint k_dim;
    uint ncols;
    uint w_row_bytes;
    uint x_stride;
    uint y_stride;
    uint pad6;
    uint pad7;
};

ByteAddressBuffer W : register(t0);
RWByteAddressBuffer X : register(u1);
RWStructuredBuffer<float> Y : register(u0);

#define TILE 64u
#define K_TILE 32u
#define LDS_STRIDE 33u

groupshared float sW[TILE][LDS_STRIDE];
groupshared float sX[COLS_TILE][LDS_STRIDE];

uint ld16u(uint a) {
    return (W.Load(a & ~3u) >> ((a & 2u) * 8u)) & 0xffffu;
}

uint ld32u(uint a) {
    const uint lo = W.Load(a & ~3u);
    const uint hi = W.Load((a & ~3u) + 4u);
    const uint sh = (a & 3u) * 8u;
    const uint mask = 0u - (uint)(sh != 0u);
    return (lo >> sh) | ((hi << ((32u - sh) & 31u)) & mask);
}

int sb8(uint v, uint shift) {
    const int x = int((v >> shift) & 0xffu);
    return x >= 128 ? x - 256 : x;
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

    const uint row_l = tid >> 2;
    const uint qi = tid & 3u;
    const uint klocal = qi * 8u;
    const uint xcol = tid >> 2;
    const uint xk = (tid & 3u) * 8u;

    for (uint k0 = 0u; k0 < k_dim; k0 += K_TILE) {
        const uint blk = k0 >> 5;

        [unroll]
        for (uint rp = 0u; rp < RPASS; ++rp) {
            const uint rl = row_l + rp * ROW_GROUPS;
            const uint row = min(row0 + rl, n - 1u);
            const uint bb = row * w_row_bytes + blk * 34u;
            const float d = f16tof32(ld16u(bb));
            const uint q0 = ld32u(bb + 2u + klocal);
            const uint q1 = ld32u(bb + 6u + klocal);
            [unroll]
            for (uint i = 0u; i < 8u; ++i) {
                const uint wd = i < 4u ? q0 : q1;
                sW[rl][klocal + i] = d * (float)sb8(wd, (i & 3u) * 8u);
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
