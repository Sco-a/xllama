// Tiled Q4_K x F32 GEMM for prefill: reuse each weight block across 64
// activation columns. The activation is read directly as F32 from X (u1,
// host-visible); c[4]=x_stride is BYTES (k_dim*4). No CPU q8_K quantization.
// One group covers 64 rows x 64 columns; 256 threads, tx = tid%16,
// ty = tid/16, each thread owns a 4x4 output sub-tile.
//
// Root constants b0 (8 dwords):
//   c[0]=n (rows of W), c[1]=k_dim (multiple of 256), c[2]=ncols,
//   c[3]=w_row_bytes, c[4]=x_stride (BYTES, K*4), c[5]=y_stride (floats),
//   c[6]=nchunk=k_dim/256, c[7]=0.
// Dispatch(ceil(n/64), ceil(ncols/64), 1).
//
// K_TILE=32. The two 64x36 f32 tiles (18 KiB total) keep three workgroups per
// CU. LDS_STRIDE is a multiple of 4 floats (144 B rows) so both tiles are read
// and written as float4: one 128-bit LDS instruction per 4 k instead of four
// 32-bit ones. A 128-bit LDS access is phased over 8 threads, and within a
// phase the 16 lanes hit distinct banks (columns interleaved by 16), so the
// vector reads are conflict-free.
// q4_K sub-block index is sub = (k0 % 256)/32 (0..7): chunk = sub>>1 (NOT
// sub/4) and the quarter base is 0 for even sub, 2 for odd sub. The scale
// index is exactly `sub`.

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
#define LDS_STRIDE 36u          // floats per row; 144 B keeps float4 alignment
#define LDS_VEC (LDS_STRIDE / 4u) // float4 per row

groupshared float4 sW[TILE][LDS_VEC];
groupshared float4 sX[TILE][LDS_VEC];

int sb8(uint v, uint shift) {
    int x = int((v >> shift) & 0xffu);
    return x >= 128 ? x - 256 : x;
}

// Constant shifts only: fxc /O2 miscompiles this unpack when the byte index is
// a variable.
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

    const uint row_l = tid >> 2; // 64 rows, 4 threads each
    const uint qi = tid & 3u;    // 8 k-values per thread
    const uint wrow = min(row0 + row_l, n - 1u);
    const uint xcol = min(col0 + row_l, ncols - 1u);
    const uint wslot = qi * 2u;  // two float4 per thread per tile

    // Register prefetch of the next K tile is deliberately absent: with
    // ncols >= 64 the extra registers cost more occupancy than the latency
    // they hide (A/B 2026-12-07: +10% at 64 columns, -3% at 512).
    for (uint k0 = 0u; k0 < k_dim; k0 += K_TILE) {
        const uint blk = k0 >> 8;          // k0 / 256
        const uint sub = (k0 & 255u) >> 5; // scale index 0..7
        const uint high = sub & 1u;        // low or high nibble half
        const uint chunk = sub >> 1;       // 64-element chunk

        {
            const uint bb = wrow * w_row_bytes + blk * 144u;
            const uint4 hdr = W.Load4(bb);
            const float d = f16tof32(hdr.x & 0xffffu);
            const float dmin = f16tof32(hdr.x >> 16);
            uint sc, m;
            get_scale_min_k4_sub(sub, hdr, sc, m);
            const float d1 = d * (float)sc;
            const float m1 = dmin * (float)m;
            const uint qs_off = 16u + chunk * 32u + qi * 8u;
            const uint q0 = W.Load(bb + qs_off);
            const uint q1 = W.Load(bb + qs_off + 4u);
            float wv[8];
            [unroll]
            for (uint i = 0u; i < 8u; ++i) {
                const uint wd = i < 4u ? q0 : q1;
                const uint nib = (wd >> ((i & 3u) * 8u + (high ? 4u : 0u))) & 0xFu;
                wv[i] = d1 * (float)nib - m1;
            }
            sW[row_l][wslot] = float4(wv[0], wv[1], wv[2], wv[3]);
            sW[row_l][wslot + 1u] = float4(wv[4], wv[5], wv[6], wv[7]);
        }

        {
            // 16 B aligned (x_stride is K*4 and the offset is a multiple of 8
            // floats).
            const uint xb = xcol * x_stride + (k0 + qi * 8u) * 4u;
            const uint4 xv0 = X.Load4(xb);
            const uint4 xv1 = X.Load4(xb + 16u);
            sX[row_l][wslot] = asfloat(xv0);
            sX[row_l][wslot + 1u] = asfloat(xv1);
        }

        GroupMemoryBarrierWithGroupSync();

        const uint wr0 = ty * 4u;
        const uint xc0 = tx; // columns interleaved by 16 (see header)
        [unroll]
        for (uint kq = 0u; kq < K_TILE / 4u; ++kq) {
            float4 wv[4];
            float4 xv[4];
            [unroll]
            for (uint lr = 0; lr < 4u; ++lr)
                wv[lr] = sW[wr0 + lr][kq];
            [unroll]
            for (uint lc = 0; lc < 4u; ++lc)
                xv[lc] = sX[xc0 + 16u * lc][kq];
            [unroll]
            for (uint ar = 0; ar < 4u; ++ar) {
                [unroll]
                for (uint ac = 0; ac < 4u; ++ac) {
                    acc[ar][ac] += wv[ar].x * xv[ac].x;
                    acc[ar][ac] += wv[ar].y * xv[ac].y;
                    acc[ar][ac] += wv[ar].z * xv[ac].z;
                    acc[ar][ac] += wv[ar].w * xv[ac].w;
                }
            }
        }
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
