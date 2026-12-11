// extern "C" gate+up fused Q4_K x F32 GEMM with the SwiGLU epilogue (R8/F1, A5).
// EPILOGUE REGIMES (A5): this shader and the unfused swiglu elem kernel
// both compile -FastMath in compile-gpugemv-fxc.ps1, so the native
// exp()/division below lowers exactly as the current epilogue does in
// the GEMM regime. The MMV sibling (compiled /Od) cannot say that and
// uses an explicit exp2/rcp epilogue instead; both arms are bit-
// compared against the unfused path at console gate G1.
// Tiled like ggml_d3d12_gemm_q4_k_f32x.hlsl (64x64 groups, K_TILE=32, same
// LDS layout and K order), but the sX tile is loaded once per k-tile and
// consumed by both the gate accumulator (W, t0) and the up accumulator
// (W2, t1). The thread owning a (row, col) output holds both accumulators,
// so the epilogue is silu(gate)*up in-register -- the exact expression of
// ggml_d3d12_swiglu_f32.hlsl:47. Compile WITH FastMath like both parents
// (gemm_q4_k_f32x and swiglu in compile-gpugemv-fxc.ps1).
// Constants and dispatch geometry identical to gemm_q4_k_f32x.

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
ByteAddressBuffer W2 : register(t1);
RWByteAddressBuffer X : register(u1);
RWStructuredBuffer<float> Y : register(u0);

#define TILE 64u
#define K_TILE 32u
#define LDS_STRIDE 33u

groupshared float sW[TILE][LDS_STRIDE];
groupshared float sX[TILE][LDS_STRIDE];

int sb8(uint v, uint shift) {
    int x = int((v >> shift) & 0xffu);
    return x >= 128 ? x - 256 : x;
}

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

    float accG[4][4];
    float accU[4][4];
    [unroll]
    for (uint ai = 0; ai < 4u; ++ai) {
        [unroll]
        for (uint aj = 0; aj < 4u; ++aj) {
            accG[ai][aj] = 0.0f;
            accU[ai][aj] = 0.0f;
        }
    }

    for (uint k0 = 0u; k0 < k_dim; k0 += K_TILE) {
        const uint blk = k0 >> 8;
        const uint sub = (k0 & 255u) >> 5;
        const uint chunk = sub >> 1;
        const uint high = sub & 1u;
        const uint row_l = tid >> 2;
        const uint qi = tid & 3u;
        const uint klocal = qi * 8u;
        const uint wr0 = ty * 4u;
        const uint xc0 = tx;

        // --- X tile (shared by gate and up) --------------------------------
        {
            const uint col = min(col0 + row_l, ncols - 1u);
            const uint xb = col * x_stride + (k0 + klocal) * 4u;
            [unroll]
            for (uint i = 0u; i < 8u; ++i)
                sX[row_l][klocal + i] = asfloat(X.Load(xb + i * 4u));
        }

        // --- gate W tile -> accG -------------------------------------------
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
            const uint qs_off = 16u + chunk * 32u + qi * 8u;
            const uint q0 = W.Load(bb + qs_off);
            const uint q1 = W.Load(bb + qs_off + 4u);
            [unroll]
            for (uint i = 0u; i < 8u; ++i) {
                const uint wd = i < 4u ? q0 : q1;
                const uint nib = (wd >> ((i & 3u) * 8u + (high ? 4u : 0u))) & 0xFu;
                sW[row_l][klocal + i] = d1 * (float)nib - m1;
            }
        }
        GroupMemoryBarrierWithGroupSync();
        [unroll]
        for (uint k = 0u; k < K_TILE; ++k) {
            float wr[4];
            float xc[4];
            [unroll]
            for (uint lr = 0; lr < 4u; ++lr)
                wr[lr] = sW[wr0 + lr][k];
            [unroll]
            for (uint lc = 0; lc < 4u; ++lc)
                xc[lc] = sX[xc0 + 16u * lc][k];
            [unroll]
            for (uint ar = 0; ar < 4u; ++ar)
                for (uint ac = 0; ac < 4u; ++ac)
                    accG[ar][ac] += wr[ar] * xc[ac];
        }
        GroupMemoryBarrierWithGroupSync();

        // --- up W tile -> accU (same sX) -----------------------------------
        {
            const uint row = min(row0 + row_l, n - 1u);
            const uint bb = row * w_row_bytes + blk * 144u;
            const uint4 hdr = W2.Load4(bb);
            const float d = f16tof32(hdr.x & 0xffffu);
            const float dmin = f16tof32(hdr.x >> 16);
            uint sc, m;
            get_scale_min_k4_sub(sub, hdr, sc, m);
            const float d1 = d * (float)sc;
            const float m1 = dmin * (float)m;
            const uint qs_off = 16u + chunk * 32u + qi * 8u;
            const uint q0 = W2.Load(bb + qs_off);
            const uint q1 = W2.Load(bb + qs_off + 4u);
            [unroll]
            for (uint i = 0u; i < 8u; ++i) {
                const uint wd = i < 4u ? q0 : q1;
                const uint nib = (wd >> ((i & 3u) * 8u + (high ? 4u : 0u))) & 0xFu;
                sW[row_l][klocal + i] = d1 * (float)nib - m1;
            }
        }
        GroupMemoryBarrierWithGroupSync();
        [unroll]
        for (uint k = 0u; k < K_TILE; ++k) {
            float wr[4];
            float xc[4];
            [unroll]
            for (uint lr = 0; lr < 4u; ++lr)
                wr[lr] = sW[wr0 + lr][k];
            [unroll]
            for (uint lc = 0; lc < 4u; ++lc)
                xc[lc] = sX[xc0 + 16u * lc][k];
            [unroll]
            for (uint ar = 0; ar < 4u; ++ar)
                for (uint ac = 0; ac < 4u; ++ac)
                    accU[ar][ac] += wr[ar] * xc[ac];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    [unroll]
    for (uint sr = 0; sr < 4u; ++sr) {
        [unroll]
        for (uint sc = 0; sc < 4u; ++sc) {
            const uint row = row0 + ty * 4u + sr;
            const uint col = col0 + tx + 16u * sc;
            if (row < n && col < ncols) {
                const float g = accG[sr][sc];
                Y[col * y_stride + row] = (g / (1.0f + exp(-g))) * accU[sr][sc];
            }
        }
    }
}
