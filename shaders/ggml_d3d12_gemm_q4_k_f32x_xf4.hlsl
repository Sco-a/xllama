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
// XF4 variant (knob d3d12-gemm-xf4.txt): B (sW) stays exactly as shipping
// (64x33 scalar, stride 33). X is staged TRANSPOSED-SWIZZLED as float4
// groups along K: sXf[g][phys], g=k/4 (0..7), phys = col ^ swz(g),
// swz(g) = ((g&7)<<3)|(g&7). The compute loop consumes 4 k-steps per
// group: 4 ds_read_b128 (one float4 per owned column) + 16 scalar sW
// reads per 4 steps, vs 32 scalar reads shipping. This is NOT the
// reverted naive float4-along-K stride36 layout (row-major [col][k]
// float4s, padding waste, both operands widened): here only X widens,
// the layout is compact [g][phys] with XOR swizzle, and scalarized
// fallback reads stay conflict-free (proof in patch header).
// Bit-exact: same dequant, same one-thread-per-output, same k-ascending
// FMA sequence; only X's LDS address changes. No exceptions.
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
#define LDS_STRIDE 33u

groupshared float sW[TILE][LDS_STRIDE];
// X: float4 groups along K, swizzled columns. 8 groups x 64 cols x 16 B.
#define XFGROUPS (K_TILE / 4u)
#define XSWZ(g) ((((g) & 7u) << 3u) | ((g) & 7u))
groupshared float4 sXf[XFGROUPS][TILE];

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

    for (uint k0 = 0u; k0 < k_dim; k0 += K_TILE) {
        const uint blk = k0 >> 8;                 // k0 / 256
        const uint sub = (k0 & 255u) >> 5;        // (k0 % 256) / 32, 0..7 = scale index
        const uint chunk = sub >> 1;              // 64-element chunk, 0..3
        const uint high = sub & 1u;               // low or high nibble half
        const uint row_l = tid >> 2;              // 64 rows, 4 threads each
        const uint qi = tid & 3u;                 // 8 k-values per thread
        const uint klocal = qi * 8u;

        // --- W tile: 8 dequantized weights for this row/quarter half --------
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
            // Each qs byte holds LOW nibble of l and HIGH nibble of l+32.
            // sub indexes one 32-element half: bytes qi*8..qi*8+7 of chunk.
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

        // --- X tile: flat assignment, conflict-free component stores -----
        // Linear float index idx over the transposed tile (offset =
        // ((g*64)+phys)*4+comp): consecutive tids write consecutive
        // banks. Decode: g = idx>>8, phys = (idx>>2)&63, comp = idx&3,
        // col = phys ^ swz(g) (XOR is self-inverse), k = g*4+comp.
        {
            [unroll]
            for (uint r = 0u; r < 8u; ++r) {
                const uint idx = tid + r * 256u;
                const uint g = idx >> 8;
                const uint phys = (idx >> 2) & 63u;
                const uint comp = idx & 3u;
                const uint col = min(col0 + (phys ^ XSWZ(g)), ncols - 1u);
                const uint kk = (g << 2) + comp;
                sXf[g][phys][comp] = asfloat(X.Load(col * x_stride + (k0 + kk) * 4u));
            }
        }

        GroupMemoryBarrierWithGroupSync();

        // 4-step chunks: one float4 per owned column (interleaved
        // tx+16*lc ownership as shipping), swizzle inverted per group.
        // Per output the FMA sequence over k is unchanged -> bit-exact.
        const uint wr0 = ty * 4u;
        [unroll]
        for (uint kk = 0u; kk < K_TILE; kk += 4u) {
            const uint g = kk >> 2;
            const uint swz = XSWZ(g);
            const float4 xc0 = sXf[g][tx ^ swz];
            const float4 xc1 = sXf[g][(tx + 16u) ^ swz];
            const float4 xc2 = sXf[g][(tx + 32u) ^ swz];
            const float4 xc3 = sXf[g][(tx + 48u) ^ swz];
            [unroll]
            for (uint step = 0u; step < 4u; ++step) {
                const uint k = kk + step;
                float wr[4];
                [unroll]
                for (uint lr = 0; lr < 4u; ++lr)
                    wr[lr] = sW[wr0 + lr][k];
                const float xc[4] = {xc0[step], xc1[step], xc2[step], xc3[step]};
                [unroll]
                for (uint ar = 0; ar < 4u; ++ar) {
                    [unroll]
                    for (uint ac = 0; ac < 4u; ++ac)
                        acc[ar][ac] += wr[ar] * xc[ac];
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
