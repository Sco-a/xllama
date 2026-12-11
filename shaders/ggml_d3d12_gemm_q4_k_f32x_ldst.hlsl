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
// LDST variant (knob d3d12-gemm-ldst.txt, patch 0001): same tile, threads
// and accumulation order as the shipping kernel, but the LDS tiles are
// stored TRANSPOSED as float4[k][row_or_col/4] so the compute phase reads
// one vertical float4 fragment per operand per k (ds_read_b128) instead
// of eight scalar ds_read_b32. Bit-exact by construction: each output is
// still accumulated by one thread over k ascending with identical
// dequantized operands; only the LDS address and the owning thread of
// each column change (contiguous tx*4+lc instead of interleaved
// tx+16*lc). No exceptions.
//
// LDS accounting (ALL groupshared in this file; no auxiliary arrays):
//   sWt: float4[32][16] = 512 float4 x 16 B = 8,192 B
//   sXt: float4[32][16] = 512 float4 x 16 B = 8,192 B
//   TOTAL = 16,384 B (cs_5_1 limit 32,768 B; slack 16,384 B = 50.0%)
// vs shipping 2 x 64x33x4 = 16,896 B. At 64 KB LDS/CU the ldst tile
// admits 4 WG/CU (shipping: 3) iff VGPR/thread <= 64; VGPR estimate is
// shipping +0..4 (same acc[4][4] and fragment registers; float4 fragment
// registers replace the scalar wr[4]/xc[4] arrays one-for-one).
//
// Bank conflicts (32 banks x 4 B, ds_read_b128 phases {0-3,20-23} etc.):
// sWt[k][ty]: a phase holds lanes of ty and ty+1 (a consecutive pair) ->
// banks 4*ty and 4*ty+4 (mod 32), disjoint. sXt[k][tx]: a phase holds
// tx = t..t+7 -> banks (64k + 4*tx) mod 32 = {0,4,...,28}, each bank
// exactly once. Both reads conflict-free with NO padding. The scalar
// component stores in the load phase may 4-way conflict (the 4 threads
// sharing a row_l hit bank row_l); writes are 16,384 B of the 278,528 B
// of LDS traffic per workgroup tile, so this is <2% even at x4 cost.
// The shipping stride-33 note below no longer applies to this file.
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
#define LDS_VEC (TILE / 4u) // float4s per k-slab: 64 rows/cols divided by 4

// Transposed LDS (see header): element (row, k) lives at linear float
// offset k*64 + row, i.e. sWt[k][row>>2] component (row&3). The compute
// phase reads sWt[k][ty] / sXt[k][tx] as one float4 fragment each.
groupshared float4 sWt[K_TILE][LDS_VEC];
groupshared float4 sXt[K_TILE][LDS_VEC];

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
                // Transposed store: component (row_l&3) of float4
                // (klocal+i, row_l>>2). Dynamic component index: each
                // thread's component is loop-invariant (row_l is fixed
                // per thread), so this stays a scalar ds_write_b32.
                sWt[klocal + i][row_l >> 2][row_l & 3u] = d1 * (float)nib - m1;
            }
        }

        // --- X tile: 8 raw F32 activations for this column/quarter half -----
        {
            const uint col = min(col0 + row_l, ncols - 1u);
            // k0 already contains sub*32, so do NOT add sub*32 again here.
            const uint xb = col * x_stride + (k0 + klocal) * 4u;
            [unroll]
            for (uint i = 0u; i < 8u; ++i)
                sXt[klocal + i][row_l >> 2][row_l & 3u] = asfloat(X.Load(xb + i * 4u));
        }

        GroupMemoryBarrierWithGroupSync();

        // One float4 fragment per operand per k (ds_read_b128 when the
        // driver vectorizes the float4 groupshared load): wr covers this
        // thread's 4 rows (ty*4..ty*4+3), xc its 4 contiguous columns
        // (tx*4..tx*4+3). Per output the FMA sequence over k is identical
        // to the shipping kernel -> bit-exact.
        [unroll]
        for (uint k = 0u; k < K_TILE; ++k) {
            const float4 wr = sWt[k][ty];
            const float4 xc = sXt[k][tx];
            [unroll]
            for (uint ar = 0; ar < 4u; ++ar) {
                [unroll]
                for (uint ac = 0; ac < 4u; ++ac)
                    acc[ar][ac] += wr[ar] * xc[ac];
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    [unroll]
    for (uint sr = 0; sr < 4u; ++sr) {
        [unroll]
        for (uint sc = 0; sc < 4u; ++sc) {
            const uint row = row0 + ty * 4u + sr;
            const uint col = col0 + tx * 4u + sc; // matches the contiguous read
            if (row < n && col < ncols)
                Y[col * y_stride + row] = acc[sr][sc];
        }
    }
}
