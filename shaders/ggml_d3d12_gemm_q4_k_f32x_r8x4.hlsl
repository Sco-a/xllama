// Register-blocked variant (8 rows x 4 cols per thread) of
// ggml_d3d12_gemm_q4_k_f32x.hlsl: one group covers 128 rows x 64 columns
// with 256 threads (tx = tid%16, ty = tid/16), each thread owning an 8x4
// output sub-tile (acc[8][4]). The activation is read directly as F32
// from X (u1, host-visible); c[4]=x_stride is BYTES (k_dim*4).
//
// Selection (host gate in submit_ops): knob d3d12-gemm-r8x4.txt +
// Q4_K F32X + fx_cols==64 + Ministral shapes only (n,k in {3072,9216},
// n%128==0). Everything else keeps the shipping 64x64 kernel.
//
// Root constants b0 (8 dwords), identical to the shipping kernel:
//   c[0]=n (rows of W), c[1]=k_dim (multiple of 256), c[2]=ncols,
//   c[3]=w_row_bytes, c[4]=x_stride (BYTES, K*4), c[5]=y_stride (floats),
//   c[6]=nchunk=k_dim/256, c[7]=0.
// Dispatch(ceil(n/128), ceil(ncols/64), 1) for this kernel only.
//
// LDS accounting (ALL groupshared here; no auxiliary arrays):
//   sW: 128 rows x 33 stride x 4 B = 16,896 B
//   sX:  64 cols x 33 stride x 4 B =  8,448 B
//   TOTAL = 25,344 B (cs_5_1 limit 32,768 B; slack 7,424 B = 22.7%)
// vs shipping 16,896 B (slack 15,872 B). At 64 KB LDS/CU (assumption of
// the shipping header): 2 WG/CU x 256 thr = 512 resident threads /
// 8 wave64s per CU, vs shipping 3 WG/CU x 256 = 768 threads / 12 waves.
//
// Per k per thread: 12 LDS loads (8 sW + 4 sX) for 32 FMA = 0.375
// LDS/FMA, vs shipping 8 loads / 16 FMA = 0.5 (25% fewer LDS loads).
// Barriers stay 2 per K tile; FMA per tile per thread doubles
// (512 -> 1024), so barrier cost per FMA halves. VGPR estimate:
// acc 32 + wr/xc fragments 12 + addressing/loader temps = ~60-68,
// vs shipping ~44-52 (acc 16 + fragments 8). VGPR count is NOT known
// locally (no compile in this patch series); if the CI DXIL disasm
// shows spills to local memory or a VGPR count that caps residency
// at 1 WG/CU, the selftest gatekeeper is expected to kill this arm.
//
// Bit-exactness by construction: each output is accumulated by one
// thread, in registers, k ascending (K tiles in order, k ascending
// inside the tile) -- the identical FMA sequence as the shipping
// kernel. Dequantization arithmetic is copied expression-for-expression
// from the shipping loader (only the thread->element map widens):
// d1*(float)nib - m1 with the same constant-shift unpack. Same FXC
// flags (-FastMath => /O2 /Gfp) as the shipping f32x GEMM. No split-K,
// no reassociation, no FP16 anywhere.
//
// K_TILE=32 with LDS stride 33 (coprime with the 32 LDS banks), same
// q4_K sub-block indexing as shipping: sub = (k0 % 256)/32 (0..7),
// chunk = sub>>1, quarter base 0 for even sub, 2 for odd sub; the
// scale index is exactly `sub`.
// Bank conflicts in the compute loop, per instruction: sW reads hit
// 4 distinct row banks broadcast across the 16 tx lanes; sX reads
// (interleaved cols tx + 16*lc, as shipping) hit 16 distinct banks.
// Identical pattern to the shipping kernel.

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

#define TILE_ROWS 128u
#define TILE_COLS 64u
#define K_TILE 32u
#define LDS_STRIDE 33u

groupshared float sW[TILE_ROWS][LDS_STRIDE];
groupshared float sX[TILE_COLS][LDS_STRIDE];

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
    const uint row0 = gid.x * TILE_ROWS;
    const uint col0 = gid.y * TILE_COLS;

    float acc[8][4];
    [unroll]
    for (uint ai = 0; ai < 8u; ++ai) {
        [unroll]
        for (uint aj = 0; aj < 4u; ++aj)
            acc[ai][aj] = 0.0f;
    }

    for (uint k0 = 0u; k0 < k_dim; k0 += K_TILE) {
        const uint blk = k0 >> 8;                 // k0 / 256
        const uint sub = (k0 & 255u) >> 5;        // (k0 % 256) / 32, 0..7 = scale index
        const uint chunk = sub >> 1;              // 64-element chunk, 0..3
        const uint high = sub & 1u;               // low or high nibble half

        // --- W tile: 128 rows x 32 k over 256 threads: 2 threads per row,
        // 16 k-values each (klocal 0..15 or 16..31 of this sub-block half).
        {
            const uint row_l = tid >> 1;          // 128 rows
            const uint qi = tid & 1u;             // 16 k-values per thread
            const uint klocal = qi * 16u;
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
            // sub indexes one 32-element half: bytes qi*16..qi*16+15 of chunk.
            const uint qs_off = 16u + chunk * 32u + klocal;
            const uint q0 = W.Load(bb + qs_off);
            const uint q1 = W.Load(bb + qs_off + 4u);
            const uint q2 = W.Load(bb + qs_off + 8u);
            const uint q3 = W.Load(bb + qs_off + 12u);
            [unroll]
            for (uint i = 0u; i < 16u; ++i) {
                const uint wd = i < 4u ? q0 : i < 8u ? q1 : i < 12u ? q2 : q3;
                const uint nib = (wd >> ((i & 3u) * 8u + (high ? 4u : 0u))) & 0xFu;
                sW[row_l][klocal + i] = d1 * (float)nib - m1;
            }
        }

        // --- X tile: 8 raw F32 activations (identical map to shipping) ----
        {
            const uint row_l = tid >> 2;          // 64 columns, 4 threads each
            const uint qi = tid & 3u;             // 8 k-values per thread
            const uint klocal = qi * 8u;
            const uint col = min(col0 + row_l, ncols - 1u);
            // k0 already contains sub*32, so do NOT add sub*32 again here.
            const uint xb = col * x_stride + (k0 + klocal) * 4u;
            [unroll]
            for (uint i = 0u; i < 8u; ++i)
                sX[row_l][klocal + i] = asfloat(X.Load(xb + i * 4u));
        }

        GroupMemoryBarrierWithGroupSync();

        // The lane's eight rows/four columns are fixed for the whole K
        // loop. Columns are interleaved (tx + 16*lc) instead of contiguous
        // (tx*4 + lc): with LDS stride 33 the interleaved form maps the
        // threads of a wavefront onto distinct banks (see header).
        const uint wr0 = ty * 8u;
        const uint xc0 = tx;
        [unroll]
        for (uint k = 0u; k < K_TILE; ++k) {
            float wr[8];
            float xc[4];
            [unroll]
            for (uint lr = 0; lr < 8u; ++lr)
                wr[lr] = sW[wr0 + lr][k];
            [unroll]
            for (uint lc = 0; lc < 4u; ++lc)
                xc[lc] = sX[xc0 + 16u * lc][k];
            [unroll]
            for (uint ar = 0; ar < 8u; ++ar) {
                [unroll]
                for (uint ac = 0; ac < 4u; ++ac)
                    acc[ar][ac] += wr[ar] * xc[ac];
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    [unroll]
    for (uint sr = 0; sr < 8u; ++sr) {
        [unroll]
        for (uint sc = 0; sc < 4u; ++sc) {
            const uint row = row0 + ty * 8u + sr;
            const uint col = col0 + tx + 16u * sc; // matches the interleaved read
            if (row < n && col < ncols)
                Y[col * y_stride + row] = acc[sr][sc];
        }
    }
}
