// Persistent grid-stride variant of ggml_d3d12_mmv_q4_k_f32x.hlsl (R9).
// t64 only: the host planner (d3d12_mmv_persist_plan) never selects it for
// K >= 4096, where the t128 live kernel already saturates (report r9).
// Root constants: the live c0..c5 are unchanged (c2 = nchunk); pad0 (c6) is
// the tile stride = dispatched groups_x, pad1 (c7) is the tile count
// ceil(n / NUM_ROWS). The host dispatches min(groups_cap, tiles) groups and
// each group loops over tiles gid.x, gid.x + stride, ... until pad1.
//
// BIT-EXACTNESS, by construction, against ggml_d3d12_mmv_q4_k_f32x.hlsl:
// the tile body below is the live kernel verbatim with row0 = gid.x*NUM_ROWS
// replaced by row0 = tile*NUM_ROWS. Hence for every output element:
//   (1) acc is zeroed per tile by the same loop as the live kernel;
//   (2) the chunk walk is identical: blk = ix, ix+IN_FLIGHT, ... ascending,
//       each thread adding its 16 weights of a chunk in the live order
//       (xl[i] then xh[i] for i = 0..7, same get_scale_min_k4_il unpack);
//   (3) reduce_store is the live /Od tree in ggml_d3d12_common.hlsli
//       (halving strides and barriers unchanged), so the intra-tile FADD
//       pairing and order are identical.
// Tiles write disjoint row sets with no atomics and no cross-tile
// accumulation, so which wave computes a tile, and the order in which one
// group visits its tiles, cannot change any output's rounding. Every
// output therefore sees the identical FADD sequence as in the live kernel.
// NOTE: the live kernel does not sum k monotonically in a single thread;
// it is IN_FLIGHT-way chunk-parallel plus a tree reduction. Preserving
// that exact order (not a new monotonic one) is what makes this bit-exact.
// VGPR RISK: the grid-stride loop adds tile/stride state on top of the live
// kernel. If the compiled blob exceeds 128 VGPRs, GCN residency drops from
// 2 waves/SIMD to 1 and the t64 shapes regress despite fewer waves queued.
// No DXIL reflection is available in this environment, so detection is the
// console gatekeeper (packed_gbs on/off on the t64 target shapes; see
// ggml_d3d12.h d3d12_mmv_persist_plan). Compile flags must stay /Od without
// FastMath like the sibling MMV: an /O2 FXC_O2_SAFE build swaps reduce_store
// to the sequential form (ggml_d3d12_common.hlsli) and breaks bit-exactness.

#include "ggml_d3d12_common.hlsli"

#if NUM_THREADS != 64
#error "mmv_q4_k_f32x_persist is t64 only; see d3d12_mmv_persist_plan"
#endif

// Constant shifts only: fxc /O2 miscompiles this unpack when the byte index is
// a variable (2*il+1 was folded to a literal offset).
void get_scale_min_k4_il(uint il, uint4 hdr,
                         out uint sc1, out uint m1,
                         out uint sc2, out uint m2) {
    const uint sc_word = (il & 2u) != 0u
        ? ((hdr.w & 0x0F0F0F0Fu) | ((hdr.y >> 2) & 0x30303030u))
        : (hdr.y & 0x3F3F3F3Fu);
    const uint m_word = (il & 2u) != 0u
        ? (((hdr.w >> 4) & 0x0F0F0F0Fu) | ((hdr.z >> 2) & 0x30303030u))
        : (hdr.z & 0x3F3F3F3Fu);
    const uint sc_pair = (il & 1u) != 0u ? (sc_word >> 16) : sc_word;
    const uint m_pair  = (il & 1u) != 0u ? (m_word  >> 16) : m_word;
    sc1 = sc_pair & 0xFFu;
    sc2 = (sc_pair >> 8) & 0xFFu;
    m1  = m_pair  & 0xFFu;
    m2  = (m_pair  >> 8) & 0xFFu;
}

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    const uint col = gid.y;
    const uint ix = tid >> 4;
    const uint itid = tid & 15u;
    const uint il = itid >> 2;
    const uint ir = itid & 3u;
    const uint qs_byte = 16u + il * 32u + ir * 8u;
    const uint e_lo = il * 64u + ir * 8u;
    const uint e_hi = e_lo + 32u;
    const uint tile_stride = max(pad0, 1u);

    // Grid-stride over row tiles. Uniform per group (depends only on gid.x),
    // so the per-tile GroupMemoryBarrierWithGroupSync cannot diverge (the
    // only sync is intra-group; there is no cross-group sync or spin, hence
    // no residency assumption and no deadlock in D3D12 scheduling order).
    [loop]
    for (uint tile = gid.x; tile < pad1; tile += tile_stride) {
        const uint row0 = tile * NUM_ROWS;
        float acc[NUM_ROWS];
        [unroll]
        for (uint r = 0; r < NUM_ROWS; ++r)
            acc[r] = 0.0;

        for (uint blk = ix; blk < nchunk; blk += IN_FLIGHT) {
            const uint xb = col * x_stride + (blk * 256u + e_lo) * 4u;
            // xb is 32 B aligned (K is a multiple of 256), so the activation is
            // read as four 16 B loads instead of sixteen scalar ones; /Od does not
            // coalesce them for us.
            const uint4 xl4a = X.Load4(xb);
            const uint4 xl4b = X.Load4(xb + 16u);
            const uint4 xh4a = X.Load4(xb + 128u);
            const uint4 xh4b = X.Load4(xb + 144u);
            const float xl[8] = {asfloat(xl4a.x), asfloat(xl4a.y), asfloat(xl4a.z), asfloat(xl4a.w),
                                asfloat(xl4b.x), asfloat(xl4b.y), asfloat(xl4b.z), asfloat(xl4b.w)};
            const float xh[8] = {asfloat(xh4a.x), asfloat(xh4a.y), asfloat(xh4a.z), asfloat(xh4a.w),
                                asfloat(xh4b.x), asfloat(xh4b.y), asfloat(xh4b.z), asfloat(xh4b.w)};

            [unroll]
            for (uint r = 0; r < NUM_ROWS; ++r) {
                const uint row = min(row0 + r, n - 1u);
                const uint bb = row * w_row_bytes + blk * 144u;
                const uint4 hdr = W.Load4(bb);
                const uint2 q = W.Load2(bb + qs_byte);
                const float d = f16tof32(hdr.x & 0xffffu);
                const float dmin = f16tof32(hdr.x >> 16);
                uint sc1, m1, sc2, m2;
                get_scale_min_k4_il(il, hdr, sc1, m1, sc2, m2);
                const float d1 = d * (float)sc1;
                const float m1f = dmin * (float)m1;
                const float d2 = d * (float)sc2;
                const float m2f = dmin * (float)m2;
                [unroll]
                for (uint i = 0u; i < 8u; ++i) {
                    const uint wd = i < 4u ? q.x : q.y;
                    const uint byte = (wd >> ((i & 3u) * 8u)) & 0xffu;
                    acc[r] += (d1 * (float)(byte & 0xFu) - m1f) * xl[i];
                    acc[r] += (d2 * (float)(byte >> 4) - m2f) * xh[i];
                }
            }
        }
        reduce_store(acc, tid, row0, col);
        // Formal LDS reuse barrier: the next tile overwrites red[][]; the
        // last tree step has no trailing barrier before the tid<4 read-out.
        GroupMemoryBarrierWithGroupSync();
    }
}
