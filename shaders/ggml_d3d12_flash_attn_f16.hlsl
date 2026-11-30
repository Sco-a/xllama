// Prefill/decode FLASH_ATTN (r33, generalized for GQA). One group per
// (head, 16-query tile). Q F32 [64,N,n_head] (t1), K/V F16
// [64,n_kv,n_head_kv] (t2/t3), mask F16 [n_kv,N] (t4), out F32
// [64,n_head,N] (u0). kv_head = head / (n_head / n_head_kv) = head*n_head_kv/n_head.
// max_bias=0, softcap=0, no sinks. N=1 decode is allowed (15 of the 16 query
// rows are padded and masked out); n_kv <= 2048.
//
// b0: c[0]=n_kv, c[1]=N, c[2]=n_head, c[3]=n_head_kv, c[4]=dk=64,
//     c[5]=asuint(scale), c[6]=mask_stride, c[7]=0.
// Dispatch(n_head, ceil(N/16), 1). 256 threads: qrow=tid>>4, slot=tid&15.
// F16 is a load format only; QK/softmax/AV stay in F32.

#ifndef NUM_THREADS
#define NUM_THREADS 256
#endif

cbuffer Params : register(b0) {
    uint n_kv;
    uint N;
    uint n_head;
    uint n_head_kv;
    uint dk;
    uint scale_bits;
    uint mask_stride;
    uint pad0;
};

ByteAddressBuffer Q : register(t1);
ByteAddressBuffer K : register(t2);
ByteAddressBuffer V : register(t3);
ByteAddressBuffer Mask : register(t4);
RWStructuredBuffer<float> Y : register(u0);

#define QT 16u
#define DIM 64u
#define KVSTEP 16u

groupshared float qLds[QT][DIM];
groupshared float kTile[DIM][17];
groupshared float vTile[QT][68];
groupshared float p[QT][17];
groupshared float mrow[QT];
groupshared float lrow[QT];
groupshared float alpha[QT];

float ldf16(ByteAddressBuffer B, uint elem) {
    const uint a = elem * 2u;
    const uint w = B.Load(a & ~3u);
    const uint h = (a & 2u) != 0u ? (w >> 16) : (w & 0xffffu);
    return f16tof32(h);
}

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    const uint head = gid.x;
    const uint tile = gid.y;
    const uint kv_head = n_head_kv > 0u ? (head * n_head_kv) / n_head : 0u;
    const float scale = asfloat(scale_bits);
    const uint qrow = tid >> 4;
    const uint slot = tid & 15u;
    const uint token = tile * QT + qrow;

    // Q tile: 16 rows x 64 dims, 4 floats per thread.
    {
        uint d = slot * 4u;
        [unroll]
        for (uint j = 0u; j < 4u; ++j) {
            const uint dim = d + j;
            qLds[qrow][dim] = token < N ? asfloat(Q.Load(((head * N + token) * DIM + dim) * 4u)) : 0.0f;
        }
    }
    if (slot == 0u) {
        mrow[qrow] = -1.0e30f;
        lrow[qrow] = 0.0f;
        alpha[qrow] = 1.0f;
    }
    GroupMemoryBarrierWithGroupSync();

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    // No causal skip in v1: the relative-position test is wrong when
    // n_kv > N (2nd/3rd prefill ubatch). The F16 mask already encodes
    // causality; masked scores become exp(0) in the online softmax.
    for (uint kv0 = 0u; kv0 < n_kv; kv0 += KVSTEP) {
        // K/V tile: 16 kv x 64 dims, 4 values per thread.
        {
            const uint kv = kv0 + (tid >> 4);
            const uint d = (tid & 15u) * 4u;
            const uint kb = (kv_head * n_kv + kv) * DIM;
            [unroll]
            for (uint j = 0u; j < 4u; ++j) {
                const uint dim = d + j;
                const bool valid = kv < n_kv;
                kTile[dim][tid >> 4] = valid ? ldf16(K, kb + dim) : 0.0f;
                vTile[tid >> 4][dim] = valid ? ldf16(V, kb + dim) : 0.0f;
            }
        }
        GroupMemoryBarrierWithGroupSync();

        // QK: one thread owns one (qrow, kv) pair and scans all 64 dims.
        {
            const uint kv = kv0 + slot;
            float s = 0.0f;
            [unroll]
            for (uint d = 0u; d < DIM; ++d)
                s += qLds[qrow][d] * kTile[d][slot];
            float mv = (token < N && kv < n_kv) ? ldf16(Mask, token * mask_stride + kv) : -65504.0f;
            if (isinf(mv))
                mv = -65504.0f;
            p[qrow][slot] = s * scale + mv;
        }
        GroupMemoryBarrierWithGroupSync();

        // Online softmax, one thread per qrow.
        if (slot == 0u) {
            float mx = -1.0e30f;
            [unroll]
            for (uint k = 0u; k < KVSTEP; ++k)
                mx = max(mx, p[qrow][k]);
            const float oldm = mrow[qrow];
            const float newm = max(oldm, mx);
            const float a = exp(oldm - newm);
            float sum = 0.0f;
            [unroll]
            for (uint k = 0u; k < KVSTEP; ++k) {
                const float v = p[qrow][k];
                const float e = v <= -60000.0f ? 0.0f : exp(v - newm);
                p[qrow][k] = e;
                sum += e;
            }
            alpha[qrow] = a;
            mrow[qrow] = newm;
            lrow[qrow] = lrow[qrow] * a + sum;
        }
        GroupMemoryBarrierWithGroupSync();

        // AV: acc[4] stays in registers; 16x4 FMA per tile.
        {
            const uint d = (tid & 15u) * 4u;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            [unroll]
            for (uint k = 0u; k < KVSTEP; ++k) {
                const float w = p[qrow][k];
                a0 += w * vTile[k][d];
                a1 += w * vTile[k][d + 1u];
                a2 += w * vTile[k][d + 2u];
                a3 += w * vTile[k][d + 3u];
            }
            const float a = alpha[qrow];
            acc0 = acc0 * a + a0;
            acc1 = acc1 * a + a1;
            acc2 = acc2 * a + a2;
            acc3 = acc3 * a + a3;
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (token < N) {
        const uint d = (tid & 15u) * 4u;
        const uint out_base = (token * n_head + head) * DIM;
        const float inv = lrow[qrow] > 0.0f ? 1.0f / lrow[qrow] : 0.0f;
        Y[out_base + d] = acc0 * inv;
        Y[out_base + d + 1u] = acc1 * inv;
        Y[out_base + d + 2u] = acc2 * inv;
        Y[out_base + d + 3u] = acc3 * inv;
    }
}
