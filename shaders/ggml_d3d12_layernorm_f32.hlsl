// F32 LayerNorm (GGML_OP_NORM, eps in b0): y = (x - mean) * rsqrt(var + eps),
// then * w + b when the flags ask for them. One group per row, 128 threads.
// The row is staged in groupshared, so X is read once and Y written once:
// pass 1 sums x and fills srow, pass 2 sums (srow[i] - mean)^2, pass 3 writes.
// That is the two-pass form the CPU uses (sum, then sum of squared
// deviations), not sumsq/n - mean^2.
// Root constants b0: c[0] = n (elements per row), c[1] = rows,
// c[2] = asuint(eps), c[3] = flags (bit0 has w, bit1 has b).
// t0 X, t1 W, t2 B, u0 Y. Bind t1/t2 to any valid SRV even with the flag off:
// fxc flattens the uniform branches and may issue the load anyway.
// Dispatch(1, rows, 1). The reductions are sequential and use [loop] on
// purpose: fxc /O2 mis-compiles the equivalent tree reduction on GCN2.

#ifndef NUM_THREADS
#define NUM_THREADS 128
#endif

// n must not exceed this, because the whole row lives in groupshared. The
// backend gate rejects bigger rows and leaves the node on the CPU. 768
// (SmolVLM) and 1152 (LFM2.5-VL) fit; 2048 floats is 8 KiB of LDS and keeps
// eight groups per CU.
#ifndef LN_MAX_N
#define LN_MAX_N 2048
#endif

cbuffer Params : register(b0) {
    uint n;
    uint rows;
    uint eps_bits;
    uint flags;
};

StructuredBuffer<float> X : register(t0);
StructuredBuffer<float> W : register(t1);
StructuredBuffer<float> B : register(t2);
RWStructuredBuffer<float> Y : register(u0);

groupshared float srow[LN_MAX_N];
groupshared float partial[NUM_THREADS];
groupshared float s_mean;
groupshared float s_inv;

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    const uint row = gid.y;
    const uint base = row * n;
    const float eps = asfloat(eps_bits);
    const bool with_w = (flags & 1u) != 0u;
    const bool with_b = (flags & 2u) != 0u;

    float sum = 0.0f;
    for (uint i = tid; i < n; i += NUM_THREADS) {
        const float x = X[base + i];
        srow[i] = x;
        sum += x;
    }
    partial[tid] = sum;
    GroupMemoryBarrierWithGroupSync();

    if (tid == 0) {
        float total = 0.0f;
        [loop]
        for (uint j = 0; j < NUM_THREADS; ++j)
            total += partial[j];
        s_mean = total / (float)n;
    }
    GroupMemoryBarrierWithGroupSync();

    const float mean = s_mean;
    float acc = 0.0f;
    for (uint i = tid; i < n; i += NUM_THREADS) {
        const float d = srow[i] - mean;
        acc += d * d;
    }
    partial[tid] = acc;
    GroupMemoryBarrierWithGroupSync();

    if (tid == 0) {
        float total = 0.0f;
        [loop]
        for (uint j = 0; j < NUM_THREADS; ++j)
            total += partial[j];
        s_inv = rsqrt(total / (float)n + eps);
    }
    GroupMemoryBarrierWithGroupSync();

    const float inv = s_inv;
    for (uint i = tid; i < n; i += NUM_THREADS) {
        float y = (srow[i] - mean) * inv;
        if (with_w)
            y *= W[i];
        if (with_b)
            y += B[i];
        Y[base + i] = y;
    }
}
