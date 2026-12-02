// F32 RMSNorm for any row width: y[row*n + i] = x[row*n + i] *
// rsqrt(sum(x[row]^2)/n + eps). One group per row, 128 threads; each thread
// walks i = tid, tid+128, ... twice (sum, then store). Root constants b0:
//   c[0] = n (elements per row, any positive value), c[1] = rows,
//   c[2] = asuint(eps), c[3] = 0.
// Dispatch(1, rows, 1). The reduction is sequential and uses [loop] on
// purpose: fxc /O2 mis-compiles the equivalent tree reduction on GCN2.

#ifndef NUM_THREADS
#define NUM_THREADS 128
#endif

cbuffer Params : register(b0) {
    uint n;
    uint rows;
    uint eps_bits;
    uint pad0;
};

StructuredBuffer<float> X : register(t0);
StructuredBuffer<float> W : register(t1);
RWStructuredBuffer<float> Y : register(u0);

groupshared float partial[NUM_THREADS];

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    const uint row = gid.y;
    const uint base = row * n;
    const float eps = asfloat(eps_bits);

    float sum = 0.0f;
    for (uint i = tid; i < n; i += NUM_THREADS) {
        const float x = X[base + i];
        sum += x * x;
    }
    partial[tid] = sum;
    GroupMemoryBarrierWithGroupSync();

    float total = 0.0f;
    if (tid == 0) {
        [loop]
        for (uint j = 0; j < NUM_THREADS; ++j)
            total += partial[j];
        partial[0] = rsqrt(total / (float)n + eps);
    }
    GroupMemoryBarrierWithGroupSync();

    const float scale = partial[0];
    const bool has_w = pad0 != 0u; // c[3]=1: fused MUL(weight) after the norm
    for (uint i = tid; i < n; i += NUM_THREADS) {
        const float w = has_w ? W[i] : 1.0f;
        Y[base + i] = X[base + i] * scale * w;
    }
}
