// F32 RMSNorm: y[row*n + i] = x[row*n + i] * rsqrt(mean(x[row]^2) + eps).
// One group per row, 128 threads. Root constants b0:
//   c[0] = n (elements per row), c[1] = rows, c[2] = asuint(eps), c[3] = 0.
// Dispatch(ceil(n/128), rows, 1). The reduction is sequential and uses [loop]
// on purpose: fxc /O2 mis-compiles the equivalent tree reduction on GCN2.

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
RWStructuredBuffer<float> Y : register(u0);

groupshared float partial[NUM_THREADS];

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    const uint row = gid.y;
    const uint base = row * n;
    const float eps = asfloat(eps_bits);
    const uint i = gid.x * NUM_THREADS + tid;

    const float x = i < n ? X[base + i] : 0.0f;
    partial[tid] = x * x;
    GroupMemoryBarrierWithGroupSync();

    float sum = 0.0f;
    if (tid == 0) {
        [loop]
        for (uint j = 0; j < NUM_THREADS; ++j)
            sum += partial[j];
        partial[0] = rsqrt(sum / (float)n + eps);
    }
    GroupMemoryBarrierWithGroupSync();

    if (i < n)
        Y[base + i] = x * partial[0];
}
