// F32 broadcast over the leading dimension, one thread per element:
//   BCAST_MODE 0 (GGML_OP_MUL): y[i] = a[i] * b[i % C]   (a [C,N] x weight [C])
//   BCAST_MODE 1 (GGML_OP_ADD): y[i] = a[i] + b[i % C]   (same shape, the bias
//                                                          of the LayerNorm pair)
// a is contiguous [C, N]; b is [C] (ne[1] == 1). Compile twice with
// -D BCAST_MODE=0/1 so the mode is a compile-time constant: fxc /Od on GCN2
// read the runtime mode field as `rows` (the selftest measured a+b for mode=0
// and then a blend with m=rows), so a root-constant branch is not reliable.
// Root constants b0: c[0] = C, c[1] = N, c[2] = 0, c[3] = 0.
// Dispatch(ceil(C*N/256), 1, 1). No ByteAddressBuffer, no barriers.

#ifndef NUM_THREADS
#define NUM_THREADS 256
#endif

#ifndef BCAST_MODE
#define BCAST_MODE 0
#endif

cbuffer Params : register(b0) {
    uint width;
    uint rows;
    uint pad0;
    uint pad1;
};

StructuredBuffer<float> A : register(t0);
StructuredBuffer<float> B : register(t1);
RWStructuredBuffer<float> Y : register(u0);

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint i : SV_DispatchThreadID) {
    if (i >= width * rows)
        return;
    const float a = A[i];
    const float b = B[i % width];
#if BCAST_MODE == 0
    Y[i] = a * b;
#else
    Y[i] = a + b;
#endif
}
