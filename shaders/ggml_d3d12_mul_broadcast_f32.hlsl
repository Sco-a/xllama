// F32 broadcast over the leading dimension, one thread per element:
//   BCAST_MODE 0 (GGML_OP_MUL): y[i] = a[i] * b[i % C]   (a [C,N] x weight [C])
//   BCAST_MODE 1 (GGML_OP_ADD): y[i] = a[i] + b[i % C]   (same shape, the bias
//                                                          of the LayerNorm pair)
// a is contiguous [C, N]; b is [C] (ne[1] == 1). Compile twice with
// -D BCAST_MODE=0/1 so the operation is a compile-time constant.
//
// fxc /Od on GCN2 does not map the first two cbuffer dwords to the declared
// width/rows fields consistently (the selftest measured width=rows). Pack both
// into one 32-bit root constant, 16 bits each, so the shader only reads dword 0:
//   c[0] = C | (N << 16), c[1..3] = 0.
// Dispatch(ceil(C*N/256), 1, 1). No ByteAddressBuffer, no barriers.

#ifndef NUM_THREADS
#define NUM_THREADS 256
#endif

#ifndef BCAST_MODE
#define BCAST_MODE 0
#endif

cbuffer Params : register(b0) {
    uint packed;
    uint pad0;
    uint pad1;
    uint pad2;
};

StructuredBuffer<float> A : register(t0);
StructuredBuffer<float> B : register(t1);
RWStructuredBuffer<float> Y : register(u0);

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint i : SV_DispatchThreadID) {
    const uint width = packed & 0xffffu;
    const uint rows = packed >> 16;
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
