// F32 broadcast over the leading dimension, one thread per element:
//   mode 0 (GGML_OP_MUL): y[i] = a[i] * b[i % C]   (a [C,N] x weight [C])
//   mode 1 (GGML_OP_ADD): y[i] = a[i] + b[i % C]   (same shape, the bias of
//                                                   the LayerNorm w/b pair)
// a is contiguous [C, N]; b is [C] (ne[1] == 1). The mode is a root constant
// so one blob serves both ops. Same-shape MUL/ADD keep their own kernels.
// Root constants b0: c[0] = C, c[1] = N, c[2] = mode (0 mul, 1 add), c[3] = 0.
// Dispatch(ceil(C*N/256), 1, 1). No ByteAddressBuffer, no barriers.

#ifndef NUM_THREADS
#define NUM_THREADS 256
#endif

cbuffer Params : register(b0) {
    uint width;
    uint rows;
    uint mode;
    uint pad0;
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
    Y[i] = mode == 0u ? a * b : a + b;
}
