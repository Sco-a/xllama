// F32 SWIGLU (fused): y[row*nc + c] = silu(x) * g, with x/g taken from the
// two halves of src0 unless swapped. Matches ggml_vec_swiglu_f32
// (llama.cpp/ggml/src/ggml-cpu/vec.cpp:417) and the pointer selection in
// ggml_compute_forward_swiglu_f32 (ggml-cpu/ops.cpp:3350-3380).
//
// Root constants b0: c[0]=nc, c[1]=rows, c[2]=swapped, c[3..7]=0.
// Dispatch(ceil(nc*rows/64), 1, 1), one thread per output. Host rejects
// src1 != nullptr (split), non-F32 or non-contiguous tensors.

#ifndef NUM_THREADS
#define NUM_THREADS 64
#endif

cbuffer Params : register(b0) {
    uint nc;
    uint rows;
    uint swapped;
    uint pad0;
    uint pad1;
    uint pad2;
    uint pad3;
    uint pad4;
};

StructuredBuffer<float> X : register(t0);
RWStructuredBuffer<float> Y : register(u0);

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint i : SV_DispatchThreadID) {
    const uint total = nc * rows;
    if (i >= total)
        return;
    const uint row = i / nc;
    const uint c = i % nc;
    const uint base = row * 2u * nc;
    const float x = swapped != 0u ? X[base + nc + c] : X[base + c];
    const float g = swapped != 0u ? X[base + c] : X[base + nc + c];
    Y[i] = (x / (1.0f + exp(-x))) * g;
}
