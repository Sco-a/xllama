// Greedy argmax reduction over lm_head partials written by
// ggml_d3d12_mmv_q6_k_f32x_lmhead.hlsl: one {value-bits, row} pair per
// MMV group. Same first-maximum semantics as ggml_d3d12_argmax_f32.hlsl
// (strict >, ties keep the lower index, NaN never wins -- a NaN partial
// value fails every > comparison), so the token chosen here is the one
// the full-logits scan would choose over the same stored logits.
//
// b0: c[0]=n (number of partials). Dispatch(1,1,1). Y (u0) gets the id.

cbuffer Params : register(b0) {
    uint n;
    uint pad0;
    uint pad1;
    uint pad2;
};

StructuredBuffer<uint2> X : register(t0);
RWStructuredBuffer<uint> Y : register(u0);

#define NTHREADS 256

groupshared float gv[NTHREADS];
groupshared uint gi[NTHREADS];

[numthreads(NTHREADS, 1, 1)]
void CSMain(uint tid : SV_GroupIndex) {
    float best = -1.0e38f;
    uint bi = 0;
    [loop]
    for (uint i = tid; i < n; i += NTHREADS) {
        const uint2 p = X[i];
        const float v = asfloat(p.x);
        if (v > best) {
            best = v;
            bi = p.y;
        }
    }
    gv[tid] = best;
    gi[tid] = bi;
    GroupMemoryBarrierWithGroupSync();

    [unroll]
    for (uint s = NTHREADS / 2u; s > 0u; s >>= 1) {
        if (tid < s) {
            const float v2 = gv[tid + s];
            const uint i2 = gi[tid + s];
            const float v1 = gv[tid];
            const uint i1 = gi[tid];
            if (v2 > v1 || (v2 == v1 && i2 < i1)) {
                gv[tid] = v2;
                gi[tid] = i2;
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (tid == 0u)
        Y[0] = gi[0];
}
