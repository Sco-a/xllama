// F32 SOFT_MAX, one group per (head, token) row. Mirrors ggml's CPU softmax:
// y[p] = exp(x[p]*scale + mask[p]) / sum_j exp(x[j]*scale + mask[j]).
//
// Root constants b0 (8 dwords):
//   c[0]=n_kv (<= 2048), c[1]=n_head, c[2]=n_tokens, c[3]=asuint(scale),
//   c[4]=has_mask, c[5]=mask_stride (elements between mask tokens),
//   c[6]=x_stride (elements between rows; n_kv when contiguous), c[7]=0.
// Dispatch(1, n_head*n_tokens, 1), 128 threads. gid.y is the row index in the
// contiguous [n_kv, n_head, n_tokens] layout: row = head + n_head*token, so
// token = row / n_head. The host rejects n_kv>2048, bias/sinks,
// non-F32/non-contiguous tensors and non-F32 masks.

#ifndef NUM_THREADS
#define NUM_THREADS 128
#endif

#define MAX_KV 2048u

cbuffer Params : register(b0) {
    uint n_kv;
    uint n_head;
    uint n_tokens;
    uint scale_bits;
    uint has_mask;
    uint mask_stride;
    uint x_stride;
    uint pad0;
};

StructuredBuffer<float> X : register(t0);
StructuredBuffer<float> M : register(t1);
RWStructuredBuffer<float> Y : register(u0);

groupshared float s[MAX_KV];
groupshared float s_max;
groupshared float s_sum;

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    const uint row = gid.y;
    const uint token = row / n_head;
    const float scale = asfloat(scale_bits);
    const uint xb = row * x_stride;

    for (uint p = tid; p < n_kv; p += NUM_THREADS) {
        float v = X[xb + p] * scale;
        if (has_mask != 0u)
            v += M[token * mask_stride + p];
        s[p] = v;
    }
    GroupMemoryBarrierWithGroupSync();

    if (tid == 0) {
        float mx = s[0];
        [loop]
        for (uint p = 1u; p < n_kv; ++p)
            mx = max(mx, s[p]);
        s_max = mx;
    }
    GroupMemoryBarrierWithGroupSync();

    const float mx = s_max;
    for (uint p = tid; p < n_kv; p += NUM_THREADS)
        s[p] = exp(s[p] - mx);
    GroupMemoryBarrierWithGroupSync();

    if (tid == 0) {
        float sum = 0.0f;
        [loop]
        for (uint p = 0u; p < n_kv; ++p)
            sum += s[p];
        s_sum = sum;
    }
    GroupMemoryBarrierWithGroupSync();

    const float inv = 1.0f / s_sum;
    for (uint p = tid; p < n_kv; p += NUM_THREADS)
        Y[xb + p] = s[p] * inv;
}
