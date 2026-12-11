# Xbox One S performance receipts — Ministral 3B Reasoning 2512 Q4_K_M

Operator-declared measurements taken on the project Xbox One S (Developer
Mode, "Game" designation) during the Pithos fork bring-up, via the LAN API
on the installed `Pithos.Xbox` package. These are session receipts, not
generated `bench/results/` rows; the generated summary in
`docs/benchmarks.md` remains the upstream Series S/X history.

| Measurement                                    | Value               | Method                                         |
| ---------------------------------------------- | ------------------- | ---------------------------------------------- |
| Decode, greedy (temp 0), 256 tok               | 10.5–10.8 tok/s     | `POST /v1/chat/completions`, usage tokens      |
| Decode, temp 0.15 / top-p 0.95, 256 tok        | 10.5–10.7 tok/s     | same, after sparse-penalties patch (0012)      |
| Sampler time, temp 0.15                        | 5.4 → 1.0 ms/token  | `host breakdown` log before/after patch 0012   |
| Prefill, 2102-token prompt (TTFT)              | 71–79 tok/s (~78)   | streamed, first-token time; ubatch 256 default |
| Prefill, 2102-token prompt, ubatch 64 (before) | 71.4 tok/s          | same method                                    |
| GPU streaming read (gpubw, 1024 MB buffer)     | 38.63 GB/s          | `scripts/bench-gpubw.sh`                       |
| D3D12 selftest                                 | GATE=PASS, 68 cases | `bench-d3d12-selftest.sh --device one-s`       |

Reference points for future iterations on this hardware:

- Decode reads ~2042 MiB of weights per token, so the streaming ceiling is
  ~18–19 tok/s at 38.6 GB/s; the engine sustains ~28 GB/s effective.
- Prefill at 78 tok/s is ~0.47 TFLOPS against a ~1.3–1.4 TFLOPS FP32 peak.
- Rejected by measurement (reverted): GEMM K_TILE 16 (+18% selftest ms),
  GEMM header hoist (+26–42%), direct-L1 activation reads (4.2–4.5× worse),
  async submission ring (neutral; 1 submission per graph call already).

## PerfGPU2 campaign stack (2026-12-11, same-session receipts)

Headless bench (`bench-xbox-gguf.sh`, `--gpu-layers 99`, ubatch 256),
medians of 5 recorded runs; every kept step proven bit-identical
(selftest GATE=PASS + greedy byte-identical vs the Q1 baseline):

| Measurement                                       | Baseline (Q1)          | Stack (final) | Delta  |
| ------------------------------------------------- | ---------------------- | ------------- | ------ |
| Decode, standard-512 prompt, ctx 2048             | 11.28 tok/s (CV 0.17%) | 12.08 tok/s   | +7.1%  |
| Decode, 2131-token prompt, ctx 4096, KV-device on | 11.32 tok/s (KV off)   | 12.75 tok/s   | +12.6% |
| Prefill, 2131-token prompt, ctx 4096              | 78.41 tok/s (CV 0.09%) | 92.14 tok/s   | +17.5% |

Kept, in landing order: xq scratch pre-grow to high-water (prefill
+8.8%), device-KV supports gates (knob-gated; +3.45% long-context
decode at −4.3% prefill, ships OFF), flash-attn dead-qrow guard
(decode +7.8% stacked), PV output remap (prefill +7.9% stacked),
decode-only vectorized-V GQA variant (decode-long).

Rejected by measurement in this campaign (all reverted, receipts in
`bench/results/r7-*.csv`): f32x loop diet (+0.09%), `/O2` without
`/Gfp` for MMV (flat at the selftest gate), Q6_K repack incl.
token_embd (+0.18% / −0.08%), RAW-only barriers (+0.45% stacked),
ubatch 512 (loses the whole stack), double-buffered GEMM both tiles
(64-row exceeds the cs_5_1 LDS limit; 48-row −14% prefill), 128-row
GEMM tile (−25% prefill), GQA-shared prefill kernel (−13%), MMV
one-block prefetch (−5…−18% on Q4_K shapes).

Ceiling analysis carried forward: the MMV kernel alone sustains
~39 GB/s packed in the selftest (≈ streaming peak), while wall-clock
decode moves ~23.5 GB/s of weights — the remaining gap is dispatch
tails/count (~140 dispatches/token) and non-MMV work, not the kernel.
Prefill at 92 tok/s is ~0.57 TFLOPS against ~1.35 TFLOPS FP32 peak.
