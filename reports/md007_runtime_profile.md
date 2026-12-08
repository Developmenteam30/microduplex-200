# MD-007 runtime profile

Decision: `optimization_insufficient`.

Frame verdict: `DESKTOP_FRAME_BUDGET_FAIL`.

Desktop CPU measurement of the unchanged d1 step. It is not an Android or iOS result. The weights are the untrained deterministic initializer. No checkpoint was written.

The frame deadline stays 13.333333 ms. A pass would require the measured complete-step median, at fp32 and at both context 600 and context 1,200, to land on or under that deadline. Reduced context and reduced precision were not used.

## What stayed fixed

Parameter count 26,114,816. Dialogue file SHA-256 `e8bcf9826539686c9b220bfbd578e83a87221f8d897b73171b9ea1f571dfb6aa`. Frozen checkpoint SHA-256 `d7cc33bcf1aad7f2dad9836f36431530744abeace3ca033005e3290ed4fa47bf`. Adapter SHA-256 `b7854f67b009926c35aefb2199b095e1ce65f857ec545fe7e9b45c48c531e953`. Hashes matched before and after the run: True.

The baseline `GroupedAttention.forward` still concatenates the cache and repeats K and V. The variants live beside it and were accepted only when codes matched exactly and hidden states and label heads stayed within atol 1e-5 and rtol 1e-5.

## Baseline complete step

Warmup 40, measured frames 200, batch 1, fp32, eager PyTorch. The clock inside `DialogueD1.step` is the figure used for the deadline. MD-006, on a longer sample of 1,000 frames, reported medians 19.81 ms at context 600 and 23.61 ms at context 1,200. Those numbers are the previous run, not this before column.

| Context | Temporal p50 | Depth p50 | Complete p50 | p90 | p95 | p99 | Mean |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 600 | 10.18 | 9.99 | 20.38 | 25.51 | 28.80 | 32.49 | 21.12 |
| 1200 | 12.69 | 10.97 | 24.01 | 29.30 | 34.80 | 38.92 | 25.25 |

## Where the time goes

Component times come from a repeat of the baseline math with timers around each region. They are diagnostic. A distortion above 5% against an adjacent uninstrumented control would make them unfit as deadline numbers.

### Context 600

Uninstrumented control median 19.54 ms. Instrumented median 19.54 ms. Relative change -0.0%. Material: False. Profiled repeat path max abs hidden 0.000e+00, codes equal True.

Separate calls: temporal only p50 8.87 ms, depth only p50 10.09 ms.

| Group | Mean ms |
| --- | ---: |
| rope | 5.63 |
| temporal_projections_and_mlp | 3.81 |
| depth_projections_mlp_logits | 3.81 |
| norm_and_residual | 2.69 |
| attention_scores_and_values | 1.59 |
| gqa_repeat | 1.06 |
| kv_cache_update | 0.81 |
| unaccounted Python and glue | 0.64 |

| Component | p50 | p90 | p95 | p99 | Mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| depth_rope | 3.44 | 4.38 | 4.53 | 5.62 | 3.55 |
| temporal_mlp | 2.23 | 2.53 | 2.58 | 2.79 | 2.25 |
| temporal_rope | 2.05 | 2.63 | 2.78 | 3.43 | 2.07 |
| depth_norm | 1.65 | 2.05 | 2.32 | 2.64 | 1.73 |
| depth_mlp | 1.61 | 1.97 | 2.11 | 2.33 | 1.66 |
| depth_attn_qkv | 1.03 | 1.35 | 1.47 | 1.62 | 1.09 |
| temporal_attn_qkv | 0.90 | 1.04 | 1.14 | 1.21 | 0.91 |
| temporal_norm | 0.81 | 1.10 | 1.21 | 1.58 | 0.84 |
| temporal_gqa_repeat | 0.72 | 0.89 | 1.00 | 1.57 | 0.76 |
| temporal_kv_cat | 0.68 | 0.80 | 0.86 | 0.91 | 0.70 |
| temporal_attn_scores | 0.42 | 0.60 | 0.64 | 0.70 | 0.45 |
| temporal_attn_out | 0.41 | 0.55 | 0.57 | 0.60 | 0.43 |
| depth_attn_out | 0.39 | 0.49 | 0.54 | 0.64 | 0.40 |
| depth_logits | 0.38 | 0.47 | 0.48 | 0.50 | 0.39 |
| depth_attn_scores | 0.37 | 0.48 | 0.53 | 0.59 | 0.39 |
| temporal_attn_softmax | 0.31 | 0.35 | 0.37 | 0.37 | 0.31 |
| depth_gqa_repeat | 0.29 | 0.36 | 0.38 | 0.47 | 0.30 |
| depth_token_add | 0.22 | 0.33 | 0.35 | 0.38 | 0.24 |
| temporal_attn_values | 0.20 | 0.25 | 0.27 | 0.32 | 0.21 |
| depth_attn_values | 0.14 | 0.18 | 0.20 | 0.22 | 0.15 |
| depth_kv_cat | 0.10 | 0.14 | 0.15 | 0.21 | 0.11 |
| temporal_embed | 0.10 | 0.10 | 0.10 | 0.17 | 0.10 |
| temporal_heads | 0.08 | 0.24 | 0.25 | 0.27 | 0.13 |
| depth_attn_softmax | 0.08 | 0.10 | 0.11 | 0.12 | 0.08 |
| depth_residual | 0.06 | 0.07 | 0.08 | 0.10 | 0.06 |
| temporal_residual | 0.04 | 0.06 | 0.06 | 0.08 | 0.04 |
| depth_project | 0.02 | 0.04 | 0.04 | 0.05 | 0.03 |
| depth_stack | 0.02 | 0.02 | 0.02 | 0.02 | 0.02 |
| unaccounted | 0.60 | 0.75 | 0.82 | 0.93 | 0.64 |

Analytical temporal cache write 9,830,400 bytes per frame. Analytical GQA repeat 19,660,800 bytes per frame. Depth repeat, summed over the eight growing steps, 147,456 bytes.

One baseline step issued 2892 ATen calls (repeat_interleave 48, cat 44, empty 0). One combined step issued 3059 (repeat_interleave 0, cat 28, empty 1). Those counts come from a dispatch wrapper and are not latency samples.

Sampled RSS during the baseline measure 452,935,680 bytes. KV cache 9,830,400 bytes. Python tracemalloc peak for one step 7,854 bytes.

One profiler step wall 474.72 ms against the uninstrumented median 20.38 ms. The trace is used for operator rank, not for the deadline.

| Operator | Self ms | Count |
| --- | ---: | ---: |
| aten::mm | 4.03 | 172 |
| aten::copy_ | 1.62 | 386 |
| aten::mul | 1.16 | 451 |
| aten::matmul | 1.11 | 220 |
| aten::_to_copy | 0.87 | 330 |
| aten::cat | 0.78 | 93 |
| aten::bmm | 0.72 | 48 |
| aten::pow | 0.70 | 153 |

### Context 1200

Uninstrumented control median 22.90 ms. Instrumented median 23.97 ms. Relative change +4.7%. Material: False. Profiled repeat path max abs hidden 0.000e+00, codes equal True.

Separate calls: temporal only p50 12.65 ms, depth only p50 11.12 ms.

| Group | Mean ms |
| --- | ---: |
| rope | 6.64 |
| temporal_projections_and_mlp | 4.35 |
| depth_projections_mlp_logits | 4.24 |
| norm_and_residual | 3.18 |
| attention_scores_and_values | 2.05 |
| gqa_repeat | 1.71 |
| kv_cache_update | 1.30 |
| unaccounted Python and glue | 0.76 |

| Component | p50 | p90 | p95 | p99 | Mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| depth_rope | 3.93 | 4.82 | 5.51 | 5.97 | 4.09 |
| temporal_mlp | 2.50 | 2.75 | 2.86 | 3.00 | 2.52 |
| temporal_rope | 2.44 | 3.02 | 3.31 | 3.62 | 2.55 |
| depth_norm | 1.91 | 2.45 | 2.75 | 2.87 | 2.00 |
| depth_mlp | 1.78 | 2.19 | 2.28 | 2.38 | 1.85 |
| temporal_gqa_repeat | 1.30 | 1.59 | 1.89 | 2.26 | 1.36 |
| depth_attn_qkv | 1.18 | 1.50 | 1.59 | 1.78 | 1.20 |
| temporal_kv_cat | 1.16 | 1.30 | 1.31 | 1.41 | 1.17 |
| temporal_attn_qkv | 1.03 | 1.21 | 1.26 | 1.35 | 1.05 |
| temporal_norm | 0.98 | 1.32 | 1.37 | 1.64 | 1.03 |
| temporal_attn_scores | 0.69 | 0.86 | 0.90 | 1.07 | 0.72 |
| temporal_attn_out | 0.51 | 0.62 | 0.69 | 0.74 | 0.52 |
| depth_attn_out | 0.45 | 0.56 | 0.59 | 0.62 | 0.46 |
| depth_attn_scores | 0.43 | 0.54 | 0.59 | 0.64 | 0.45 |
| depth_logits | 0.41 | 0.51 | 0.55 | 0.58 | 0.42 |
| depth_gqa_repeat | 0.33 | 0.40 | 0.48 | 0.52 | 0.34 |
| temporal_attn_values | 0.32 | 0.39 | 0.40 | 0.41 | 0.33 |
| temporal_attn_softmax | 0.29 | 0.34 | 0.35 | 0.37 | 0.30 |
| depth_token_add | 0.25 | 0.35 | 0.38 | 0.42 | 0.27 |
| depth_attn_values | 0.16 | 0.21 | 0.22 | 0.24 | 0.17 |
| depth_kv_cat | 0.12 | 0.15 | 0.18 | 0.20 | 0.13 |
| temporal_embed | 0.11 | 0.12 | 0.25 | 0.26 | 0.12 |
| temporal_heads | 0.10 | 0.25 | 0.26 | 0.29 | 0.14 |
| depth_attn_softmax | 0.09 | 0.11 | 0.12 | 0.13 | 0.09 |
| depth_residual | 0.07 | 0.09 | 0.10 | 0.10 | 0.07 |
| temporal_residual | 0.05 | 0.07 | 0.07 | 0.09 | 0.05 |
| depth_project | 0.02 | 0.04 | 0.05 | 0.07 | 0.03 |
| depth_stack | 0.02 | 0.02 | 0.04 | 0.05 | 0.02 |
| unaccounted | 0.76 | 0.88 | 0.96 | 1.01 | 0.76 |

Analytical temporal cache write 19,660,800 bytes per frame. Analytical GQA repeat 39,321,600 bytes per frame. Depth repeat, summed over the eight growing steps, 147,456 bytes.

One baseline step issued 2892 ATen calls (repeat_interleave 48, cat 44, empty 0). One combined step issued 3059 (repeat_interleave 0, cat 28, empty 1). Those counts come from a dispatch wrapper and are not latency samples.

Sampled RSS during the baseline measure 605,417,472 bytes. KV cache 19,660,800 bytes. Python tracemalloc peak for one step 7,822 bytes.

One profiler step wall 568.63 ms against the uninstrumented median 24.01 ms. The trace is used for operator rank, not for the deadline.

| Operator | Self ms | Count |
| --- | ---: | ---: |
| aten::mm | 4.35 | 172 |
| aten::copy_ | 2.85 | 386 |
| aten::cat | 1.84 | 93 |
| aten::mul | 1.13 | 451 |
| aten::matmul | 1.10 | 220 |
| aten::bmm | 0.90 | 48 |
| aten::_to_copy | 0.78 | 330 |
| aten::pow | 0.67 | 153 |

## Isolated tensor microbenchmarks

These loops are eight temporal layers and no depth stack. They explain the memory buckets. They are not a frame time.

| Context | Repeat K/V p50 | Cache cat p50 | Prealloc shift p50 | Scores with repeat p50 | Grouped scores p50 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 600 | 0.60 | 0.51 | 0.85 | 1.79 | 2.22 |
| 1200 | 0.96 | 0.77 | 1.70 | 3.06 | 3.86 |

Q/K/V/out plus MLP, without the cache or the depth loop's other work: temporal p50 4.43 ms, eight depth steps p50 3.88 ms, sum of those medians 8.31 ms.

## Experiments

Each accepted variant ran the same warmup and the same 200 measured frames from the same prefill cache as the baseline. A variant that missed the tolerance was not timed.

`cached_rope` keeps the baseline attention and builds each position's cosine and sine once. Depth positions 0 through 7 are built once and reused. `stack` adds that reuse, an fp32 RMSNorm without a dtype cast, the preallocated cache, and SDPA.

| Context | Variant | Accepted | Max abs hidden | Complete p50 | p90 | p95 | p99 | Delta vs baseline p50 | Temporal p50 | Depth p50 |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 600 | baseline | yes | 0 | 20.38 | 25.51 | 28.80 | 32.49 | 0.00 | 10.18 | 9.99 |
| 600 | grouped | yes | 0.000e+00 | 20.43 | 24.35 | 27.05 | 32.68 | -0.05 | 10.22 | 9.90 |
| 600 | prealloc | yes | 0.000e+00 | 19.87 | 24.02 | 26.93 | 33.07 | 0.51 | 9.65 | 10.15 |
| 600 | combined | yes | 0.000e+00 | 20.10 | 24.46 | 26.64 | 31.95 | 0.28 | 9.90 | 9.90 |
| 600 | sdp | yes | 7.451e-09 | 20.06 | 25.22 | 28.77 | 34.82 | 0.32 | 9.89 | 10.06 |
| 600 | cached_rope | yes | 0.000e+00 | 17.28 | 21.77 | 24.59 | 32.16 | 3.11 | 9.04 | 8.04 |
| 600 | stack | yes | 7.451e-09 | 15.75 | 19.80 | 23.84 | 27.51 | 4.64 | 8.05 | 7.46 |
| 1200 | baseline | yes | 0 | 24.01 | 29.30 | 34.80 | 38.92 | 0.00 | 12.69 | 10.97 |
| 1200 | grouped | yes | 2.910e-11 | 25.00 | 30.33 | 34.07 | 37.92 | -0.99 | 13.47 | 11.34 |
| 1200 | prealloc | yes | 0.000e+00 | 24.39 | 30.87 | 38.05 | 43.84 | -0.38 | 12.52 | 11.80 |
| 1200 | combined | yes | 2.910e-11 | 25.25 | 29.80 | 33.25 | 39.04 | -1.24 | 13.40 | 11.69 |
| 1200 | sdp | yes | 1.490e-08 | 24.73 | 30.06 | 35.03 | 37.98 | -0.72 | 13.47 | 11.29 |
| 1200 | cached_rope | yes | 0.000e+00 | 20.87 | 26.05 | 31.06 | 35.77 | 3.14 | 11.70 | 9.21 |
| 1200 | stack | yes | 1.490e-08 | 19.72 | 25.37 | 31.87 | 39.50 | 4.28 | 10.83 | 8.79 |

Short trajectories of 10 frames with max context 4, including cache trims:

| Variant | Accepted | Codes equal | Max abs hidden | Max abs heads |
| --- | --- | --- | ---: | ---: |
| repeat | True | True | 0.000e+00 | 0.000e+00 |
| grouped | True | True | 0.000e+00 | 0.000e+00 |
| prealloc | True | True | 0.000e+00 | 0.000e+00 |
| combined | True | True | 0.000e+00 | 0.000e+00 |
| sdp | True | True | 7.451e-09 | 3.725e-09 |
| cached_rope | True | True | 0.000e+00 | 0.000e+00 |
| stack | True | True | 7.451e-09 | 3.725e-09 |

## Decision

Fastest accepted complete-step median at context 600 is 15.75 ms (stack), a +4.64 ms change against the baseline. At context 1,200 it is 19.72 ms (stack), a +4.28 ms change against the baseline. A positive change is a faster median.

At context 600 the baseline median is 20.38 ms, 7.05 ms over the deadline. Rebuilding RoPE is the largest region, 5.63 ms. Projection and MLP regions average 7.63 ms, attention scores and values 1.59 ms, GQA repeat plus cache updates 1.87 ms, and the unaccounted residual 0.64 ms. At context 1200 the baseline median is 24.01 ms, 10.68 ms over the deadline. Rebuilding RoPE is the largest region, 6.64 ms. Projection and MLP regions average 8.59 ms, attention scores and values 2.05 ms, GQA repeat plus cache updates 3.00 ms, and the unaccounted residual 0.76 ms. The linear-only microbenchmark sums to 8.31 ms before norms, RoPE, softmax, and cache traffic. Dropping the K/V repeat did not beat the baseline. The grouped score loop was slower than the repeated one. The measured change from the fastest equivalent implementation is +4.64 ms at context 600 and +4.28 ms at context 1,200. That stack still measures 15.75 ms and 19.72 ms, 2.41 ms and 6.39 ms over 13.333333 ms. The remaining miss is larger than the cache-copy budget. The frame verdict remains FAIL.

## Machine

Apple M1, macOS-26.5.2-x86_64-i386-64bit, Python 3.12.13 (64bit, machine x86_64), PyTorch 2.2.2. Device cpu, precision fp32, threads 8, MKLDNN True. Rosetta: True. Compilation was not used. `scaled_dot_product_attention` has no `enable_gqa` on this build, so the SDPA variant still repeats K and V. Command: `/Users/raghunathsingh/Projects/Proposal-Maker/AI-Practice/microduplex-200/.venv/bin/python benchmarks/md007_profile.py`. Git HEAD `884dad746fccd0ff8978a6262ebc995be37bbce8`.

Corrected MAC count at context 600 remains 3,096,883,200 per second. This run did not change that count or the d1 shapes.

The d1 dimensions were not reduced. Dialogue-model training was not started.
