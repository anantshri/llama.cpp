# llama.cpp

![llama.cpp](https://raw.githubusercontent.com/ggml-org/llama-brand/refs/heads/master/logo/svg/cover/llama-cpp/cover-llama-cpp-dark.svg)

<div align="center">

<b>LLM inference in C/C++</b>

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Release](https://img.shields.io/github/v/release/ggml-org/llama.cpp?color=brightgreen)](https://github.com/ggml-org/llama.cpp/releases?q=tag:v1)
[![Nightly](https://img.shields.io/github/v/release/ggml-org/llama.cpp?label=nightly&filter=b*&color=orange)](https://github.com/ggml-org/llama.cpp/releases?q=b)
[![Server](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/server.yml?label=Server)](https://github.com/ggml-org/llama.cpp/actions/workflows/server.yml)
[![Docker](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/docker.yml?label=Docker)](https://github.com/ggml-org/llama.cpp/actions/workflows/docker.yml)
[![Winget](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/winget.yml?label=Winget)](https://github.com/ggml-org/llama.cpp/actions/workflows/winget.yml)

[v1.0.0](https://huggingface.co/blog/ggml-org/llama-cpp-v1) / [ggml](https://github.com/ggml-org/ggml) / [ops](https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md) / [maintainer PRs](https://github.com/ggml-org/llama.cpp/pulls?q=is%3Apr%20is%3Aopen%20draft%3AFalse%20(author%3Asanmai%20OR%20author%3Argerganov%20OR%20author%3AKitaitiMakoto%20OR%20author%3Adanbev%20OR%20author%3Aaldehir%20OR%20author%3Amax-krasnyansky%20OR%20author%3ACISC%20OR%20author%3Aggerganov%20OR%20author%3Aam17an%20OR%20author%3Ajhen0409%20OR%20author%3Abartowski1182%20OR%20author%3Anikwen%20OR%20author%3Ahipudding%20OR%20author%3Aravi9%20OR%20author%3AServeurpersoCom%20OR%20author%3Athelittlefireman%20OR%20author%3Apwilkin%20OR%20author%3Areeselevine%20OR%20author%3Angxson%20OR%20author%3Ajeffbolznv%20OR%20author%3Amarty1885%20OR%20author%3A0cc4m%20OR%20author%3ATitaniumtown%20OR%20author%3Aangt%20OR%20author%3AIMbackK%20OR%20author%3Aarthw%20OR%20author%3AJohannesGaessler%20OR%20author%3AORippler%20OR%20author%3Aruixiang63%20OR%20author%3Axctan%20OR%20author%3AmasterFoad%20OR%20author%3Aallozaur%20OR%20author%3AAndreas-Krebbel%20OR%20author%3Ayomaytk%20OR%20author%3Aaendk%20OR%20author%3Awine99%20OR%20author%3Agaugarg-nv%20OR%20author%3Ataronaeo%20OR%20author%3Aforforever73%20OR%20author%3Achaxu01%20OR%20author%3Alhez%20OR%20author%3AAlekseiNikiforovIBM%20OR%20author%3Anetrunnereve%20OR%20author%3Afairydreaming%20OR%20author%3Aynankani%20OR%20author%3Aanujj%20OR%20author%3AAaronStGeorge%20OR%20author%3Aanavp-nvidia%20OR%20author%3AGeramy%20OR%20author%3Atboinovski1%20OR%20author%3Awanghqc)%20sort%3Aupdated-desc) / [dev stats](https://github.com/ggml-org/llama.cpp-dev) / [lib llama API](https://github.com/ggml-org/llama.cpp/issues/9289) / [llama-server REST API](https://github.com/ggml-org/llama.cpp/issues/9291)

</div>

## Description

The main goal of `llama.cpp` is to enable LLM (and MLLM) inference with minimal setup and state-of-the-art performance on a wide range of hardware - locally and in the cloud.

The `llama.cpp` project is built on top of the [ggml](https://github.com/ggml-org/ggml) library.

## Quick start

A few options to get `llama.cpp` installed on your machine:

```bash
# curl
curl -LsSf https://llama.app/install.sh | sh

# powershell
irm https://llama.app/install.ps1 | iex
```

- Visit https://llama.app and follow the instructions
- Run with Docker - see our [Docker documentation](docs/docker.md)
- Download pre-built binaries from the [releases page](https://github.com/ggml-org/llama.cpp/releases)
- Build from source by cloning this repository - check out [our build guide](docs/build.md)

Once installed:

```sh
# Download and run a model directly from Hugging Face
llama cli -hf ggml-org/Qwen3.5-0.8B-GGUF

# Launch OpenAI-compatible API server
llama serve -hf ggml-org/Qwen3.5-0.8B-GGUF
```

<table align="center">
    <tr>
        <td align="center" width=50%>
            <img width="1310" height="888" alt="VLM session with `llama cli`" src="https://github.com/user-attachments/assets/88726b48-1713-48aa-a525-95a02e78afc4" />
            <i>VLM session with <b>llama cli</b></i>
        </td>
        <td align="center">
            <img width="1392" height="958" alt="Llama Chat, the built-in chat app, against `llama serve` running Qwen 3.6" src="https://github.com/user-attachments/assets/b402f972-2e32-4def-8771-8d849f08cf2e" />
            <i>Llama Chat, the built-in chat app, against <b>llama serve</b></i>
        </td>
    </tr>
<table>

## Documentation

#### Tools

- [cli](tools/cli/README.md)
- [completion](tools/completion/README.md)
- [server](tools/server/README.md)
- [Text-to-speech (TTS) models](docs/multimodal/tts.md)
- [GBNF grammars](grammars/README.md)

#### Development

- [How to build](docs/build.md)
- [Running on Docker](docs/docker.md)
- [Build on Android](docs/android.md)
- [Multi-GPU usage](docs/multi-gpu.md)
- [Performance troubleshooting](docs/development/token_generation_performance_tips.md)
- [GGML tips & tricks](https://github.com/ggml-org/llama.cpp/wiki/GGML-Tips-&-Tricks)
- [XCFramework](docs/xcframework.md)
- [Completions](docs/completions.md)
- [Models](docs/models.md)
- [Release process](docs/release.md)

## Contributing

- Contributors can open PRs
- Collaborators will be invited based on contributions
- Maintainers can push to branches in the `llama.cpp` repo and merge PRs into the `master` branch
- Any help with managing issues, PRs and projects is very appreciated!
- Read the [CONTRIBUTING.md](CONTRIBUTING.md) for more information

## Acknowledgements

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - Single-header HTTP server and client, used by `llama-server`, `llama-cli` and model downloading - MIT License
- [google/wuffs](https://github.com/google/wuffs) - Single-file image format decoder, used by multimodal subsystem - Apache 2.0 or MIT License
- [nlohmann/json](https://github.com/nlohmann/json) - Single-header JSON library, used by various tools/examples - MIT License
- [mackron/miniaudio](https://github.com/mackron/miniaudio) - Single-header audio format decoder, used by multimodal subsystem - Public domain or MIT-0
- [sheredom/subprocess.h](https://github.com/sheredom/subprocess.h) - Single-header process launching solution for C and C++, used by `llama-server`, `llama service` and the multimodal subsystem - Public domain
- [Cyan4973/xxHash](https://github.com/Cyan4973/xxHash) - Fast non-cryptographic hash algorithm, used by `llama-gguf-hash` - BSD 2-Clause License
- [clibs/sha1](https://github.com/clibs/sha1) - SHA-1 implementation in C, used by `llama-gguf-hash` - Public domain
- [jb55/sha256.c](https://github.com/jb55/sha256.c) - SHA-256 implementation in C, used by `llama-server`, multimodal subsystem and `llama-gguf-hash` - Public domain
- [jb55/rotate-bits.h](https://github.com/jb55/rotate-bits.h) - Single-header bit rotation helpers, used by `sha256.c` - MIT License
- [google/shaderc](https://github.com/google/shaderc) - Shader compilation library, used by Vulkan backend - Apache 2.0 License

# fleet-opt-20261231 — combined fleet performance branch

> **Fleet deploy branch.** Not stock llama.cpp: upstream master `4a14631660`
> (2026-12-30) plus the full fleet-opt-20261225 carry replayed (136 upstream
> commits since the 1225 base absorbed a large part of the SYCL/CUDA carry —
> see the replayed-away list), plus the new-cycle picks below. Supersedes
> fleet-opt-20261225.

## Why this cycle

1. **The biggest upstream-merge window of the fleet era**: 136 commits in 6
   days, including the merges of several fleet carries (#35447 dpas-F16-KV,
   #34310 pipelined MoE MMQ, #35253, #31793, #34070, #35569, #35201, #35355,
   #35716, #35708, the deferred #34832 DPAS K/V staging overlap, #33595's
   inkling fusion family and the MMVF small-batch experts) — the carry
   manifest shrinks and those features ride the base from now on.
2. The 12-28 sweep's headline RPC pick (#35928 rdma_cm guard) merged upstream
   on 12-29; #36036 (DSV4_HC vector paths) merged on 12-29 too. Both ride the
   base.
3. Standing sweep: upstream work for the fleet hardware — 2x Arc B70 Pro
   (SYCL), RTX 5000 Pro sm_120, 2x DGX Spark sm_121, Metal M4 Max 128 GB /
   M4 Air 24 GB / M1 mini 8 GB.

## Replayed away as merged/superseded upstream (no action)

- **#35447** (dpas F16-KV decode) — merged as `69018f9521` in the author's
  reworked form (default-on D=128 decode kernel + decode-ok gate); the fleet
  carry and its f16kv-gate fixup dropped.
- **#34310** (pipelined quantized MoE MMQ) — merged as `5f73971935`.
- **#35253** (SYCL CONCAT row packing) — `b65472f408`.
- **#31793** (gemma4 contiguous per-layer embeddings) — `54fa06524e`.
- **#34070** (SYCL strided-src1 quantize layout) — `43c91934ab`.
- **#35569** (fg_reorder_layout block_q4_0) — `02ee8be7c8`.
- **#35201** (SYCL IQ4_NL/XS bit-logic decode) — `cda1baf939`.
- **#35355** (SYCL FA mask scan wrap) — `525dba5653`.
- **#35716** (comm_allreduce !COMPUTE zeroing) — `b8f8ff2d64`.
- **#35708** (SOFT_MAX local memory) — carried commit was the upstream commit
  itself; dropped as duplicate.
- **#34832** (SYCL DPAS decode K/V staging overlap; deferred last cycle) —
  merged as `b9ecced53a`; rides the base.
- **the #33595 inkling fusion family** — upstream merged the short conv
  (`short_conv_f32<has_dyn,has_res>`), SiTU and BF16 depth-mix in evolved
  form (vec4 templates, PDL); the fleet squashes and their four repair
  fixups dropped as superseded.
- **MMVF float MUL_MAT_ID experts** — upstream merged the series; the
  carried copy dropped (the follow-up #34889 precision propagation is
  picked below).
- **#35928** (rpc rdma_cm guard; 12-28 Tier-1 pick) — merged `8c3666c453`
  the day after the sweep.
- **#36036** (DSV4_HC 16-byte vector paths; 12-28 section-C find) — merged
  `e7cf044795`.
- **q8_1 clamp family** (#21652) and **#35006** (RMSNorm Q8_1 reuse) — both
  gate-reverted in the 1225 cycle (net zero); neither side replayed.
- **#36164** (MMVQ partial-row clamp) — upstream already carries the
  `ggml_cuda_mmvq_row_offsets` clamp mechanism; the pick dropped.
- **#36016's base commit** (skinny small-M kernels) — superseded by the
  merged #36014; only the fusion commits were picked (below).

## Deferred this cycle (conflicts, not hand-merged)

- **#26704** (CUTLASS dense NVFP4 prefill): 20 conflict blocks across 8 CUDA
  files — the PR predates the merged #34310/#36068/#36014 layouts. Author
  rebase needed; re-sweep post-rebase. The 12-28 "pick if gate-green"
  premise is void until it applies.
- **#30788** (lane-packed small-K NVFP4 MMVQ): PR head sits on the
  pre-divergence history (no merge base with current master); stale October
  kernel code against December's NVFP4 rework.
- **#35948** (2-stage cp.async DKV=512 MMA FA): the fleet's carried #31802
  fused-KV staging already implements chunk-granular staging for the same
  kernel (`pipe_K`/`pipe_V`); taking the PR's parallel pipeline would create
  two competing staging paths in one kernel — the #34310 lesson class.
- **#33595's decode split of depth_mix across blocks**: upstream's merged
  kernel gained BF16 templates + PDL + vec4; the split needs re-authoring
  against that form (reduction-order invariant is subtle).
- **#34602** (moe-cache dropped-group budget redistribution): upstream's
  disk-backed host cache refactor (#33248) rewrote the budget model; needs
  re-authoring against the new model.
- **#35740** (DFlash2 arenas), **#30728** (Metal fa-vec GQA bundling; #35490
  actively targets the same kernel), #35256, #35383, #35317: unchanged from
  the 1225 deferrals.
- **#36359** (Metal/WebGPU view offsets + BF16 attention accumulation):
  fresh PR (12-31), no review yet — watch, re-sweep next cycle.
- **#36337** (CUDA FP32/FP16/BF16 MMQ, ~4.8k lines): monster diff against
  the fastest-churning MMQ surface of the window; re-sweep when the MMQ
  family settles. **#35995** (MoE skip not-needed J cols, 13 commits) and
  **#34719** (fused gate/up MMQ quantized src1) deferred for the same
  churn reason.

## Carried from 1225 (replay notes)

The replay kept 80 of the 97 replayed commits as distinct commits (17
dropped by the merged-carry list above, 12 skipped as the two net-zero
revert families). Conflict resolutions this cycle:

- `fattn-tile.hpp` (large-GRF carry x upstream #35351/#33487 rework): the
  fleet's `Q->ne[1] >= 32` large-register-file dispatch ported onto
  upstream's 8-arg `flash_attn_tile` template (`use_large_grf` mechanism is
  upstream now; only the threshold dispatch carried).
- `ggml-sycl.cpp` (#33154 strided-src1 quantize): keeps the merged #34070
  `quantize_f` pass-through; the carried #32961 follow-up's kernel-side
  padded-tail zeroing applies in quantize.hpp (the stale call-site comment
  block dropped).
- `ggml-sycl.cpp` env plumbing (#31993 u4-GEMM x upstream #35259
  DNN_DETERMINISTIC): both env families registered; SYCL.md table carries
  both rows.
- `tests/fusion/MTL.csv` (#35446): union — the PR's muse-glimmer and
  sigmoid-mul rows plus the fleet's gated MUL+ADD count.
- `src/llama-moe-cache.cpp` (#35172 prefill-copy skip): kept whole; the
  guards' helpers (`is_borrowed`, `dev_newer`) survived the #33248 refactor.
- Three repair commits during the replay (same class as the 1225 fixups):
  the #36016 fusion.cu splice initially lost the shared closing lines of
  the rms_norm_gate dispatch (fixed: `fixup: repair the #36016 fusion.cu
  splice ...`), the freq_factors pick committed test-rope.cpp with the raw
  conflict block (fixed: `fixup: resolve test-rope.cpp ...`), and the
  #34381 pick double-called `init_mappings` (the union kept both the
  upstream prefetch-aware call and the pick's own; caught by the container
  context suite — all 158 models failed to load — fixed: `fixup(#34381):
  single init_mappings ...`). All repairs verified marker-free tree-wide;
  the final tree carries no conflict markers (the vendor miniaudio hit is
  upstream ASCII art).

## New this cycle

### RPC / multi-node (the 2x Spark pair path)

| PR | What it brings |
| --- | --- |
| #35679 | rpc: buffer type in the supports_op cache key (correctness) |
| #35331 | rpc: cut subgraph boundary recursion + lockstep FIFO cache; CUDA/Metal/SYCL fusion range checks learn GGML_OP_NONE boundary inputs |
| #26291 | rpc: parallelize cached tensor hashing during model load (pair boot time) |
| #34381 | llama: direct I/O for oversized RPC tensor splits (1216 retry — clean this cycle) |
| #34444 | ggml: concurrent split-weight uploads to RPC endpoints + async backend transfers |

### SYCL (dual Arc B70 Pro, Xe2)

| PR | What it brings |
| --- | --- |
| #36043 | fuse the MoE weighted sum (MUL + VIEWs + ADD chain) |
| #36111 | drop the unnecessary multi-GPU host wait in fattn-onednn |
| #36094 | do not record oneMKL flash attention into a SYCL graph (fixes issue #36092) |
| #36321 | un-reorder quantized weights on get_tensor + guard cpy_tensor |
| #36352 | deterministic tie-break in radix top_k (campaign reproducibility) |
| #36146 | SET_ROWS with BF16 source (5 commits) |
| #36144 | SSM_CONV non-contiguous inputs (one-line correctness fix) |
| #36050 | ESIMD MoE mat-vec coverage: non-reordered weights, MoE-cache views, 13 more types, SWIGLU_CLAMP fuse (gate-first: issue #31068's XMX-ESIMD pp cost is a campaign arm) |

### CUDA (RTX 5000 Pro sm_120, DGX Spark sm_121)

| PR | What it brings |
| --- | --- |
| #36354 | faster IQ2/IQ3 mat-vec |
| #36331 | few-row MMQ for IQ2_XXS/XS/S and IQ3_XXS experts (the merged #35548 family) |
| #36297 | dedicated MoE MMQ kernel for Q4_K/Q5_K experts, rebased by the author onto post-#34310 master (gate-first: competing-dispatch check in the campaign) |
| #36265 | sliding window in the fused SSM convolution (inkling-class decode) |
| #36172 | aligned 32-bit MXFP4 loads in MMVQ/MMQ (4 commits, AMD/HIP riders included) |
| #36107 | multi-token 4-head MMA lightning_indexer (the 12-26 profile's qwen4 indexer cost) |
| #36016 | fuse shared-expert gate + GDN gated norm + SILU/SCALE around the one-column BF16 mat-vec (2 commits; base commit superseded by merged #36014) |
| #36054 | non-contiguous dequantize paths for K/I-quants, MXFP4 and NVFP4 |
| #34889 | propagate accumulation precision in the MMVF MUL_MAT + ADD fusion (3 commits) |
| #36079 | q8_0-to-f16 conversion OOB fix |
| #36325 | avoid F16 overflow of the FA accumulators (fixes issue #35562, long context) |
| #36134 | clamp pool2d warp window extents (fixes issue #35313; muse vision) |

### Metal (M4 Max 128 GB / M4 Air 24 GB / M1 mini 8 GB)

| PR | What it brings |
| --- | --- |
| #36289 | the lookup, fill and book MoE-cache ops inside the metal graph (+#36132 direct-I/O slots, +host_map via MTLSharedEvent) — the MoE cache becomes usable on Metal |
| #36093 | report unified-memory devices as integrated GPUs (pairs with the merged #36149 auto-fit) |
| #36336 | leave RAM for the prompt cache when fitting a MoE cache on integrated GPUs |
| #23440 | avoid per-layer graph splits for the MoE cache (3 commits) |
| #36070 | copy aligned K/V rows in larger chunks |
| #36090 | Q4/Q5 dequant precision fix + Q6_K mul_mv/CPY optimization (3 commits) |
| #35920 | dedicated few-row MMA kernel for Q4_K (rt == 1) |
| #36320 | online softmax + wider threadgroups for wide SOFT_MAX rows |

### llama / server / ggml-cpu

| PR | What it brings |
| --- | --- |
| #36058 | server: defer non-read-only tasks until after decode yields (pairs with the carried #35018 yield) |
| #36231 | kv-cache: keep SWA cells during prepare() (fixes issue #36199) |
| #36299 | scheduler reservation after media-embedding batches (sibling of merged #36083) |
| #36105 | restore KV write heads by stream id in prepare |
| #35918 | gather the DFlash2 selector top-k on the lm-head device |
| #36110 | ggml-cpu: fuse chains of F32 ADD nodes (MoE expert sum) |
| #36193 | ggml-cpu: AVX2 Q4_K 8x8 GEMV + c-pair GEMM |
| #36130 | ggml-cpu: AVX-512 IQ2_XXS for -cmoe offload (3 commits, f16c_unsafe + IQ2_S riders) |
| #36285 | freq_factors OOB read fix in partial-RoPE cache init (test ported into the new tests/test-rope.cpp layout) |
| #36283 | subnormal q2_0 scales |
| #36225 | balance the sign of exact zeros in IQ2/IQ3 |

## Swept and NOT carried (with reasons)

- **#35316** (SoloSpec speculative): bench candidate, not a proven perf
  carry; needs its own A/B session against MTP/DFlash2 entries.
- **#33527** (rpc-server CPU expert cache): meaningful only once the pair
  recipe moves from the TensorFold engine to llama.cpp TP; revisit with the
  pair bench (sweep-doc §E).
- **#26311, #26159** (NVFP4 drafts): stale drafts, unchanged from 12-28.
- **#34845, #36035, #36277** (M5-class Metal tuning): no M5 in the fleet.
- **RPC hardening/validation family**, UI/server-features, other backends
  (vulkan/opencl/hexagon/cann/webgpu/hip/et/hrx), model adds, docs/CI:
  ride the base.
- **#35562** (f16 FA accumulator overflow): fix picked (#36325 above);
  watch the long-context entries in the campaign regardless.

## Issues sweep (fleet watch items, 2026-12-31)

1. **#35599 head-256 smem crash boundary (sm_120)** — standing config rule.
2. **#31068 XMX-ESIMD MoE pp cost** — now default-ON upstream
   (`GGML_SYCL_ENABLE_XMX_ESIMD=1` default): the B70-host campaign MUST carry
   the off arm for the MoE roster.
3. **#34920** qwen4exp endless "////" under multi-slot -kvu; **#33751**
   qwen4 greedy depends on batch split — campaign checks for the qwen4
   entries.
4. **#27623** qwen3.8 hybrid decode collapse >80k ctx — sparks long-ctx
   boundary note.
5. **#35562** f16 FA accumulator overflow — fix picked; long-context CUDA
   entries verified in the campaign.
6. **#36199** SWA unified-KV cell loss — fix picked (#36231).
7. **#36342/#35857** MoE-cache timing side channel — inherent to the cache
   hit path; noted for the pentest deployments (no upstream fix; document
   in the config notes if it matters for a target).
8. **#30944-class deepseek prefix-reuse corruption** — verify prefix-reuse
   output on the deepseek entries in the A/B (1219/1225 rule, still owed).
9. **#36092** oneMKL FA graph recording abort — fix picked (#36094).
10. Standing: #32607 B70 MMQ hang watch, #35476 muse-dflash IMA watch,
    #31656 dflash hybrid abort watch, #35141 Metal MTP `-ub 256` pin,
    #34651 Spark arch pin (scripts already pin), #33294 NCCL hang without
    NVLink (pair is RDMA; note for any PCIe TP experiment).

## Previous cycle (fleet-opt-20261225)

# fleet-opt-20261225 — combined fleet performance branch

> **Fleet deploy branch.** Not stock llama.cpp: upstream master `237d04487`
> (2026-12-24; its tip commit is the fleet's own #32486 merge — the
> F16-KV/Q8_0 dpas decode arms are now the base) plus the full
> fleet-opt-20261219 carry replayed (49 of its 50 commits cross as distinct
> commits; 3 skipped as merged/superseded upstream and 1 silently-missing
> pick restored), plus the new-cycle picks below. Supersedes
> fleet-opt-20261219.

## Why this cycle

1. **The 8th fleet PR merged upstream** (#32486, 2026-12-25 00:07 UTC): the
   dpas F16-KV/Q8_0 decode arms leave the carry manifest and become base.
2. **The two DGX Sparks are onboarded and serving** (sm_121 GB10, running
   lc-fleet-20261219): the sm_121 build gate upgrades from container
   compile-only to on-device build + gates this cycle.
3. Standing sweep of upstream work for the fleet hardware: 2× Arc B70 Pro
   (SYCL), RTX 5000 Pro sm_120, 2× DGX Spark sm_121, Metal M4 Max 128 GB /
   M4 Air 24 GB / M1 mini 8 GB.

## Replayed away as merged/superseded upstream (no action)

- #32486 — merged as the base tip `237d04487`.
- #34386 (ssm_conv tiling) — merged as `cbaade73f`.
- #34822 — fully merged (`e3f4539a`); the doc-comment remnant the 1219 pick
  kept is dropped too.
- #35154 core (`--cache-type-k-swa` / `--cache-type-v-swa`) — upstream
  shipped its own implementation (arg.cpp `--cache-type-k-swa`,
  `llama_memory_params.type_k_swa`); both picks dropped.
- #35170 (Muse video frame sampling) — merged as `998b40928` (the 1219 pick
  predates that base by hours).

## Restored (silent drop fix)

- **#34600** — listed as carried in the fleet-opt-20261216 cycle but absent
  from both published trees (verified in-tree, and not upstream either).
  Re-picked from the PR head (`e4fb23843`): ggml-cpu MUL_MAT_ID takes all
  16x16 chunks from the per-expert atomic counter for small batches
  (hybrid-CPU straggler fix, bit-exact).

## New this cycle

### SYCL (dual Arc B70 Pro, Xe2)

| PR | What it brings |
| --- | --- |
| #35447 | F16-KV single-token decode gets its own DPAS kernel at head size 128 (one sub-group per KV split + GQA head bundling, GRF 256). Merged with the fleet's #32486 base: D=128 routes to the new kernel by default; the D=256 tile-kernel arm keeps its experimental `GGML_SYCL_FA_DPAS_F16_KV=1` gate. `fattn_dpas_f16_ok` carries the shape/crossover/alignment gate (B60-measured crossovers at 1024/8192/16384 keys) |
| #32961 follow-up (`0ceca2175`) | The PR head moved after our carry: q8_1 correction sum built from the quantized values (`ds.y = d * sum(q)`, same fix as CUDA #31247) — fixes the offset term of Q4_0/Q4_1/Q5_1 dot products; the padded-tail zeroing moves from the call-site memsets into the quantize kernel (the fleet memsets are replaced by it; the #34070 `quantize_f` pass-through is kept) |
| #34070 | Non-contiguous src1 quantize passes the enclosing `quantize_f` through — with reordered weights the MMVQ kernel reads the `quantize_and_reorder_q8_1_soa` layout, not plain q8_1 (`test_mul_mat_strided_b` fails 12/30 cases on a B70 without it) |
| #35355 | FA mask scan wraps the sequence index for shared masks (long-context multi-request correctness) |
| #35716 | comm_allreduce zeroes tensors without the COMPUTE flag (dual-B70 tensor-split correctness) |

### CUDA (RTX 5000 Pro sm_120, DGX Spark sm_121)

| PR | What it brings |
| --- | --- |
| #34310 | Pipelined quantized MoE MMQ kernel for sm_12x: one block per SM, cp.async weight/q8_1 staging overlaps the MMAs (bitwise-equal to `mul_mat_q`); Q4_K/Q5_K/IQ4_XS experts with 8-47 mean tokens per expert. The 2-stage config is attempted before the regular J-best search; non-Blackwell falls back to the sentinel config (upstream's Pascal HGGC route kept after the nstages route) |
| #34808 | Fuses the gated RMS norm of GDN layers (Qwen3.6/3.8, Qwen4, Spark-X2.5/2.6, Laguna class) |
| #35124 | Vectorizes `gated_delta_net` loads/stores (302/148 lines, kernel-local) |
| #35467 | Fuses RMS_NORM → MUL → ADD → RMS_NORM → MUL chains (Gemma-4-26B norm shape) |
| #35360 | Preserves the RoPE + SET_ROWS fusion through cache views and reshapes (fusion metadata + scheduler lifetime safety) |
| #35270 | Attention mask fill: span-based fast path for the common causal shapes, byte-checked fallback loop retained (long-context prefill helper on every host) |

### Metal (M4 Max 128 GB / M4 Air 24 GB / M1 mini 8 GB)

| PR | What it brings |
| --- | --- |
| #35819 | `kernel_mul_mm_id_map0` ne20 becomes a function constant (any n_expert_used gets a valid kernel) + shared-memory guard replaces the ne20-instantiation set. **Supersedes the fleet's local M4-Max dispatch-gate patch (0015, `db190d859`) — drop it from host build flows.** Merged with the fleet's #34110 widening: the grouped-kernel dispatch keeps `ne20*ne21 >= 128` beside `ne21 >= 32`, now under the smem guard |
| #35480 | Row-bounds guard in `kernel_mul_mv_t_t_4_impl` (correctness beside the #25453 16-row family) |
| #35461 | Zeroes the dst row of a skipped mul_mv_id slot once |
| #35446 | Fuses FP32 add+scale and sigmoid+mul (kernels + fusion table) |
| #35779 | F16 source for all SET_ROWS destination types |
| #35389 | `tensor_set_n` batching: expert uploads batch through `ggml_backend_tensor_set_n` for optimized mma copy paths; set/get source-range fix |

### Exhaustive sweep additions (all 2,503 open PRs read; 2026-12-25)

Every open PR's title was read (2,500 of 2,503 enumerated via the search API
with date buckets; the refs list cross-checked). 655 titles matched the
hardware/serving classes and were dispositioned individually; the picks that
survived the fleet rule (hardware-relevant, verifiable here, not superseded):

| PR | What it brings |
| --- | --- |
| #35253 | SYCL: pack short rows into one work-group for contiguous CONCAT along dim 0 |
| #32835 | SYCL: zero the stack before compiling a oneDNN SDPA partition |
| #34343 | SYCL: support dim 3 broadcast in mul_mat |
| #35569 | SYCL: include block_q4_0 in fg_reorder_layout (the fleet's reordered-weight paths) |
| #35201 | SYCL: decode IQ4_NL/IQ4_XS codes with bit logic (a fleet host serves an IQ4_NL engram) |
| #30477 | CUDA: fix duplicate expert IDs |
| #34498 | ggml: fix long-context RoPE phase precision (CPU double / CUDA two-float 2pi reduction; tests mapped, 1M-ctx cases added) |
| #34963 | CUDA: zero padded K/V rows in FlashAttention (kv_rows padding tests mapped) |
| #34926 | CUDA: parallelize F32→Q8_0 quantization in SET_ROWS (q8_0 KV entries; tests mapped) |
| #30792 | CUDA: native q8_0 KV (and f16 K / q8_0 V) in the flash-attn tile kernel |
| #33595 | CUDA: fuse the short conv at prefill (state read in place) + the depth-mix fusion (Inkling 2; scheduler-path tests mapped) |
| #34367 | CUDA: BF16 kernel for conv_2d_dw (muse vision mmproj) |
| #33822 | llama: avoid initializing an unused CUDA device during memory fitting (1216 retry, picked from the fix commit) |
| #34134 | llama: honor MoE expert weight normalization metadata |
| #35172 | moe-cache: optional skip of fragmented copy_experts splits during large-batch prefill |
| #34602 | moe-cache: give the budget of dropped groups to the other groups |
| #34577 | moe-cache: decide the in-graph lookup after the experts are pinned (already in base — verified empty) |
| #31058 | ggml-cpu: improve gemm4xN Q8_0 on AVX2 (the x86 CPU expert tier) |
| #33809 | ggml-cpu: copy small same-type src1 on thread 0 in mul_mat |
| #35657 | Metal: optimize Q4_K mul_mm_tensor with KS=64 and uint SWAR dequant |
| #35281 | Metal: 4x16 narrow-B Q4_K tensor GEMM kernel for N=9..64 |
| #35013 | Metal: pack channels per threadgroup in ssm_conv decode |
| #33645 | Metal: optimize Gated DeltaNet with 8-lane SIMD subgroups (tests mapped) |
| #34042 | Metal: dequantize quantized kv_rows directly to F16 (rides on the #34806 carry) |

Swept and NOT carried (with reasons — the moving-target class dominates):

- **mmq-split family** (#30493, #22448, #26977, #30489, #30797, #30477-adjacent
  #31850, #20596, #21698): their merge-bases predate upstream's mmq
  file split; the fleet gate caught one of them (#34310) producing wrong
  results on Blackwell — dropped from this cycle. These need author rebases
  onto the split layout; re-sweep next cycle.
- **superseded in-tree** (#32899 by fattn_normalize, #31333 by the upstream
  bounds check, #32501 by n_embd_head_k_all normalization, #34216 by the
  ctx_type cache filter, #31390 by upstream's sigmoid TOPK_MOE fusions,
  #30047's ne20 whitelist by the carried #35819, #33093 by upstream's metal
  mul_mat/rope changes, #35708, #35569-adjacent reorder fixes already in).
- **moving targets** (#29768, #29796 — the cuda-graph/stream-owner
  restructure; #33881 — the vec-dot dispatcher; #27441, #25533, #34124,
  #32808 — metal regions reworked upstream).
- **watch-list, need their own A/B sessions** (#34318 --moe-cache-fit,
  #35485 --moe-cache-host-mib, #35646 ClassLRU, #35007 read-ahead,
  #26414/#27861/#30594/#30971/#32066/#25294/#34306 — the MoE-cache system
  family; #35200 ngram drafters; #34996 DeepSeek V4 k-pools; #35602
  live-slot prefix sharing; #21652 q8_1 clamps partially adopted in
  adapted form).
- **excluded classes**: other backends (vulkan/opencl/webgpu/hip/hexagon/
  cann/ANE/et/freeptu), UI/server-features/tests/docs/CI-only, model-support
  for non-roster arches, drafts/WIP, and the 2024-era superseded PRs.

## Deferred this cycle (conflicts, not hand-merged)

- **#34832** (SYCL DPAS decode K/V staging overlap): template shape predates
  the merged #32486 arms (`bool PIPE` vs `bool F16` slot); the author will
  rebase onto the new decode arms — take it post-rebase next cycle.
- **#35740** (DFlash2 inject/draft arenas): scheduler-lifecycle refactor
  against a moved `llama-context.cpp` (4 interleaved conflicts); PR updated
  the same day. Revisit once rebased.
- **#30728** (Metal fa-vec GQA bundling, the fleet's own 9th PR): the
  kernel's q4 tile indexing was reworked by the carried kv_rows feature
  (#34806) after the PR forked, and another author's #35490 targets the same
  kernel. Rebase #30728 onto current master first (it needs the per-op test
  mapping anyway); the fleet takes it post-merge. The M4-Max-validated
  kernels stay deployed via the host-local 0009-0014 patch set.
- #33487 (kv_rows FA on SYCL): sparse-attention only, no fleet model.
- #35256 (top_k_rows subgroup rank): sparse-attention only.
- #35201 (IQ4_NL/XS bit-logic decode): no IQ4_NL/XS roster entries.
- #35383 (mapped host buffer type): buffer-type plumbing without a caller
  wired to the MoE cache; the fleet pin covers the deepseek case.
- #35317 (Metal bias+residual mat-vec store fusion): kernel-scale rework of
  mul_mv.metal, clean-apply-only would be blind.

## Previous cycle (fleet-opt-20261219)

# fleet-opt-20261219 — combined fleet performance branch

> **Fleet deploy branch.** Not stock llama.cpp: upstream master `79513e8fb`
> (2026-12-19; includes the Muse Glimmer 1.5 merge `b4db4ebf` — vision+video
> and converter support) plus the full fleet-opt-20261216 carry (49 commits,
> replayed with the test-suite mappings for upstream's #35075 per-op test
> split) plus the new-cycle picks below. Supersedes fleet-opt-20261216.

## New this cycle (5 picks)

| PR | What it brings |
| --- | --- |
| #35154 (core: 0823873f4 + 2ab119e54) | kv-cache: `--cache-type-k-swa` / `--cache-type-v-swa` — separate KV cache dtype for sliding-window layers. The hybrid-int4 muse-glimmer-1.5 arm (q4_1 global / f16 SWA) and any SWA VRAM squeeze ride on this. The PR's DeepSeek-V4.1-specific tail commit (e09483ccb) is deliberately NOT carried — it collides with the fleet's own deepseek41 carries and the muse rollout does not need it |
| #35170 | mtmd: Muse Glimmer video frame sampling matches Transformers (temporal patch embedding exactness) |
| #34149 | cuda: `GGML_CUDA_STAGED_UPLOAD=<n>` — pageable uploads through small pinned buffers (31 → 62 GB/s on the link for the unpinned remainder; opt-in env, zero effect when unset) |

Rebased away as already-superseded upstream (no action needed, upstream's
shape is in the base): the fleet's split-mode compute-buffer pick (#34202 +
the #34318 refactor), `GGML_SYCL_ENABLE_COMMU_FAST` (e06355a36), SYCL
`ggml_internal_top_k_rows` (#34569), SYCL bf16-GEMV (4f883fdd5), and the
SOLVE_TRI overflow fix (#32103 as 4180722ee — the fleet variant survives
only as its two comment blocks, which upstream's merge lacks). Deferred,
stale: #27475 (Muse Glimmer thinking tags) — 300-line conflict against the
rewritten chat.cpp; `--chat-template-kwargs` covers the use case.

Test-suite note: upstream #35075 split `test-backend-ops.cpp` into
`tests/test-backend-ops/` per-op files. Every carried commit's test hunk was
mapped onto the new files (attention/gemm/fusion/other/…), with per-hunk
anchors asserted.

## Previous cycle (fleet-opt-20261216)

## fleet-opt-20261216 — combined fleet performance branch

> **Superseded by fleet-opt-20261219 above** (kept here for the carry
> manifest below; was never deployed to production).

> **Fleet deploy branch.** Not stock llama.cpp: upstream master at pick
> time `31b1a6119` (2026-12-16, v1.2.0; the branch is kept rebased onto the
> current head) plus cherry-picked commits covering the current SYCL / CUDA /
> Metal performance work, the MoE-cache host-pinning fix and a DeepSeek V4.1
> attention-mask correctness fix, built and gated
> as one tree. This is the branch production serving runs.

## Carry manifest (16 entries; a second tranche of 20 follows below)

Twelve PRs kept from fleet-opt-20261211 (rebased onto the 2026-12-16 master)
plus four new this cycle:

| PR | What it brings |
| --- | --- |
| #25453 | Metal: extend small-batch mat-vec dispatch to 16 rows — rebased onto master's r1ptg machinery (#33034): ne11 9–16 map to r1ptg 3/4/5 |
| #31748 | SYCL: large-register-file flash_attn_tile |
| #32486 | SYCL: env-gated F16-KV decode arm + re-tiled (KG=4) Q8_0 decode arm for fattn-dpas on Xe2 |
| #32961 | SYCL: MMQ re-enabled for Q4_0/Q4_1/Q5_0/Q5_1/Q8_0, with the q8_1 scratch padding zeroed (fixes the bug that got MMQ disabled) |
| #33131 | SYCL: fixed dp4a/XMX MMQ kernels, K-quant (Q2_K–Q6_K) MMQ enablement, reordered-weight MMQ whitelist + GGML_SYCL_FORCE_MMQ runtime env (fixup keeps #32961's AMPERE linear-type tiles; XE-name tile dispatch is K-quant-only) |
| #33154 | SYCL: ESIMD DMMV for reordered IQ3_S single-column decode (+12% tg128 on Qwen3.8-27B Q3_K_P) |
| #31993 | SYCL: oneDNN reads reordered Q4_0 as u4 — removes the per-call weight-to-f16 walk (env GGML_SYCL_Q4_0_U4_GEMM to revert; fixup uses GGML_PREC_UNDEFINED, the alias upstream removed) |
| #31641 | CUDA: FA MMA ncols2 picked with the least head padding for large batches — REBASED onto master's `get_ncols2` helper: the picker now lives in the helper (NVIDIA, Q>=32 rows, gqa>4, no n_kv_max sparse hint), master's switch + sparse-preference dispatch kept; test matrix keeps master's MLA low-ratio cases and adds the PR's GQA-ratio 5/6 cases |
| #31802 | CUDA: fused q8_0/q4_0/f8_e4m3 KV dequant inside the MMA flash-attention kernels (fleet squash of the PR net diff, includes the constant-V-load change for unpadded head dims; the `use_cp_async` definition is kept on its own line — a glued-behind-comment form broke nvcc 13.2 in the 2026-12-04 side-build); vec gather_rows dropped in favor of master's merged use_kv_rows (#32520) |
| #34417 | SYCL: batched BF16 mul_mat runs on an F16 copy through the strided-batched GEMM instead of one library GEMM per batch (same element size, strides carry over) |
| #34386 | CUDA: tile the ssm_conv_state fusion along tokens for prompt batches — drops a transposed CONCAT copy for GDN conv-state models (Qwen3.5/Qwen3-Next/Qwen4/GLM5-Next class); follow-up to merged #33868 |
| #34347 | Metal: fix premature half-precision rounding in the Q4_K dequantizer (high-nibble path) |
| fleet pin | llama, ggml-cuda: the Linux follow-up to #33612. That PR page-locks the MoE cache's mmap'd host experts for fast DMA and enabled host-buffer registration by default on Windows only, deferring Linux because read-only `cudaHostRegister` was believed unsupported there. It works on the open kernel module (driver 615): registration default flipped on Linux too, `MemAvailable` for the free cap, `LLAMA_MOE_CACHE_PIN_FRACTION` overrides the half-of-RAM budget (58 of 121 GiB pinned at half the RAM). Without it every cache-miss upload on Linux is a pageable staged copy. Decode 2-3x on an experts-on-host MoE at 1 token; greedy output bit-identical |
| fleet tuning | ggml-cuda: six cache-fill side streams (was three); matters once the copies are pinned and asynchronous |
| #34600 | ggml-cpu: for small batches, MUL_MAT_ID cuts each expert into 16x16 chunks that all threads take from the per-expert atomic counter instead of a fixed 1/nth slice per thread — on hybrid CPUs (P-cores + E-cores) the fixed split makes the fast threads wait for the slow ones. +13% tg at -t 14, +26% at -t 20 on CPU experts, bit-exact |
| #34914 | deepseek41: rebuild the small-batch attention mask when the window mask is replaced. The cached gather mask bundles the window mask and was only cleared for a sliced ubatch, so layers after the last KV source (21-23 of the real model) could reuse a mask naming window rows earlier ubatches never computed. Stale after any earlier request in the context; the last logits of a prompt moved by up to 0.67 with a 4/16/32-token last ubatch. Fixes #34913; new `skipped_rows` test fails on master (NMSE 6.4e-4) and passes here (6.2e-12) |

Three small fixups ride along: GGML_PREC_UNDEFINED for #31993, AMPERE tile
dispatch for #33131, the esimd moe-route `ngroups` completion for #33154,
the ncols2-picker mirror for #31802, and a whitespace restore for #25453.

## Second tranche: DGX Spark / dual B70 / Metal (20 more picks, all clean applies)

Cherry-picked onto the first tranche. CUDA and SYCL picks are compile- and
run-gated on the fleet's sm_120 card, a B70 and an sm_121 (GB10) compile-only
build. **The Metal picks are NOT compiled by the fleet's agent** (no Metal
toolchain, no SSH to the Mac hosts): they are clean applies with upstream CI
as the only proxy, and the Metal build gate is owed on the Metal hosts
(M4 Max, M1 Mac mini 8 GB, M4 MacBook Air 24 GB).

DGX Spark (GB10, sm_121, unified memory) and dual-node RPC:

| PR | What it brings |
| --- | --- |
| #33755 | ggml-cpu: report MemAvailable as free host memory on Linux (the same fix the pin commit made locally for the MoE cache, done at the source; unified-memory hosts size their fits from this) |
| #32992 | llama: release the page cache copy of each tensor after a buffered read (a model of several hundred GiB no longer sits twice in a shared memory pool) |
| #34607 | cuda : skip fully masked tiles in vector FlashAttention |
| #34718 | CUDA : use MMVF for float MUL_MAT_ID experts on NVIDIA at small batch sizes |
| #32851 | NCCL compilation and use docs (dual-node tensor parallelism) |

Dual Arc B70 Pro (SYCL, Xe2):

| PR | What it brings |
| --- | --- |
| #34863 | llama : do not share compute buffers with split mode tensor (#34202 + `-sm tensor` on two GPUs) |
| #33609 | [SYCL] `GGML_SYCL_ENABLE_COMMU_FAST` to switch the commu_fast method off in `-sm tensor` |
| #34643 | sycl: do not record a mul_mat that ends in the host-waiting gemm into a SYCL graph |
| #34569 | sycl : support `ggml_internal_top_k_rows` (the sparse-attention models on SYCL) |
| #34671 | [SYCL] bf16 in GEMV, permuted fp16/bf16 tensors |

Metal (M4 Max / M1 mini 8 GB / M4 Air 24 GB):

| PR | What it brings |
| --- | --- |
| #32801 | metal : limit reported free memory to what the system has available (the fitting on an 8 GB host) |
| #34165 | metal : avoid redundant blit copies on unified memory (up to 2x faster MoE offload) |
| #34806 | metal : support `ggml_internal_top_k_rows` and inline kv_rows in FA (sparse-attention models on Metal) |
| #34822 | metal : more rows a simdgroup for k-quant MUL_MAT_ID mat-vec |
| #34110 | metal : grouped mul_mat_id kernel at 128+ token-expert pairs |
| #34821 | metal : align the direct mul_mm path for mmap'd F16/BF16 weights |
| #34211 | metal : fix dst stride in kernel_diag_f32, loop counter overflow in gated_delta_net |
| #32622 | metal : fix SOLVE_TRI threadgroup memory overflow for large n |

Deferred (conflicted; not hand-merged): #34381 (direct I/O for oversized RPC
tensor splits — semantic merge in the model loader), #34149 (staged pageable
uploads — predates the `common.cuh` header split), #33822 (did not apply),
#33487 and #34832 (SYCL kv_rows FA and the DPAS decode overlap — both touch
`fattn-dpas.cpp` where this branch carries its own arms), #32750 (XMX 4/4,
3 commits), #32058 (comm_exchange_fast V2, 10 commits), #34716 (Metal mixed-KV
FA, `ggml-metal-ops.cpp`), #33455 and #33093 (Metal fixes whose
`test-backend-ops.cpp` hunks collide with each other's rework of the same test
declarations). Each is a candidate for the next cycle once rebased upstream.

## Dropped from fleet-opt-20261211 (this rebase)

All merged upstream in the 2026-12-12..12-16 window; upstream's form is kept.

- #33161 (CUDA constant V load length, unpadded head dim): merged as
  `4a32c88fe` in its revised form (explicit `DVp == DV` short-circuit, the
  `use_cp_async` definition on its own line). The fleet draft and its nvcc
  own-line fixup are both superseded.
- SYCL lightning-indexer query-tile rewrite (the fleet patch deployed since
  2026-11-11): merged upstream as #31313 (`d6affb538`, "VEC and XMX
  optimization") in a different structure — `ROWS_PER_BLOCK` blocking with
  INT32_MAX launch chunking and the `GGML_SYCL_LIGHTNING_INDEXER*` knobs.
- #34391 (SYCL CONV_2D_DW BF16 kernel + layout-true `supports_op`): merged
  as `330962f16`; both fleet commits (kernel, supports_op) are in it.
- #34401 (SYCL port of CUDA's Inkling 2 fusions): merged as `692475695`,
  three of four files byte-identical and one review fix upstream adds that
  the fleet draft lacked (a `max_work_group_sizes >= 1024` guard).
- #34392 (CUDA one warp per row for BF16 mat-vecs): merged as `1f073164f`
  and already built upon by #33381 (`T_dst` template parameter).

## Free with the rebase (upstream master 2026-12-12..12-16)

Of note for MoE models with experts on the host: #33473 (the large prefill
scratch buffer becomes the decode MoE cache, automatic), #34173 (MUL_MAT_ID
for the MoE cache: one tile record per routed column instead of scheduling
`n_experts` mostly-empty tiles; 3.4-5.3x for batched decode on a 5090),
#34267 (the CPU share of cache misses is computed within the graph —
re-tune `--moe-cache-cpu-share` after this one, the author's own numbers
show it can go either way when the CPUs are saturated), #34202 (a draft
context shares the target's compute buffers — makes a speculative drafter
affordable in device memory), #34215 (BF16 for SSM_CONV and GATED_DELTA_NET
q/k/v), #31234 (q4_0/q8_0 K/V in the CUDA tile kernel), #34635, #34911,
#33130 (MoE cache: non-host CPU buffers, per-device expert binding,
deduplicated banks across looped layers).

## Screened out this cycle (not carried)

- #33946 (layer-wise prefill for host MoE experts, env-gated, pp16384
  707 -> 5282 t/s on a PRO 6000 with all experts on the host): **not wired
  for deepseek41** — the PR touches qwen35moe and qwen4exp only. A
  deepseek41 wiring is the prerequisite; then it is the prefill lever for
  experts-on-host models.
- #34318 (`--moe-cache-fit`): automates the arguments that are tuned by
  hand here (cache size, CPU share, ubatch, load mode, threads). Its rules
  agree with the hand tuning (CPU share 0.5-0.75 with pinned host experts,
  threads = CPUs - 2); carry when it merges.
- #32076 (MoE cache without syncs, +2288 lines, open since 2026-11-11):
  the author measures about 10% on CUDA/Linux. Re-evaluate on this base.
- #34577 (decide the in-graph lookup after pinning), #34602 (budget of
  dropped groups), #33248 (disk-backed host cache), #34893 (virtual CPU
  devices): interaction with the pin fix is real (#34577) or the gain is
  for a regime this branch does not serve yet.
- #34774 is only a warning, but its measurement matters: a speculative
  drafter on the CPU next to CPU-pinned host experts costs 20-50% of
  decode on low-bandwidth hosts; the drafter belongs in device memory.

## Previous cycle (fleet-opt-20261211)

Kept from fleet-opt-20261127: the twelve PRs above. Dropped then (all
merged or superseded upstream): #32944, #33064, the #31850 upload-stream
chain (superseded by upstream's `llama_moe_cache`, #33963/#34038/#34226),
the #30728 Metal GQA fa_vec bundle (superseded by master's fa_vec rework and
#33034), and the fattn ncols2 type_K/type_V fixup (master's dispatch carries
the template args everywhere).
