# Flow Ledger — `simonw/tools` (`lib/speech-cleanup/re-use-webgpu.js`)

## 1. Session & Target Summary

- **Upstream:** `simonw/tools` (`main` @ `d1d2f4265983fe761bfacbbbd808e1bbb8b1fc47`, 0 overlapping open PRs)
- **License:** Repository root `Apache-2.0`; target `lib/speech-cleanup/re-use-webgpu.js` is `MIT` (`Copyright (c) 2026 geronimo`). Purely permissive; zero copyleft boundaries.
- **Target kernels:** `fft2`, `Bluestein`, `stft`, `istft` in `lib/speech-cleanup/re-use-webgpu.js` (Jev scouting: `webgpu_js_fft2_bluestein`, `cov = 1.64`, `proved_domain_crate`, backed by `dsp_core`).
- **Host environment:** Linux x86-64, AMD Ryzen 9 7900X3D (AVX2 / AVX-512), Node.js `v26.15.1` (V8), Bun `1.5.0` (JSC), Python `3.14.10` (system) / `3.13.18` (`uv`), Bazel `8.4.2` (via `rattle_opt/.bazelversion`).
- **Scope boundary:** Formal proofs apply strictly to the x86-64 Linux Rattle crates in `rattle_opt/` (branch `rattle-opt` only). The pure-JS backport on topic branch `opt/webgpu-stft-fft` is **not** claimed to be formally verified. The WebAssembly CPU fallback (`lib/speech-cleanup/re-use.wasm`) is untouched; no gains are claimed for it.

## 2. Bottleneck Diagnosis & Optimization Design

All 7 RE-USE sample rates (`8000, 16000, 22050, 24000, 32000, 44100, 48000` Hz) produce even 7-smooth FFT lengths `nFft` (`320, 640, 882, 960, 1280, 1764, 1920`) whose half-lengths `H = nFft / 2` (`160, 320, 441, 480, 640, 882, 960`) factor completely into `{2, 3, 4, 5, 7}`:

| Sample rate | `nFft` | `H = nFft / 2` | `H` factorization | Upstream Bluestein `m` |
|---:|---:|---:|---|---:|
| 8,000 Hz | 320 | 160 | `5 * 4 * 4 * 2` | 1,024 |
| 16,000 Hz | 640 | 320 | `5 * 4 * 4 * 4` | 2,048 |
| 22,050 Hz | 882 | 441 | `7 * 7 * 3 * 3` | 2,048 |
| 24,000 Hz | 960 | 480 | `5 * 3 * 4 * 4 * 2` | 2,048 |
| 32,000 Hz | 1,280 | 640 | `5 * 4 * 4 * 4 * 2` | 4,096 |
| 44,100 Hz | 1,764 | 882 | `7 * 7 * 3 * 3 * 2` | 4,096 |
| 48,000 Hz | 1,920 | 960 | `5 * 3 * 4 * 4 * 4` | 4,096 |

Upstream allocated a fresh `new Bluestein(nFft)` per `stft()` / `istft()` call and executed two complex power-of-2 `fft2` transforms of length `1024..4096` per frame with `[re[i], re[j]] = [re[j], re[i]]` destructuring swaps and drifting iterative twiddles.

Implemented optimization (zero dependencies, classic Web Worker global scope preserved):
1. Cleaned up `fft2(re, im, sign)` with scalar temp swaps (zero allocation in bit-reversal) for arbitrary non-7-smooth `Bluestein` fallbacks.
2. Added Stockham mixed-radix `ComplexFFT(n)` supporting radices `{7, 5, 3, 4, 2}` (ordered largest-first so the largest radix executes on the twiddle-free `m === 1` stage and longest unit-stride `j` loops run on light radix-4/3/2 kernels), with precomputed stage twiddles, reusable `tmpR`/`tmpI` scratch buffers, `m === 1` fast paths, and cached `Bluestein` fallback for any prime factor `> 7`.
3. Added half-size `RealFFT(n)` for even `n`: packs `(x[2i], x[2i+1])` into length `H = n/2`, executes one forward `ComplexFFT(H)`, unpacks `[0..H]` via precomputed Hermitian twiddles (`unpack`); inverse packs `conj(Z[k])` (`packConj`), runs the same forward `ComplexFFT(H)`, and unscales by `1/H` with negated imaginary part. Odd `n` falls back cleanly to `ComplexFFT(n)`.
4. Added bounded 16-entry `Map` caches (`realFftCache`, `hannCache`) for `stft()` / `istft()` while always returning fresh, non-aliasing `Float32Array` outputs and keeping public `hann(n)` isolated.
5. Preserved all exact `stft()` / `istft()` behaviors (reflect padding, DC/Nyquist zeroing, `Math.abs(v) < 1e-10 ? 0 : v` `+0` zero-snapping, `w > 1e-11 ? w : 1` OLA normalization).

## 3. Rattle Formal Proofs & Shared Library Audit (`rattle_opt/`)

- **Crate structure:** Portable Bazel module (`rattle_opt/MODULE.bazel`, `.bazelversion = 8.4.2`, gitignored `.bazelrc.local` pointing to local `rattle` and `rattle_dsp_proofs` checkouts).
- **`dsp_core` reuse:** Reuses `@rattle_dsp_proofs//dsp_core` (`add64`, `sub64`, `mul64`, `neg64`, `cmul64`, `conj_cmul64`, `dft2_64`). Note: `jev_proof_match.py` failed with an external script bug (`failed to locate body for pub fn load_f64x4`), so `dsp_core` specs and lemmas were inspected directly.
- **`//base:simonw_tools_base`** (`#![targets("x86_64-linux")]`, `#![total]`, `proved = True`, **0 axioms**, **0 `unsafe`**):
  - Reference non-FMA IEEE-754 binary64 specs and scalar implementations: `r2c_unpack_nofma64`, `c2r_pack_conj_nofma64`, `stockham_radix2/3/4/5_step`, `r2c_unpack_batch_base`, `c2r_pack_conj_batch_base`, `stockham_radix4_stage_base`.
  - `base/proofs/DftAlgebra.antt`: **20 zero-axiom exact `ℚ` theorems** proving our factored radix-3, radix-4, and radix-5 butterflies equal direct complex DFT sums.
- **`//opt:simonw_tools_opt`** (`#![targets("x86_64-linux")]`, `#![total]`, `proved = True`, **0 axioms**, **0 `unsafe`**):
  - Proved AVX2 `f64x4` SIMD kernels matching `simonw_tools_base` at **0 ULP**: `r2c_unpack_nofma_f64x4`, `r2c_unpack_batch_opt`, `c2r_pack_conj_nofma_f64x4`, `c2r_pack_conj_batch_opt`, `dft4_nofma_f64x4`, `stockham_radix4_step_f64x4`, `stockham_radix4_m1_step_opt`, `stockham_radix4_step_opt`, `stockham_radix3_step_opt`, `stockham_radix5_step_opt`, `stockham_radix4_m1_stage_opt`, `stockham_radix4_stage_opt`.
- **`//:libsimonw_tools_rattle.so`** (`simonw_tools_bridge`, `rattle_join(o3 = True, whole_program = True)`):
  - `bazel test --nocache_test_results //base:simonw_tools_base_test //opt:simonw_tools_opt_test`: **2/2 PASSED** (0 axioms).
  - `dup_scan.py --min 2 --extra rattle_opt`: **exit 0, 0 duplicates** of `dsp_core`.
  - `objdump -d rattle_opt/build/libsimonw_tools_rattle.so`:
    - `kernel_ud2 = 0` across all non-runtime functions (`total_ud2 = 2`, strictly Rattle's two global runtime stubs `_overflow: 1` and `_panic: 1`).
    - `proved_kernel_traps = 0` (zero calls to `_panic` or `_overflow` inside any `simonw_tools_base::*` or `simonw_tools_opt::*` kernel).
    - `opt_avx2_ymm_insns = 209` (confirmed AVX2 `%ymm` vector codegen in `simonw_tools_opt::*`).

## 4. Direct FFI Parity (`rattle_opt/bench/verify_ffi.py`)

Cross-checked compiled x86-64 `libsimonw_tools_rattle.so` (`rattle-base` and `rattle-opt`) via Python `ctypes` directly against `lib/speech-cleanup/re-use-webgpu.js` executed in Node.js on identical deterministic binary64 test vectors, plus `RealFFT` against `numpy.fft.rfft`:

| Kernel / Check | Cases | Result (`rattle-base` vs `rattle-opt` vs Node JS) |
|---|---:|---|
| `r2c_unpack` (`H ∈ {2,4,6,8,10,11,14,16,30,160,320,441,480,640,960}`) | 15 | **0 ULP** (0 differing bits across all bins) |
| `c2r_pack_conj` (`H ∈ {2,4,6,8,10,11,14,16,30,160,320,441,480,640,960}`) | 15 | **0 ULP** (0 differing bits across all bins) |
| `stockham_r4_m1` (`q ∈ {1,2,3,4,5,15,240}`) | 7 | **0 ULP** (0 differing bits across all bins) |
| `stockham_r4` (`(q,m) ∈ {(1,4),(3,4),(2,8),(5,16),(4,60),(1,240)}`) | 6 | **0 ULP** (0 differing bits across all bins) |
| `RealFFT` vs `numpy.fft.rfft` (all 7 RE-USE rates + odd/prime fallbacks) | 11 | worst rel fwd `2.20e-15`, worst abs fwd `7.42e-14`, worst inv roundtrip `5.77e-15` |

## 5. Planted-Bug Verification Log

### 5a. Rattle Formal Proof Planted Bugs (`bazel test //opt:simonw_tools_opt_test`)

| # | Kernel | Planted Mutation | Result |
|---:|---|---|---|
| 1 | `r2c_unpack_nofma_f64x4` | Flipped `er + t.0` to `er - t.0` | **CAUGHT** (exit 1, proof rejected); restored -> PASS |
| 2 | `stockham_radix4_m1_stage_opt` | Swapped `dst_r[o + 2] = ay2r[l]` to `ay3r[l]` | **CAUGHT** (exit 1, proof rejected); restored -> PASS |

### 5b. JavaScript Unit Test Planted Bugs (`rattle_opt/bench/planted_bugs_js.py`)

Initial run caught **20/21** mutations (`stft_zero_snap` survived, revealing a real test gap for sub-`1e-10` bin snapping). Added a dedicated `1e-13`-amplitude signal zero-snap assertion to `tests/speech-cleanup-webgpu-stft.test.cjs` and split the mutation into both `re` and `im` checks. Final run: **22/22 CAUGHT (0 survived)**:

| # | Mutation ID | Target Branch / Kernel | Result | First Failing Test |
|---:|---|---|---|---|
| 1 | `fft2_swap` | `fft2` bit-reversal scalar swap | **CAUGHT** | `fft2 forward and inverse match direct O(N^2) DFT` |
| 2 | `cfft_n1_identity` | `ComplexFFT` `n === 1` fast path | **CAUGHT** | `ComplexFFT matches direct O(N^2) DFT...` |
| 3 | `cfft_inplace_copyback` | `ComplexFFT` in-place copy-back | **CAUGHT** | `ComplexFFT matches direct O(N^2) DFT...` |
| 4 | `stageR2M1_sign` | Radix-2 `m=1` butterfly sign | **CAUGHT** | `ComplexFFT matches direct O(N^2) DFT...` |
| 5 | `stageR2_twiddle` | Radix-2 `m>1` twiddle product sign | **CAUGHT** | `ComplexFFT matches direct O(N^2) DFT...` |
| 6 | `stageR4M1_sign` | Radix-4 `m=1` butterfly sign | **CAUGHT** | `ComplexFFT matches direct O(N^2) DFT...` |
| 7 | `stageR4_sign` | Radix-4 `m>1` butterfly sign | **CAUGHT** | `ComplexFFT matches direct O(N^2) DFT...` |
| 8 | `stageR3M1_sign` | Radix-3 `m=1` butterfly sign | **CAUGHT** | `ComplexFFT matches direct O(N^2) DFT...` |
| 9 | `stageR3_sign` | Radix-3 `m>1` butterfly sign | **CAUGHT** | `ComplexFFT matches direct O(N^2) DFT...` |
| 10 | `stageR5M1_sign` | Radix-5 `m=1` butterfly sign | **CAUGHT** | `ComplexFFT matches direct O(N^2) DFT...` |
| 11 | `stageR5_sign` | Radix-5 `m>1` butterfly sign | **CAUGHT** | `ComplexFFT matches direct O(N^2) DFT...` |
| 12 | `stageR7M1_sign` | Radix-7 `m=1` butterfly sign | **CAUGHT** | `ComplexFFT matches direct O(N^2) DFT...` |
| 13 | `stageR7_sign` | Radix-7 `m>1` butterfly sign | **CAUGHT** | `ComplexFFT matches direct O(N^2) DFT...` |
| 14 | `bluestein_fallback` | `ComplexFFT` prime `> 7` Bluestein fallback | **CAUGHT** | `ComplexFFT matches direct O(N^2) DFT...` |
| 15 | `realfft_unpack_mid` | `RealFFT.unpack` `H/2` midpoint sign | **CAUGHT** | `RealFFT forward and inverse match direct DFT...` |
| 16 | `realfft_unpack_conj` | `RealFFT.unpack` mirror bin `H-k` sign | **CAUGHT** | `RealFFT forward and inverse match direct DFT...` |
| 17 | `realfft_pack_dc_sign` | `RealFFT.packConj` DC/Nyquist sign | **CAUGHT** | `RealFFT forward and inverse match direct DFT...` |
| 18 | `realfft_pack_conj_sign` | `RealFFT.packConj` conjugate imag sign | **CAUGHT** | `RealFFT forward and inverse match direct DFT...` |
| 19 | `realfft_inv_even_imag` | `RealFFT.inverse` even odd-sample imag sign | **CAUGHT** | `RealFFT forward and inverse match direct DFT...` |
| 20 | `realfft_inv_odd_conj` | `RealFFT.inverse` odd-`n` Hermitian mirror | **CAUGHT** | `RealFFT forward and inverse match direct DFT...` |
| 21 | `stft_zero_snap_re` | `stft` `< 1e-10` real zero-snap | **CAUGHT** | `edge cases: silence (+0 snap)...` |
| 22 | `stft_zero_snap_im` | `stft` `< 1e-10` imag zero-snap | **CAUGHT** | `edge cases: silence (+0 snap)...` |

## 6. Two-Reference Numerical Comparison (`rattle_opt/bench/two_ref_compare.cjs`)

Compared across all 7 RE-USE sample rates against:
- **Reference 1 (Compatibility):** Unmodified `upstream/main` (`Bluestein` + iterative-twiddle `fft2`)
- **Reference 2 (Independent Accuracy):** Direct `O(N^2)` Float64 real DFT

| `sr` (Hz) | `nFft` | Differing `f32` STFT bins (out of total) | Max compat STFT diff | Closer / Farther vs `O(N^2)` DFT | Differing `f32` iSTFT samples | Max roundtrip err | Upstream `f64` RMS vs `O(N^2)` DFT | Candidate `f64` RMS vs `O(N^2)` DFT |
|---:|---:|---:|---:|---|---:|---:|---:|---:|
| 8,000 | 320 | `0 / 3,220` | `0` | `0 / 0` | `0 / 360` | `7.45e-9` | `6.09e-14` | **`3.95e-14`** |
| 16,000 | 640 | `0 / 6,420` | `0` | `0 / 0` | `0 / 720` | `1.49e-8` | `1.23e-13` | **`1.09e-13`** |
| 22,050 | 882 | `0 / 8,840` | `0` | `0 / 0` | `0 / 990` | `1.49e-8` | `2.00e-13` | **`1.82e-13`** |
| 24,000 | 960 | `0 / 9,620` | `0` | `0 / 0` | `0 / 1,080` | `1.49e-8` | `1.96e-13` | **`1.85e-13`** |
| 32,000 | 1,280 | `1 / 12,820` | `7.28e-12` (1 ULP) | **`1 / 0`** (`ca == ref32`) | `0 / 1,440` | `7.45e-9` | `4.25e-13` | **`3.19e-13`** |
| 44,100 | 1,764 | `0 / 17,660` | `0` | `0 / 0` | `0 / 1,980` | `1.49e-8` | `6.02e-13` | **`5.14e-13`** |
| 48,000 | 1,920 | `0 / 19,220` | `0` | `0 / 0` | `0 / 2,160` | `1.49e-8` | `6.68e-13` | **`5.66e-13`** |

**Verdict:** Across **77,800** Float32 STFT bins and **8,730** Float32 iSTFT samples, **77,799/77,800 STFT bins** and **8,730/8,730 iSTFT samples** are bit-identical to upstream. On the single differing bin (`32 kHz`, `idx=891 re`, 1 Float32 ULP `7.28e-12`), our precomputed-twiddle Stockham candidate matches the exact `O(N^2)` DFT (`ref32`) while upstream drifted by 1 ULP. In raw Float64, our candidate achieves strictly lower RMS error against the exact `O(N^2)` DFT on all 7/7 sample rates.

## 7. Pinned CPU-0 Multi-Arm Benchmarks (`rattle_opt/bench/bench_ab.cjs`)

**Methodology:** Paired interleaved A/B benchmark (`A->B` on even rounds, `B->A` on odd rounds) pinned to CPU 0 (`taskset -c 0`), 24 measured rounds after 3 warmup rounds, on 4-second audio chunks (`chunkSeconds = 4` default in `enhance()`, `T = 801..802` frames per call), executing both arms in the JS engine's native global realm (matching browser Web Worker `importScripts()`).
*(Diagnostic note: an initial benchmark harness using `node:vm` showed an artificial +100 ms in V8 / +35 ms in Bun on `stft()` alone due to `node:vm`'s global-proxy lookup penalty on 1.54M `Math.abs` calls; switching the benchmark loader to native realm via `new Function(...)` matched real Web Worker execution and also confirmed native `Math.abs` is faster than a two-comparison branch because V8/JSC emit a single hardware `fabs`/`vandpd` instruction.)*

### 7a. Node.js `v26.15.1` (V8) — 4-Second Chunk, `taskset -c 0`, 24 Rounds

| `sr` (Hz) | `nFft` | Upstream `stft` med (IQR) | Opt `stft` med (IQR) | `stft` Speedup | Upstream `istft` med (IQR) | Opt `istft` med (IQR) | `istft` Speedup | Upstream Total med [min–max] | Opt Total med [min–max] | Total Speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8,000 | 320 | 28.05 ms (0.66) | 2.15 ms (0.40) | **13.08x** | 28.21 ms (0.53) | 2.14 ms (0.05) | **13.16x** | 56.24 ms [55.63–63.45] | 4.31 ms [3.90–10.33] | **13.05x** |
| 16,000 | 640 | 60.35 ms (1.68) | 3.69 ms (0.09) | **16.37x** | 60.69 ms (1.44) | 3.71 ms (0.39) | **16.37x** | 120.71 ms [118.82–143.04] | 7.39 ms [7.30–12.93] | **16.34x** |
| 22,050 | 882 | 61.68 ms (1.75) | 5.77 ms (0.17) | **10.68x** | 62.51 ms (3.92) | 5.85 ms (0.15) | **10.68x** | 124.66 ms [120.02–138.78] | 11.66 ms [11.47–17.33] | **10.69x** |
| 24,000 | 960 | 61.67 ms (2.39) | 5.93 ms (0.06) | **10.39x** | 62.58 ms (1.57) | 5.97 ms (0.06) | **10.48x** | 123.62 ms [121.94–142.78] | 11.92 ms [11.78–16.01] | **10.37x** |
| 32,000 | 1,280 | 129.63 ms (4.11) | 7.79 ms (0.16) | **16.64x** | 129.83 ms (4.92) | 7.96 ms (0.10) | **16.30x** | 259.88 ms [254.76–272.89] | 15.78 ms [15.51–21.77] | **16.46x** |
| 44,100 | 1,764 | 131.86 ms (6.23) | 12.61 ms (0.23) | **10.46x** | 132.65 ms (4.78) | 12.83 ms (0.12) | **10.34x** | 267.09 ms [256.44–286.21] | 25.46 ms [25.27–30.42] | **10.49x** |
| 48,000 | 1,920 | 133.33 ms (5.48) | 12.01 ms (0.53) | **11.10x** | 134.85 ms (6.03) | 12.17 ms (4.69) | **11.08x** | 268.22 ms [260.36–279.08] | 24.60 ms [23.92–31.81] | **10.90x** |

### 7b. Bun `1.5.0` (JavaScriptCore) — 4-Second Chunk, `taskset -c 0`, 24 Rounds

| `sr` (Hz) | `nFft` | Upstream `stft` med (IQR) | Opt `stft` med (IQR) | `stft` Speedup | Upstream `istft` med (IQR) | Opt `istft` med (IQR) | `istft` Speedup | Upstream Total med [min–max] | Opt Total med [min–max] | Total Speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8,000 | 320 | 22.22 ms (0.33) | 1.30 ms (0.17) | **17.04x** | 22.42 ms (0.27) | 1.28 ms (0.13) | **17.56x** | 44.76 ms [44.23–46.20] | 2.61 ms [2.49–5.14] | **17.17x** |
| 16,000 | 640 | 48.07 ms (0.61) | 2.95 ms (0.35) | **16.30x** | 48.06 ms (0.92) | 2.79 ms (0.16) | **17.22x** | 96.31 ms [95.20–99.86] | 5.76 ms [4.73–7.84] | **16.72x** |
| 22,050 | 882 | 48.83 ms (0.72) | 5.23 ms (0.79) | **9.33x** | 48.92 ms (0.50) | 4.94 ms (0.62) | **9.91x** | 97.74 ms [96.98–101.25] | 10.20 ms [8.77–14.77] | **9.58x** |
| 24,000 | 960 | 49.69 ms (1.42) | 5.21 ms (0.88) | **9.54x** | 49.88 ms (1.19) | 4.70 ms (0.67) | **10.61x** | 99.03 ms [97.27–118.34] | 9.92 ms [8.20–13.14] | **9.98x** |
| 32,000 | 1,280 | 102.60 ms (1.56) | 6.89 ms (0.65) | **14.89x** | 102.51 ms (1.67) | 6.22 ms (0.81) | **16.49x** | 205.83 ms [203.54–1382.39] | 13.09 ms [10.76–13.42] | **15.73x** |
| 44,100 | 1,764 | 105.10 ms (1.22) | 11.74 ms (0.34) | **8.95x** | 105.61 ms (1.21) | 10.70 ms (0.84) | **9.87x** | 210.47 ms [207.82–227.60] | 22.37 ms [18.77–23.04] | **9.41x** |
| 48,000 | 1,920 | 106.51 ms (2.32) | 10.66 ms (0.19) | **9.99x** | 106.75 ms (0.92) | 9.77 ms (0.21) | **10.93x** | 213.08 ms [210.97–220.84] | 20.43 ms [19.91–22.92] | **10.43x** |

## 8. Cost Accounting & End-to-End Verification Gate

- **Upstream topic branch diff (`opt/webgpu-stft-fft` vs `upstream/main`):**
  - `lib/speech-cleanup/re-use-webgpu.js`: `+631 / -26` lines (net `+605` lines), zero external dependencies, classic Web Worker global scope preserved.
  - `tests/speech-cleanup-webgpu-stft.test.cjs`: `+360` lines (13 tests, zero external dependencies).
  - Zero `rattle_opt/` files, zero workflow edits, zero unrelated tool edits.
- **Memory cost:** ~69 KB per cached 48 kHz plan + Hann window; bounded 16-entry `Map` cache `< 1.1 MB` worst-case; eliminates upstream's ~131 KB per-call `Bluestein` allocations and per-swap array allocations.
- **End-to-end check (`./rattle_opt/scripts/check.sh`):** **PASS (9/9, exit 0)**:
  1. `bazel test --nocache_test_results //base:simonw_tools_base_test //opt:simonw_tools_opt_test` -> 2/2 PASSED
  2. `bazel build //:simonw_tools_bridge //:libsimonw_tools_rattle.so` -> SUCCEEDED
  3. `dup_scan.py --min 2 --extra rattle_opt` -> exit 0 (0 duplicates)
  4. `objdump -d` audit -> `kernel_ud2=0`, `proved_kernel_traps=0`, `opt_avx2_ymm_insns=209`, `runtime_stubs={'_overflow': 1, '_panic': 1}`
  5. `verify_ffi.py` -> PASS (0 ULP across 43 cases; `2.20e-15` rel vs `numpy.fft.rfft`)
  6. `node --check lib/speech-cleanup/re-use-webgpu.js` -> PASS
  7. `node --test tests/speech-cleanup-webgpu-stft.test.cjs tests/blog-to-newsletter-index.test.cjs` -> 15/15 PASS
  8. `bun test tests/speech-cleanup-webgpu-stft.test.cjs` -> 13/13 PASS
  9. `uv run pytest tests/test_build_tags.py` -> 31/31 PASS
