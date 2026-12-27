# Target Sheet — `simonw/tools` (`lib/speech-cleanup/re-use-webgpu.js`)

## 1. Repository & Upstream Policy

- **Upstream repository:** `https://github.com/simonw/tools`
- **Fork repository:** `https://github.com/offlineartisan/tools`
- **Integration / PR base branch:** `main` (HEAD `d1d2f4265983fe761bfacbbbd808e1bbb8b1fc47` at audit time)
- **License audit:**
  - Repository root `LICENSE`: **Apache License 2.0**
  - Target file `lib/speech-cleanup/re-use-webgpu.js` (lines 1-28): **MIT License** (`Copyright (c) 2026 geronimo`, adapted from `https://github.com/geronimi73/re-use-demo`).
  - Sibling files in `lib/speech-cleanup/` (`re-use.wasm` / Rust CPU engine): Apache-2.0 (`altunenes/re-use-rs`); untouched by this work.
  - Other tools in the repo (including `lib/webperl/`): strictly out of scope and untouched.
  - **Copyleft status:** Purely permissive (MIT target file inside Apache-2.0 repository). Zero copyleft boundaries triggered.
- **Work in flight:** 0 open PRs touching `lib/speech-cleanup/re-use-webgpu.js` or `speech-cleanup.html`. Most recent commit touching the target is `38ab85abfd21c91f214798c7d2f8692ec03f943f` (`speech-cleanup.html: clean up speech with NVIDIA RE-USE (#367)`).
- **CI & test gates (`.github/workflows/test.yml`, `AGENTS.md`):**
  - Python suite via `uv run pytest` (notably `tests/test_build_tags.py` verifying deterministic HTML/JS tagging for GitHub Pages).
  - Node built-in test runner convention seen in `tests/blog-to-newsletter-index.test.cjs` (`node:test`, `node:assert/strict`, `node:vm`, `.cjs` suffix, zero npm dependencies).
  - CI policy: never modify `.github/workflows/`.
- **Coding conventions & script constraints:**
  - `lib/speech-cleanup/re-use-webgpu.js` is a **classic Web Worker script** loaded via `importScripts(gpuScript)` in `speech-cleanup.html:206`.
  - **Zero dependencies**, **no `import` / `export` syntax**, all top-level entry points (`ReuseGPU`, `enhanceSegment`, `enhance`, `stft`, `istft`, `stftParams`, `hann`, `fft2`, `Bluestein`, `findAdapter`, `parseSafetensors`, `packWeights`, `tensorSizes`, `largestBufferBytes`, `fitChunkSeconds`) remain cleanly in global scope.
  - 2-space indentation, double quotes in `re-use-webgpu.js`, concise inline comments, `Float64Array` internal FFT/STFT math returning `Float32Array` spectrograms/waveforms.

## 2. Intended Execution Environments & Build Matrix

| Target / Runtime | Hot-Path Backend | JS Engine / Arch | Default FP Contraction | Memory / Stack Constraints | Verification Method |
|---|---|---|---|---|---|
| Browser Web Worker (Chrome / Edge) | Classic `importScripts()` JS STFT/iSTFT on CPU + WebGPU model | V8 (x86-64 / ARM64) | None (ECMAScript binary64 non-FMA IEEE-754) | Mobile Safari tab memory budget (~350 MB/chunk); keep plan caches small/bounded | Verified via Node.js V8 (`v26.15.1`) native + `vm` classic-script Web Worker harness |
| Browser Web Worker (Safari / WebKit) | Classic `importScripts()` JS STFT/iSTFT on CPU + WebGPU model | JavaScriptCore (ARM64 / x86-64) | None (ECMAScript binary64 non-FMA IEEE-754) | Same bounded cache budget (<= 16 plans) | Verified via Bun JSC (`v1.5.0`) native on x86-64 Linux (ARM64 mobile not locally attached: labeled not tested on real ARM hardware) |
| Node.js CLI / Test Runner | `node:vm` / `node:test` loading `re-use-webgpu.js` | V8 (`v26.15.1`, x86-64 Linux) | None (IEEE-754 binary64) | Minimal heap allocation; reusable scratch per cached plan | **Run** natively (pinned CPU-0 on AMD Ryzen 9 7900X3D) |
| Bun Runtime | `bun` executing `re-use-webgpu.js` | JavaScriptCore (`v1.5.0`, x86-64 Linux) | None (IEEE-754 binary64) | Same bounded plan & window caches | **Run** natively (pinned CPU-0 on AMD Ryzen 9 7900X3D) |
| Rattle Proved Reference (`rattle_opt/` only) | Proved `x86_64-linux` AVX2 `f64x4` shared library (`libsimonw_tools_rattle.so`) | Rattle / LLVM `-O3` whole-program (x86-64 Linux) | Strict non-FMA `cmul64` / `conj_cmul64` (`0 ULP` match to JS) | Zero heap allocation; explicit `(ptr, len)` slices | **Run** natively (`bazel test` proofs + Python `ctypes` FFI parity vs Node JS) |

## 3. Configuration Options

`lib/speech-cleanup/re-use-webgpu.js` has no compile-time build flags. Its runtime parameters are:

| Option / Parameter | Default | Effect on Output | Effect on Speed / Memory | Upstream Tests / Callers |
|---|---|---|---|---|
| `sr` (sample rate) | `auto` (matched from WAV in `RATES = [8000, 16000, 22050, 24000, 32000, 44100, 48000]`) | Sets `nFft = makeEven(floor(320 * sr / 8000))`, `hop = makeEven(floor(40 * sr / 8000))`, `F = nFft / 2 + 1` | Larger `sr` scales `nFft` from `320` to `1920` (5 ms hop across all rates, ~801 frames per 4 s chunk) | `speech-cleanup.html:251`, `stftParams(sr)` |
| `chunkSeconds` | `4` in `enhance()` (`5` desktop / `1..5` mobile in `speech-cleanup.html`) | Splits long audio with linear/Hann crossfade | Controls `T = 1 + floor(N / hop)` per `stft`/`istft` call and number of repeated calls hitting plan/window cache | `enhance()` (`re-use-webgpu.js:1148`), `speech-cleanup.html:435` |
| `nFft` (arbitrary direct callers of `stft`/`istft`/`RealFFT`/`ComplexFFT`) | Even 7-smooth for all 7 RE-USE rates (`H = nFft / 2` factors strictly into `{2, 3, 4, 5, 7}`) | Exact centered reflect-padded Hann STFT / OLA iSTFT | 7-smooth `H` uses Stockham mixed-radix (`4, 2, 3, 5, 7`) + half-size R2C/C2R; prime factors `> 7` fall back to cached `Bluestein` | Direct unit tests in `tests/speech-cleanup-webgpu-stft.test.cjs` |
| Plan & Hann window caches | Bounded `Map` (max 16 entries) | Bit-identical output vs uncached fresh plan (scratch buffers never escape) | Eliminates repeated twiddle/Hann `cos`/`sin` table allocation across chunks | Warm/cold benchmark coverage + non-aliasing unit test |

### Exact RE-USE STFT Dimensions Across All 7 Sample Rates

| `sr` (Hz) | `nFft` | `hop` | `F = nFft/2 + 1` | `H = nFft/2` | `H` Factorization | Upstream Bluestein `m` | `T` (4 s chunk) |
|---:|---:|---:|---:|---:|---|---:|---:|
| 8,000 | 320 | 40 | 161 | 160 | `4 * 4 * 2 * 5` | 1,024 | 801 |
| 16,000 | 640 | 80 | 321 | 320 | `4 * 4 * 4 * 5` | 2,048 | 801 |
| 22,050 | 882 | 110 | 442 | 441 | `3 * 3 * 7 * 7` | 2,048 | 802 |
| 24,000 | 960 | 120 | 481 | 480 | `4 * 4 * 2 * 3 * 5` | 2,048 | 801 |
| 32,000 | 1,280 | 160 | 641 | 640 | `4 * 4 * 4 * 2 * 5` | 4,096 | 801 |
| 44,100 | 1,764 | 220 | 883 | 882 | `2 * 3 * 3 * 7 * 7` | 4,096 | 802 |
| 48,000 | 1,920 | 240 | 961 | 960 | `4 * 4 * 4 * 3 * 5` | 4,096 | 801 |

## 4. Shipped-Build Impact Truth Table

| Caller / Path | Executes `lib/speech-cleanup/re-use-webgpu.js` STFT/iSTFT? | Notes |
|---|---|---|
| `speech-cleanup.html` -> Web Worker (`engine === "webgpu"`, default when WebGPU available) -> `enhanceSegment(gpu, x, rate)` | **YES** (every chunk calls `stft()` then GPU `model.run()` then `istft()`) | Persistent Web Worker reuses cached `RealFFT` & `hann` plans across all chunks of a file |
| Direct callers of `enhance(model, wav, sr)` (`re-use-webgpu.js:1148`) | **YES** (every 4 s chunk calls `enhanceSegment` -> `stft` + `istft`) | Directly benefits from both half-size mixed-radix FFT and bounded plan caching |
| Direct callers of `stft()`, `istft()`, `fft2()`, `Bluestein` | **YES** | All public symbols preserved in global scope; `fft2` also cleaned up (scalar swap) |
| `speech-cleanup.html` -> Web Worker (`engine === "wasm"`, CPU fallback) | **NO** (bypasses `re-use-webgpu.js`; executes `lib/speech-cleanup/re-use.wasm`) | Never claim gains for the WASM CPU fallback |

## 5. Numerical & Cross-Backend API Contract

- **Regime:** **Regime C** (end-to-end STFT/iSTFT algebraic equivalence over `ℚ` / IEEE-754 binary64 with explicit error bounds) combined with **Regime B (`0 ULP` non-FMA IEEE-754 binary64)** between the proved Rattle kernels (`r2c_unpack_batch_opt`, `c2r_pack_conj_batch_opt`, `stockham_radix4_stage_opt`) and the corresponding JavaScript kernels in `lib/speech-cleanup/re-use-webgpu.js`.
- **Two independent references:**
  1. **Compatibility reference (unmodified upstream `lib/speech-cleanup/re-use-webgpu.js` at `d1d2f426`):** `Bluestein` over iterative-twiddle `fft2`. Outputs are compared bin-by-bin (`Float32Array` STFT `re`/`im`) and sample-by-sample (`Float32Array` iSTFT waveform) across all 7 RE-USE sample rates. Expected compatibility tolerance: `< 1e-5` max abs diff in `Float32Array` (driven by upstream's iterative twiddle drift vs precomputed twiddles and `f64 -> f32` rounding near ties).
  2. **Independent accuracy reference (direct `O(N^2)` real-input DFT in `Float64Array` and `numpy.fft.rfft`):** Computed independently without either upstream's `Bluestein` or our Stockham FFT. Required accuracy:
     - Raw `RealFFT.forward` / `RealFFT.inverse` in `Float64Array`: `< 1e-12` (`< 1e-13` normalized) vs direct `O(N^2)` DFT and `numpy.fft.rfft`.
     - `stft()` `Float32Array` output vs `Float32Array`-rounded direct `O(N^2)` STFT: `< 1e-5` (and equal or strictly more accurate than unmodified upstream!).
     - `stft() -> istft()` roundtrip waveform reconstruction: `< 1e-6` max abs error across all 7 sample rates.
- **Exact behavioral invariants preserved:**
  - Centered reflect padding: `j = i - half; if (j < 0) j = -j; if (j >= N) j = 2 * (N - 1) - j;`
  - Periodic Hann window: `0.5 - 0.5 * Math.cos((2 * Math.PI * i) / n)`
  - DC (`f = 0`) and Nyquist (`f = half`) imaginary parts explicitly zeroed in `stft()` and ignored in `istft()`
  - Zero-snapping in `stft()`: `Math.abs(v) < 1e-10 ? 0 : v` (produces `+0`, never `-0`)
  - OLA normalization in `istft()`: `out[i + half] / (w > 1e-11 ? w : 1)`
  - Return types: `stft()` -> `{ re: Float32Array, im: Float32Array, F, T }`, `istft()` -> `Float32Array(hop * (T - 1))`
  - Non-aliasing: consecutive calls return fresh output typed arrays even when reusing cached FFT/window plans.
  - Odd/prime fallback: `ComplexFFT(n)` handles any `n >= 1` (using `Bluestein` for any remaining factor `> 7`), and `RealFFT(n)` handles odd `n` cleanly via `ComplexFFT(n)` fallback.

## 6. Memory & Stack Budget

- JavaScript runs in garbage-collected V8/JSC Web Workers rather than fixed C thread stacks; primary constraint is heap churn and Mobile Safari tab memory (~350 MB/chunk for GPU/WASM buffers).
- **Per-plan memory budget:** For the largest rate (`sr = 48000`, `nFft = 1920`, `H = 960`):
  - `RealFFT(1920)` scratch + twiddles: `zr, zi` (`2 * 960 * 8 B`), `tmpR, tmpI` (`2 * 960 * 8 B`), unpack twiddles (`2 * 480 * 8 B`), Stockham stage twiddles (`~2 * 960 * 8 B`), `hann(1920)` (`1920 * 8 B`) -> **~69 KB total per cached sample rate**.
  - Bounded `Map` cache (max 16 entries): **< 1.1 MB worst-case** even if all 7 rates + 9 custom sizes are cached simultaneously, versus upstream's per-call allocation of `new Bluestein(1920)` (~131 KB allocated and discarded on every single `stft()` and `istft()` call!).
  - Zero per-frame temporary allocations inside `fft2`, `ComplexFFT`, `RealFFT`, `stft`, and `istft` inner loops (eliminates upstream's `[re[i], re[j]] = [re[j], re[i]]` destructuring array swaps in `fft2`).

## 7. Role of Rattle on Each Target

- **x86-64 Linux (`rattle_opt/`, branch `rattle-opt` only):**
  - Formally proved (`#![total]`, `proved = True`, 0 axioms, 0 `unsafe`) scalar (`simonw_tools_base`) and AVX2 `f64x4` SIMD (`simonw_tools_opt`) kernels for Hermitian `r2c_unpack_batch_opt`, inverse conjugate `c2r_pack_conj_batch_opt`, Stockham radix-3/4/5 butterflies (with exact `ℚ` equivalence to direct complex DFT sums), and slice-level `stockham_radix4_stage_opt` (including `m == 1` unit-twiddle fast path).
  - Compiled to `libsimonw_tools_rattle.so` (`-O3`, whole-program, 0 `ud2` traps) and cross-checked via Python `ctypes` FFI against the JS backport (`0 ULP` parity on non-FMA binary64 kernels).
- **Browser Web Worker (V8 / JSC / SpiderMonkey), Node.js, Bun (clean topic branch `opt/webgpu-stft-fft`):**
  - Ships pure, zero-dependency, idiomatic JavaScript inside `lib/speech-cleanup/re-use-webgpu.js` and `tests/speech-cleanup-webgpu-stft.test.cjs`. Zero Rattle files or dependencies ever enter the upstream topic branch. The JS backport is **not** called "formally verified"; formal proofs apply strictly to the x86-64 Linux Rattle crates in `rattle_opt/`.
