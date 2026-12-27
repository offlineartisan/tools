'use strict';
// Deterministic STFT/iSTFT oracle & pinned benchmark runner for Node (V8) and Bun (JSC).
// Usage:
//   node rattle_opt/bench/bench_stft.cjs --script lib/speech-cleanup/re-use-webgpu.js --mode bench --rounds 20
//   node rattle_opt/bench/bench_stft.cjs --script lib/speech-cleanup/re-use-webgpu.js --mode oracle

const fs = require('node:fs');
const crypto = require('node:crypto');

const RATES = [8000, 16000, 22050, 24000, 32000, 44100, 48000];

function parseArgs(argv) {
  const args = { script: 'lib/speech-cleanup/re-use-webgpu.js', mode: 'bench', rounds: 20, warmup: 3, seconds: 4, rates: RATES };
  for (let i = 2; i < argv.length; i++) {
    const k = argv[i];
    if (k === '--script') args.script = argv[++i];
    else if (k === '--mode') args.mode = argv[++i];
    else if (k === '--rounds') args.rounds = Number(argv[++i]);
    else if (k === '--warmup') args.warmup = Number(argv[++i]);
    else if (k === '--seconds') args.seconds = Number(argv[++i]);
    else if (k === '--rates') args.rates = argv[++i].split(',').map(Number);
  }
  return args;
}

function loadWorkerScript(filePath) {
  const code = fs.readFileSync(filePath, 'utf8');
  const factory = new Function(
    'GPUBufferUsage',
    'GPUMapMode',
    `${code}\nreturn { stft, istft, stftParams, hann };\n//# sourceURL=${filePath}`,
  );
  return factory({}, {});
}

// Deterministic xorshift32 + multi-tone speech-like test signal in Float32Array.
function makeSignal(len, seed) {
  const x = new Float32Array(len);
  let s = seed >>> 0;
  for (let i = 0; i < len; i++) {
    s ^= s << 13; s >>>= 0;
    s ^= s >>> 17; s >>>= 0;
    s ^= s << 5; s >>>= 0;
    const noise = ((s >>> 0) / 4294967296 - 0.5) * 0.25;
    const tone = 0.4 * Math.sin(0.031 * i) + 0.25 * Math.cos(0.173 * i + 0.4) + 0.1 * Math.sin(0.619 * i);
    x[i] = tone + noise;
  }
  return x;
}

function sha256Typed(arr) {
  const buf = Buffer.from(arr.buffer, arr.byteOffset, arr.byteLength);
  return crypto.createHash('sha256').update(buf).digest('hex');
}

function stats(samples) {
  const s = [...samples].sort((a, b) => a - b);
  const n = s.length;
  const median = n % 2 ? s[(n - 1) >> 1] : 0.5 * (s[(n >> 1) - 1] + s[n >> 1]);
  const q1 = s[Math.floor((n - 1) * 0.25)];
  const q3 = s[Math.floor((n - 1) * 0.75)];
  return { median, iqr: q3 - q1, min: s[0], max: s[n - 1] };
}

// Exact O(N^2) real-input DFT on a single frame for independent accuracy reference.
function naiveRfft(frame) {
  const n = frame.length;
  const F = (n >> 1) + 1;
  const re = new Float64Array(F);
  const im = new Float64Array(F);
  for (let k = 0; k < F; k++) {
    let sr = 0, si = 0;
    const base = (-2 * Math.PI * k) / n;
    for (let j = 0; j < n; j++) {
      const ang = base * j;
      sr += frame[j] * Math.cos(ang);
      si += frame[j] * Math.sin(ang);
    }
    re[k] = sr;
    im[k] = (k === 0 || (n % 2 === 0 && k === F - 1)) ? 0 : si;
  }
  return { re, im };
}

function naiveStft(x, nFft, hop) {
  const half = nFft / 2, N = x.length;
  const padded = new Float64Array(N + nFft);
  for (let i = 0; i < padded.length; i++) {
    let j = i - half;
    if (j < 0) j = -j;
    if (j >= N) j = 2 * (N - 1) - j;
    padded[i] = x[j];
  }
  const T = 1 + Math.floor(N / hop), F = half + 1;
  const win = new Float64Array(nFft);
  for (let i = 0; i < nFft; i++) win[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / nFft);
  const fr = new Float64Array(nFft);
  const re64 = new Float64Array(F * T), im64 = new Float64Array(F * T);
  const re32 = new Float32Array(F * T), im32 = new Float32Array(F * T);
  for (let t = 0; t < T; t++) {
    for (let i = 0; i < nFft; i++) fr[i] = padded[t * hop + i] * win[i];
    const d = naiveRfft(fr);
    for (let f = 0; f < F; f++) {
      const rv = Math.abs(d.re[f]) < 1e-10 ? 0 : d.re[f];
      const iv = Math.abs(d.im[f]) < 1e-10 ? 0 : d.im[f];
      re64[f * T + t] = rv;
      im64[f * T + t] = iv;
      re32[f * T + t] = rv;
      im32[f * T + t] = iv;
    }
  }
  return { re64, im64, re32, im32, F, T };
}

function runBench(ctx, args) {
  const runtime = typeof Bun !== 'undefined' ? `bun-${Bun.version}` : `node-${process.version}`;
  const results = [];
  for (const sr of args.rates) {
    const { nFft, hop } = ctx.stftParams(sr);
    const wav = makeSignal(Math.floor(args.seconds * sr), 0x9e3779b9 ^ sr);
    let spec;
    // Warmup
    for (let w = 0; w < args.warmup; w++) {
      spec = ctx.stft(wav, nFft, hop);
      ctx.istft(spec.re, spec.im, spec.F, spec.T, nFft, hop);
    }
    const stftMs = [];
    const istftMs = [];
    const totalMs = [];
    let sink = 0;
    for (let r = 0; r < args.rounds; r++) {
      const t0 = performance.now();
      spec = ctx.stft(wav, nFft, hop);
      const t1 = performance.now();
      const out = ctx.istft(spec.re, spec.im, spec.F, spec.T, nFft, hop);
      const t2 = performance.now();
      stftMs.push(t1 - t0);
      istftMs.push(t2 - t1);
      totalMs.push(t2 - t0);
      sink += out[0] + spec.re[0];
    }
    results.push({
      runtime,
      sr,
      nFft,
      hop,
      F: spec.F,
      T: spec.T,
      seconds: args.seconds,
      rounds: args.rounds,
      stft: stats(stftMs),
      istft: stats(istftMs),
      total: stats(totalMs),
      sink,
    });
  }
  console.log(JSON.stringify({ runtime, script: args.script, seconds: args.seconds, rounds: args.rounds, results }, null, 2));
}

function runOracle(ctx, args) {
  const out = [];
  for (const sr of args.rates) {
    const { nFft, hop } = ctx.stftParams(sr);
    // 10 frames (small enough for exact O(N^2) DFT in <1s, large enough to exercise reflect pad + OLA)
    const len = hop * 9 + Math.floor(hop / 2);
    const wav = makeSignal(len, 0x12345678 ^ sr);
    const s = ctx.stft(wav, nFft, hop);
    const rec = ctx.istft(s.re, s.im, s.F, s.T, nFft, hop);
    const ref = naiveStft(wav, nFft, hop);

    let maxErrRe64 = 0, maxErrIm64 = 0, maxErrRe32 = 0, maxErrIm32 = 0;
    for (let i = 0; i < s.re.length; i++) {
      maxErrRe64 = Math.max(maxErrRe64, Math.abs(s.re[i] - ref.re64[i]));
      maxErrIm64 = Math.max(maxErrIm64, Math.abs(s.im[i] - ref.im64[i]));
      maxErrRe32 = Math.max(maxErrRe32, Math.abs(s.re[i] - ref.re32[i]));
      maxErrIm32 = Math.max(maxErrIm32, Math.abs(s.im[i] - ref.im32[i]));
    }
    let maxRtErr = 0;
    const cmpLen = Math.min(wav.length, rec.length);
    for (let i = 0; i < cmpLen; i++) {
      maxRtErr = Math.max(maxRtErr, Math.abs(rec[i] - wav[i]));
    }
    out.push({
      sr, nFft, hop, len, F: s.F, T: s.T,
      stftReSha256: sha256Typed(s.re),
      stftImSha256: sha256Typed(s.im),
      istftWavSha256: sha256Typed(rec),
      maxErrVsNaiveF32_re: maxErrRe32,
      maxErrVsNaiveF32_im: maxErrIm32,
      maxErrVsNaiveF64_re: maxErrRe64,
      maxErrVsNaiveF64_im: maxErrIm64,
      maxRoundtripErr: maxRtErr,
    });
  }
  console.log(JSON.stringify(out, null, 2));
}

const args = parseArgs(process.argv);
const ctx = loadWorkerScript(args.script);
if (args.mode === 'oracle') runOracle(ctx, args);
else runBench(ctx, args);
