'use strict';
// Paired interleaved A/B benchmark on pinned CPU-0 for Node (V8) and Bun (JSC).
// Compares unmodified upstream/main (arm A) vs working-tree candidate (arm B)
// on 4-second chunks across all 7 RE-USE sample rates, alternating A->B / B->A.
//
// Usage:
//   taskset -c 0 node rattle_opt/bench/bench_ab.cjs --rounds 24 --warmup 3 --seconds 4
//   taskset -c 0 bun  rattle_opt/bench/bench_ab.cjs --rounds 24 --warmup 3 --seconds 4

const fs = require('node:fs');
const { execFileSync } = require('node:child_process');

const RATES = [8000, 16000, 22050, 24000, 32000, 44100, 48000];

function parseArgs(argv) {
  const args = {
    baseRef: 'upstream/main',
    script: 'lib/speech-cleanup/re-use-webgpu.js',
    rounds: 24,
    warmup: 3,
    seconds: 4,
    rates: RATES,
  };
  for (let i = 2; i < argv.length; i++) {
    const k = argv[i];
    if (k === '--base-ref') args.baseRef = argv[++i];
    else if (k === '--script') args.script = argv[++i];
    else if (k === '--rounds') args.rounds = Number(argv[++i]);
    else if (k === '--warmup') args.warmup = Number(argv[++i]);
    else if (k === '--seconds') args.seconds = Number(argv[++i]);
    else if (k === '--rates') args.rates = argv[++i].split(',').map(Number);
  }
  return args;
}

// Execute classic Web Worker script in the engine's native global realm
// (matching browser Worker importScripts() without node:vm global proxy overhead).
function loadFromCode(code, filename) {
  const factory = new Function(
    'GPUBufferUsage',
    'GPUMapMode',
    `${code}\nreturn { stft, istft, stftParams };\n//# sourceURL=${filename}`,
  );
  return factory({}, {});
}

function makeSignal(len, seed) {
  const x = new Float32Array(len);
  let s = seed >>> 0;
  for (let i = 0; i < len; i++) {
    s ^= s << 13; s >>>= 0;
    s ^= s >>> 17; s >>>= 0;
    s ^= s << 5; s >>>= 0;
    const noise = ((s >>> 0) / 4294967296 - 0.5) * 0.25;
    x[i] = 0.4 * Math.sin(0.031 * i) + 0.25 * Math.cos(0.173 * i + 0.4) + 0.1 * Math.sin(0.619 * i) + noise;
  }
  return x;
}

function stats(samples) {
  const s = [...samples].sort((a, b) => a - b);
  const n = s.length;
  const median = n % 2 ? s[(n - 1) >> 1] : 0.5 * (s[(n >> 1) - 1] + s[n >> 1]);
  const q1 = s[Math.floor((n - 1) * 0.25)];
  const q3 = s[Math.floor((n - 1) * 0.75)];
  return { median, iqr: q3 - q1, min: s[0], max: s[n - 1] };
}

function timeOnce(api, wav, nFft, hop) {
  const t0 = performance.now();
  const spec = api.stft(wav, nFft, hop);
  const t1 = performance.now();
  const out = api.istft(spec.re, spec.im, spec.F, spec.T, nFft, hop);
  const t2 = performance.now();
  return {
    stft: t1 - t0,
    istft: t2 - t1,
    total: t2 - t0,
    F: spec.F,
    T: spec.T,
    sink: out[0] + spec.re[0],
  };
}

const args = parseArgs(process.argv);
const runtime = typeof Bun !== 'undefined' ? `bun-${Bun.version}` : `node-${process.version}`;
const baseCode = execFileSync('git', ['show', `${args.baseRef}:${args.script}`], { encoding: 'utf8' });
const candCode = fs.readFileSync(args.script, 'utf8');
const baseApi = loadFromCode(baseCode, 'upstream-re-use-webgpu.js');
const candApi = loadFromCode(candCode, 'candidate-re-use-webgpu.js');

const results = [];
for (const sr of args.rates) {
  const { nFft, hop } = candApi.stftParams(sr);
  const wav = makeSignal(Math.floor(args.seconds * sr), 0x9e3779b9 ^ sr);

  // Warmup both arms identically
  for (let w = 0; w < args.warmup; w++) {
    timeOnce(baseApi, wav, nFft, hop);
    timeOnce(candApi, wav, nFft, hop);
  }

  const baseStft = [], baseIstft = [], baseTotal = [];
  const candStft = [], candIstft = [], candTotal = [];
  let baseSink = 0, candSink = 0, F = 0, T = 0;

  // Alternate order A->B / B->A each round to cancel thermal/scheduling drift
  for (let r = 0; r < args.rounds; r++) {
    let a, b;
    if ((r & 1) === 0) {
      a = timeOnce(baseApi, wav, nFft, hop);
      b = timeOnce(candApi, wav, nFft, hop);
    } else {
      b = timeOnce(candApi, wav, nFft, hop);
      a = timeOnce(baseApi, wav, nFft, hop);
    }
    baseStft.push(a.stft); baseIstft.push(a.istft); baseTotal.push(a.total); baseSink += a.sink;
    candStft.push(b.stft); candIstft.push(b.istft); candTotal.push(b.total); candSink += b.sink;
    F = b.F; T = b.T;
  }

  const bs = stats(baseStft), bi = stats(baseIstft), bt = stats(baseTotal);
  const cs = stats(candStft), ci = stats(candIstft), ct = stats(candTotal);

  results.push({
    runtime,
    sr,
    nFft,
    hop,
    F,
    T,
    seconds: args.seconds,
    rounds: args.rounds,
    base: { stft: bs, istft: bi, total: bt, sink: baseSink },
    cand: { stft: cs, istft: ci, total: ct, sink: candSink },
    speedup: {
      stft: bs.median / cs.median,
      istft: bi.median / ci.median,
      total: bt.median / ct.median,
    },
  });
}

console.log(JSON.stringify({ runtime, baseRef: args.baseRef, script: args.script, seconds: args.seconds, rounds: args.rounds, warmup: args.warmup, results }, null, 2));
