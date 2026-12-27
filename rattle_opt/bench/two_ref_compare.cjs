'use strict';
// Two-reference numerical comparison across all 7 RE-USE sample rates:
//   Reference 1 (compatibility): unmodified upstream/main lib/speech-cleanup/re-use-webgpu.js
//   Reference 2 (accuracy):      independent direct O(N^2) Float64 DFT STFT
// Reports differing bin counts, worst individual diffs, and closer/farther counts vs O(N^2) DFT.

const fs = require('node:fs');
const vm = require('node:vm');
const { execFileSync } = require('node:child_process');

const RATES = [8000, 16000, 22050, 24000, 32000, 44100, 48000];

function loadFromCode(code, filename) {
  const ctx = vm.createContext({
    GPUBufferUsage: {}, GPUMapMode: {}, performance, Math,
    Float32Array, Float64Array, Uint32Array, Uint8Array, Int16Array,
    BigInt64Array, ArrayBuffer, DataView, TextDecoder, Map, Set,
  });
  vm.runInContext(code, ctx, { filename });
  return vm.runInContext(
    '({ stft, istft, stftParams, hann, Bluestein, RealFFT: typeof RealFFT !== "undefined" ? RealFFT : null })',
    ctx,
  );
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
  for (let t = 0; t < T; t++) {
    for (let i = 0; i < nFft; i++) fr[i] = padded[t * hop + i] * win[i];
    for (let k = 0; k < F; k++) {
      let sr = 0, si = 0;
      const base = (-2 * Math.PI * k) / nFft;
      for (let j = 0; j < nFft; j++) {
        const ang = base * j;
        sr += fr[j] * Math.cos(ang);
        si += fr[j] * Math.sin(ang);
      }
      if (k === 0 || k === F - 1) si = 0;
      re64[k * T + t] = Math.abs(sr) < 1e-10 ? 0 : sr;
      im64[k * T + t] = Math.abs(si) < 1e-10 ? 0 : si;
    }
  }
  return { re64, im64, F, T };
}

const upstreamCode = execFileSync('git', ['show', 'upstream/main:lib/speech-cleanup/re-use-webgpu.js'], { encoding: 'utf8' });
const candCode = fs.readFileSync('lib/speech-cleanup/re-use-webgpu.js', 'utf8');
const up = loadFromCode(upstreamCode, 'upstream-re-use-webgpu.js');
const ca = loadFromCode(candCode, 'cand-re-use-webgpu.js');

const rows = [];
for (const sr of RATES) {
  const { nFft, hop } = ca.stftParams(sr);
  const len = hop * 9 + Math.floor(hop / 2);
  const wav = makeSignal(len, 0x12345678 ^ sr);

  const uS = up.stft(wav, nFft, hop);
  const cS = ca.stft(wav, nFft, hop);
  const uW = up.istft(uS.re, uS.im, uS.F, uS.T, nFft, hop);
  const cW = ca.istft(cS.re, cS.im, cS.F, cS.T, nFft, hop);
  const ref = naiveStft(wav, nFft, hop);

  // Raw Float64 single-frame DFT accuracy: upstream Bluestein vs candidate RealFFT vs direct O(N^2) DFT
  const win = ca.hann(nFft);
  const frame = new Float64Array(nFft);
  const frameZ = new Float64Array(nFft);
  for (let i = 0; i < nFft; i++) frame[i] = wav[i % wav.length] * win[i];
  const F = (nFft >> 1) + 1;
  const upFft = new up.Bluestein(nFft);
  const upR = new Float64Array(nFft), upI = new Float64Array(nFft);
  upFft.forward(frame, frameZ, upR, upI);
  const caRfft = new ca.RealFFT(nFft);
  const caR = new Float64Array(F), caI = new Float64Array(F);
  caRfft.forward(frame, caR, caI);
  let maxUpF64VsDft = 0, maxCaF64VsDft = 0;
  let upL2 = 0, caL2 = 0;
  for (let k = 0; k < F; k++) {
    let sr = 0, si = 0;
    const base = (-2 * Math.PI * k) / nFft;
    for (let j = 0; j < nFft; j++) {
      const ang = base * j;
      sr += frame[j] * Math.cos(ang);
      si += frame[j] * Math.sin(ang);
    }
    if (k === 0 || k === F - 1) si = 0;
    const euR = Math.abs(upR[k] - sr);
    const euI = Math.abs((k === 0 || k === F - 1 ? 0 : upI[k]) - si);
    const ecR = Math.abs(caR[k] - sr);
    const ecI = Math.abs(caI[k] - si);
    maxUpF64VsDft = Math.max(maxUpF64VsDft, euR, euI);
    maxCaF64VsDft = Math.max(maxCaF64VsDft, ecR, ecI);
    upL2 += euR * euR + euI * euI;
    caL2 += ecR * ecR + ecI * ecI;
  }
  const rmsUpF64VsDft = Math.sqrt(upL2 / (2 * F));
  const rmsCaF64VsDft = Math.sqrt(caL2 / (2 * F));

  let diffBins = 0, maxCompatStft = 0, closerStft = 0, fartherStft = 0;
  let maxUpVsRefF32 = 0, maxCaVsRefF32 = 0;
  let worstCompatBin = null;
  const totalBins = cS.re.length * 2;
  for (let i = 0; i < cS.re.length; i++) {
    for (const [part, uVal, cVal, r64] of [['re', uS.re[i], cS.re[i], ref.re64[i]], ['im', uS.im[i], cS.im[i], ref.im64[i]]]) {
      const r32 = Math.fround(r64);
      const dCompat = Math.abs(cVal - uVal);
      if (uVal !== cVal) {
        diffBins++;
        const eUp = Math.abs(uVal - r64);
        const eCa = Math.abs(cVal - r64);
        if (eCa < eUp) closerStft++;
        else if (eCa > eUp) fartherStft++;
      }
      if (dCompat > maxCompatStft) {
        maxCompatStft = dCompat;
        worstCompatBin = { idx: i, part, upstream: uVal, candidate: cVal, ref64: r64, ref32: r32 };
      }
      maxUpVsRefF32 = Math.max(maxUpVsRefF32, Math.abs(uVal - r32));
      maxCaVsRefF32 = Math.max(maxCaVsRefF32, Math.abs(cVal - r32));
    }
  }

  let diffWav = 0, maxCompatWav = 0, maxUpRt = 0, maxCaRt = 0, closerWav = 0, fartherWav = 0;
  let worstWav = null;
  const cmpLen = Math.min(wav.length, cW.length);
  for (let i = 0; i < cmpLen; i++) {
    const d = Math.abs(cW[i] - uW[i]);
    if (cW[i] !== uW[i]) {
      diffWav++;
      const eUp = Math.abs(uW[i] - wav[i]);
      const eCa = Math.abs(cW[i] - wav[i]);
      if (eCa < eUp) closerWav++;
      else if (eCa > eUp) fartherWav++;
    }
    if (d > maxCompatWav) {
      maxCompatWav = d;
      worstWav = { i, orig: wav[i], upstream: uW[i], candidate: cW[i] };
    }
    maxUpRt = Math.max(maxUpRt, Math.abs(uW[i] - wav[i]));
    maxCaRt = Math.max(maxCaRt, Math.abs(cW[i] - wav[i]));
  }

  rows.push({
    sr, nFft, hop, totalBins, diffBins,
    closerToRefStft: closerStft, fartherFromRefStft: fartherStft,
    maxCompatStft, maxUpVsRefF32, maxCaVsRefF32, worstCompatBin,
    maxUpF64VsDft, maxCaF64VsDft, rmsUpF64VsDft, rmsCaF64VsDft,
    wavSamples: cmpLen, diffWav, closerToOrigWav: closerWav, fartherFromOrigWav: fartherWav,
    maxCompatWav, maxUpRoundtrip: maxUpRt, maxCaRoundtrip: maxCaRt, worstWav,
  });
}

console.log(JSON.stringify(rows, null, 2));
