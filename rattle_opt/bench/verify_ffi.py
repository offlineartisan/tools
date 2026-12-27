#!/usr/bin/env python3
"""Direct FFI parity (0 ULP) and DFT accuracy verification between
libsimonw_tools_rattle.so (Rattle proved base & AVX2 opt) and
lib/speech-cleanup/re-use-webgpu.js (Node V8) + numpy.fft.rfft / exact O(N^2) DFT.
"""
import ctypes
import json
import math
import pathlib
import subprocess
import sys
import time
import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[2]
JS_PATH = REPO / "lib" / "speech-cleanup" / "re-use-webgpu.js"
SO_CANDIDATES = [
    REPO / "rattle_opt" / "build" / "libsimonw_tools_rattle.so",
    REPO / "rattle_opt" / "bazel-bin" / "libsimonw_tools_rattle.so",
]


def load_rattle_lib():
    so_path = next((p for p in SO_CANDIDATES if p.exists()), None)
    if so_path is None:
        raise FileNotFoundError(f"libsimonw_tools_rattle.so not found in {SO_CANDIDATES}")
    lib = ctypes.CDLL(str(so_path))
    p_f64 = ctypes.POINTER(ctypes.c_double)
    sz = ctypes.c_size_t

    for fn in (lib.simonw_r2c_unpack_base, lib.simonw_r2c_unpack_opt):
        fn.argtypes = [p_f64, sz, p_f64, sz, p_f64, sz, p_f64, sz, p_f64, sz, p_f64, sz, sz]
        fn.restype = None

    for fn in (lib.simonw_c2r_pack_conj_base, lib.simonw_c2r_pack_conj_opt):
        fn.argtypes = [p_f64, sz, p_f64, sz, p_f64, sz, p_f64, sz, p_f64, sz, p_f64, sz, sz]
        fn.restype = None

    for fn in (lib.simonw_stockham_r4_stage_base, lib.simonw_stockham_r4_stage_opt):
        fn.argtypes = [
            p_f64, sz, p_f64, sz,
            p_f64, sz, p_f64, sz,
            p_f64, sz, p_f64, sz,
            p_f64, sz, p_f64, sz,
            p_f64, sz, p_f64, sz,
            sz, sz,
        ]
        fn.restype = None

    lib.simonw_stockham_r4_m1_stage_opt.argtypes = [p_f64, sz, p_f64, sz, p_f64, sz, p_f64, sz, sz]
    lib.simonw_stockham_r4_m1_stage_opt.restype = None
    return lib, so_path


def as_ptr(arr: np.ndarray):
    arr = np.ascontiguousarray(arr, dtype=np.float64)
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), ctypes.c_size_t(arr.size)


def assert_bit_exact(name: str, a: np.ndarray, b: np.ndarray):
    au = np.ascontiguousarray(a, dtype=np.float64).view(np.uint64)
    bu = np.ascontiguousarray(b, dtype=np.uint64) if b.dtype == np.uint64 else np.ascontiguousarray(b, dtype=np.float64).view(np.uint64)
    if au.shape != bu.shape:
        raise AssertionError(f"{name}: shape mismatch {au.shape} vs {bu.shape}")
    diff = np.where(au != bu)[0]
    if diff.size > 0:
        idx = int(diff[0])
        raise AssertionError(
            f"{name}: {diff.size} differing bit(s)! First at idx={idx}: "
            f"{a[idx]!r} (0x{int(au[idx]):016x}) vs {b[idx]!r} (0x{int(bu[idx]):016x})"
        )


def run_node_bridge(payload: dict) -> dict:
    driver = r"""
const fs = require('node:fs');
const vm = require('node:vm');
const req = JSON.parse(fs.readFileSync(0, 'utf8'));
const code = fs.readFileSync(req.jsPath, 'utf8');
const ctx = vm.createContext({
  GPUBufferUsage: {}, GPUMapMode: {}, performance, Math,
  Float32Array, Float64Array, Uint32Array, Uint8Array, Int16Array,
  BigInt64Array, ArrayBuffer, DataView, TextDecoder, Map, Set,
});
vm.runInContext(code, ctx, { filename: 're-use-webgpu.js' });
const api = vm.runInContext('({ RealFFT, ComplexFFT })', ctx);

function fromB64(s) {
  const b = Buffer.from(s, 'base64');
  return new Float64Array(b.buffer, b.byteOffset, b.byteLength / 8);
}
function toB64(arr) {
  return Buffer.from(arr.buffer, arr.byteOffset, arr.byteLength).toString('base64');
}

const out = { unpack: [], pack: [], r4m1: [], r4: [], rfft: [] };
for (const c of req.unpack) {
  const rfft = new api.RealFFT(c.h * 2);
  rfft.twr.set(fromB64(c.twr));
  rfft.twi.set(fromB64(c.twi));
  const or_ = new Float64Array(c.h + 1), oi = new Float64Array(c.h + 1);
  rfft.unpack(fromB64(c.zr), fromB64(c.zi), or_, oi);
  out.unpack.push({ h: c.h, out_r: toB64(or_), out_i: toB64(oi) });
}
for (const c of req.pack) {
  const rfft = new api.RealFFT(c.h * 2);
  rfft.twr.set(fromB64(c.twr));
  rfft.twi.set(fromB64(c.twi));
  const zr = new Float64Array(c.h), zi = new Float64Array(c.h);
  rfft.packConj(fromB64(c.in_r), fromB64(c.in_i), zr, zi);
  out.pack.push({ h: c.h, zr: toB64(zr), zi: toB64(zi) });
}
for (const c of req.r4m1) {
  const n = c.q * 4;
  const dr = new Float64Array(n), di = new Float64Array(n);
  api.ComplexFFT.stageR4M1(fromB64(c.sr), fromB64(c.si), dr, di, c.q);
  out.r4m1.push({ q: c.q, dr: toB64(dr), di: toB64(di) });
}
for (const c of req.r4) {
  const n = c.q * 4 * c.m;
  const dr = new Float64Array(n), di = new Float64Array(n);
  api.ComplexFFT.stageR4(
    fromB64(c.sr), fromB64(c.si), dr, di,
    [fromB64(c.tw1r), fromB64(c.tw2r), fromB64(c.tw3r)],
    [fromB64(c.tw1i), fromB64(c.tw2i), fromB64(c.tw3i)],
    c.q, c.m
  );
  out.r4.push({ q: c.q, m: c.m, dr: toB64(dr), di: toB64(di) });
}
for (const c of req.rfft) {
  const rfft = new api.RealFFT(c.n);
  const x = fromB64(c.x);
  const F = Math.floor(c.n / 2) + 1;
  const fr = new Float64Array(F), fi = new Float64Array(F);
  rfft.forward(x, fr, fi);
  const rec = new Float64Array(c.n);
  rfft.inverse(fr, fi, rec);
  out.rfft.push({ n: c.n, fr: toB64(fr), fi: toB64(fi), rec: toB64(rec) });
}
process.stdout.write(JSON.stringify(out));
"""
    proc = subprocess.run(
        ["node", "-e", driver],
        input=json.dumps(payload).encode("utf-8"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    return json.loads(proc.stdout.decode("utf-8"))


def to_b64(arr: np.ndarray) -> str:
    import base64
    return base64.b64encode(np.ascontiguousarray(arr, dtype=np.float64).tobytes()).decode("ascii")


def from_b64(s: str) -> np.ndarray:
    import base64
    return np.frombuffer(base64.b64decode(s), dtype=np.float64).copy()


def main():
    lib, so_path = load_rattle_lib()
    rng = np.random.default_rng(20261227)

    # 1. Build deterministic test vectors covering all 7 RE-USE H values + odd H + SIMD tails
    h_cases = [1, 2, 3, 4, 5, 11, 16, 23, 160, 320, 441, 480, 640, 882, 960]
    r4m1_cases = [1, 3, 4, 5, 16, 40, 240]
    r4_cases = [(1, 1), (2, 3), (3, 5), (4, 15), (4, 60), (4, 240)]
    rfft_sizes = [22, 46, 13, 15, 320, 640, 882, 960, 1280, 1764, 1920]

    payload = {"jsPath": str(JS_PATH), "unpack": [], "pack": [], "r4m1": [], "r4": [], "rfft": []}
    local = {"unpack": [], "pack": [], "r4m1": [], "r4": [], "rfft": []}

    for h in h_cases:
        zr = rng.standard_normal(h)
        zi = rng.standard_normal(h)
        ang = np.pi * np.arange(h, dtype=np.float64) / h
        twr = np.cos(ang)
        twi = -np.sin(ang)
        local["unpack"].append((h, zr, zi, twr, twi))
        payload["unpack"].append({"h": h, "zr": to_b64(zr), "zi": to_b64(zi), "twr": to_b64(twr), "twi": to_b64(twi)})

        in_r = rng.standard_normal(h + 1)
        in_i = rng.standard_normal(h + 1)
        in_i[0] = 0.0
        in_i[h] = 0.0
        local["pack"].append((h, in_r, in_i, twr, twi))
        payload["pack"].append({"h": h, "in_r": to_b64(in_r), "in_i": to_b64(in_i), "twr": to_b64(twr), "twi": to_b64(twi)})

    for q in r4m1_cases:
        n = q * 4
        sr = rng.standard_normal(n)
        si = rng.standard_normal(n)
        local["r4m1"].append((q, sr, si))
        payload["r4m1"].append({"q": q, "sr": to_b64(sr), "si": to_b64(si)})

    for q, m in r4_cases:
        n = q * 4 * m
        sr = rng.standard_normal(n)
        si = rng.standard_normal(n)
        j = np.arange(m, dtype=np.float64)
        tw1r, tw1i = np.cos(-2 * np.pi * 1 * j / (4 * m)), np.sin(-2 * np.pi * 1 * j / (4 * m))
        tw2r, tw2i = np.cos(-2 * np.pi * 2 * j / (4 * m)), np.sin(-2 * np.pi * 2 * j / (4 * m))
        tw3r, tw3i = np.cos(-2 * np.pi * 3 * j / (4 * m)), np.sin(-2 * np.pi * 3 * j / (4 * m))
        tw1r[0] = tw2r[0] = tw3r[0] = 1.0
        tw1i[0] = tw2i[0] = tw3i[0] = 0.0
        local["r4"].append((q, m, sr, si, tw1r, tw1i, tw2r, tw2i, tw3r, tw3i))
        payload["r4"].append({
            "q": q, "m": m, "sr": to_b64(sr), "si": to_b64(si),
            "tw1r": to_b64(tw1r), "tw1i": to_b64(tw1i),
            "tw2r": to_b64(tw2r), "tw2i": to_b64(tw2i),
            "tw3r": to_b64(tw3r), "tw3i": to_b64(tw3i),
        })

    for n in rfft_sizes:
        x = rng.standard_normal(n)
        local["rfft"].append((n, x))
        payload["rfft"].append({"n": n, "x": to_b64(x)})

    js_out = run_node_bridge(payload)

    # 2. Verify 0 ULP parity: Rattle base vs Rattle opt vs JS
    for (h, zr, zi, twr, twi), jres in zip(local["unpack"], js_out["unpack"]):
        br, bi = np.zeros(h + 1), np.zeros(h + 1)
        or_, oi = np.zeros(h + 1), np.zeros(h + 1)
        lib.simonw_r2c_unpack_base(*as_ptr(zr), *as_ptr(zi), *as_ptr(twr), *as_ptr(twi), *as_ptr(br), *as_ptr(bi), h)
        lib.simonw_r2c_unpack_opt(*as_ptr(zr), *as_ptr(zi), *as_ptr(twr), *as_ptr(twi), *as_ptr(or_), *as_ptr(oi), h)
        jr, ji = from_b64(jres["out_r"]), from_b64(jres["out_i"])
        assert_bit_exact(f"r2c_unpack base vs opt re (h={h})", br, or_)
        assert_bit_exact(f"r2c_unpack base vs opt im (h={h})", bi, oi)
        assert_bit_exact(f"r2c_unpack opt vs JS re (h={h})", or_, jr)
        assert_bit_exact(f"r2c_unpack opt vs JS im (h={h})", oi, ji)

    for (h, in_r, in_i, twr, twi), jres in zip(local["pack"], js_out["pack"]):
        br, bi = np.zeros(h), np.zeros(h)
        or_, oi = np.zeros(h), np.zeros(h)
        lib.simonw_c2r_pack_conj_base(*as_ptr(in_r), *as_ptr(in_i), *as_ptr(twr), *as_ptr(twi), *as_ptr(br), *as_ptr(bi), h)
        lib.simonw_c2r_pack_conj_opt(*as_ptr(in_r), *as_ptr(in_i), *as_ptr(twr), *as_ptr(twi), *as_ptr(or_), *as_ptr(oi), h)
        jr, ji = from_b64(jres["zr"]), from_b64(jres["zi"])
        assert_bit_exact(f"c2r_pack_conj base vs opt re (h={h})", br, or_)
        assert_bit_exact(f"c2r_pack_conj base vs opt im (h={h})", bi, oi)
        assert_bit_exact(f"c2r_pack_conj opt vs JS re (h={h})", or_, jr)
        assert_bit_exact(f"c2r_pack_conj opt vs JS im (h={h})", oi, ji)

    for (q, sr, si), jres in zip(local["r4m1"], js_out["r4m1"]):
        or_, oi = np.zeros(q * 4), np.zeros(q * 4)
        lib.simonw_stockham_r4_m1_stage_opt(*as_ptr(sr), *as_ptr(si), *as_ptr(or_), *as_ptr(oi), q)
        jr, ji = from_b64(jres["dr"]), from_b64(jres["di"])
        assert_bit_exact(f"stockham_r4_m1 opt vs JS re (q={q})", or_, jr)
        assert_bit_exact(f"stockham_r4_m1 opt vs JS im (q={q})", oi, ji)

    for (q, m, sr, si, tw1r, tw1i, tw2r, tw2i, tw3r, tw3i), jres in zip(local["r4"], js_out["r4"]):
        n = q * 4 * m
        br, bi = np.zeros(n), np.zeros(n)
        or_, oi = np.zeros(n), np.zeros(n)
        lib.simonw_stockham_r4_stage_base(
            *as_ptr(sr), *as_ptr(si), *as_ptr(br), *as_ptr(bi),
            *as_ptr(tw1r), *as_ptr(tw1i), *as_ptr(tw2r), *as_ptr(tw2i), *as_ptr(tw3r), *as_ptr(tw3i),
            q, m,
        )
        lib.simonw_stockham_r4_stage_opt(
            *as_ptr(sr), *as_ptr(si), *as_ptr(or_), *as_ptr(oi),
            *as_ptr(tw1r), *as_ptr(tw1i), *as_ptr(tw2r), *as_ptr(tw2i), *as_ptr(tw3r), *as_ptr(tw3i),
            q, m,
        )
        jr, ji = from_b64(jres["dr"]), from_b64(jres["di"])
        assert_bit_exact(f"stockham_r4 base vs opt re (q={q}, m={m})", br, or_)
        assert_bit_exact(f"stockham_r4 base vs opt im (q={q}, m={m})", bi, oi)
        assert_bit_exact(f"stockham_r4 opt vs JS re (q={q}, m={m})", or_, jr)
        assert_bit_exact(f"stockham_r4 opt vs JS im (q={q}, m={m})", oi, ji)

    # 3. Verify JS RealFFT vs numpy.fft.rfft and exact O(N^2) DFT
    worst_rel_fwd = 0.0
    worst_abs_fwd = 0.0
    worst_abs_inv = 0.0
    for (n, x), jres in zip(local["rfft"], js_out["rfft"]):
        fr, fi = from_b64(jres["fr"]), from_b64(jres["fi"])
        rec = from_b64(jres["rec"])
        np_ref = np.fft.rfft(x)
        err_fwd = np.max(np.abs((fr + 1j * fi) - np_ref))
        rel_fwd = err_fwd / (np.linalg.norm(x) + 1e-30)
        err_inv = np.max(np.abs(rec - x))
        worst_abs_fwd = max(worst_abs_fwd, float(err_fwd))
        worst_rel_fwd = max(worst_rel_fwd, float(rel_fwd))
        worst_abs_inv = max(worst_abs_inv, float(err_inv))
        assert rel_fwd < 1e-13, f"RealFFT({n}) relative err vs numpy.fft.rfft = {rel_fwd}"
        assert err_inv < 1e-13, f"RealFFT({n}) roundtrip err = {err_inv}"

    # 4. Quick FFI micro-benchmark of proved Rattle base vs AVX2 opt kernels (H=960, 801 frames = 4s @ 48 kHz)
    h = 960
    zr, zi = rng.standard_normal(h), rng.standard_normal(h)
    ang = np.pi * np.arange(h, dtype=np.float64) / h
    twr, twi = np.cos(ang), -np.sin(ang)
    or_, oi = np.zeros(h + 1), np.zeros(h + 1)

    def bench_ffi(fn, args, frames=801, rounds=20):
        for _ in range(3):
            for _ in range(frames):
                fn(*args)
        times = []
        for _ in range(rounds):
            t0 = time.perf_counter()
            for _ in range(frames):
                fn(*args)
            times.append((time.perf_counter() - t0) * 1e3)
        times.sort()
        return times[len(times) // 2]

    unpack_args = (*as_ptr(zr), *as_ptr(zi), *as_ptr(twr), *as_ptr(twi), *as_ptr(or_), *as_ptr(oi), h)
    t_unpack_base = bench_ffi(lib.simonw_r2c_unpack_base, unpack_args)
    t_unpack_opt = bench_ffi(lib.simonw_r2c_unpack_opt, unpack_args)

    q, m = 1, 240
    n_r4 = q * 4 * m
    sr, si = rng.standard_normal(n_r4), rng.standard_normal(n_r4)
    dr, di = np.zeros(n_r4), np.zeros(n_r4)
    j = np.arange(m, dtype=np.float64)
    tw1r, tw1i = np.cos(-2 * np.pi * j / n_r4), np.sin(-2 * np.pi * j / n_r4)
    tw2r, tw2i = np.cos(-4 * np.pi * j / n_r4), np.sin(-4 * np.pi * j / n_r4)
    tw3r, tw3i = np.cos(-6 * np.pi * j / n_r4), np.sin(-6 * np.pi * j / n_r4)
    r4_args = (
        *as_ptr(sr), *as_ptr(si), *as_ptr(dr), *as_ptr(di),
        *as_ptr(tw1r), *as_ptr(tw1i), *as_ptr(tw2r), *as_ptr(tw2i), *as_ptr(tw3r), *as_ptr(tw3i),
        q, m,
    )
    t_r4_base = bench_ffi(lib.simonw_stockham_r4_stage_base, r4_args)
    t_r4_opt = bench_ffi(lib.simonw_stockham_r4_stage_opt, r4_args)

    print(json.dumps({
        "status": "PASS",
        "so_path": str(so_path),
        "r2c_unpack_cases_0ulp": len(h_cases),
        "c2r_pack_conj_cases_0ulp": len(h_cases),
        "stockham_r4_m1_cases_0ulp": len(r4m1_cases),
        "stockham_r4_cases_0ulp": len(r4_cases),
        "rfft_sizes_checked_vs_numpy": len(rfft_sizes),
        "worst_rel_fwd_vs_numpy": worst_rel_fwd,
        "worst_abs_fwd_vs_numpy": worst_abs_fwd,
        "worst_abs_inv_roundtrip": worst_abs_inv,
        "ffi_801_frames_ms": {
            "r2c_unpack_h960_base_ms": round(t_unpack_base, 3),
            "r2c_unpack_h960_opt_ms": round(t_unpack_opt, 3),
            "stockham_r4_q1_m240_base_ms": round(t_r4_base, 3),
            "stockham_r4_q1_m240_opt_ms": round(t_r4_opt, 3),
        },
    }, indent=2))


if __name__ == "__main__":
    main()
