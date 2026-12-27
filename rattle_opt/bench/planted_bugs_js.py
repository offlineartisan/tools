#!/usr/bin/env python3
"""Run planted-bug checks against lib/speech-cleanup/re-use-webgpu.js using
tests/speech-cleanup-webgpu-stft.test.cjs. Restores the source in finally.
"""
import json
import pathlib
import subprocess
import sys

REPO = pathlib.Path(__file__).resolve().parents[2]
TARGET = REPO / "lib" / "speech-cleanup" / "re-use-webgpu.js"
TEST = REPO / "tests" / "speech-cleanup-webgpu-stft.test.cjs"

MUTATIONS = [
    ("fft2_swap", "let t = re[i]; re[i] = re[j]; re[j] = t;", "let t = re[i]; re[i] = re[i]; re[j] = t;"),
    ("cfft_n1_identity", "outR[0] = inR[0];", "outR[0] = 0;"),
    ("cfft_inplace_copyback", "if (srcR !== outR) {", "if (false && srcR !== outR) {"),
    ("stageR2M1_sign", "dstR[o + 1] = a0r - a1r; dstI[o + 1] = a0i - a1i;", "dstR[o + 1] = a0r + a1r; dstI[o + 1] = a0i - a1i;"),
    ("stageR2_twiddle", "const t1r = a1r * wr - a1i * wi;", "const t1r = a1r * wr + a1i * wi;"),
    ("stageR4M1_sign", "dstR[o + 1] = a1r + b1i; dstI[o + 1] = a1i - b1r;", "dstR[o + 1] = a1r + b1i; dstI[o + 1] = a1i + b1r;"),
    ("stageR4_sign", "dstR[o0 + m] = e1r + f1i; dstI[o0 + m] = e1i - f1r;", "dstR[o0 + m] = e1r - f1i; dstI[o0 + m] = e1i - f1r;"),
    ("stageR3M1_sign", "dstR[o + 1] = mr + ni; dstI[o + 1] = mi - nr;", "dstR[o + 1] = mr - ni; dstI[o + 1] = mi - nr;"),
    ("stageR3_sign", "dstR[o0 + m2] = mr - ni; dstI[o0 + m2] = mi + nr;", "dstR[o0 + m2] = mr - ni; dstI[o0 + m2] = mi - nr;"),
    ("stageR5M1_sign", "dstR[o + 2] = m2r + n2i; dstI[o + 2] = m2i - n2r;", "dstR[o + 2] = m2r - n2i; dstI[o + 2] = m2i - n2r;"),
    ("stageR5_sign", "const n2r = FFT_S52 * d1r - FFT_S51 * d2r;", "const n2r = FFT_S52 * d1r + FFT_S51 * d2r;"),
    ("stageR7M1_sign", "const n2r = FFT_S72 * d1r - FFT_S73 * d2r - FFT_S71 * d3r;", "const n2r = FFT_S72 * d1r - FFT_S73 * d2r + FFT_S71 * d3r;"),
    ("stageR7_sign", "dstR[o0 + m5] = m2r - n2i; dstI[o0 + m5] = m2i + n2r;", "dstR[o0 + m5] = m2r - n2i; dstI[o0 + m5] = m2i - n2r;"),
    ("bluestein_fallback", "bluestein.forward(br, bi, bor, boi);", "bor.fill(0); boi.fill(0);"),
    ("realfft_unpack_mid", "outI[mid] = -yi[mid];", "outI[mid] = yi[mid];"),
    ("realfft_unpack_conj", "outI[mk] = ti - ei;", "outI[mk] = ei - ti;"),
    ("realfft_pack_dc_sign", "zi[0] = (inR[H] - inR[0]) * 0.5;", "zi[0] = (inR[0] - inR[H]) * 0.5;"),
    ("realfft_pack_conj_sign", "zi[k] = -(ei + or_);", "zi[k] = ei + or_;"),
    ("realfft_inv_even_imag", "out[(i << 1) + 1] = -yi[i] * invH;", "out[(i << 1) + 1] = yi[i] * invH;"),
    ("realfft_inv_odd_conj", "zr[n - k] = xr; zi[n - k] = xi;", "zr[n - k] = xr; zi[n - k] = -xi;"),
    ("stft_zero_snap_re", "re[idx] = Math.abs(rv) < 1e-10 ? 0 : rv;", "re[idx] = rv;"),
    ("stft_zero_snap_im", "im[idx] = Math.abs(iv) < 1e-10 ? 0 : iv;", "im[idx] = iv;"),
]


def main():
    orig = TARGET.read_text(encoding="utf-8")
    results = []
    survived = []
    try:
        for name, old, new in MUTATIONS:
            cnt = orig.count(old)
            if cnt == 0:
                raise RuntimeError(f"Mutation {name}: pattern not found: {old!r}")
            mutated = orig.replace(old, new, 1)
            TARGET.write_text(mutated, encoding="utf-8")
            proc = subprocess.run(
                ["node", "--test", str(TEST)],
                cwd=str(REPO),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            failed_tests = [
                line.strip()
                for line in (proc.stdout + "\n" + proc.stderr).splitlines()
                if line.strip().startswith("✖ ")
            ]
            caught = proc.returncode != 0
            results.append({
                "mutation": name,
                "caught": caught,
                "returncode": proc.returncode,
                "first_failing_test": failed_tests[0] if failed_tests else None,
            })
            if not caught:
                survived.append(name)
    finally:
        TARGET.write_text(orig, encoding="utf-8")

    print(json.dumps({"total": len(results), "caught": len(results) - len(survived), "survived": survived, "results": results}, indent=2))
    if survived:
        sys.exit(1)


if __name__ == "__main__":
    main()
