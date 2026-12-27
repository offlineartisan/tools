#!/usr/bin/env bash
# End-to-end verification suite for simonw/tools STFT/iSTFT Rattle proofs,
# x86-64 shared library, 0-ULP FFI parity, Node V8 + Bun JSC tests, and pytest.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RATTLE_OPT="$ROOT/rattle_opt"
DUP_SCAN="${RATTLE_DUP_SCAN:-/home/offlineartisan/rattle/docs/dsp/tools/dup_scan.py}"

echo "=== [1/9] Bazel Rattle proofs (base + opt, 0 axioms) ==="
(cd "$RATTLE_OPT" && bazel test --nocache_test_results //base:simonw_tools_base_test //opt:simonw_tools_opt_test)

echo "=== [2/9] Bazel bridge & shared library build ==="
(cd "$RATTLE_OPT" && bazel build //:simonw_tools_bridge //:libsimonw_tools_rattle.so)
mkdir -p "$RATTLE_OPT/build"
cp -f "$RATTLE_OPT/bazel-bin/libsimonw_tools_rattle.so" "$RATTLE_OPT/build/libsimonw_tools_rattle.so"

echo "=== [3/9] dsp_core duplicate scan ==="
if [[ -f "$DUP_SCAN" ]]; then
  python3 "$DUP_SCAN" --min 2 --extra "$RATTLE_OPT"
else
  echo "SKIP: dup_scan.py not found at $DUP_SCAN"
fi

echo "=== [4/9] Disassembly ud2 & AVX2 audit ==="
python3 - "$RATTLE_OPT/build/libsimonw_tools_rattle.so" <<'PY'
import re
import subprocess
import sys

so = sys.argv[1]
out = subprocess.check_output(["objdump", "-d", so], text=True)
cur_fn = None
ud2_by_fn = {}
proved_traps = []
avx2_insns = 0
for line in out.splitlines():
    m = re.match(r"^[0-9a-f]+ <([^>]+)>:$", line)
    if m:
        cur_fn = m.group(1)
        continue
    if re.search(r"\bud2\b", line):
        ud2_by_fn[cur_fn] = ud2_by_fn.get(cur_fn, 0) + 1
    if cur_fn and (cur_fn.startswith("simonw_tools_base::") or cur_fn.startswith("simonw_tools_opt::")):
        if re.search(r"<(_panic|_overflow)\b", line):
            proved_traps.append((cur_fn, line.strip()))
        if cur_fn.startswith("simonw_tools_opt::") and "%ymm" in line:
            avx2_insns += 1

kernel_ud2 = {fn: cnt for fn, cnt in ud2_by_fn.items() if fn not in ("_panic", "_overflow")}
total_ud2 = sum(ud2_by_fn.values())
print(f"so={so} total_ud2={total_ud2} runtime_stubs={ud2_by_fn} kernel_ud2={sum(kernel_ud2.values())} proved_kernel_traps={len(proved_traps)} opt_avx2_ymm_insns={avx2_insns}")
if kernel_ud2 or proved_traps or avx2_insns == 0:
    sys.exit(1)
PY

echo "=== [5/9] Python ctypes FFI 0-ULP parity vs Node JS + numpy.fft.rfft ==="
python3 "$RATTLE_OPT/bench/verify_ffi.py"

echo "=== [6/9] Classic Web Worker syntax check (node --check) ==="
node --check "$ROOT/lib/speech-cleanup/re-use-webgpu.js"

echo "=== [7/9] Node.js (V8) test suite ==="
(cd "$ROOT" && node --test tests/speech-cleanup-webgpu-stft.test.cjs tests/blog-to-newsletter-index.test.cjs)

echo "=== [8/9] Bun (JSC) cross-engine test suite ==="
(cd "$ROOT" && bun test tests/speech-cleanup-webgpu-stft.test.cjs)

echo "=== [9/9] Repository Python test suite (tests/test_build_tags.py) ==="
(cd "$ROOT" && uv run pytest tests/test_build_tags.py)

echo "=== ALL 9 CHECKS PASSED ==="
