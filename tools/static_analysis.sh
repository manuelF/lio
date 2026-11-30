#!/usr/bin/env bash
# Automated static (and optional GPU runtime) analysis suite for LIO.
#
# Usage:
#   tools/static_analysis.sh            # Run fortitude, cppcheck, and clang-tidy
#   tools/static_analysis.sh --gpu      # Also run compute-sanitizer on 00_agua
#   tools/static_analysis.sh --strict   # Treat any finding as a non-zero exit
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

RUN_GPU=0
STRICT=0
for arg in "$@"; do
  case "$arg" in
    --gpu)    RUN_GPU=1 ;;
    --strict) STRICT=1 ;;
    -h|--help)
      sed -n '2,8p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $arg" >&2
      exit 2
      ;;
  esac
done

TMPDIR_AUDIT="$(mktemp -d)"
trap 'rm -rf "$TMPDIR_AUDIT"' EXIT

FAIL=0

echo "=== 1/4 Fortran static analysis (fortitude: C081,C161,C191,C152,C181,C011) ==="
if command -v fortitude >/dev/null 2>&1; then
  if ! fortitude check lioamber liosolo --select C081,C161,C191,C152,C181,C011 --output-format concise 2>/dev/null; then
    FAIL=1
  fi
else
  echo "SKIP: fortitude not found in PATH (install via: uv tool install fortitude-lint)"
fi

echo ""
echo "=== 2/4 C++ static analysis (cppcheck: warning,performance,portability) ==="
if command -v cppcheck >/dev/null 2>&1; then
  if ! cppcheck --enable=warning,performance,portability --error-exitcode=1 \
      --std=c++14 --inline-suppr -j"$(nproc)" \
      -Ig2g -DCPU_KERNELS=1 -DGPU_KERNELS=1 -DUSE_LIBXC=0 -DLIBXC_CPU=1 \
      -DAINT_MP=1 -DFULL_DOUBLE=0 -DUNIX \
      g2g/*.cpp g2g/cpu/*.cpp g2g/analytic_integral/*.cpp \
      g2g/excited/fake_subs.cpp g2g/excited/saverho.cpp \
      g2g/libint/g2g_libint_fake.cpp; then
    FAIL=1
  fi
else
  echo "SKIP: cppcheck not found in PATH"
fi

echo ""
echo "=== 3/4 C++ clang-tidy (bugprone, clang-analyzer, performance, readability) ==="
if command -v compiledb >/dev/null 2>&1 && command -v run-clang-tidy.py >/dev/null 2>&1; then
  compiledb -d g2g -o "$TMPDIR_AUDIT/compile_commands.json" -n make -C g2g -B cuda=1 cpu=1 >/dev/null 2>&1
  python3 - "$TMPDIR_AUDIT/compile_commands.json" "$REPO_ROOT/g2g" << 'PY'
import json, os, sys
p, g2g_dir = sys.argv[1], sys.argv[2]
d = json.load(open(p))
cuda_inc = os.environ.get("CUDA_HOME", "/usr/local/cuda") + "/include"
for entry in d:
    entry["directory"] = g2g_dir
    args = []
    for a in entry.get("arguments", []):
        if a in ("-fno-semantic-interposition", "-fopenmp"):
            continue
        if a == "-I/include":
            a = f"-I{cuda_inc}"
        args.append(a)
    entry["arguments"] = args
json.dump(d, open(p, "w"), indent=2)
PY
  GCC_VER="$(g++ -dumpversion | cut -d. -f1)"
  EXTRA_CXX_ARGS=(
    "-extra-arg=-isystem/usr/include/c++/${GCC_VER}"
    "-extra-arg=-isystem/usr/include/x86_64-linux-gnu/c++/${GCC_VER}"
    "-extra-arg=-isystem/usr/include/c++/${GCC_VER}/backward"
    "-extra-arg=-isystem/usr/lib/gcc/x86_64-linux-gnu/${GCC_VER}/include"
  )
  if ! run-clang-tidy.py -p "$TMPDIR_AUDIT" -j "$(nproc)" \
      "${EXTRA_CXX_ARGS[@]}" \
      -checks='-*,bugprone-*,clang-analyzer-*,performance-*,misc-unused-*,misc-redundant-*,readability-misleading-indentation,readability-redundant-control-flow,-bugprone-easily-swappable-parameters,-bugprone-narrowing-conversions,-bugprone-implicit-widening-of-multiplication-result,-bugprone-reserved-identifier,-bugprone-return-const-ref-from-parameter,-performance-enum-size,-performance-avoid-endl,-misc-unused-parameters' \
      > "$TMPDIR_AUDIT/clang_tidy.log" 2>&1; then
    grep -E "warning:|error:" "$TMPDIR_AUDIT/clang_tidy.log" | grep -v "^/usr/" | sort -u | head -n 40 || true
    FAIL=1
  else
    echo "clang-tidy: clean"
  fi
else
  echo "SKIP: compiledb/run-clang-tidy.py not found in PATH"
fi

echo ""
echo "=== 4/4 C++ second-frontend diagnostics (clang++) ==="
CLANG_BIN=""
for cand in clang++ clang++-18 clang++-17 clang++-16 clang++-15; do
  if command -v "$cand" >/dev/null 2>&1; then
    CLANG_BIN="$cand"
    break
  fi
done
if [ -n "$CLANG_BIN" ]; then
  CLANG_STD_ARGS=()
  if [ -d /usr/include/c++/11 ] && [ -d /usr/lib/gcc/x86_64-linux-gnu/11/include ]; then
    CLANG_STD_ARGS=(
      "-isystem/usr/include/c++/11"
      "-isystem/usr/include/x86_64-linux-gnu/c++/11"
      "-isystem/usr/include/c++/11/backward"
      "-isystem/usr/lib/gcc/x86_64-linux-gnu/11/include"
    )
  fi
  CLANG_WARNS=0
  (
    cd "$REPO_ROOT/g2g"
    for f in *.cpp cpu/*.cpp analytic_integral/*.cpp excited/fake_subs.cpp excited/saverho.cpp libint/g2g_libint_fake.cpp cioverlap/cioverlap_fake.cpp; do
      [ -f "$f" ] || continue
      if ! "$CLANG_BIN" -fsyntax-only -fopenmp -fPIC -I. -I"${CUDA_HOME:-/usr/local/cuda}/include" \
          "${CLANG_STD_ARGS[@]}" \
          -DCPU_KERNELS=1 -DGPU_KERNELS=1 -DUSE_LIBXC=0 -DLIBXC_CPU=1 \
          -DAINT_MP=1 -DCPU_RECOMPUTE=0 -DFULL_DOUBLE=0 -DINTEL_COMP=0 -DUSE_LIBINT=0 -DUNIX \
          -O3 -DNDEBUG \
          -Wall -Wextra -Wshadow -Wunreachable-code -Wuninitialized -Wsometimes-uninitialized \
          -Wunused-private-field -Wunused-member-function -Wunused-const-variable \
          -Wnon-virtual-dtor -Woverloaded-virtual -Wdelete-non-virtual-dtor \
          -Wformat=2 -Wnull-dereference -Wcomma -Wimplicit-fallthrough \
          -Wloop-analysis -Wself-assign -Wself-move -Wtautological-compare \
          -Wno-sign-compare -Wno-unused-parameter -Wno-deprecated-declarations -Wno-unknown-pragmas \
          "$f" >> "$TMPDIR_AUDIT/clang_diag.log" 2>&1; then
        CLANG_WARNS=1
      fi
    done
    if grep -qE "warning:|error:" "$TMPDIR_AUDIT/clang_diag.log"; then
      grep -E "warning:|error:" "$TMPDIR_AUDIT/clang_diag.log" | sort -u | head -n 40
      exit 1
    fi
    exit "$CLANG_WARNS"
  ) && echo "$CLANG_BIN: clean (0 errors, 0 warnings)" || FAIL=1
else
  echo "SKIP: clang++ not found in PATH"
fi

if [ "$RUN_GPU" -eq 1 ]; then
  echo ""
  echo "=== GPU Runtime Sanitizer (compute-sanitizer: memcheck + synccheck on 00_agua) ==="
  CS="/usr/local/cuda/bin/compute-sanitizer"
  if [ -x "$CS" ]; then
    # shellcheck source=/dev/null
    source "$REPO_ROOT/liohome.sh"
    for tool in memcheck synccheck; do
      echo "--- compute-sanitizer --tool $tool ---"
      (cd "$REPO_ROOT/test/LIO_test/00_agua" && \
        "$CS" --error-exitcode=1 --tool "$tool" ../../../liosolo/liosolo -i agua.in -b basis -c agua.xyz > "$TMPDIR_AUDIT/cs_${tool}.log" 2>&1) || FAIL=1
      grep -E "ERROR SUMMARY" "$TMPDIR_AUDIT/cs_${tool}.log" || true
    done
  else
    echo "SKIP: $CS not found"
  fi
fi

if [ "$STRICT" -eq 1 ] && [ "$FAIL" -ne 0 ]; then
  exit 1
fi
echo ""
echo "Static analysis complete."
