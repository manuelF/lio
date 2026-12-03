#!/bin/bash
# Standalone full-protein RT-TDDFT benchmark (642 QM atoms, M=5,559, Md=12,444, 2,520 electrons, 10,000 Magnus steps).
# Named run_bench.sh (not run.sh) so `make check` / `test/new_tests.py` skips this multi-hour exact benchmark.
set -eo pipefail
if [ -z "${LIOBIN:-}" ]; then
  LIOBIN=../../../liosolo/liosolo
fi
SALIDA="${1:-output}"
source ../../../liohome.sh
"$LIOBIN" -i crambin_td.in -c crambin.xyz -v > "$SALIDA"
