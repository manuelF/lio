#!/bin/bash
# Standalone large-molecule QM/MM RT-TDDFT benchmark (84 QM + 28,188 MM atoms, M=688, 10,000 Magnus steps).
# Named run_bench.sh (not run.sh) so `make check` / `test/new_tests.py` skips this multi-minute benchmark.
set -eo pipefail
if [ -z "${LIOBIN:-}" ]; then
  LIOBIN=../../../liosolo/liosolo
fi
SALIDA="${1:-output}"
source ../../../liohome.sh
"$LIOBIN" -i gfp77_td.in -c gfp77.xyz -v > "$SALIDA"
