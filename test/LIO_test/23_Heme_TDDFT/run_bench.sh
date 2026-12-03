#!/bin/bash
# Standalone open-shell transition-metal RT-TDDFT benchmark (64-atom Fe(II) Heme, UKS nunp=4, M=685, 10,000 Magnus steps).
# Named run_bench.sh (not run.sh) so `make check` / `test/new_tests.py` skips this multi-minute benchmark.
set -eo pipefail
if [ -z "${LIOBIN:-}" ]; then
  LIOBIN=../../../liosolo/liosolo
fi
SALIDA="${1:-output}"
source ../../../liohome.sh
"$LIOBIN" -i heme_td.in -b DZVP -c heme.xyz -v > "$SALIDA"
