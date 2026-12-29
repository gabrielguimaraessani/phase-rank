#!/bin/sh
set -eu
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B phase/real_jacobian.py
python -B phase/check_phase.py
python -B phase/reduced.py
python -B block.py --check
python -B cover/trees.py
python -B audit.py
sh build.sh
python -B time_cpu.py --check --generic
python -B time_cpu.py --check
sh shared-inputs/check.sh
python -B shared-inputs/summary.py
