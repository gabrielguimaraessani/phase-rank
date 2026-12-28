#!/bin/sh
set -eu
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
sh build.sh
python -Bu shared.py
python -Bu refine.py
python -Bu block.py
python -Bu cover/trees.py --build
python -Bu time_cpu.py --generic
python -Bu time_cpu.py
sh check.sh
python -B figures.py
