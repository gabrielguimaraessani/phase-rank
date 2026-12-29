#!/bin/sh
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
sh build.sh
python -B proof.py --check
sh floor/run.sh
for f in ridges joint limit allpass; do python -B ridges/$f.py; done
python -B validate.py
python -B triples.py
python -B replay.py
