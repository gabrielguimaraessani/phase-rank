#!/bin/sh
set -eu
g++ -O3 -march=native -std=c++17 -ffp-contract=off -fno-fast-math -fPIC -shared cpu.cpp -o cpu.so
g++ -O3 -march=native -std=c++17 -ffp-contract=off -fno-fast-math -fPIC -shared generic.cpp -o generic.so
