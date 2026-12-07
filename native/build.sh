#!/usr/bin/env bash
# Never add -ffast-math: it changes the rounding and the results stop matching V1.
set -e
cd "$(dirname "$0")"
g++ -O3 -std=c++17 -fopenmp -ffp-contract=off -shared -fPIC score.cpp -o libscore.so
echo "built native/libscore.so"