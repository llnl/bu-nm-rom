#!/bin/sh
set -eu
if [ "$(uname)" = Darwin ]; then
  for name in material sparse packed; do
    flags=""
    if [ "$name" = material ]; then flags="-ffast-math"; fi
    clang++ -std=c++17 -O3 $flags -Wno-deprecated-declarations -dynamiclib "$name.cpp" -framework Accelerate -o "$name.dylib"
  done
fi
