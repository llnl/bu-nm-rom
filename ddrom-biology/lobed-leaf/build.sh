#!/bin/sh
set -eu
if [ "$(uname)" = Darwin ]; then
  for name in material sparse packed; do
    flags=""
    if [ "$name" = material ]; then flags="-ffast-math"; fi
    clang++ -std=c++17 -O3 $flags -Wno-deprecated-declarations -dynamiclib "$name.cpp" -framework Accelerate -o "$name.dylib"
  done
elif [ "$(uname)" = Linux ]; then
  cxx=${CXX:-c++}
  "$cxx" -std=c++17 -O3 -fPIC -shared material.cpp -o material.so
  blas_flags=$(pkg-config --cflags --libs openblas)
  "$cxx" -std=c++17 -O3 -fPIC -shared packed.cpp -o libpacked.so $blas_flags
  # Older builds left a shared library that shadows the Python module.
  rm -f packed.so
fi
