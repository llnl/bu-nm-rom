#!/bin/sh
# Build the standalone single-rank driver from unmodified libROM source.
# Requires C++17, MPI, serial HDF5 headers, ScaLAPACK and BLAS/LAPACK.
set -eu
src=$(cd "${1:?Pass path to libROM source checkout}" && pwd)
here=$(cd "$(dirname "$0")" && pwd)
out=${2:-"$here/librom_eqp"}
work=$(mktemp -d)
trap 'rm -f "$work"/*.o "$work"/FCMangle.h "$work"/CAROM_config.h; rmdir "$work"' EXIT
# For the lowercase trailing-underscore Fortran ABI of our ScaLAPACK build.
echo '#define CAROM_FC_GLOBAL(x,y) x ## _' > "$work/FCMangle.h"
sed -e '/^#cmakedefine /d' -e 's/^#cmakedefine01 HDF5_IS_PARALLEL.*/#define HDF5_IS_PARALLEL 0/' \
    -e 's/^#cmakedefine01 \([^ ]*\).*/#define \1 1/' \
    "$src/lib/CAROM_config.h.in" > "$work/CAROM_config.h"
case "$(uname)" in
  Darwin) stripflag=-Wl,-dead_strip ;;
  *) stripflag=-Wl,--gc-sections ;;
esac
# Only the referenced libROM functions are linked. No MFEM mesh is needed.
for f in linalg/Matrix linalg/Vector linalg/NNLS utils/Utilities utils/ParallelBuffer utils/mpi_utils; do
  ${CXX:-mpicxx} -O3 -std=c++17 -ffunction-sections -fdata-sections -I"$work" -I"$src/lib" ${CPPFLAGS:-} \
    -c "$src/lib/$f.cpp" -o "$work/${f##*/}.o"
done
${CXX:-mpicxx} -O3 -std=c++17 -I"$work" -I"$src/lib" ${CPPFLAGS:-} \
  "$here/librom_eqp.cpp" "$work"/*.o "$stripflag" ${LDFLAGS:-} \
  ${EQP_LIBS:--lscalapack -llapack -lblas} -o "$out"
