#!/bin/sh
# The toolchain of a release build inside a manylinux_2_28 container (glibc 2.28, root). Sourced by the build step, before
# ci/release_build.sh: it sets CXX and NM and puts cargo and clang on PATH.
#   gcc-toolset-14   the C++23 compiler the cpu library's runtime is built with (and nvcc's host compiler)
#   clang, llvm      the binding is compiled with clang, and the contract's static libraries are LTO bitcode, which only LLVM's nm reads
#   rust stable      the same channel the branch CI builds with
#   numpy            the binding's tests import it; each interpreter that runs them gets it (a free-threaded one needs a binary wheel)
# the workspace belongs to the runner's user, not to root: git must still read it (version.sh, ls-files)
git config --global --add safe.directory '*'
dnf install -y --quiet clang llvm >/dev/null
. /opt/rh/gcc-toolset-14/enable
export CXX=g++
NM=$(ls /usr/bin/llvm-nm* | head -n 1)
export NM
curl -fsSL --retry 5 https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable >/dev/null
. "$HOME/.cargo/env"
for tag in cp312-cp312 cp314-cp314t cp315-cp315t; do
  /opt/python/$tag/bin/python -m pip install --quiet --prefer-binary "numpy>=2.2.5"
done
