#!/bin/sh
# Offline build for Gemma4-Neo unified engine + API server (`gemma_neo`) and streaming SBS packager (`gemma_neo_pack`).
set -eu
Q=~/Documents/AI/gemma4-qat
A=~/Documents/AI/ALife-Platform/Google-Gemma4
SRC=$Q/native/src/gemma-native
B=$Q/native/build-mac
T=$A/originals/tools/native-20261014-r1
L=$A/build/legacy-20261013/_deps
SPM=~/Documents/AI/ALife-Platform/runs/google_gemma4_private_upload/20261014/export-repo/Google-Gemma4/work/source/native-dependencies/native-20261014-r1/sentencepiece

mkdir -p "$Q/native/bin/mac"
cmake -S "$SRC" -B "$B" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_DISABLE_FIND_PACKAGE_OpenSSL=ON \
  -DFETCHCONTENT_FULLY_DISCONNECTED=ON \
  -DHWY_ENABLE_TESTS=OFF \
  -DHWY_ENABLE_EXAMPLES=OFF \
  -DNATIVE_SQLITE_SOURCE="$T/sqlite-amalgamation-3500400" \
  -DNATIVE_ABSL_SOURCE="$T/abseil-source" \
  -DFETCHCONTENT_SOURCE_DIR_HIGHWAY="$L/highway-src" \
  -DFETCHCONTENT_SOURCE_DIR_JSON="$L/json-src" \
  -DFETCHCONTENT_SOURCE_DIR_HTTPLIB="$L/httplib-src" \
  -DFETCHCONTENT_SOURCE_DIR_BENCHMARK="$L/benchmark-src" \
  -DFETCHCONTENT_SOURCE_DIR_SENTENCEPIECE="$SPM" \
  "-DCMAKE_CXX_FLAGS=-mcpu=apple-m1 -DHWY_HAVE_SCALAR_BF16_TYPE=0"

cmake --build "$B" --target gemma_neo gemma_neo_pack --parallel 6
cp "$B/gemma_neo" "$Q/native/bin/mac/gemma_neo"
cp "$B/gemma_neo_pack" "$Q/native/bin/mac/gemma_neo_pack"
/usr/bin/strip -S "$Q/native/bin/mac/gemma_neo" "$Q/native/bin/mac/gemma_neo_pack"
ls -lh "$Q/native/bin/mac/gemma_neo" "$Q/native/bin/mac/gemma_neo_pack"
echo "NATIVE_BUILD_DONE"
