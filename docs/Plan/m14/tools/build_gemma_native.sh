#!/usr/bin/env bash
# Build gemma_native (CPU, Release) on the Jetson from ~/gemma4-qat/src.
# Rules: nice -n 10, make -j2, abort if available RAM < 800 MB, never touch ALife.
set -euo pipefail
ROOT="${ROOT:-$HOME/gemma4-qat}"
cd "$ROOT"
ST="$ROOT/STATUS.txt"
log() { printf '%s\n' "$*"; }
status() {
  local stage="$1" pct="$2" note="$3"
  local now
  now="$(date '+%Y-%m-%d %H:%M:%S %Z')"
  mkdir -p "$ROOT/logs"
  cat > "$ST" <<EOT
stage: $stage
percent: $pct
time: $now
note: $note
EOT
  cp "$ST" "$ROOT/logs/STATUS.txt"
  printf '%s  [%s] %s%%  %s\n' "$now" "$stage" "$pct" "$note" | tee -a "$ROOT/logs/build.log"
}
avail_mb() { awk '/MemAvailable:/ {printf "%d", $2/1024}' /proc/meminfo; }
check_idle() {
  if ps -ef | grep -E 'cell_sim|ALife|alife' | grep -v grep >/dev/null; then
    status aborted 0 "ALife/cell_sim process detected; not starting a heavy job"
    exit 2
  fi
  local a
  a="$(avail_mb)"
  if [[ "$a" -lt 800 ]]; then
    status aborted 0 "available RAM ${a}MB < 800MB; abort"
    exit 3
  fi
  log "available RAM ${a}MB; no ALife job"
}
check_idle
# sentencepiece may expect third_party/absl
if [[ ! -e src/deps/sentencepiece/third_party/absl ]]; then
  ln -sfn ../../abseil/absl src/deps/sentencepiece/third_party/absl
fi
status cmake-configure 15 "cmake Release CPU, FETCHCONTENT disconnected"
cmake -S "$ROOT/src/gemma-native" -B "$ROOT/build" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_DISABLE_FIND_PACKAGE_OpenSSL=ON \
  -DFETCHCONTENT_FULLY_DISCONNECTED=ON \
  -DHWY_ENABLE_TESTS=OFF \
  -DHWY_ENABLE_EXAMPLES=OFF \
  -DHWY_ENABLE_CONTRIB=ON \
  -DNATIVE_SQLITE_SOURCE="$ROOT/src/deps/sqlite" \
  -DNATIVE_ABSL_SOURCE="$ROOT/src/deps/abseil" \
  -DFETCHCONTENT_SOURCE_DIR_HIGHWAY="$ROOT/src/deps/highway" \
  -DFETCHCONTENT_SOURCE_DIR_JSON="$ROOT/src/deps/json" \
  -DFETCHCONTENT_SOURCE_DIR_SENTENCEPIECE="$ROOT/src/deps/sentencepiece" \
  -DFETCHCONTENT_SOURCE_DIR_HTTPLIB="$ROOT/src/deps/httplib" \
  -DFETCHCONTENT_SOURCE_DIR_BENCHMARK="$ROOT/src/deps/benchmark" \
  -DCMAKE_CXX_FLAGS="-DHWY_HAVE_SCALAR_BF16_TYPE=0" \
  | tee -a "$ROOT/logs/cmake-configure.log"
check_idle
status cmake-build 30 "nice -n 10 cmake --build -j2 gemma_native"
nice -n 10 cmake --build "$ROOT/build" --target gemma_native -- -j2 2>&1 | tee -a "$ROOT/logs/cmake-build.log"
check_idle
BIN=$(find "$ROOT/build" -type f -name gemma_native -perm -111 | head -1)
if [[ -z "$BIN" ]]; then
  status build-failed 0 "gemma_native binary not found"
  exit 4
fi
install -d "$ROOT/bin"
cp -f "$BIN" "$ROOT/bin/gemma_native"
chmod +x "$ROOT/bin/gemma_native"
"$ROOT/bin/gemma_native" --help | tee -a "$ROOT/logs/cmake-build.log"
status build-done 70 "gemma_native built at $ROOT/bin/gemma_native"
