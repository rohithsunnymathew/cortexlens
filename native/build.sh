#!/usr/bin/env bash
# Build the cortexlens llama.cpp helper against an existing llama.cpp build.
#   ./native/build.sh                      # uses $LLAMA_CPP_DIR or ~/.unsloth/llama.cpp
#   LLAMA_CPP_DIR=~/src/llama.cpp ./native/build.sh
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
LLAMA="${LLAMA_CPP_DIR:-$HOME/.unsloth/llama.cpp}"
[ -f "$LLAMA/include/llama.h" ] || { echo "llama.cpp not found at $LLAMA (set LLAMA_CPP_DIR)"; exit 1; }

# find the directory holding libllama (shared or static)
LIBDIR=""
for d in "$LLAMA/build/bin" "$LLAMA/build/src" "$LLAMA/build/lib" "$LLAMA/build"; do
  if ls "$d"/libllama.* >/dev/null 2>&1; then LIBDIR="$d"; break; fi
done
[ -n "$LIBDIR" ] || { echo "libllama not found under $LLAMA/build. Build llama.cpp first (cmake -B build && cmake --build build -j)"; exit 1; }

OUT="$HERE/../cortexlens/bin"
mkdir -p "$OUT"
CXX="${CXX:-c++}"
LIBS=(-L"$LIBDIR" -lllama)
# static builds need ggml libs too; shared builds pick them up via libllama
if ls "$LIBDIR"/libllama.a >/dev/null 2>&1; then
  for d in "$LLAMA/build/ggml/src" "$LLAMA/build/ggml/src/ggml-metal" "$LLAMA/build/ggml/src/ggml-blas" "$LLAMA/build/ggml/src/ggml-cpu"; do
    for l in "$d"/libggml*.a; do [ -f "$l" ] && LIBS+=("$l"); done
  done
  [ "$(uname)" = "Darwin" ] && LIBS+=(-framework Metal -framework Foundation -framework MetalKit -framework Accelerate)
fi
for d in "$LIBDIR" "$LLAMA/build/ggml/src"; do
  if compgen -G "$d/libggml.so*" >/dev/null || compgen -G "$d/libggml*.dylib" >/dev/null; then LIBS+=(-L"$d" -lggml -lggml-base); break; fi
done

"$CXX" -std=c++17 -O2 "$HERE/cortexlens_llama.cpp" \
  -I"$LLAMA/include" -I"$LLAMA/ggml/include" \
  "${LIBS[@]}" -Wl,-rpath,"$LIBDIR" -Wl,-rpath,"$LLAMA/build/ggml/src" -lpthread \
  -o "$OUT/cortexlens-llama"
echo "built $OUT/cortexlens-llama"
