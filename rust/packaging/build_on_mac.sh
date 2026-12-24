#!/bin/bash
# VisionStation.exe and vision-run.exe for Windows x86_64, built on a Mac (or Linux)
# with MinGW, and everything a PC needs beside them, in dist/program and a zip.
#   packaging/build_on_mac.sh
# Needs rustup, mingw-w64 and OpenCV from tools/build_opencv_mingw.sh. Folders can be
# named: VS_OPENCV_DIR (OpenCV for Windows), VS_WINDOWS_DLLS (onnxruntime.dll,
# DirectML.dll with their LICENSE and ThirdPartyNotices.txt, msvcp140.dll, msvcp140_1.dll,
# vcruntime140.dll, vcruntime140_1.dll), VS_MODELS (the networks), VS_DEMO, VS_DIST.
set -euo pipefail
cd "$(dirname "$0")/.."
T=x86_64-pc-windows-gnu
export VS_OPENCV_DIR=${VS_OPENCV_DIR:-$PWD/third_party/opencv-windows}
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-$PWD/target}
DLLS=${VS_WINDOWS_DLLS:-$PWD/runtime/windows}; MODELS=${VS_MODELS:-$PWD/models}
DEMO=${VS_DEMO:-$PWD/../projects/demo_led_panel}; DIST=${VS_DIST:-$PWD/dist}; OUT=$DIST/program
for f in onnxruntime.dll DirectML.dll LICENSE ThirdPartyNotices.txt msvcp140.dll msvcp140_1.dll vcruntime140.dll vcruntime140_1.dll; do
  [ -f "$DLLS/$f" ] || { echo "$DLLS/$f is missing"; exit 1; }
done
for d in projects part_library; do [ ! -e "$OUT/$d" ] || { echo "$OUT/$d exists: move it away first"; exit 1; }; done

# icon, version and manifest
VER=$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -1)
MADE=$CARGO_TARGET_DIR/package; mkdir -p "$MADE"
printf '#define VER_TEXT "%s"\n#define VER_NUMBERS %s,0\n' "$VER" "${VER//./,}" > "$MADE/version.h"
sed 's/\\\\/\//g' packaging/VisionStation.rc > "$MADE/VisionStation.rc"
x86_64-w64-mingw32-windres -I "$MADE" -I "$PWD" "$MADE/VisionStation.rc" -O coff -o "$MADE/VisionStation.o"

# see tools/build_opencv_mingw.sh: GCC, AVX and the stack on Windows
export CFLAGS_x86_64_pc_windows_gnu=-Wa,-muse-unaligned-vector-move CXXFLAGS_x86_64_pc_windows_gnu=-Wa,-muse-unaligned-vector-move
# the C++ runtime is inside the programs; function names stay, for the stacks in logs\crash.log
GCC=$(dirname "$(x86_64-w64-mingw32-gcc -print-file-name=libstdc++.a)")
W32=$(dirname "$(x86_64-w64-mingw32-gcc -print-file-name=libwinpthread.a)")
export CARGO_PROFILE_RELEASE_STRIP=debuginfo CXXSTDLIB_x86_64_pc_windows_gnu=static=stdc++
export CARGO_ENCODED_RUSTFLAGS=$(printf '%s\x1f' "--remap-path-prefix=$HOME=home" "--remap-path-prefix=$HOME/.cargo/registry/src=crates" "--remap-path-prefix=$PWD=vision-station" -Ctarget-feature=+crt-static "-Lnative=$GCC" "-Lnative=$W32" "-Clink-arg=$MADE/VisionStation.o" -Clink-arg=-static | sed $'s/\x1f$//')
export CARGO_TARGET_X86_64_PC_WINDOWS_GNU_LINKER=x86_64-w64-mingw32-gcc
RUSTC=$(rustup which rustc) "$(rustup which cargo)" build --release --locked --target $T -p vs-app -p vs-package

rm -rf "$OUT"; mkdir -p "$OUT/licenses"; : > "$DIST/missing.txt"
cp "$CARGO_TARGET_DIR/$T/release/vision-station.exe" "$OUT/VisionStation.exe"
cp "$CARGO_TARGET_DIR/$T/release/vision-run.exe" "$OUT/"
cp "$DLLS"/*.dll "$OUT/"
cp "$DLLS/LICENSE" "$OUT/licenses/onnxruntime-LICENSE.txt"; cp "$DLLS/ThirdPartyNotices.txt" "$OUT/licenses/onnxruntime-ThirdPartyNotices.txt"
network() { if [ -f "$MODELS/$1/$2" ]; then mkdir -p "$OUT/models/$1"; cp "$MODELS/$1/$2" "$OUT/models/$1/"; else echo "models\\$1\\$2" >> "$DIST/missing.txt"; fi; }
S=small; [ -f "$MODELS/ocr/rec_medium.onnx" ] && S=medium
for f in det_$S.onnx rec_$S.onnx rec_$S.txt textline_ori.onnx; do network ocr $f; done
for f in detect.onnx sr.onnx ESPCN_x2.onnx; do network cvai $f; done
network backbone resnet18_features.onnx; network parts parts_general.onnx
for f in vforge.exe WebView2Loader.dll; do network forge $f; done
if [ -f "$DEMO/project.json" ]; then mkdir -p "$OUT/demo"; rsync -a --exclude results --exclude dataset --exclude __pycache__ --exclude .DS_Store "$DEMO" "$OUT/demo/"; else echo 'demo\demo_led_panel' >> "$DIST/missing.txt"; fi
cp packaging/README.txt packaging/LICENSE.txt "$OUT/"; cp packaging/THIRD-PARTY.txt "$OUT/licenses/"
cp -R "$VS_OPENCV_DIR/share/licenses/opencv5" "$OUT/licenses/opencv"
CHANGED=$(git status --porcelain . 2>/dev/null | head -1)
echo "$(date '+%Y-%m-%d %H:%M') $(git rev-parse --short HEAD 2>/dev/null || echo nogit)${CHANGED:++changes}" > "$OUT/build_stamp.txt"
(cd "$OUT" && rm -f "$DIST/VisionStation-$VER.zip" && zip -qr "$DIST/VisionStation-$VER.zip" .)
echo "Made $OUT and $DIST/VisionStation-$VER.zip"
[ ! -s "$DIST/missing.txt" ] || { echo "NOT IN IT, because not here:"; cat "$DIST/missing.txt"; }
