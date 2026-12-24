#!/bin/sh
# OpenCV 5.1.0 for Windows x86_64, built on a Mac or Linux with MinGW, as static
# libraries in third_party/opencv-windows. The options are those of
# tools/build_opencv.sh plus DirectShow cameras. Without Intel IPP, which is for
# Microsoft's compiler only: pictures are computed as on the Mac, where the
# program was compared with Python.
#   tools/build_opencv_mingw.sh <unpacked opencv_contrib_python-5.1.0.95 source folder>
# Needs cmake and mingw-w64 (brew install mingw-w64).
set -e
SRC=$(cd "${1:?give the unpacked opencv_contrib_python-5.1.0.95 folder}" && pwd)
HERE=$(cd "$(dirname "$0")/.." && pwd)
WORK=${VS_OPENCV_WORK:-$HERE/third_party/build-windows}
OUT=${VS_OPENCV_DIR:-$HERE/third_party/opencv-windows}
mkdir -p "$WORK"
cat > "$WORK/mingw.cmake" <<'T'
set(CMAKE_SYSTEM_NAME Windows)
set(CMAKE_SYSTEM_PROCESSOR AMD64)
set(CMAKE_C_COMPILER x86_64-w64-mingw32-gcc)
set(CMAKE_CXX_COMPILER x86_64-w64-mingw32-g++)
set(CMAKE_RC_COMPILER x86_64-w64-mingw32-windres)
execute_process(COMMAND x86_64-w64-mingw32-gcc -print-sysroot OUTPUT_VARIABLE SR OUTPUT_STRIP_TRAILING_WHITESPACE)
# GCC does not align the stack to 32 bytes on Windows but reads AVX values from it as if it
# did: random crashes. The assembler then writes every such move as an unaligned one.
set(CMAKE_C_FLAGS_INIT "-Wa,-muse-unaligned-vector-move -ffile-prefix-map=${CMAKE_SOURCE_DIR}=opencv")
set(CMAKE_CXX_FLAGS_INIT "-Wa,-muse-unaligned-vector-move -ffile-prefix-map=${CMAKE_SOURCE_DIR}=opencv")
set(CMAKE_FIND_ROOT_PATH ${SR}/x86_64-w64-mingw32)
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)
T
cmake -S "$SRC/opencv" -B "$WORK" -DCMAKE_TOOLCHAIN_FILE="$WORK/mingw.cmake" -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=OFF -DCMAKE_INSTALL_PREFIX="$OUT" -DOPENCV_EXTRA_MODULES_PATH="$SRC/opencv_contrib/modules" \
  -DOPENCV_INCLUDE_INSTALL_PATH=include/opencv5 -DOPENCV_LIB_INSTALL_PATH=lib \
  -DOPENCV_LIB_ARCHIVE_INSTALL_PATH=lib -DOPENCV_3P_LIB_INSTALL_PATH=lib/opencv5/3rdparty \
  -DOPENCV_LICENSES_INSTALL_PATH=share/licenses/opencv5 \
  -DBUILD_LIST=core,imgproc,imgcodecs,geometry,calib,features,flann,objdetect,photo,dnn,dnn_superres,wechat_qrcode,videoio,video \
  -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_opencv_apps=OFF \
  -DBUILD_JAVA=OFF -DBUILD_opencv_python3=OFF -DWITH_FFMPEG=OFF -DWITH_VTK=OFF -DWITH_MSMF=OFF \
  -DWITH_OBSENSOR=OFF -DWITH_DIRECTX=OFF -DWITH_IPP=OFF -DWITH_LAPACK=OFF -DWITH_GSTREAMER=OFF \
  -DWITH_OPENEXR=OFF -DWITH_OPENCL=OFF -DBUILD_ZLIB=ON -DBUILD_PNG=ON -DBUILD_JPEG=ON \
  -DBUILD_TIFF=ON -DBUILD_WEBP=ON -DWITH_OPENJPEG=OFF -DWITH_JASPER=OFF -DWITH_AVIF=OFF
cmake --build "$WORK" -j "${JOBS:-6}"
cmake --install "$WORK"
