#!/bin/sh
# Builds the OpenCV the app links with: 5.1.0, the version and options of the
# Python app's opencv-contrib-python 5.1.0.95, as static libraries in
# third_party/opencv. Needs cmake and a C++ compiler; about 10 minutes.
#   tools/build_opencv.sh <unpacked opencv_contrib_python-5.1.0.95 source folder>
# The source is the package's .tar.gz on PyPI.
set -e
SRC=${1:?give the unpacked opencv_contrib_python-5.1.0.95 folder}
SRC=$(cd "$SRC" && pwd)
HERE=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$HERE/third_party/build"
cd "$HERE/third_party/build"
cmake -S "$SRC/opencv" -B . -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
  -DCMAKE_INSTALL_PREFIX="$HERE/third_party/opencv" \
  -DOPENCV_EXTRA_MODULES_PATH="$SRC/opencv_contrib/modules" \
  -DBUILD_LIST=core,imgproc,imgcodecs,geometry,calib,features,flann,objdetect,photo,dnn,dnn_superres,wechat_qrcode,videoio,video \
  -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_opencv_apps=OFF \
  -DBUILD_JAVA=OFF -DBUILD_opencv_python3=OFF -DWITH_FFMPEG=OFF -DWITH_VTK=OFF \
  -DWITH_OPENEXR=OFF -DWITH_OPENCL=OFF -DBUILD_ZLIB=ON -DBUILD_PNG=ON -DBUILD_JPEG=ON \
  -DBUILD_TIFF=ON -DBUILD_WEBP=ON -DWITH_OPENJPEG=OFF -DWITH_JASPER=OFF -DWITH_AVIF=OFF
cmake --build . --config Release -j "${JOBS:-6}"
cmake --install . --config Release
