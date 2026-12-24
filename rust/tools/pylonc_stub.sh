#!/bin/zsh
# Checks crates/vs-camera/src/pylonc.rs against Basler's headers (tools/pylonc_stub.py), then
# builds .check/camera/libpylonc.dylib, a stand-in for Basler's PylonC library.
#   tools/pylonc_stub.sh [folder with pylonc/PylonC.h and genapic/GenApiC.h]
# Without a folder it uses .check/camera/include, and fills that first with
# Basler's headers (pylon 11.2) from a public repository; they are not ours to keep in git.
set -e
cd "$(dirname "$0")/.."
INC=${1:-$PWD/.check/camera/include}
if [ ! -f $INC/pylonc/PylonC.h ]; then
  for f in pylonc/{PylonC,PylonCEnums,PylonCDefines,PylonCError,PylonC32BitMethods}.h genapic/{GenApiC,GenApiCEnums,GenApiCDefines,GenApiCError,GenApiCTypes,GenApiC32BitMethods}.h; do
    mkdir -p $INC/${f:h}
    gh api -H "Accept: application/vnd.github.raw" repos/2060490154/blaser/contents/$f > $INC/$f
  done
fi
python3 tools/pylonc_stub.py $INC
cc -shared -fPIC -O1 -Wall -Wno-unused -Wno-empty-body -Werror=incompatible-pointer-types -I $INC tools/pylonc_stub.c -o .check/camera/libpylonc.dylib
