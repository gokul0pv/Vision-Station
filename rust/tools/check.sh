#!/bin/zsh
# Compares this app with the Python one, everything recorded, side by side.
#   tools/check.sh [Vision-Station folder]
# Keeps in .check/ (not in git) what it needs, and makes only what is missing:
#   venv        the Python and packages the recordings are made with
#   eng1..3     inspections, three seeds      (tools/record_engine.py, 150 jobs)
#   mod1..3     text, codes, networks         (tools/record_models.py)
#   adv1..2     jobs with their own network   (tools/record_advanced.py)
#   train       whole training sessions       (tools/record_training.py)
#   rest        exposure, colour, teaching    (tools/record_rest.py)
#   parts       Find parts, the parts library (tools/record_parts.py)
#   light       light, scanner, firewall      (tools/record_light.py; needs .check/qt)
#   camera      camera settings, thread   (tools/record_camera.py, two seeds; tools/pylonc_stub.sh: Pylon's stand-in)
#   canvas      the picture canvas, its bars, previews (tools/record_canvas.py, look_canvas.py; .check/qt)
#   tuning      light, diagnostics, dataset   (tools/record_tuning.py; needs parts)
#   pack        packages, preflight, pictures (tools/record_package.py)
#   rules       rules the others hardly reach (tools/record_rules.py)
#   station     the station, whole sessions of the window (tools/record_station.py, station_sessions.py; .check/qt, needs parts)
# The look has its recordings in crates/vs-ui/tests/cases (tools/record_design.py, record_controls.py; .check/qt).
# Delete one of them to have it recorded again. Needs models/ and runtime/
# (tools/get_models.py) and third_party/opencv (tools/build_opencv.sh).
cd "$(dirname "$0")/.."
REPO=${1:-..}
C=$PWD/.check
PY=$C/venv/bin/python
need_python() {
  [ -x $PY ] && return
  python3.12 -m venv $C/venv && $C/venv/bin/pip install -q numpy==2.5.5 opencv-contrib-python==5.1.0.95 onnx==1.24.0 onnxruntime==1.32.0 pillow==13.0.0
}
for k in 1 2 3; do
  [ -f $C/eng$k/engine.jsonl ] || { need_python; $PY tools/record_engine.py $REPO $C/eng$k 150 $k || exit 1; }
  [ -f $C/mod$k/models.jsonl ] || { need_python; $PY tools/record_models.py $REPO $C/mod$k $((k == 1 ? 12 : 30)) $k || exit 1; }
done
[ -f $C/mod4/models.jsonl ] || { need_python; $PY tools/record_models.py $REPO $C/mod4 40 4 earlier || exit 1; }
for k in 1 2; do
  [ -f $C/adv$k/advanced.jsonl ] || { need_python; $PY tools/record_advanced.py $REPO $C/adv$k 25 $k || exit 1; }
done
SETS=(first poor big-nothing rounds many)
for s in $SETS; do
  [ -f $C/train/training-$s.jsonl ] || { need_python; PYTHONPATH=tools $PY tools/record_training.py $REPO $C/train ${s/-/,} || exit 1; }
done
for s in small teach learn; do
  [ -f $C/rest/rest-$s.jsonl ] || { need_python; PYTHONPATH=tools $PY tools/record_rest.py $REPO $C/rest $s || exit 1; }
done
need_python
for s in looks colours turned trained pieces; do
  [ -f $C/parts/$s/parts.jsonl ] || $PY tools/record_parts.py $REPO $C/parts $s > $C/parts-$s.log 2>&1 &
done; wait
for s in looks colours turned trained pieces; do
  [ -f $C/parts/$s/parts.jsonl ] || { tail -5 $C/parts-$s.log; exit 1; }
done
# the light and the scanner, recorded with .check/qt (PySide6)
[ -f $C/light/light.jsonl ] || $C/qt/bin/python tools/record_light.py $REPO $C/light || exit 1
[ -f $C/light/ai.jsonl ] || $C/qt/bin/python tools/record_light.py $REPO $C/light ai 1223 $C/parts > $C/light-ai-rec.log 2>&1 || { tail -5 $C/light-ai-rec.log; exit 1; }
mkdir -p $C/canvas
[ -f $C/canvas/canvas.json ] || $C/qt/bin/python tools/record_canvas.py $REPO $C/canvas/canvas.json > $C/canvas-rec.log 2>&1 || { tail -5 $C/canvas-rec.log; exit 1; }
[ -f $C/canvas/pixels-grid.png ] || $C/qt/bin/python tools/look_canvas.py $REPO $C/canvas > $C/canvas-rec.log 2>&1 || { tail -5 $C/canvas-rec.log; exit 1; }
[ -f $C/camera/camera.jsonl ] || { mkdir -p $C/camera; $PY tools/record_camera.py $REPO $C/camera/camera.jsonl || exit 1; }
[ -f $C/camera/seed2.jsonl ] || $PY tools/record_camera.py $REPO $C/camera/seed2.jsonl 2 || exit 1
[ -f $C/camera/libpylonc.dylib ] || tools/pylonc_stub.sh || exit 1
[ -f $C/tuning/tuning.jsonl ] || $PY tools/record_tuning.py $REPO $C/tuning $C/parts || exit 1
[ -f $C/pack/package.jsonl ] || $PY tools/record_package.py $REPO $C/pack > $C/pack-rec.log 2>&1 || { tail -5 $C/pack-rec.log; exit 1; }
[ -f $C/pack/more.jsonl ] || $PY tools/record_package.py $REPO $C/pack more > $C/pack-rec.log 2>&1 || { tail -5 $C/pack-rec.log; exit 1; }
[ -f $C/rules/models.jsonl ] || $PY tools/record_rules.py $REPO $C/rules > $C/rules-rec.log 2>&1 || { tail -5 $C/rules-rec.log; exit 1; }
for s in small edit jobs run more ai few; do
  [ -f $C/station/$s.jsonl ] || $C/qt/bin/python tools/record_station.py $REPO $C/station $s > $C/station-rec.log 2>&1 || { tail -5 $C/station-rec.log; exit 1; }
done
# one build each, the parts that do not depend on each other three at a time; every log is kept
python3 tools/check_engine.py cargo; A=$?
python3 tools/check_tests.py cargo; B=$?
# packages: Python reads what Rust wrote
$PY tools/check_package.py $REPO $C/pack; P=$?
[ $A = 0 ] && [ $B = 0 ] && [ $P = 0 ] && echo "ALL THE SAME" || { echo "SOMETHING DIFFERS (engine $A, tests $B, packages $P)"; exit 1; }
