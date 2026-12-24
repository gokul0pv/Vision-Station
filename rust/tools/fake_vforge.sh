#!/bin/sh
# Stands in for the trainer (vforge) in the comparisons: keeps what it was
# given beside itself, and answers with a network made beforehand. What it
# does is written in the file "mode": one word for each time it is started.
HERE=$(cd "$(dirname "$0")" && pwd)
echo "$*" >> "$HERE/args.txt"
while [ $# -gt 0 ]; do case $1 in --data) D=$2;; --out) O=$2;; esac; shift; done
MODE=$(head -1 "$HERE/mode"); sed 1d "$HERE/mode" > "$HERE/mode2"; mv "$HERE/mode2" "$HERE/mode"
rm -rf "$HERE/data"; cp -R "$(dirname "$D")" "$HERE/data"
echo '{"t":"start","epochs":3}'
echo 'not a line of JSON'
echo '{"t":"batch","epoch":1,"batch":2,"batches":4}'
echo '{"t":"epoch","epoch":1,"epochs":3,"metrics":{"precision":0.5,"recall":0.25,"map50":0.4}}'
case $MODE in
  full) echo '{"t":"error","message":"CUDA: Out of memory","oom":false}'; exit 0;;
  error) echo '{"t":"error","message":"no such tiles"}'; exit 1;;
  dies) echo "starting" >&2; echo "the driver is too old" >&2; exit 3;;
  gone) echo "{\"t\":\"done\",\"onnx\":\"$O/nothing.onnx\"}"; exit 0;;
  sleeps) echo $$ > "$HERE/pid"; exec sleep 60;;
esac
echo '{"t":"epoch","epoch":3,"epochs":3,"metrics":{"precision":0.991,"recall":0.98,"map50":0.97}}'
echo '{"t":"export"}'
cp "$HERE/net.onnx" "$O/best.onnx"; echo weights > "$O/best.vfm"
if [ "$MODE" = plain ]; then M=''; else M=',"metrics":{"precision":0.99,"recall":0.98,"map50":0.97}'; fi
echo "{\"t\":\"done\",\"onnx\":\"$O/best.onnx\",\"model\":\"$O/best.vfm\"$M}"
