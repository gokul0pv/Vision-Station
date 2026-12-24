Detector dataset exported from Vision Station

  train images : {train}
  val images   : {val}
  classes      : {classes}

On a PC with a graphics card (any make, 4 GB or more), with Vision on
Rust's vforge.exe beside this file, on PATH, or named by VFORGE:

    train.bat

Training prints mAP50 ("map50") after every pass. Read the best like this:

    above 0.95   ready for the line
    0.85 - 0.95  usable, expect occasional misses
    below 0.85   more labelled images, not more epochs

The model is runs\best.onnx. Copy that file into
    projects\<your model>\models\
then in Vision Station add a "Detect with YOLO" tool and point its
Model file setting at it. No GPU is needed to run it.
