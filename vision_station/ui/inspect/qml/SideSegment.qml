// One side of the board in the track: its number, name and state. Done,
// failed, being inspected, waiting for the operator, or later.
import QtQuick

Rectangle {
    id: seg
    objectName: "sideSegment"
    property int number: 1
    property string sideName: ""
    property string sideState: "wait"     // pass | fail | now | turn | wait
    property string sub: ""
    property bool compact: false

    radius: 9
    clip: true
    color: sideState === "fail" ? Qt.rgba(0.898, 0.282, 0.302, 0.08)
         : sideState === "now" ? Qt.rgba(0.239, 0.545, 0.992, 0.09)
         : sideState === "turn" ? Qt.rgba(0.941, 0.639, 0.227, 0.10)
         : T.s2
    border.width: 1
    border.color: sideState === "fail" ? Qt.rgba(0.898, 0.282, 0.302, 0.55)
                : sideState === "now" ? T.accent
                : sideState === "turn" ? T.warn
                : T.line
    Behavior on color { ColorAnimation { duration: 200 } }

    Rectangle {
        id: num
        width: 26; height: 26; radius: 13
        anchors { left: parent.left; leftMargin: seg.compact ? 9 : 14; verticalCenter: parent.verticalCenter }
        color: seg.sideState === "pass" ? T.pass
             : seg.sideState === "fail" ? T.fail
             : seg.sideState === "now" ? T.accent
             : seg.sideState === "turn" ? T.warn
             : T.s3
        Text {
            anchors.centerIn: parent
            text: seg.number
            color: seg.sideState === "turn" ? "#1A1200"
                 : seg.sideState === "wait" ? T.text2 : "#FFFFFF"
            font.family: T.font; font.pixelSize: 13; font.weight: Font.Bold
        }
    }

    Column {
        anchors {
            left: num.right; leftMargin: 10; right: icon.left; rightMargin: 6
            verticalCenter: parent.verticalCenter
        }
        spacing: 1
        Text {
            width: parent.width
            text: seg.sideName; color: T.text
            font.family: T.font; font.pixelSize: 14; font.weight: Font.DemiBold
            elide: Text.ElideRight
        }
        Text {
            width: parent.width
            visible: !seg.compact
            text: seg.sub; color: T.muted
            font.family: T.font; font.pixelSize: 12
            elide: Text.ElideRight
        }
    }

    // The state mark. The spinner and the progress bar exist only while
    // this side is inspected: an Animator stopped by `running: false` kept
    // the scene drawing ~30 frames a second after the side had passed, and
    // left the mark turned at whatever angle it stopped.
    Item {
        id: icon
        width: 22; height: 22
        anchors { right: parent.right; rightMargin: seg.compact ? 8 : 14; verticalCenter: parent.verticalCenter }
        visible: seg.sideState !== "wait"
        Text {
            anchors.centerIn: parent
            visible: seg.sideState !== "now"
            font.family: ico.family
            font.pixelSize: 19
            text: seg.sideState === "pass" ? ico.check_circle_fill
                : seg.sideState === "fail" ? ico.x_circle_fill
                : seg.sideState === "turn" ? ico.arrows_clockwise : ""
            color: seg.sideState === "pass" ? T.passInk
                 : seg.sideState === "fail" ? T.failInk : T.warnInk
        }
        Loader {
            anchors.centerIn: parent
            active: seg.sideState === "now"
            sourceComponent: Text {
                font.family: ico.family
                font.pixelSize: 19
                text: ico.spinner_gap
                color: T.accentInk
                RotationAnimator on rotation { from: 0; to: 360; duration: 1100; loops: Animation.Infinite }
            }
        }
    }

    // progress while inspecting: a bar sliding in, drawn on the render thread
    Loader {
        anchors { left: parent.left; right: parent.right; bottom: parent.bottom }
        height: 3
        active: seg.sideState === "now"
        sourceComponent: Item {
            clip: true
            Rectangle {
                id: bar
                width: parent.width; height: 3; color: T.accent
                x: -width
                XAnimator on x {
                    from: -bar.width; to: -bar.width * 0.05
                    duration: Math.max(600, station.expectedMs > 0 ? station.expectedMs : 2500)
                    easing.type: Easing.OutCubic
                }
            }
        }
    }
}
