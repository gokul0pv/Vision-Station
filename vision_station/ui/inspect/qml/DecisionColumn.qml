// The verdict, the one next step with its key, and what was found.
import QtQuick

Rectangle {
    id: col
    property bool compact: false
    readonly property string st: station.state
    readonly property bool solid: st === "accept" || st === "reject"
    readonly property int pad: compact ? 20 : 26
    color: T.s1

    Rectangle { anchors { left: parent.left; top: parent.top; bottom: parent.bottom } width: 1; color: T.line }

    // ---- the verdict / state block --------------------------------------
    Rectangle {
        id: verdict
        objectName: "verdictBlock"
        anchors { left: parent.left; right: parent.right; top: parent.top; leftMargin: 1 }
        height: content.implicitHeight + (col.compact ? 32 : 42)
        color: col.st === "accept" ? T.passBg
             : col.st === "reject" ? T.failBg
             : col.st === "inspecting" ? T.busyBg
             : (col.st === "turn" || col.st === "error") ? T.turnBg
             : T.s2
        Behavior on color { ColorAnimation { duration: 180 } }
        // the state strip, as on every card that carries a result (design.py)
        Rectangle {
            objectName: "stateStrip"
            anchors { left: parent.left; top: parent.top; bottom: parent.bottom }
            width: T.strip
            visible: col.st !== "ready"
            color: col.st === "accept" ? T.pass
                 : col.st === "reject" ? T.fail
                 : col.st === "inspecting" ? T.accent : T.warn
        }
        Rectangle {
            visible: !col.solid
            anchors { left: parent.left; right: parent.right; bottom: parent.bottom }
            height: 1
            color: col.st === "inspecting" ? T.busyLine
                 : (col.st === "turn" || col.st === "error") ? T.turnLine : T.line
        }

        Column {
            id: content
            anchors { left: parent.left; right: parent.right; top: parent.top
                      leftMargin: col.pad; rightMargin: col.pad; topMargin: col.compact ? 16 : 22 }
            spacing: 8

            Text {
                visible: !col.solid && text !== ""
                text: col.st === "ready" ? ""
                    : col.st === "inspecting" ? "Inspecting side " + (station.activeIndex + 1) + " of " + station.sideCount
                    : col.st === "error" ? "Not inspected"
                    : "Side " + (station.activeIndex + 1) + " of " + station.sideCount
                color: col.st === "inspecting" ? T.busyInk
                     : (col.st === "turn" || col.st === "error") ? T.turnInk
                     : T.muted
                font.family: T.font; font.pixelSize: 13; font.weight: Font.DemiBold
            }
            Text {
                id: word
                objectName: "verdictWord"
                width: parent.width - (meta.visible ? meta.width + 12 : 0)
                text: station.title
                // never cut off: a long title shrinks to the column's width
                fontSizeMode: Text.HorizontalFit
                minimumPixelSize: col.compact ? 24 : 30
                color: col.st === "accept" ? T.passInk
                     : col.st === "reject" ? T.failInk
                     : col.st === "inspecting" ? T.busyText
                     : (col.st === "turn" || col.st === "error") ? T.warnInk
                     : T.text
                font.family: T.fontDisplay
                font.pixelSize: col.solid ? (col.compact ? 48 : 68) : (col.compact ? 40 : 52)
                font.weight: Font.Bold
                font.letterSpacing: col.solid ? 1 : 0
                transformOrigin: Item.Left
                // the verdict arrives: it settles into place (render thread)
                ScaleAnimator on scale { id: reveal; from: 0.96; to: 1; duration: 180; running: false
                                         easing.type: Easing.OutCubic }
            }
            Text {
                objectName: "verdictSub"
                width: parent.width
                text: station.subtitle
                wrapMode: Text.WordWrap
                color: col.solid ? T.text2
                     : col.st === "inspecting" ? T.busyText
                     : (col.st === "turn" || col.st === "error") ? T.turnText
                     : T.text2
                font.family: T.font; font.pixelSize: 15
            }
            Rectangle {
                visible: col.st === "inspecting"
                width: parent.width; height: 6; radius: 3
                color: T.track
                clip: true
                Rectangle {
                    id: pfill
                    width: parent.width; height: 6; radius: 3; color: T.accentInk
                    x: -width
                    XAnimator on x {
                        running: col.st === "inspecting"
                        from: -pfill.width; to: -pfill.width * 0.05
                        duration: Math.max(600, station.expectedMs > 0 ? station.expectedMs : 2500)
                        easing.type: Easing.OutCubic
                    }
                }
            }
        }
        Text {
            id: meta
            visible: col.solid && station.metaText !== ""
            anchors { right: parent.right; top: parent.top; rightMargin: col.pad - 2; topMargin: col.compact ? 16 : 22 }
            horizontalAlignment: Text.AlignRight
            text: station.metaText
            color: T.text2
            font.family: T.font; font.pixelSize: 13; lineHeight: 1.3
        }
    }

    Connections {
        target: station
        property string was: ""
        function onChanged() {
            if (station.state !== was && (station.state === "accept" || station.state === "reject"))
                reveal.restart()
            was = station.state
        }
    }

    // ---- next step -------------------------------------------------------
    Column {
        id: next
        anchors { left: parent.left; right: parent.right; top: verdict.bottom
                  leftMargin: col.pad; rightMargin: col.pad; topMargin: col.compact ? 14 : 18 }
        spacing: 10

        Text {
            objectName: "nextText"
            width: parent.width
            visible: station.nextText !== ""
            text: station.nextText
            wrapMode: Text.WordWrap
            color: T.text
            font.family: T.font; font.pixelSize: 15; lineHeight: 1.15
        }
        PrimaryButton {
            objectName: "primaryButton"
            width: parent.width
            compact: col.compact
            text: station.buttonText
            key: station.buttonKey
            enabled: station.buttonEnabled
            glyph: col.st === "inspecting" ? ico.hourglass_medium
                 : station.buttonKey === "F6" ? ico.barcode
                 : (col.st === "turn" || col.st === "error") ? ico.camera : ico.play
            onClicked: station.primary()
        }
        Row {
            width: parent.width
            spacing: 8
            visible: station.canUndo || station.canCancel
            SecondaryButton {
                visible: station.canUndo
                width: station.canCancel ? (parent.width - 8) / 2 : parent.width
                glyph: ico.arrow_counter_clockwise; text: "Undo"; key: "Ctrl+Z"
                onClicked: station.undo()
            }
            SecondaryButton {
                visible: station.canCancel
                width: station.canUndo ? (parent.width - 8) / 2 : parent.width
                glyph: ico.x; text: "Cancel board"; key: "Esc"
                onClicked: station.cancel()
            }
        }
    }

    Rectangle {
        id: rule
        anchors { left: parent.left; right: parent.right; top: next.bottom; topMargin: col.compact ? 14 : 18 }
        height: 1; color: T.line
    }

    // ---- findings ---------------------------------------------------------
    Item {
        anchors { left: parent.left; right: parent.right; top: rule.bottom; bottom: parent.bottom
                  leftMargin: col.pad; rightMargin: col.pad; topMargin: 14 }

        Text {
            id: findHead
            visible: col.st === "reject"
            text: "Failed checks"
            color: T.text2; font.family: T.font; font.pixelSize: 14
            font.weight: Font.DemiBold
        }
        Text {
            anchors { right: parent.right; baseline: findHead.baseline }
            visible: col.st === "reject"
            text: "Worst first"
            color: T.muted; font.family: T.font; font.pixelSize: 13
        }

        ListView {
            id: fails
            objectName: "failedChecks"
            visible: col.st === "reject"
            anchors { left: parent.left; right: parent.right; top: findHead.bottom; bottom: parent.bottom; topMargin: 10 }
            clip: true
            spacing: 10
            model: col.st === "reject" ? station.failuresModel : null
            delegate: FailedCheck {
                width: fails.width
                compact: col.compact
                cropSource: model.cropUrl
                checkName: model.name
                where: model.where
                value: model.value
                limit: model.limit
                margin: model.margin
                onPicked: station.jumpToFault(index)
            }
        }
    }
}
