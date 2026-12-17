// The operator's Inspect view: the board's sides, the active side's picture,
// the verdict with the one next step, and the shift. Context: station (the
// StationModel), T (colours), ico (Phosphor glyphs).
import QtQuick

Rectangle {
    id: root
    objectName: "inspectView"
    color: T.bg

    readonly property bool compact: width < 1600
    readonly property int trackH: compact ? 58 : 68
    readonly property int stripH: compact ? 34 : 40
    readonly property int colW: compact ? 380 : 500

    onCompactChanged: station.compact = compact
    Component.onCompleted: station.compact = compact

    BoardTrack {
        id: track
        objectName: "boardTrack"
        anchors { left: parent.left; right: parent.right; top: parent.top }
        height: root.trackH
        compact: root.compact
    }

    Item {
        id: body
        anchors { left: parent.left; right: parent.right; top: track.bottom; bottom: strip.top }

        Grid {
            id: photos
            anchors { left: parent.left; top: parent.top; bottom: parent.bottom; right: column.left }
            spacing: 3
            columns: Math.max(1, Math.ceil(Math.sqrt(jobs.count)))
            readonly property int rowCount: Math.max(1, Math.ceil(jobs.count / columns))
            Repeater {
                id: jobs
                model: station.sidesModel
                delegate: Stage {
                    width: Math.max(1, (photos.width + photos.spacing) / photos.columns - photos.spacing)
                    height: Math.max(1, (photos.height + photos.spacing) / photos.rowCount - photos.spacing)
                    sideIndex: index
                    sideName: model.name
                    sideState: model.state
                    pid: model.pid || ""
                    photoUrl: model.photoUrl || ""
                    imageWidth: model.photoWidth || 0
                    placing: !!model.isReference
                }
            }
        }

        DecisionColumn {
            id: column
            objectName: "decisionColumn"
            width: root.colW
            compact: root.compact
            anchors { right: parent.right; top: parent.top; bottom: parent.bottom }
        }
    }

    ShiftStrip {
        id: strip
        objectName: "shiftStrip"
        height: root.stripH
        showDeviceLabels: root.width >= 1500
        anchors { left: parent.left; right: parent.right; bottom: parent.bottom }
    }
}
