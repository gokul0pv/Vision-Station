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
            // 12-17: the columns that give each job's picture the most room in
            // this window's shape (3 jobs on a wide screen: 3 x 1, not 2 x 2
            // with a hole). Pictures are taken 3:2 (the 20 MP sensor).
            columns: bestColumns(jobs.count, width, height, 1.5)
            function bestColumns(n, w, h, aspect) {
                if (n <= 1 || w <= 0 || h <= 0)
                    return 1
                var best = 1, bestScale = -1
                for (var c = 1; c <= n; c++) {
                    var r = Math.ceil(n / c)
                    if (c > 1 && Math.ceil(n / (c - 1)) === r)
                        continue                    // the same rows with fewer columns
                    var cw = (w - spacing * (c - 1)) / c
                    var ch = (h - spacing * (r - 1)) / r
                    var s = Math.min(cw / aspect, ch)
                    if (s > bestScale * 1.001) { bestScale = s; best = c }
                }
                return best
            }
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
