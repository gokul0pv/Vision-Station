// The board and its sides: one segment per side sharing the width; up to 12
// fit, more scroll with the current side kept in view.
import QtQuick

Rectangle {
    id: track
    property bool compact: false
    color: T.s1

    Rectangle { anchors { left: parent.left; right: parent.right; bottom: parent.bottom } height: 1; color: T.line }

    Item {
        id: idBlock
        width: track.compact ? 190 : 250
        anchors { left: parent.left; top: parent.top; bottom: parent.bottom }

        Column {
            anchors { left: parent.left; leftMargin: track.compact ? 14 : 20; verticalCenter: parent.verticalCenter }
            spacing: 2
            Text {
                text: station.boardCode !== "" ? "Board"
                    : station.scanning ? "No board yet" : "Boards are not scanned"
                color: T.muted
                font.family: T.font; font.pixelSize: 12
            }
            Text {
                visible: station.boardCode !== ""
                text: station.boardCode
                color: T.text
                font.family: T.font
                font.features: { "tnum": 1 }
                font.pixelSize: track.compact ? 15 : 17
                font.weight: Font.DemiBold
                elide: Text.ElideRight
                width: idBlock.width - 30
            }
        }
        Rectangle { anchors { right: parent.right; top: parent.top; bottom: parent.bottom } width: 1; color: T.line }
    }

    // A Row in a Flickable, not a ListView: a ListView whose delegates took
    // their width from the view laid itself out again every frame (~30
    // frames a second with the board at rest).
    Flickable {
        id: list
        objectName: "sideList"
        anchors {
            left: idBlock.right; right: parent.right; top: parent.top; bottom: parent.bottom
            leftMargin: 12; rightMargin: 12; topMargin: track.compact ? 8 : 10; bottomMargin: track.compact ? 8 : 10
        }
        clip: true
        flickableDirection: Flickable.HorizontalFlick
        boundsBehavior: Flickable.StopAtBounds
        readonly property int count: sides.count
        readonly property int spacing: 8
        interactive: count > 12
        contentWidth: row.width
        contentHeight: height
        readonly property int shown: Math.max(1, Math.min(count, 12))
        readonly property real segW: Math.max(64, Math.floor((width - (shown - 1) * spacing) / shown))

        Row {
            id: row
            spacing: list.spacing
            height: list.height
            Repeater {
                id: sides
                model: station.sidesModel
                delegate: SideSegment {
                    width: list.segW
                    height: row.height
                    number: index + 1
                    sideName: model.name
                    sideState: model.state
                    sub: model.sub
                    compact: track.compact || list.segW < 150
                }
            }
        }

        // the current side kept in view when there are more than fit
        function follow() {
            if (count <= 12 || width <= 0) { contentX = 0; return }
            var i = Math.min(station.activeIndex, count - 1)
            var x0 = i * (segW + spacing), x1 = x0 + segW
            var maxX = Math.max(0, contentWidth - width)
            if (x0 < contentX) contentX = Math.max(0, x0)
            else if (x1 > contentX + width) contentX = Math.min(maxX, x1 - width)
        }
        onCountChanged: follow()
        onWidthChanged: follow()
        onContentWidthChanged: follow()
        Connections {
            target: station
            function onChanged() { list.follow() }
        }
    }
}
