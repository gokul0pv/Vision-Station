// A failed check: a close-up of where it failed, its value against the
// limit, and how near it came (the bar).
import QtQuick

Rectangle {
    id: row
    objectName: "failedCheck"
    property bool compact: false
    property string cropSource: ""
    property string checkName: ""
    property string where: ""
    property string value: ""
    property string limit: ""
    property real margin: 0
    signal picked()

    height: Math.max((compact ? 66 : 88) + 20, info.implicitHeight + 24)
    radius: T.radius
    color: area.containsMouse ? T.s3 : T.s2
    border.color: T.line

    Rectangle {
        id: frame
        anchors { left: parent.left; leftMargin: 10; verticalCenter: parent.verticalCenter }
        width: row.compact ? 96 : 132
        height: row.compact ? 66 : 88
        radius: 6
        color: T.stage
        border.width: 2
        border.color: station.ngColour      // the NG colour (Settings > Results)
        clip: true
        Image {
            anchors.fill: parent
            anchors.margins: 2
            fillMode: Image.PreserveAspectCrop
            asynchronous: false   // the provider answers at once (ui/inspect/images.py)
            cache: false
            source: row.cropSource
            sourceSize: Qt.size(width, height)
        }
    }

    Column {
        id: info
        anchors { left: frame.right; leftMargin: 14; right: parent.right; rightMargin: 14
                  verticalCenter: parent.verticalCenter }
        spacing: 3
        Text { width: parent.width; text: row.checkName; elide: Text.ElideRight
               color: T.text; font.family: T.font; font.pixelSize: 15; font.weight: Font.DemiBold }
        Text { width: parent.width; text: row.where; elide: Text.ElideRight
               color: T.muted; font.family: T.font; font.pixelSize: 13 }
        // the value wraps: cut off at 1366 px it lost the number that mattered
        Text { width: parent.width; topPadding: 4; text: row.value; wrapMode: Text.WordWrap
               maximumLineCount: 2; elide: Text.ElideRight
               color: T.failInk; font.family: T.font; font.pixelSize: 16; font.weight: Font.Bold }
        Text { width: parent.width; visible: row.limit !== ""; text: row.limit
               elide: Text.ElideRight; color: T.muted; font.family: T.font; font.pixelSize: 13 }
        Rectangle {
            width: parent.width; height: 4; radius: 2
            color: T.s3
            visible: row.limit !== ""
            Rectangle { width: parent.width * Math.max(0.02, row.margin); height: 4; radius: 2; color: T.fail }
        }
    }

    MouseArea {
        id: area
        anchors.fill: parent
        hoverEnabled: true
        cursorShape: Qt.PointingHandCursor
        onClicked: row.picked()
    }
}
