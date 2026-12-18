// A good check where it was found: a box and an "OK" tag in the OK colour
// chosen in Settings > Results (shown while "OK labels on every check" is on).
import QtQuick

Item {
    id: box
    objectName: "okBox"
    property string label: ""
    property color colour: "#1F6FFF"
    // where the tag goes (Stage.arrangeOkTags keeps tags off each other):
    // above the box, inside it, or none
    property string tagPlace: "above"
    readonly property real tagWidth: tag.width
    readonly property real tagHeight: tag.height

    Rectangle {
        anchors.fill: parent
        color: "transparent"
        radius: 3
        border.width: 2
        border.color: box.colour
    }
    // never wider than its box (tags of boxes side by side covered each
    // other); a box too narrow for a readable tag shows only "OK"
    Rectangle {
        id: tag
        objectName: "okTag"
        readonly property real full: okText.implicitWidth + nameText.implicitWidth + 20
        x: -2
        y: box.tagPlace === "inside" ? 2 : -height - 2
        visible: box.tagPlace !== "none"
        height: 20
        width: Math.max(okText.implicitWidth + 12, Math.min(full, box.width + 4))
        radius: 4
        color: box.colour
        clip: true
        Text {
            id: okText
            x: 6
            anchors.verticalCenter: parent.verticalCenter
            text: "OK"
            color: T.onState
            font.family: T.font; font.pixelSize: 11; font.weight: Font.Bold
        }
        Text {
            id: nameText
            x: okText.x + okText.width + 6
            anchors.verticalCenter: parent.verticalCenter
            visible: width > 20
            width: Math.max(0, Math.min(implicitWidth, tag.width - okText.width - 18))
            elide: Text.ElideRight
            text: box.label
            color: T.onStateSoft
            font.family: T.font; font.pixelSize: 11
        }
    }
}
