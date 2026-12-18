// A failed check where it was found: a red box and its name and value.
import QtQuick

Item {
    id: box
    objectName: "faultBox"
    property string label: ""
    property string value: ""
    property bool focused: false                  // jumped to: its label shows whatever its size
    property color colour: T.fail                 // the NG colour (Settings > Results)

    Rectangle {
        anchors.fill: parent
        color: "transparent"
        radius: 3
        border.width: 2
        border.color: box.colour
    }
    Rectangle {
        anchors.fill: parent
        anchors.margins: -3
        color: "transparent"
        radius: 5
        border.width: 3
        border.color: Qt.rgba(box.colour.r, box.colour.g, box.colour.b, 0.28)
    }
    // The tag is never wider than its box: tags of boxes side by side
    // covered each other. A box too narrow for a readable tag shows none
    // (the failed-checks list says what it is) until it is jumped to.
    Rectangle {
        id: tag
        objectName: "faultTag"
        readonly property real full: nameText.implicitWidth + (box.value !== "" ? valueText.implicitWidth + 6 : 0) + 14
        x: -2
        y: box.y >= height + 2 ? -height - 2 : 2     // inside at the picture's top
        height: 22
        width: box.focused ? full : Math.min(full, box.width + 4)
        visible: box.focused || box.width + 4 >= 66
        radius: 4
        color: box.colour
        clip: true
        Text {
            id: nameText
            x: 7
            anchors.verticalCenter: parent.verticalCenter
            width: Math.min(implicitWidth, tag.width - 14)
            elide: Text.ElideRight
            text: box.label
            color: T.onState
            font.family: T.font; font.pixelSize: 12; font.weight: Font.DemiBold
        }
        Text {
            id: valueText
            x: nameText.x + nameText.width + 6
            anchors.verticalCenter: parent.verticalCenter
            visible: box.value !== "" && width > 24
            width: Math.max(0, Math.min(implicitWidth, tag.width - 14 - nameText.width - 6))
            elide: Text.ElideRight
            text: box.value
            color: T.onStateSoft
            font.family: T.font; font.pixelSize: 12
        }
    }
}
