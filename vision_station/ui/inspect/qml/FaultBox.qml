// A failed check where it was found: a red box and its name and value.
import QtQuick

Item {
    id: box
    objectName: "faultBox"
    property string label: ""
    property string value: ""
    property bool focused: false                  // jumped to: its label shows whatever its size

    Rectangle {
        anchors.fill: parent
        color: "transparent"
        radius: 3
        border.width: 2
        border.color: T.fail
    }
    Rectangle {
        anchors.fill: parent
        anchors.margins: -3
        color: "transparent"
        radius: 5
        border.width: 3
        border.color: Qt.rgba(0.898, 0.282, 0.302, 0.25)
    }
    // The tag is never wider than its box: tags of boxes side by side
    // covered each other. A box too narrow for a readable tag shows none
    // (the failed-checks list says what it is) until it is jumped to.
    Rectangle {
        id: tag
        objectName: "faultTag"
        readonly property real full: nameText.implicitWidth + (box.value !== "" ? valueText.implicitWidth + 6 : 0) + 14
        x: -2
        y: -height - 2
        height: 22
        width: box.focused ? full : Math.min(full, box.width + 4)
        visible: box.focused || box.width + 4 >= 66
        radius: 4
        color: T.fail
        clip: true
        Text {
            id: nameText
            x: 7
            anchors.verticalCenter: parent.verticalCenter
            width: Math.min(implicitWidth, tag.width - 14)
            elide: Text.ElideRight
            text: box.label
            color: "#FFFFFF"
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
            color: Qt.rgba(1, 1, 1, 0.82)
            font.family: T.font; font.pixelSize: 12
        }
    }
}
