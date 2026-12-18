// A secondary step beside the big button: Undo, Cancel.
import QtQuick

Rectangle {
    id: btn
    property string text: ""
    property string key: ""
    property string glyph: ""
    signal clicked()

    height: 40
    radius: T.radiusSmall
    color: area.pressed ? T.s3 : area.containsMouse ? T.s2 : "transparent"
    border.color: T.line2

    Row {
        anchors.centerIn: parent
        spacing: 8
        Text { text: btn.glyph; font.family: ico.family; font.pixelSize: 16; color: T.text2
               anchors.verticalCenter: parent.verticalCenter }
        Text { text: btn.text; color: T.text2; font.family: T.font; font.pixelSize: 14
               font.weight: Font.DemiBold; anchors.verticalCenter: parent.verticalCenter }
        Rectangle {
            visible: btn.key !== ""
            anchors.verticalCenter: parent.verticalCenter
            radius: 5; height: 20; width: k.implicitWidth + 12
            color: T.s3
            Text { id: k; anchors.centerIn: parent; text: btn.key; color: T.muted
                   font.family: T.font; font.pixelSize: 12; font.weight: Font.DemiBold }
        }
    }
    MouseArea {
        id: area
        anchors.fill: parent
        hoverEnabled: true
        cursorShape: Qt.PointingHandCursor
        onClicked: btn.clicked()
    }
}
