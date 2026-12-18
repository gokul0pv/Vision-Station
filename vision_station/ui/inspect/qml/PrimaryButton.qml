// The one big next-step button, with its key.
import QtQuick

Rectangle {
    id: btn
    property string text: ""
    property string key: ""
    property string glyph: ""
    property bool compact: false
    signal clicked()

    height: compact ? 50 : 58
    radius: T.radiusSmall
    color: !enabled ? T.s3 : area.pressed ? Qt.darker(T.accent, 1.15)
         : area.containsMouse ? Qt.lighter(T.accent, 1.08) : T.accent
    Behavior on color { ColorAnimation { duration: 120 } }

    Row {
        anchors.centerIn: parent
        spacing: 10
        Text {
            visible: btn.glyph !== ""
            text: btn.glyph
            font.family: ico.family; font.pixelSize: btn.compact ? 19 : 22
            color: btn.enabled ? T.onAccent : T.muted
            anchors.verticalCenter: parent.verticalCenter
        }
        Text {
            text: btn.text
            color: btn.enabled ? T.onAccent : T.muted
            font.family: T.font; font.pixelSize: btn.compact ? 16 : 18; font.weight: Font.Bold
            anchors.verticalCenter: parent.verticalCenter
        }
        Rectangle {
            visible: btn.key !== "" && btn.enabled
            anchors.verticalCenter: parent.verticalCenter
            radius: 5; height: 20; width: keyText.implicitWidth + 14
            color: T.keyBg
            Text { id: keyText; anchors.centerIn: parent; text: btn.key; color: T.onAccent
                   font.family: T.font; font.pixelSize: 12; font.weight: Font.DemiBold }
        }
    }

    MouseArea {
        id: area
        anchors.fill: parent
        hoverEnabled: true
        enabled: btn.enabled
        cursorShape: Qt.PointingHandCursor
        onClicked: btn.clicked()
    }
}
