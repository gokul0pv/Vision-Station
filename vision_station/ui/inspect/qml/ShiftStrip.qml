// The shift along the bottom: OK, NG, yield, average cycle, the last boards
// as ticks, the engine's note and the devices (names fold to dots when narrow).
import QtQuick

Rectangle {
    id: strip
    property bool showDeviceLabels: true
    color: T.dark ? "#0C0E10" : T.s1

    Rectangle { anchors { left: parent.left; right: parent.right; top: parent.top } height: 1; color: T.line }

    Row {
        id: figures
        anchors { left: parent.left; leftMargin: 16; verticalCenter: parent.verticalCenter }
        spacing: 22

        Repeater {
            model: [
                { label: "OK", value: station.okCount, ink: T.text },
                { label: "NG", value: station.ngCount, ink: station.ngCount > 0 ? T.failInk : T.text },
                { label: "Yield", value: (station.okCount + station.ngCount) > 0
                                         ? station.yieldPct.toFixed(1) + "%" : "-", ink: T.text },
                { label: "Avg cycle", value: station.avgCycleS > 0
                                             ? station.avgCycleS.toFixed(1) + " s" : "-", ink: T.text }
            ]
            delegate: Row {
                spacing: 6
                Text { text: modelData.label; color: T.text2; font.family: T.font; font.pixelSize: 13 }
                Text {
                    text: modelData.value; color: modelData.ink; font.family: T.font
                    font.pixelSize: 13; font.weight: Font.DemiBold
                    font.features: { "tnum": 1 }
                }
            }
        }

        Row {
            spacing: 8
            visible: station.lastBoards.length > 0
            Text {
                text: "Last " + station.lastBoards.length; color: T.text2
                font.family: T.font; font.pixelSize: 13
                anchors.verticalCenter: parent.verticalCenter
            }
            Row {
                spacing: 2
                anchors.verticalCenter: parent.verticalCenter
                Repeater {
                    model: station.lastBoards
                    delegate: Rectangle {
                        width: 5; height: 16; radius: 1.5
                        color: modelData ? T.pass : T.fail
                    }
                }
            }
        }
    }

    Row {
        anchors { right: parent.right; rightMargin: 16; verticalCenter: parent.verticalCenter }
        spacing: 16

        Text {
            visible: station.engineNote !== ""
            text: station.engineNote; color: T.warnInk
            font.family: T.font; font.pixelSize: 13; font.weight: Font.DemiBold
            anchors.verticalCenter: parent.verticalCenter
        }

        // names beside their dots, wide windows
        Row {
            objectName: "deviceLabels"
            visible: strip.showDeviceLabels
            spacing: 14
            anchors.verticalCenter: parent.verticalCenter
            Repeater {
                model: station.devices
                delegate: Row {
                    spacing: 6
                    Rectangle {
                        width: 7; height: 7; radius: 3.5
                        anchors.verticalCenter: parent.verticalCenter
                        color: modelData.state === "ok" ? T.pass
                             : modelData.state === "error" ? T.fail : T.muted
                    }
                    Text { text: modelData.name; color: T.text2; font.family: T.font; font.pixelSize: 13 }
                }
            }
        }

        // dots only, narrow windows
        Row {
            visible: !strip.showDeviceLabels
            spacing: 8
            anchors.verticalCenter: parent.verticalCenter
            Repeater {
                model: station.devices
                delegate: Rectangle {
                    width: 8; height: 8; radius: 4
                    color: modelData.state === "ok" ? T.pass
                         : modelData.state === "error" ? T.fail : T.muted
                }
            }
        }
    }
}
