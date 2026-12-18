// One job in the Run grid. Keep its photo, verdict and fault coordinates together.
import QtQuick
import QtQuick.Shapes

Rectangle {
    id: stage
    color: T.stage
    clip: true

    property int sideIndex
    property string sideName
    property string sideState
    property string pid
    property string photoUrl
    property int imageWidth
    property bool placing
    readonly property bool active: sideIndex === station.activeIndex
    objectName: active ? "stage" : "otherStage"
    property int focusIndex: -1
    property var focusItem: null              // the fault box jumped to

    // ---- header -------------------------------------------------------
    Rectangle {
        id: head
        anchors { left: parent.left; right: parent.right; top: parent.top }
        height: Math.min(stage.height / 4, stage.width < 450 ? 32 : 42)
        color: stage.active ? T.busyBg : T.s1
        z: 3
        Rectangle { anchors { left: parent.left; right: parent.right; bottom: parent.bottom } height: 1; color: T.line }

        Text {
            anchors { left: parent.left; leftMargin: 10; right: status.left; rightMargin: 6; verticalCenter: parent.verticalCenter }
            text: (stage.sideIndex + 1) + ". " + stage.sideName
            elide: Text.ElideRight
            color: T.text; font.family: T.font; font.pixelSize: 14; font.weight: Font.DemiBold
        }
        Text {
            id: status
            anchors { right: parent.right; rightMargin: 10; verticalCenter: parent.verticalCenter }
            text: stage.sideState === "pass" ? "PASS" : stage.sideState === "fail" ? "FAIL"
                : stage.sideState === "now" ? "Inspecting" : stage.photoUrl === "" ? "No picture"
                : stage.sideState === "turn" ? "Place board" : "Reference"
            color: stage.sideState === "pass" ? T.passInk : stage.sideState === "fail" ? T.failInk
                : stage.sideState === "turn" ? T.warnInk : T.text2
            font.family: T.font; font.pixelSize: 12; font.weight: Font.DemiBold
        }
    }

    // ---- the picture ----------------------------------------------------
    Item {
        id: view
        objectName: stage.active ? "stageView" : "other_stageView"
        anchors { left: parent.left; right: parent.right; top: head.bottom; bottom: parent.bottom }
        clip: true

        Item {
            id: zoomer
            objectName: stage.active ? "zoomer" : "other_zoomer"
            width: view.width; height: view.height
            transformOrigin: Item.TopLeft

            Image {
                id: pic
                objectName: stage.active ? "stageImage" : "other_stageImage"
                anchors.fill: parent
                fillMode: Image.PreserveAspectFit
                asynchronous: false   // the provider answers at once (ui/inspect/images.py)
                cache: false
                smooth: true
                mipmap: true
                sourceSize: Qt.size(Math.max(1, Math.round(view.width)), Math.max(1, Math.round(view.height)))
                source: stage.photoUrl
                opacity: stage.placing ? 0.72 : 1.0
            }

            // where the picture is drawn inside the item, in item pixels
            readonly property real scaleK: stage.imageWidth > 0 ? pic.paintedWidth / stage.imageWidth : 0
            readonly property real offX: (pic.width - pic.paintedWidth) / 2
            readonly property real offY: (pic.height - pic.paintedHeight) / 2

            // the reference outline while the board is placed
            Shape {
                id: outline
                objectName: stage.active ? "outline" : "other_outline"
                visible: stage.active && stage.placing && pic.status === Image.Ready
                x: zoomer.offX + pic.paintedWidth * 0.04
                y: zoomer.offY + pic.paintedHeight * 0.04
                width: pic.paintedWidth * 0.92
                height: pic.paintedHeight * 0.92
                ShapePath {
                    strokeColor: T.warnInk; strokeWidth: 2
                    strokeStyle: ShapePath.DashLine; dashPattern: [5, 4]
                    fillColor: "transparent"
                    startX: 0; startY: 0
                    PathLine { x: outline.width; y: 0 }
                    PathLine { x: outline.width; y: outline.height }
                    PathLine { x: 0; y: outline.height }
                    PathLine { x: 0; y: 0 }
                }
            }

            // the good checks of this side (Settings > Results > OK labels
            // on every check), under the failed ones
            Repeater {
                id: oks
                model: station.okTags && !stage.placing
                       && (stage.sideState === "pass" || stage.sideState === "fail")
                       ? station.passesModel : null
                onItemAdded: tagLayout.restart()
                onItemRemoved: tagLayout.restart()
                delegate: OkBox {
                    visible: model.pid === stage.pid && model.box.width > 0
                    x: zoomer.offX + model.box.x * zoomer.scaleK
                    y: zoomer.offY + model.box.y * zoomer.scaleK
                    width: Math.max(10, model.box.width * zoomer.scaleK)
                    height: Math.max(10, model.box.height * zoomer.scaleK)
                    label: model.name
                    colour: station.okColour
                }
            }

            // the failed checks of this side, where they were found
            Repeater {
                id: faults
                model: stage.sideState === "fail" && !stage.placing ? station.failuresModel : null
                delegate: FaultBox {
                    id: fb
                    visible: model.pid === stage.pid && model.box.width > 0
                    x: zoomer.offX + model.box.x * zoomer.scaleK
                    y: zoomer.offY + model.box.y * zoomer.scaleK
                    width: Math.max(10, model.box.width * zoomer.scaleK)
                    height: Math.max(10, model.box.height * zoomer.scaleK)
                    label: model.name
                    value: model.value
                    colour: station.ngColour
                    focused: stage.focusItem === fb
                }
            }
        }

        // a light sweep while the side is inspected (render thread, only then)
        Rectangle {
            id: sweep
            objectName: stage.active ? "sweep" : "other_sweep"
            visible: stage.active && station.state === "inspecting"
            readonly property bool animating: sweepAnim.running
            width: 180; height: view.height
            gradient: Gradient {
                orientation: Gradient.Horizontal
                GradientStop { position: 0.0; color: T.sweep0 }
                GradientStop { position: 0.85; color: T.sweep1 }
                GradientStop { position: 1.0; color: T.sweep2 }
            }
            XAnimator on x {
                id: sweepAnim
                running: sweep.visible
                from: -sweep.width; to: view.width
                duration: 1400; loops: Animation.Infinite
            }
        }

        // what to do, over the picture, while the board is placed
        Rectangle {
            visible: stage.active && station.state === "turn" && view.width >= 260 && view.height >= 130
            anchors { horizontalCenter: parent.horizontalCenter; bottom: parent.bottom; bottomMargin: 22 }
            radius: T.radius
            color: T.veil
            border.color: T.line2
            height: 44
            width: hintRow.implicitWidth + 32
            Row {
                id: hintRow
                anchors.centerIn: parent
                spacing: 10
                Text { text: ico.arrows_clockwise; font.family: ico.family; font.pixelSize: 20; color: T.warnInk
                       anchors.verticalCenter: parent.verticalCenter }
                Text { text: "Line up with the outline."
                       color: T.text; font.family: T.font; font.pixelSize: 14
                       anchors.verticalCenter: parent.verticalCenter }
            }
        }

        // jump to a fault, and back
        Row {
            visible: station.state === "reject" && stage.sideState === "fail" && faults.count > 0 && view.width > 165
            anchors { right: parent.right; bottom: parent.bottom; margins: 14 }
            spacing: 6
            Rectangle {
                radius: 7; height: 30; width: jumpRow.implicitWidth + 18
                color: T.veilSoft
                border.color: T.line2
                Row {
                    id: jumpRow
                    anchors.centerIn: parent
                    spacing: 6
                    Text { text: ico.crosshair; font.family: ico.family; font.pixelSize: 15; color: T.text2
                           anchors.verticalCenter: parent.verticalCenter }
                    Text { text: stage.focusIndex < 0 ? "Jump to fault" : "Whole picture"
                           color: T.text2; font.family: T.font; font.pixelSize: 13
                           anchors.verticalCenter: parent.verticalCenter }
                }
                MouseArea {
                    anchors.fill: parent
                    cursorShape: Qt.PointingHandCursor
                    onClicked: {
                        if (stage.focusIndex >= 0) { stage.unzoom(); return }
                        for (var j = 0; j < faults.count; j++) {
                            if (faults.itemAt(j).visible) { station.jumpToFault(j); break }
                        }
                    }
                }
            }
        }
    }

    // ---- the job's frame: OK colour when every check passed, NG colour
    // when any failed (Settings > Results colours); none before a result
    Rectangle {
        id: frame
        objectName: "jobFrame"
        property string sideState: stage.sideState
        readonly property color frameColour: stage.sideState === "pass" ? station.okColour
                                           : station.ngColour
        anchors.fill: parent
        z: 4
        color: "transparent"
        visible: !stage.placing && (stage.sideState === "pass" || stage.sideState === "fail")
        border.width: 3
        border.color: frameColour
    }

    // ---- OK tags kept off each other -------------------------------------
    // Each good check's tag goes above its box, else inside its top edge,
    // else is left out (the box stays): nested and neighbouring checks'
    // tags were drawn over each other, and the top one under the header.
    Timer { id: tagLayout; interval: 0; onTriggered: stage.arrangeOkTags() }
    Connections {
        target: zoomer
        function onScaleKChanged() { tagLayout.restart() }
        function onOffXChanged() { tagLayout.restart() }
        function onOffYChanged() { tagLayout.restart() }
    }

    function arrangeOkTags() {
        var boxes = []
        for (var j = 0; j < oks.count; j++) {
            var it = oks.itemAt(j)
            if (it && it.visible) boxes.push(it)
        }
        // top to bottom, then left to right: the reading order of the board
        boxes.sort(function (a, b) { return a.y - b.y || a.x - b.x })
        var placed = []
        function free(r) {
            if (r.y < 0) return false                         // under the header
            for (var k = 0; k < placed.length; k++) {
                var p = placed[k]
                if (r.x < p.x + p.w && p.x < r.x + r.w && r.y < p.y + p.h && p.y < r.y + r.h)
                    return false
            }
            return true
        }
        for (var i = 0; i < boxes.length; i++) {
            var b = boxes[i]
            var above = { x: b.x - 2, y: b.y - b.tagHeight - 2, w: b.tagWidth, h: b.tagHeight }
            var inside = { x: b.x - 2, y: b.y + 2, w: b.tagWidth, h: b.tagHeight }
            if (free(above)) { b.tagPlace = "above"; placed.push(above) }
            else if (free(inside)) { b.tagPlace = "inside"; placed.push(inside) }
            else b.tagPlace = "none"
        }
    }

    // ---- fault zoom (render-thread animators) ----------------------------
    ParallelAnimation {
        id: zoomAnim
        property real toScale: 1
        property real toX: 0
        property real toY: 0
        ScaleAnimator { target: zoomer; to: zoomAnim.toScale; duration: 250; easing.type: Easing.OutCubic }
        XAnimator { target: zoomer; to: zoomAnim.toX; duration: 250; easing.type: Easing.OutCubic }
        YAnimator { target: zoomer; to: zoomAnim.toY; duration: 250; easing.type: Easing.OutCubic }
    }

    function zoomTo(i) {
        var k = zoomer.scaleK
        var item = faults.itemAt(i)
        if (!item || !item.visible || k <= 0) {
            if (focusIndex >= 0) unzoom()
            return
        }
        var s = Math.min(4, Math.max(1.5, 0.45 * Math.min(view.width / item.width, view.height / item.height)))
        var cx = item.x + item.width / 2
        var cy = item.y + item.height / 2
        zoomAnim.toScale = s
        zoomAnim.toX = view.width / 2 - cx * s
        zoomAnim.toY = view.height / 2 - cy * s
        focusIndex = i
        focusItem = item
        zoomAnim.restart()
    }

    function unzoom() {
        zoomAnim.toScale = 1; zoomAnim.toX = 0; zoomAnim.toY = 0
        focusIndex = -1
        focusItem = null
        zoomAnim.restart()
    }

    Connections {
        target: station
        function onFaultFocus(i) { stage.zoomTo(i) }
        function onChanged() { if (stage.focusIndex >= 0 && station.state !== "reject") stage.unzoom() }
    }
}
