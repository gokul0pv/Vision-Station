"""Vision Result's mark (the user's pick, 2026-12-10): a viewfinder -- four
corner brackets round a check mark -- on a teal-to-blue rounded tile.

Drawn with QPainter so the window icon, the .exe's .ico and the page's
inline SVG (web/index.html) are the same drawing at every size."""
SVG = (
    '<svg viewBox="0 0 48 48" aria-hidden="true">'
    '<defs><linearGradient id="vrg" x1="0" y1="0" x2="1" y2="1">'
    '<stop offset="0" stop-color="#00b4a6"/><stop offset="1" stop-color="#0a59f7"/>'
    '</linearGradient></defs>'
    '<rect width="48" height="48" rx="13" fill="url(#vrg)"/>'
    '<path d="M12 18v-6h6M30 12h6v6M36 30v6h-6M18 36h-6v-6" fill="none" stroke="#fff" '
    'stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round"/>'
    '<path d="M17.5 24.5l4.5 4.5 9-9.5" fill="none" stroke="#fff" stroke-width="3.6" '
    'stroke-linecap="round" stroke-linejoin="round"/></svg>')

SIZES = (16, 20, 24, 32, 40, 48, 64, 96, 128, 256)


def image(size):
    """The mark as a QImage, size x size."""
    from PySide6.QtCore import QPointF, QRectF, Qt
    from PySide6.QtGui import QColor, QImage, QLinearGradient, QPainter, QPainterPath, QPen
    img = QImage(size, size, QImage.Format_ARGB32_Premultiplied)
    img.fill(Qt.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.Antialiasing)
    k = size / 48.0
    p.scale(k, k)
    g = QLinearGradient(0, 0, 48, 48)
    g.setColorAt(0, QColor("#00b4a6"))
    g.setColorAt(1, QColor("#0a59f7"))
    p.setPen(Qt.NoPen)
    p.setBrush(g)
    p.drawRoundedRect(QRectF(0, 0, 48, 48), 13, 13)
    small = size <= 20                   # thicker lines where pixels are few
    pen = QPen(QColor("#ffffff"), 4.2 if small else 3.2, Qt.SolidLine, Qt.RoundCap,
               Qt.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.NoBrush)
    for pts in (((12, 18), (12, 12), (18, 12)), ((30, 12), (36, 12), (36, 18)),
                ((36, 30), (36, 36), (30, 36)), ((18, 36), (12, 36), (12, 30))):
        path = QPainterPath(QPointF(*pts[0]))
        for q in pts[1:]:
            path.lineTo(QPointF(*q))
        p.drawPath(path)
    pen.setWidthF(4.6 if small else 3.6)
    p.setPen(pen)
    tick = QPainterPath(QPointF(17.5, 24.5))
    tick.lineTo(QPointF(22, 29))
    tick.lineTo(QPointF(31, 19.5))
    p.drawPath(tick)
    p.end()
    return img


def icon():
    from PySide6.QtGui import QIcon, QPixmap
    ic = QIcon()
    for s in SIZES:
        ic.addPixmap(QPixmap.fromImage(image(s)))
    return ic


def write_ico(path):
    """The .exe's icon: every size drawn at its own size, PNG-compressed
    entries in one .ico (Windows Vista and later)."""
    import struct
    from PySide6.QtCore import QBuffer, QByteArray, QIODevice
    blobs = []
    for s in (16, 20, 24, 32, 40, 48, 64, 128, 256):
        ba = QByteArray()
        buf = QBuffer(ba)
        buf.open(QIODevice.WriteOnly)
        image(s).save(buf, "PNG")
        blobs.append((s, bytes(ba)))
    head = struct.pack("<HHH", 0, 1, len(blobs))
    off = 6 + 16 * len(blobs)
    dirs, data = b"", b""
    for s, b in blobs:
        dirs += struct.pack("<BBBBHHII", s % 256, s % 256, 0, 0, 1, 32, len(b), off + len(data))
        data += b
    with open(path, "wb") as f:
        f.write(head + dirs + data)
    return path
