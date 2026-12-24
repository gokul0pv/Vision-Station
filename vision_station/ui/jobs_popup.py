"""The jobs of the project, in one popup (12-17).

Opened from the Job dropdown in the Job Editor and from File / More > Jobs...:
every job with a pencil (rename it here) and a bin (delete it), a click on a
name opens that job, and + Add job at the foot. It replaces separate Add,
Rename and Remove entries scattered over menus and a right-click.
"""
from PySide6.QtCore import QPoint, Qt, QTimer
from PySide6.QtGui import QCursor, QPalette
from PySide6.QtWidgets import (QComboBox, QFrame, QHBoxLayout, QLabel, QLineEdit,
                               QPushButton, QToolButton, QVBoxLayout, QWidget)

from vision_station.ui import icons


class JobsPopup(QFrame):
    """on_pick(pid): a job chosen (its name clicked, or a job just added)."""

    def __init__(self, qb, current=None, on_pick=None):
        super().__init__(qb, Qt.Popup)
        self.setObjectName("jobsPopup")
        self.setFrameShape(QFrame.StyledPanel)
        self.setAutoFillBackground(True)
        self.qb, self.current, self.on_pick = qb, current, on_pick
        self._editing = None
        v = QVBoxLayout(self)
        v.setContentsMargins(8, 8, 8, 8)
        v.setSpacing(4)
        self.title = QLabel()
        self.title.setObjectName("hint")
        v.addWidget(self.title)
        self.rows = QVBoxLayout()
        self.rows.setSpacing(2)
        v.addLayout(self.rows)
        sep = QFrame()
        sep.setFrameShape(QFrame.HLine)
        sep.setFrameShadow(QFrame.Plain)
        v.addWidget(sep)
        self.addBtn = QPushButton("  Add job")
        self.addBtn.setObjectName("jobsPopupAdd")
        self.addBtn.setFlat(True)
        self.addBtn.setCursor(Qt.PointingHandCursor)
        self.addBtn.setToolTip("Add a job to this project   (Ctrl+J)")
        self.addBtn.clicked.connect(self.add)
        v.addWidget(self.addBtn, 0, Qt.AlignLeft)
        self.addBtn.setIcon(self._icon("add"))
        self.fill()

    # ------------------------------------------------------------ rows
    def _icon(self, name):
        """In the popup's own text colour: the theme's default ink was lost
        on the dark popup."""
        ink = self.palette().color(QPalette.WindowText).name()
        return icons.icon(name, ink=ink, accent=ink)

    def locked(self):
        return bool(getattr(self.qb, "operator_mode", False))

    def can_delete(self):
        st = self.qb.station
        return st.is_job_app() and len(st.jobs) > 1 and not self.locked()

    def fill(self):
        while self.rows.count():
            it = self.rows.takeAt(0)
            w = it.widget()
            if w is not None:
                w.hide()
                w.deleteLater()
        st = self.qb.station
        name = next((a["name"] for a in st.applications() if a["id"] == st.app_id), "")
        self.title.setText("Jobs in %s" % name if name else "Jobs")
        self.buttons = {}
        for j in st.jobs:
            self.rows.addWidget(self._row(j["pid"], j["name"]))
        self.addBtn.setEnabled(not self.locked() and st.is_job_app())
        self.adjustSize()

    def _row(self, pid, name):
        row = QWidget()
        row.setObjectName("jobsPopupRow")
        h = QHBoxLayout(row)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(2)
        if pid == self._editing:
            ed = QLineEdit(name)
            ed.setObjectName("jobsPopupName")
            ed.selectAll()
            ed.returnPressed.connect(lambda: self.commit_rename(pid, ed.text()))
            h.addWidget(ed, 1)
            ed.setFocus()
            ok = QToolButton()
            ok.setText("OK")
            ok.setToolButtonStyle(Qt.ToolButtonTextOnly)
            ok.clicked.connect(lambda: self.commit_rename(pid, ed.text()))
            h.addWidget(ok)
            self.buttons[pid] = (ed, ok, None)
            return row
        b = QPushButton(name + ("   ✓" if pid == self.current else ""))
        b.setObjectName("jobsPopupJob")
        b.setFlat(True)
        b.setCursor(Qt.PointingHandCursor)
        b.setStyleSheet("text-align: left; padding: 6px 10px;")
        f = b.font()
        f.setBold(pid == self.current)
        b.setFont(f)
        b.setMinimumWidth(200)
        b.setToolTip("Open %s" % name)
        b.clicked.connect(lambda: self.pick(pid))
        h.addWidget(b, 1)
        ren = QToolButton()
        ren.setObjectName("jobsPopupRename")
        ren.setIcon(self._icon("rename"))
        ren.setToolTip("Rename %s" % name)
        ren.setAutoRaise(True)
        ren.setEnabled(not self.locked())
        ren.clicked.connect(lambda: self.start_rename(pid))
        h.addWidget(ren)
        rm = QToolButton()
        rm.setObjectName("jobsPopupDelete")
        rm.setIcon(self._icon("delete"))
        rm.setAutoRaise(True)
        rm.setEnabled(self.can_delete())
        rm.setToolTip("Delete %s (its folder is kept under removed\\)" % name
                      if rm.isEnabled() else "A project keeps at least one job")
        rm.clicked.connect(lambda: self.delete(pid))
        h.addWidget(rm)
        self.buttons[pid] = (b, ren, rm)
        return row

    # ------------------------------------------------------------ actions
    def _commit_pending(self):
        """A name typed but not yet confirmed is kept, as a click elsewhere
        does in Explorer; Escape is the way to drop it. Clicking away, or on
        another job's pencil, threw it away without a word."""
        pid = self._editing
        if pid is not None:
            self.commit_rename(pid, self.buttons[pid][0].text())

    def hideEvent(self, e):
        super().hideEvent(e)
        if self._editing is not None:
            # once the popup is gone: a "name already used" box may follow
            QTimer.singleShot(0, self._commit_pending)

    def pick(self, pid):
        self._commit_pending()
        self.close()
        if self.on_pick is not None:
            self.on_pick(pid)
        else:
            self.qb.open_job_editor(pid)

    def start_rename(self, pid):
        if self.locked():
            return
        self._commit_pending()
        self._editing = pid
        self.fill()
        ed = self.buttons[pid][0]
        ed.setFocus()
        ed.selectAll()

    def commit_rename(self, pid, text):
        self._editing = None
        text = (text or "").strip()
        if text and text != self.qb.job_name(pid):
            self.qb.rename_job(pid, text)
        self.fill()

    def delete(self, pid):
        if not self.can_delete():
            return False
        self._commit_pending()
        self.close()                       # the question box takes the focus anyway
        return bool(self.qb.remove_job(pid))

    def add(self):
        self._commit_pending()
        self.close()
        pid = self.qb.add_job()
        if pid and self.on_pick is not None:
            self.on_pick(pid)
        return pid

    def keyPressEvent(self, e):
        if e.key() == Qt.Key_Escape and self._editing is not None:
            self._editing = None
            self.fill()
            return
        super().keyPressEvent(e)

    # ------------------------------------------------------------ placing
    def show_below(self, w):
        self.adjustSize()
        self.setMinimumWidth(max(w.width(), 300))
        self.move(w.mapToGlobal(QPoint(0, w.height() + 2)))
        self.show()
        return self

    def show_at(self, pos=None):
        self.adjustSize()
        self.setMinimumWidth(300)
        self.move(pos if pos is not None else QCursor.pos())
        self.show()
        return self


class JobPicker(QComboBox):
    """The Job dropdown of the Job Editor: looks like a dropdown, opens the
    jobs popup. Its items stay (job names, pid as data) for code and tests
    that read it."""

    def __init__(self, editor):
        super().__init__(editor)
        self.editor = editor
        self.popup_widget = None

    def showPopup(self):
        ed = self.editor

        def picked(pid):
            i = self.findData(pid)
            if i < 0:                             # a job just added: not listed yet
                ed.qb.open_job_editor(pid)
                return
            self.setCurrentIndex(i)
            self.activated.emit(i)
        self.popup_widget = JobsPopup(ed.qb, current=ed.pid, on_pick=picked)
        self.popup_widget.show_below(self)

    def hidePopup(self):
        if self.popup_widget is not None:
            try:
                self.popup_widget.close()
            except RuntimeError:
                pass
        super().hidePopup()
