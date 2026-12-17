"""Open project: the projects next to Vision Station, projects opened from
other folders before, and Browse for one anywhere.

A project is a folder with job.json (jobs) or project.json (one model) in
it. One opened from another folder is opened where it is -- not copied --
and Vision Station works from that folder until another is opened or it is
restarted (it starts with its own projects folder again).
"""
import os

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QDialog, QFileDialog, QHBoxLayout, QLabel, QListWidget,
                               QListWidgetItem, QMessageBox, QPushButton, QVBoxLayout)

RECENT_KEY = "recent_project_folders"
RECENT_MAX = 10


def is_project(folder):
    return bool(folder) and (os.path.isfile(os.path.join(folder, "job.json"))
                             or os.path.isfile(os.path.join(folder, "project.json")))


def project_name(folder):
    import json
    for f in ("job.json", "project.json"):
        p = os.path.join(folder, f)
        if os.path.isfile(p):
            try:
                with open(p, encoding="utf-8") as fh:
                    return json.load(fh).get("name") or os.path.basename(folder)
            except Exception:
                break
    return os.path.basename(folder)


def recent(settings):
    v = settings.value(RECENT_KEY, []) or []
    if isinstance(v, str):
        v = [v]
    return [p for p in v if is_project(p)]


def remember(settings, folder):
    folder = os.path.abspath(folder)
    key = os.path.normcase(folder)
    v = [p for p in recent(settings) if os.path.normcase(os.path.abspath(p)) != key]
    settings.setValue(RECENT_KEY, ([folder] + v)[:RECENT_MAX])


class OpenProjectDialog(QDialog):
    """chosen: ("id", app_id) | ("folder", path) | ("new", None) | None"""

    def __init__(self, qb):
        super().__init__(qb)
        self.qb = qb
        self.chosen = None
        self.setWindowTitle("Open project")
        self.resize(620, 460)
        lay = QVBoxLayout(self)
        self.where = QLabel()
        self.where.setObjectName("hint")
        self.where.setWordWrap(True)
        self.where.setTextInteractionFlags(Qt.TextSelectableByMouse)
        lay.addWidget(self.where)
        self.list = QListWidget()
        self.list.itemDoubleClicked.connect(lambda _it: self._open())
        self.list.currentItemChanged.connect(lambda *_: self._sync())
        lay.addWidget(self.list, 1)
        row = QHBoxLayout()
        browse = QPushButton("Browse...")
        browse.setToolTip("Open a project folder from anywhere - a USB stick, the network, "
                          "another PC's projects folder")
        browse.clicked.connect(self._browse)
        new = QPushButton("New project...")
        new.clicked.connect(self._new)
        self.openBtn = QPushButton("Open")
        self.openBtn.setDefault(True)
        self.openBtn.clicked.connect(self._open)
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        row.addWidget(browse)
        row.addWidget(new)
        row.addStretch(1)
        row.addWidget(cancel)
        row.addWidget(self.openBtn)
        lay.addLayout(row)
        self._fill()

    def _fill(self):
        qb = self.qb
        self.list.clear()
        self.where.setText("Projects in %s" % qb.root)
        cur = None
        for a in qb.station.applications():
            it = QListWidgetItem("%s   (%s)" % (a["name"], a["id"]))
            it.setData(Qt.UserRole, ("id", a["id"]))
            it.setToolTip(os.path.join(qb.root, a["id"]))
            self.list.addItem(it)
            if a["id"] == qb.station.app_id:
                cur = it
        here = os.path.normcase(os.path.abspath(qb.root))
        others = [p for p in recent(qb._settings())
                  if os.path.normcase(os.path.dirname(os.path.abspath(p))) != here]
        if others:
            head = QListWidgetItem("Opened from other folders")
            head.setFlags(Qt.NoItemFlags)
            f = head.font()
            f.setBold(True)
            head.setFont(f)
            self.list.addItem(head)
            for p in others:
                it = QListWidgetItem("%s   -   %s" % (project_name(p), p))
                it.setData(Qt.UserRole, ("folder", p))
                it.setToolTip(p)
                self.list.addItem(it)
        if cur is None:
            for i in range(self.list.count()):
                if self.list.item(i).data(Qt.UserRole):
                    cur = self.list.item(i)
                    break
        if cur is not None:
            self.list.setCurrentItem(cur)
        self._sync()

    def _sync(self):
        it = self.list.currentItem()
        self.openBtn.setEnabled(bool(it and it.data(Qt.UserRole)))

    def _open(self):
        it = self.list.currentItem()
        if it is None or not it.data(Qt.UserRole):
            return
        self.chosen = tuple(it.data(Qt.UserRole))
        self.accept()

    def _new(self):
        self.chosen = ("new", None)
        self.accept()

    def _browse(self):
        start = os.path.dirname(self.qb.root)
        folder = QFileDialog.getExistingDirectory(
            self, "Choose a project folder (with job.json or project.json in it)", start)
        if not folder:
            return
        if is_project(folder):
            self.chosen = ("folder", folder)
            self.accept()
            return
        inside = [d for d in sorted(os.listdir(folder))
                  if is_project(os.path.join(folder, d))] if os.path.isdir(folder) else []
        if not inside:
            QMessageBox.information(
                self, "Open project", "%s is not a Vision Station project and has none in "
                "it.\n\nChoose the project's own folder - the one with job.json or "
                "project.json in it." % folder)
            return
        if len(inside) == 1:
            self.chosen = ("folder", os.path.join(folder, inside[0]))
            self.accept()
            return
        from PySide6.QtWidgets import QInputDialog
        names = ["%s   (%s)" % (project_name(os.path.join(folder, d)), d) for d in inside]
        pick, ok = QInputDialog.getItem(self, "Open project", "Projects in %s:" % folder,
                                        names, 0, False)
        if ok:
            self.chosen = ("folder", os.path.join(folder, inside[names.index(pick)]))
            self.accept()
