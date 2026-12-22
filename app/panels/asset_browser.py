"""SGEO files of the project with thumbnails rendered from their real content."""

from pathlib import PurePosixPath

from PySide6.QtCore import QMimeData, QSize, Qt, Signal
from PySide6.QtGui import QColor, QIcon, QImage, QPainter, QPixmap
from PySide6.QtWidgets import QAbstractItemView, QListView, QListWidget, QListWidgetItem, QMenu, QVBoxLayout, QWidget

from ...utils.engine_helpers import digest, project_path
from ..shell import theme
from ..viewport.viewport_host import MIME

ROLE = Qt.ItemDataRole.UserRole
SIZE = QSize(184, 104)
ORDER = ("rigs", "geometry", "environments")


class Files(QListWidget):
    def __init__(self):
        super().__init__()
        self.setViewMode(QListView.ViewMode.IconMode)
        self.setIconSize(SIZE)
        self.setGridSize(QSize(SIZE.width() + 18, SIZE.height() + 40))
        self.setResizeMode(QListView.ResizeMode.Adjust)
        self.setMovement(QListView.Movement.Static)
        self.setDragDropMode(QAbstractItemView.DragDropMode.DragOnly)
        self.setAccessibleName("Project assets")
        self.setWordWrap(False)

    def mimeData(self, items):
        data = QMimeData()
        data.setData(MIME, items[0].data(ROLE).encode())
        return data


class AssetBrowser(QWidget):
    open_file = Signal(str)
    place_file = Signal(str)

    def __init__(self, session, viewport, cache):
        super().__init__(objectName="panel")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.session, self.viewport, self.cache = session, viewport, cache
        self.hashes = {}
        self.asked = set()
        box = QVBoxLayout(self)
        box.setContentsMargins(10, 8, 6, 2)
        self.list = Files()
        box.addWidget(self.list)
        self.list.itemDoubleClicked.connect(lambda i: self.open_file.emit(i.data(ROLE)))
        self.list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.list.customContextMenuRequested.connect(self.menu)
        session.files.connect(self.refresh)
        session.opened.connect(self.refresh)
        viewport.ready.connect(self.refresh)
        session.connection.connect(self._retry)

    @staticmethod
    def order(name):
        parts = PurePosixPath(name).parts
        rank = next((i for i, folder in enumerate(ORDER) if folder in parts), len(ORDER))
        return rank, name

    def refresh(self):
        names = sorted(self.session.sgeo_files(), key=self.order)
        chosen = self.list.currentItem().data(ROLE) if self.list.currentItem() else None
        self.list.clear()
        self.items = {}
        for name in names:
            item = QListWidgetItem(self.card(None), PurePosixPath(name).name)
            item.setData(ROLE, name)
            item.setToolTip(name)
            item.setTextAlignment(Qt.AlignmentFlag.AlignHCenter)
            self.list.addItem(item)
            self.items[name] = item
            if name == chosen:
                self.list.setCurrentItem(item)
        self.asked.clear()
        self.draw()

    def _retry(self):
        if self.session.worker_state()[0] == "on" and any(n not in self.asked for n in self.items_()):
            self.draw()

    def items_(self):
        return getattr(self, "items", {})

    def card(self, image):
        """The thumbnail on a framed card, or a plain card while there is none."""
        ratio = 2
        out = QPixmap(SIZE * ratio)
        out.fill(QColor(theme.HEADER))
        p = QPainter(out)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        if image is not None:
            p.drawImage(out.rect(), image)
        else:
            icon = theme.pixmap("cube", theme.DIM, 40)
            p.drawPixmap(out.width() // 2 - 40, out.height() // 2 - 40, 80, 80, icon)
        p.setPen(QColor(theme.BORDER))
        p.drawRect(out.rect().adjusted(0, 0, -1, -1))
        p.end()
        out.setDevicePixelRatio(ratio)
        return QIcon(out)

    def draw(self):
        """Fill in thumbnails from the cache. Ask the worker for the missing ones."""
        session = self.session
        if session.project is None or self.viewport.renderer is None:
            return
        for name in list(self.items_()):
            if name in self.asked:
                continue
            path = project_path(session.project.root, name, file=True)
            try:
                data = session.documents.read(path)
            except Exception as exc:
                self.asked.add(name)
                self.items[name].setToolTip(f"{name}\n{exc}")
                continue
            sha = digest(data)
            stored = self.cache / f"{sha}.png"
            image = QImage(str(stored)) if stored.is_file() else None
            if image is not None and not image.isNull():
                self.asked.add(name)
                self.items[name].setIcon(self.card(image))
            elif session.worker_state()[0] == "on":
                self.asked.add(name)
                documents = session.documents
                session.submit(
                    f"Thumbnail {name}", lambda data=data, d=documents: d.preview(data),
                    lambda asset, name=name, stored=stored: self._made(name, stored, asset),
                    lambda error, name=name: self._failed(name, error), quiet=True,
                )

    def _made(self, name, stored, asset):
        image = self.viewport.thumbnail(asset)
        if image is None:
            return
        self.cache.mkdir(parents=True, exist_ok=True)
        image.save(str(stored))
        if name in self.items_():
            self.items[name].setIcon(self.card(image))

    def _failed(self, name, error):
        if error.code == "cancel":
            self.asked.discard(name)
        elif name in self.items_():
            self.items[name].setToolTip(f"{name}\n{error}")

    def locate(self, file):
        """Select the asset with this file name."""
        for name, item in self.items_().items():
            if PurePosixPath(name).name == file:
                self.list.setCurrentItem(item)
                self.list.scrollToItem(item)
                return True
        return False

    def menu(self, point):
        item = self.list.itemAt(point)
        if item is None:
            return
        name = item.data(ROLE)
        menu = QMenu(self)
        menu.addAction("Add to scene", lambda: self.place_file.emit(name)).setEnabled(self.session.editable)
        menu.addAction("Open", lambda: self.open_file.emit(name))
        menu.exec(self.list.viewport().mapToGlobal(point))
