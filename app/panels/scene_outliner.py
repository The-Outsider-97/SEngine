"""Hierarchy of the open document. Edits go through the session."""

from uuid import uuid4

import numpy as np
from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QKeySequence
from PySide6.QtWidgets import (
    QAbstractItemView, QLineEdit, QMenu, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget,
)

from ...domain.contracts.asset import (
    Add, Body, Camera, Collider, Component, Duplicate, Light, Remove, Rename, Reparent,
)
from ...geometry.placement import compose
from ..shell import theme
from ..shell.session import flat

ROLE = Qt.ItemDataRole.UserRole


def symbol(session, obj):
    """An icon that follows from the object's own data."""
    c = obj.component
    if c and c.camera:
        return "camera"
    if c and c.light:
        return "sun" if session.workspace == "simulation" else "light"
    rig = session.info.rig
    if rig and any(j.object == obj.id for j in rig.joints):
        return "joint" if session.workspace == "simulation" else "cube"
    if obj.source and obj.kind == "group" and rig and session.workspace != "scene":
        return "rig"
    if session.workspace != "scene" and obj.kind == "mesh" and c and c.collider and not c.body and obj.parent and not any(
        o.parent == obj.id for o in session.info.objects
    ) and session.object(obj.parent) and session.object(obj.parent).parent is None:
        return "ground"
    return "cube"


class Tree(QTreeWidget):
    def __init__(self, panel):
        super().__init__()
        self.panel = panel
        self.setHeaderHidden(True)
        self.setIndentation(24)
        self.setIconSize(QSize(20, 20))
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setEditTriggers(
            QAbstractItemView.EditTrigger.EditKeyPressed | QAbstractItemView.EditTrigger.SelectedClicked
        )
        self.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self.setAccessibleName("Object hierarchy")
        self.setExpandsOnDoubleClick(False)
        self.setUniformRowHeights(True)

    def dropEvent(self, event):
        """Ask for a reparent. The tree itself changes only when the document does."""
        event.setDropAction(Qt.DropAction.IgnoreAction)
        event.accept()
        item = self.itemAt(event.position().toPoint())
        where = self.dropIndicatorPosition()
        if item is not None and where in (
            QAbstractItemView.DropIndicatorPosition.AboveItem, QAbstractItemView.DropIndicatorPosition.BelowItem
        ):
            item = item.parent()
        self.panel.move(item.data(0, ROLE) if item else None)

    def keyPressEvent(self, event):
        if event.matches(QKeySequence.StandardKey.Delete):
            self.panel.remove()
        else:
            super().keyPressEvent(event)


class Outliner(QWidget):
    keep = Signal()  # store the selection as an asset

    def __init__(self, session, viewport):
        super().__init__(objectName="panel")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.session, self.viewport = session, viewport
        self.everything = False  # rigging shows joints only until asked
        self.closed = {}
        self.items = {}
        self.busy = False
        box = QVBoxLayout(self)
        box.setContentsMargins(4, 6, 4, 4)
        self.search = QLineEdit(placeholderText="Search…", clearButtonEnabled=True)
        self.search.setAccessibleName("Search objects")
        self.search.addAction(theme.icon("search", theme.MUTED), QLineEdit.ActionPosition.LeadingPosition)
        self.search.textChanged.connect(self.filter)
        box.addWidget(self.search)
        self.tree = Tree(self)
        box.addWidget(self.tree)
        self.tree.itemSelectionChanged.connect(self._chosen)
        self.tree.itemChanged.connect(self._renamed)
        self.tree.itemExpanded.connect(lambda i: self._opened(i, True))
        self.tree.itemCollapsed.connect(lambda i: self._opened(i, False))
        self.tree.itemDoubleClicked.connect(lambda *_: self.viewport.frame())
        self.tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(
            lambda p: self.menu().exec(self.tree.viewport().mapToGlobal(p))
        )
        session.changed.connect(self.rebuild)
        session.selected.connect(self.follow)
        session.posed.connect(self.shade)
        self.signature = None

    def set_workspace(self, name):
        self.search.setVisible(name == "simulation" or bool(self.search.text()))
        self.signature = None
        self.rebuild()

    def shown(self):
        """The objects this workspace lists, or None for all."""
        info = self.session.info
        if self.session.workspace != "rigging" or self.everything or not info.rig or not info.rig.joints:
            return None
        parents = {o.id: o.parent for o in info.objects}
        keep = set()
        for joint in info.rig.joints:
            oid = joint.object
            while oid is not None and oid not in keep:
                keep.add(oid)
                oid = parents.get(oid)
        # A scene root that holds more than the rig says nothing about the rig.
        for root in [o for o in keep if parents[o] is None]:
            if sum(p == root for p in parents.values()) > 1:
                keep.discard(root)
        return keep

    def rebuild(self):
        info = self.session.info
        if info is None:
            self.tree.clear()
            self.items = {}
            self.signature = None
            return
        keep = self.shown()
        signature = (self.session.workspace, keep, info.document,
                     tuple((o.id, o.parent, o.name, symbol(self.session, o)) for o in info.objects))
        if signature == self.signature:
            return
        self.signature = signature
        self.busy = True
        scroll = self.tree.verticalScrollBar().value()
        self.tree.clear()
        self.items = {}
        parents = {o.id: o.parent for o in info.objects}
        listed = [o for o in info.objects if keep is None or o.id in keep]
        for obj in listed:
            item = QTreeWidgetItem([obj.name or "Unnamed"])
            item.setData(0, ROLE, obj.id)
            item.setIcon(0, theme.icon(symbol(self.session, obj)))
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsEditable)
            self.items[obj.id] = item
        children = {}
        for obj in listed:
            parent = parents[obj.id] if parents[obj.id] in self.items else None
            children.setdefault(parent, []).append(obj)
        # The parts that make up a scene come first, its surroundings last.
        for parent, group in children.items():
            group.sort(key=lambda o: self._rank(o, parent))
            for obj in group:
                if parent is None:
                    self.tree.addTopLevelItem(self.items[obj.id])
                else:
                    self.items[parent].addChild(self.items[obj.id])
        for obj in listed:
            item = self.items[obj.id]
            default = parents[obj.id] is None or bool(info.rig and self._holds_joint(obj.id, 3)
                                                                 and not self._holds_joint(obj.id, 2)) \
                or self.session.workspace == "rigging"
            item.setExpanded(self.closed.get(obj.id, default))
        self.busy = False
        self.tree.verticalScrollBar().setValue(scroll)
        self.filter(self.search.text())
        self.shade()
        self.follow()

    def _rank(self, obj, parent):
        if parent is None or self.session.object(parent).parent is not None:
            return (0 if self._holds_joint(obj.id, 99) else 1, 0)
        c = obj.component
        if c and c.camera:
            return 3, 0
        if c and c.light:
            return 4, 0
        if obj.kind == "group" and not obj.source:
            return 5, 0
        return (2 if c and c.body else 1 if obj.kind == "group" else 0), 0

    def _holds_joint(self, oid, depth):
        """Whether a joint sits this many levels below."""
        info = self.session.info
        joints = {j.object for j in info.rig.joints} if info.rig else set()
        level = [oid]
        for _ in range(depth):
            if any(o in joints for o in level):
                return True
            level = [o.id for o in info.objects if o.parent in level]
            if not level:
                return False
        return False

    def filter(self, text):
        text = text.strip().lower()

        def visit(item):
            inside = [visit(item.child(i)) for i in range(item.childCount())]
            keep = not text or text in item.text(0).lower() or any(inside)
            item.setHidden(not keep)
            if text and any(inside):
                self.busy = True
                item.setExpanded(True)
                self.busy = False
            return keep

        for i in range(self.tree.topLevelItemCount()):
            visit(self.tree.topLevelItem(i))

    def find(self):
        self.search.setVisible(True)
        self.search.setFocus()
        self.search.selectAll()

    def shade(self):
        hidden = self.session.hidden
        if getattr(self, "shaded", None) == (id(self.items), hidden):
            return
        self.shaded = (id(self.items), hidden)
        self.busy = True
        for oid, item in self.items.items():
            item.setForeground(0, QBrush(QColor(theme.DIM)) if oid in hidden else QBrush())
        self.busy = False

    def follow(self):
        """Show the session selection."""
        if self.busy:
            return
        self.busy = True
        self.tree.clearSelection()
        for oid in self.session.selection:
            item = self.items.get(oid)
            if item:
                above = item.parent()
                while above:
                    above.setExpanded(True)
                    above = above.parent()
                item.setSelected(True)
        if self.session.selection and self.session.selection[-1] in self.items:
            item = self.items[self.session.selection[-1]]
            self.tree.setCurrentItem(item, 0, self.tree.selectionModel().SelectionFlag.NoUpdate)
            self.tree.scrollToItem(item)
        self.busy = False

    def _chosen(self):
        if not self.busy:
            self.busy = True
            chosen = [i.data(0, ROLE) for i in self.tree.selectedItems()]
            current = self.tree.currentItem()
            if current and current.data(0, ROLE) in chosen:  # the latest one is active
                chosen.remove(current.data(0, ROLE))
                chosen.append(current.data(0, ROLE))
            self.session.select(chosen)
            self.busy = False

    def _opened(self, item, on):
        if not self.busy:
            self.closed[item.data(0, ROLE)] = on

    def _renamed(self, item, _column):
        if self.busy:
            return
        oid, name = item.data(0, ROLE), item.text(0).strip()
        obj = self.session.object(oid)
        if obj is None or name == obj.name:
            return
        if not name or not self.session.edit("Rename", [Rename(op="rename", id=oid, value=name[:256])]):
            self.signature = None
            self.rebuild()

    # ---- Commands, also used by the menus ----

    def move(self, parent):
        session = self.session
        chosen = [o for o in session.roots(session.selection) if session.object(o).parent != parent]
        if parent is not None and parent in session.subtree(chosen):
            session.noticed.emit("warning", "An object cannot move into its own branch.")
            return
        session.edit("Move in hierarchy", [Reparent(op="reparent", id=o, value=parent) for o in chosen])

    def remove(self):
        session = self.session
        if session.selection:
            session.edit("Delete", [Remove(op="remove", id=o) for o in session.roots(session.selection)])

    def duplicate(self):
        session = self.session
        if session.selection:
            session.edit("Duplicate", [Duplicate(op="duplicate", id=o) for o in session.roots(session.selection)])

    def rename(self):
        item = self.items.get(self.session.selection[-1]) if self.session.selection else None
        if item:
            self.tree.setFocus()
            self.tree.editItem(item, 0)

    def add(self, kind):
        """A new object at the view target, under the scene root."""
        session = self.session
        if session.info is None:
            return
        roots = [o.id for o in session.info.objects if o.parent is None]
        parent = roots[0] if len(roots) == 1 else None
        component, shape, size, height = None, kind, (0.5, 0.5, 0.5), 0.25
        rotation = (0.0, 0.0, 0.0)
        if kind == "group":
            height = 0.0
        elif kind == "camera":
            shape, component = "group", Component(camera=Camera())
        elif kind in ("sun", "point"):
            shape, height = "group", 2.5
            rotation = (35.0, 25.0, 0.0)
            component = Component(light=Light(kind=kind, intensity=3.0 if kind == "sun" else 20.0))
        else:
            component = Component(
                body=Body(), collider=Collider(type={"box": "box", "sphere": "sphere"}.get(kind, "convex"))
            )
        x, y, _ = self.viewport.camera.target
        world = compose((x, y, height), rotation, (1, 1, 1))
        if kind == "camera":
            camera = self.viewport.camera
            world[:3, :3] = np.array(camera.axes()).T
            world[:3, 3] = camera.eye
        above = session.world_of(parent) if parent else None
        if above is not None:
            world = np.linalg.inv(above) @ world
        world[:3, 3] /= session.unit
        key = uuid4()
        name = {"box": "Box", "sphere": "Sphere", "cylinder": "Cylinder", "group": "Group",
                "camera": "Camera", "sun": "Sun", "point": "Point Light"}[kind]
        session.edit(f"Add {name}", [Add(op="add", id=key, name=name, parent=parent, shape=shape, size=size,
                                         transform=flat(world), component=component)], select=(key,))

    def menu(self):
        session = self.session
        menu = QMenu(self)
        some = bool(session.selection) and session.editable
        add = menu.addMenu("Add")
        add.setEnabled(session.editable)
        for text, kind in (("Group", "group"), ("Box", "box"), ("Sphere", "sphere"), ("Cylinder", "cylinder"),
                           ("Camera", "camera"), ("Sun light", "sun"), ("Point light", "point")):
            add.addAction(text, lambda kind=kind: self.add(kind))
        menu.addSeparator()
        for text, action, on in (
            ("Rename", self.rename, some and len(session.selection) == 1),
            ("Duplicate", self.duplicate, some),
            ("Delete", self.remove, some),
            ("Move to top level", lambda: self.move(None), some),
            ("Save as asset…", self.keep.emit, some),
        ):
            menu.addAction(text, action).setEnabled(on)
        menu.addSeparator()
        hidden = bool(session.selection) and set(session.selection) <= session.hidden
        menu.addAction("Show in view" if hidden else "Hide in view",
                       lambda: session.toggle_hidden(session.selection)).setEnabled(bool(session.selection))
        menu.addAction("Frame", self.viewport.frame).setEnabled(bool(session.selection))
        obj = session.object(session.selection[-1]) if session.selection else None
        if obj and obj.component and obj.component.camera:
            menu.addAction("Look through camera", lambda: self.viewport.look_through(obj.id))
        if session.workspace == "rigging":
            act = menu.addAction("Show all objects", self.toggle_everything)
            act.setCheckable(True)
            act.setChecked(self.everything)
        return menu

    def toggle_everything(self):
        self.everything = not self.everything
        self.rebuild()

