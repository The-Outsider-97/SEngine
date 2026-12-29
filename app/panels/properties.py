"""Property editors for the active object. Every commit is one session edit."""

import numpy as np
from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QIcon, QPixmap
from PySide6.QtWidgets import (
    QCheckBox, QColorDialog, QDialog, QDialogButtonBox, QFormLayout, QHBoxLayout, QInputDialog, QLabel,
    QLineEdit, QScrollArea, QToolButton, QVBoxLayout, QWidget,
)

from ...domain.contracts.asset import (
    Animate, Assign, Body, Collider, Component, EditMaterial, Rename, Reparent, SetComponent,
    Transform,
)
from ...geometry.placement import compose, decompose
from ...rigging import rig_editor
from ...simulation.solids import outline
from ...utils.engine_errors import EngineError
from ..shell import theme
from ..shell.session import edit_rig, flat, provenance
from .fields import Choice, Number, Section, Vector, button, note
from .scene_outliner import symbol

FULL_TURN = 360.0


def beside(first, *others, stretch=False):
    """One form field made of several widgets."""
    out = QWidget()
    row = QHBoxLayout(out)
    row.setContentsMargins(0, 0, 0, 0)
    row.setSpacing(6)
    row.addWidget(first, 1 if stretch else 0)
    if not stretch:
        row.addStretch()
    for w in others:
        row.addWidget(w)
    return out


class NameRow(QWidget):
    def __init__(self, panel):
        super().__init__()
        self.panel = panel
        row = QHBoxLayout(self)
        row.setContentsMargins(12, 9, 10, 9)
        row.setSpacing(10)
        self.icon = QLabel()
        self.title = QLabel("Name")
        self.title.setMinimumWidth(96)
        self.name = QLineEdit(maxLength=256)
        self.name.setAccessibleName("Object name")
        self.name.editingFinished.connect(self.commit)
        row.addWidget(self.icon)
        row.addWidget(self.title)
        row.addWidget(self.name, 1)

    def refresh(self, obj):
        session = self.panel.session
        rigging = session.workspace == "rigging"
        self.icon.setVisible(not rigging)
        self.title.setVisible(rigging)
        self.icon.setPixmap(theme.pixmap(symbol(session, obj), theme.TEXT, 26))
        if not (self.name.hasFocus() and self.name.isModified()):
            self.name.setText(obj.name)
        self.name.setEnabled(session.editable and len(session.selection) == 1)

    def commit(self):
        obj, text = self.panel.object, self.name.text().strip()
        if obj is None or not self.name.isModified():
            return
        self.name.setModified(False)
        if text and text != obj.name:
            self.panel.session.edit("Rename", [Rename(op="rename", id=obj.id, value=text)])
        else:
            self.name.setText(obj.name)


class TransformSection(Section):
    def __init__(self, panel):
        super().__init__("Transform")
        self.panel = panel
        self.kind = None
        self._build(False)

    def _build(self, buttons):
        while self.form.rowCount():
            self.form.removeRow(0)
        colour = not buttons
        self.position = Vector("Position", colour, buttons=buttons, step=0.01)
        self.rotation = Vector("Rotation", colour, buttons=buttons, step=1.0, low=-FULL_TURN, high=FULL_TURN)
        self.scale = Vector("Scale", colour, buttons=buttons, step=0.05, low=-1000, high=1000)
        self.labels = [self.row(t, w) for t, w in (
            ("Position (m)", self.position), ("Rotation (°)", self.rotation), ("Scale", self.scale))]
        self.sheared = note("This object is sheared, so rotation and scale cannot be shown separately.")
        self.form.addRow(self.sheared)
        for part, field in enumerate((self.position, self.rotation, self.scale)):
            field.edited.connect(lambda i, value, part=part: self.commit(part, i, value))

    def refresh(self, obj):
        session = self.panel.session
        if self.kind != session.workspace:
            self.kind = session.workspace
            self._build(self.kind == "rigging")
            units = self.kind == "simulation"
            for label, text in zip(self.labels, ("Position", "Rotation") if units else ("Position (m)", "Rotation (°)")):
                label.setText(text)
            for field, suffix, digits in ((self.position, " m", 3), (self.rotation, " °", 1)):
                field.set_suffix(suffix if units else "")
                for box in field.boxes:
                    box.setDecimals(digits if units else 3)
            self.set_title("Local Transform" if self.kind == "rigging" else "Transform")
        self.form.setRowVisible(self.scale, self.kind != "rigging")
        self.local = session.local_of(obj.id)
        position, rotation, scale = decompose(self.local)
        self.position.show_value(position * session.unit)
        self.form.setRowVisible(self.sheared, rotation is None)
        if rotation is not None:
            self.rotation.show_value(np.where(np.abs(rotation) < 5e-7, 0, rotation))
            self.scale.show_value(scale)
        free = session.at_rest and session.editable
        self.position.setEnabled(free)
        self.rotation.setEnabled(free and rotation is not None)
        self.scale.setEnabled(free and rotation is not None)
        tip = "Relative to the parent object." if free else "Reset the preview to edit the authored transform."
        for field in (self.position, self.rotation, self.scale):
            field.setToolTip(tip)

    def commit(self, part, index, value):
        session, obj = self.panel.session, self.panel.object
        if obj is None:
            return
        position, rotation, scale = decompose(obj.local)
        if part == 0:
            matrix = np.reshape(obj.local, (4, 4)).copy()
            matrix[index, 3] = value / session.unit
        else:
            values = [position, rotation, scale]
            values[part] = values[part].copy()
            values[part][index] = value
            if part == 2 and abs(value) < 1e-6:
                session.noticed.emit("warning", "Scale cannot be zero.")
                self.refresh(obj)
                return
            matrix = compose(*values)
        label = ("Move", "Rotate", "Scale")[part]
        session.edit(label, [Transform(op="transform", id=obj.id, value=flat(matrix))])


class SourceSection(Section):
    def __init__(self, panel):
        super().__init__("Source")
        self.panel = panel
        self.name = QLineEdit(readOnly=True)
        self.name.setAccessibleName("Source file")
        self.name.addAction(theme.icon("file"), QLineEdit.ActionPosition.LeadingPosition)
        self.find = button("folder", tip="Show in the asset browser", action=self.show_asset, framed=True)
        self.row("Source", beside(self.name, self.find, stretch=True))

    def refresh(self, obj):
        session = self.panel.session
        self.header.setVisible(session.workspace == "rigging")
        source = next((session.object(o).source for o in session.line(obj.id) if session.object(o).source), None)
        self.file = source.name if source else (session.path or "").rsplit("/", 1)[-1]
        self.name.setText(self.file)
        origin = source.origin if source else session.info.origin
        self.name.setToolTip("\n".join(filter(None, (
            f"Imported from {source.name}\nSHA-256 {source.sha256}" if source
            else f"Part of {session.path or 'an unsaved document'}", origin and provenance(origin)))))

    def show_asset(self):
        self.panel.locate.emit(self.file)


class MaterialDialog(QDialog):
    def __init__(self, parent, material):
        super().__init__(parent)
        self.setWindowTitle("Edit material")
        self.material = material
        form = QFormLayout(self)
        self.name = QLineEdit(material.name, maxLength=255)
        form.addRow("Name", self.name)
        self.colours = {}
        for key, text in (("base_color", "Colour"), ("emissive", "Emission")):
            chip = QToolButton()
            chip.setIconSize(QSize(64, 22))
            chip.setAccessibleName(text)
            self.colours[key] = tuple(getattr(material, key)[:3])
            chip.clicked.connect(lambda _=False, key=key, chip=chip, text=text: self.choose(key, chip, text))
            self.paint(key, chip)
            form.addRow(text, chip)
        self.metallic = Number("Metallic", 0, 1, step=0.05, buttons=True)
        self.roughness = Number("Roughness", 0, 1, step=0.05, buttons=True)
        self.opacity = Number("Opacity", 0, 1, step=0.05, buttons=True)
        for box, value, text in ((self.metallic, material.metallic, "Metallic"),
                                 (self.roughness, material.roughness, "Roughness"),
                                 (self.opacity, material.base_color[3], "Opacity")):
            box.show_value(value)
            form.addRow(text, box)
        if material.textures:
            form.addRow(note("Textures: " + ", ".join(material.textures) + ". The colour multiplies them."))
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    def paint(self, key, chip):
        image = QPixmap(64, 22)
        image.fill(theme.to_colour(self.colours[key]))
        chip.setIcon(QIcon(image))

    def choose(self, key, chip, text):
        colour = QColorDialog.getColor(theme.to_colour(self.colours[key]), self, text)
        if colour.isValid():
            self.colours[key] = tuple(min(1.0, c) for c in theme.to_linear(colour))
            self.paint(key, chip)

    def value(self):
        return self.material.model_copy(update=dict(
            name=self.name.text().strip() or self.material.name,
            base_color=(*self.colours["base_color"], self.opacity.exact),
            emissive=self.colours["emissive"], metallic=self.metallic.exact, roughness=self.roughness.exact,
        ))


class MaterialSection(Section):
    def __init__(self, panel):
        super().__init__("Material")
        self.panel = panel
        self.rows = []
        self.empty = note("This object has no surface.")
        self.form.addRow(self.empty)
        self.every = False
        self.more = button("down", tip="Show or hide the smaller materials", action=self.expand)
        self.more.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.form.addRow(self.more)

    def expand(self):
        self.every = not self.every
        self.refresh(self.panel.object)

    def area(self, oid):
        """Visible surface of one part, so the main materials come first."""
        asset = self.panel.session.asset
        if asset is None or oid not in asset.buffers:
            return 0.0
        v, f, *_ = asset.buffers[oid]
        a, b, c = np.asarray(v)[np.asarray(f)].transpose(1, 0, 2)
        return float(np.linalg.norm(np.cross(b - a, c - a), axis=1).sum())

    def refresh(self, obj):
        session = self.panel.session
        used = {}
        for oid in session.subtree([obj.id]):
            part = session.object(oid)
            if part.kind != "group":
                used.setdefault(part.material, []).append(oid)
        key = (id(session.asset), obj.id)
        if getattr(self, "sizes", (None,))[0] != key:
            self.sizes = key, {o: self.area(o) for o in session.subtree([obj.id])}
        order = sorted(used, key=lambda m: -sum(self.sizes[1].get(o, 0.0) for o in used[m]))
        self.used = used
        total = len(order)
        if not self.every:
            order = order[:2]
        self.more.setText("Show fewer" if self.every else f"Show all {total} materials")
        self.more.setIcon(theme.icon("up" if self.every else "down"))
        while len(self.rows) < len(order):
            chip = QToolButton()
            chip.setIconSize(QSize(24, 24))
            chip.setStyleSheet("padding: 1px;")
            chip.setToolTip("Edit this material")
            chip.setAccessibleName("Edit material")
            combo = Choice("Material")
            index = len(self.rows)
            chip.clicked.connect(lambda _=False, i=index: self.edit(i))
            combo.chosen.connect(lambda value, i=index: self.assign(i, value))
            self.form.insertRow(index + 1, chip, combo)
            self.rows.append((chip, combo, None))
        materials = {m.id: m for m in session.info.materials}
        for i, (chip, combo, _) in enumerate(self.rows):
            shown = i < len(order)
            self.form.setRowVisible(combo, shown)
            if not shown:
                continue
            key = order[i]
            self.rows[i] = (chip, combo, key)
            colour = materials[key].base_color if key in materials else (0.6, 0.62, 0.65)
            chip.setIcon(QIcon(theme.swatch(colour, 24)))
            chip.setEnabled(session.editable and key in materials)
            combo.fill([("Default surface", None)] + [(m.name or "Unnamed", m.id) for m in session.info.materials], key)
            combo.setEnabled(session.editable)
            combo.setToolTip(f"Used by {len(used[key])} part{'s' if len(used[key]) != 1 else ''} of the selection")
        self.form.setRowVisible(self.empty, not order)
        self.form.setRowVisible(self.more, total > 2)

    def assign(self, index, value):
        old = self.rows[index][2]
        if value != old:
            self.panel.session.edit("Assign material", [
                Assign(op="assign", id=o, value=value) for o in self.used[old]])

    def edit(self, index):
        session = self.panel.session
        material = next(m for m in session.info.materials if m.id == self.rows[index][2])
        dialog = MaterialDialog(self, material)
        if dialog.exec() and dialog.value() != material:
            session.edit("Edit material", [EditMaterial(op="material", value=dialog.value())])


class SpatialSection(Section):
    def __init__(self, panel):
        super().__init__("Spatial")
        self.panel = panel
        self.measure = button("measure", "Measure distance", framed=True, action=panel.measure.emit,
                              tip="Click two points in the view. SLAI's spatial agent computes the distance.")
        self.form.addRow(self.measure)
        self.result = note()
        self.form.addRow(self.result)
        self.form.setRowVisible(self.result, False)
        self.wanted = Number("Clearance", 0, 1000, 3, 0.01, True, " m")
        self.wanted.show_value(0.01)
        self.form.addRow("Clearance", self.wanted)
        self.near = button("measure", "Check nearest object", framed=True, action=self._check)
        self.form.addRow(self.near)
        self.found = note()
        self.form.addRow(self.found)
        self.move = button("check", "Move it clear", framed=True, action=self._accept,
                           tip="Moves the selected object once along one axis. Undo brings it back.")
        self.form.addRow(self.move)
        self.suggestion = self.asked = None
        self._show(None)

    def _place(self):
        info, obj = self.panel.session.info, self.panel.object
        return obj and info and (obj.id, info.document, info.revision, info.sha256)

    def _check(self):
        self.asked = place = self._place()
        if place:
            self.panel.session.clearance(place[0], self.wanted.exact, lambda found: self._answer(place, found))

    def _answer(self, place, found):
        if place != self._place() or place != self.asked:
            return  # another object or revision is shown now
        if found is None:
            self.found.setText("Nothing else in this model has a surface.")
            self.form.setRowVisible(self.found, True)
        else:
            self._show(found)

    def _show(self, found):
        self.suggestion = found
        if found is not None:
            other = self.panel.session.object(found.other)
            text = f"{other.name}: {found}. Revision {found.revision}, from {found.basis}, measured by {found.agent}."
            if found.move:
                axis = max(range(3), key=lambda i: abs(found.move[i]))
                text += f" A move of {found.move[axis]:+.4g} m along {'XYZ'[axis]} leaves {found.wanted:g} m to every object."
            elif found.distance < found.wanted:
                text += " No move along one axis makes enough room."
            self.found.setText(text)
        self.form.setRowVisible(self.found, found is not None)
        self.form.setRowVisible(self.move, found is not None and found.move is not None)

    def _accept(self):
        found = self.suggestion
        self._show(None)
        if found is not None:
            self.panel.session.accept(found)

    def refresh(self, obj):
        ready = self.panel.session.worker_state()[0] in ("on", "busy")
        self.near.setEnabled(ready and obj is not None)
        self.near.setToolTip("Finds the nearest object to the selected one, and a move that keeps the clearance." if ready
                             else "The SLAI worker is not running.")
        if self.asked != self._place():
            self.asked = None
            self._show(None)
        self.measure.setEnabled(ready)
        self.measure.setToolTip("Click two points in the view. SLAI's spatial agent computes the distance."
                                if ready else "The SLAI worker is not running.")

    def show_result(self, text):
        self.result.setText(text)
        self.form.setRowVisible(self.result, bool(text))


class ComponentSection(Section):
    """Base for sections that edit one part of the object's component."""

    part = None

    def __init__(self, title, panel):
        super().__init__(title)
        self.panel = panel

    def current(self, obj):
        return getattr(obj.component, self.part) if obj.component else None

    def change(self, label, **values):
        obj = self.panel.object
        try:
            value = self.current(obj).model_validate({**self.current(obj).model_dump(), **values})
        except ValueError:
            self.panel.session.noticed.emit("warning", f"{label}: the value is out of range.")
            self.refresh(obj)
            return
        self.store(label, value)

    def store(self, label, value, **more):
        obj = self.panel.object
        base = obj.component or Component()
        out = base.model_copy(update={self.part: value, **more})
        empty = all(getattr(out, n) is None for n in Component.model_fields)
        self.panel.session.edit(label, [SetComponent(op="component", id=obj.id, value=None if empty else out)])


class CameraSection(ComponentSection):
    part = "camera"

    def __init__(self, panel):
        super().__init__("Camera", panel)
        self.fov = Number("Field of view", 5, 120, 1, 1, True, " °")
        self.fov.edited.connect(lambda v: self.change("Field of view", fov=v))
        self.row("Field of view", self.fov)
        self.look = button("camera", "Look through", framed=True,
                           action=lambda: panel.look.emit(panel.object.id))
        self.form.addRow(self.look)

    def refresh(self, obj):
        self.fov.show_value(self.current(obj).fov)
        self.fov.setEnabled(self.panel.session.editable)


class LightSection(ComponentSection):
    part = "light"

    def __init__(self, panel):
        super().__init__("Light", panel)
        self.kind = Choice("Light type")
        self.kind.chosen.connect(lambda v: self.change("Light type", kind=v))
        self.row("Type", self.kind)
        self.colour = QToolButton()
        self.colour.setIconSize(QSize(64, 22))
        self.colour.setAccessibleName("Light colour")
        self.colour.clicked.connect(self.choose)
        self.row("Colour", self.colour)
        self.intensity = Number("Intensity", 0, 1e5, 2, 0.1, True)
        self.intensity.edited.connect(lambda v: self.change("Light intensity", intensity=v))
        self.row("Intensity", self.intensity)

    def refresh(self, obj):
        light = self.current(obj)
        self.kind.fill([("Sun", "sun"), ("Point", "point")], light.kind)
        image = QPixmap(64, 22)
        image.fill(theme.to_colour(light.colour))
        self.colour.setIcon(QIcon(image))
        self.intensity.show_value(light.intensity)
        for w in (self.kind, self.colour, self.intensity):
            w.setEnabled(self.panel.session.editable)

    def choose(self):
        colour = QColorDialog.getColor(theme.to_colour(self.current(self.panel.object).colour), self, "Light colour")
        if colour.isValid():
            self.change("Light colour", colour=tuple(min(1.0, c) for c in theme.to_linear(colour)))


class BodySection(ComponentSection):
    part = "body"

    def __init__(self, panel):
        super().__init__("Rigid Body", panel)
        self.mass = Number("Mass", 0.001, 1e5, 1, 0.1, True, " kg")
        self.mass.edited.connect(lambda v: self.change("Mass", mass=v))
        self.row("Mass", self.mass)
        self.dynamic = QCheckBox("Dynamic")
        self.dynamic.setToolTip("A body that is not dynamic only blocks others.")
        self.dynamic.clicked.connect(lambda on: self.change("Dynamic", dynamic=on))
        self.drop = button("trash", tip="Remove rigid body", action=lambda: self.store("Remove rigid body", None))
        self.line = beside(self.dynamic, self.drop)
        self.form.addRow(self.line)
        self.friction = Number("Friction", 0, 10, 2, 0.05, True)
        self.friction.edited.connect(lambda v: self.change("Friction", friction=v))
        self.row("Friction", self.friction)
        self.bounce = Number("Bounce", 0, 1, 2, 0.05, True)
        self.bounce.setToolTip("Restitution: the share of speed kept after an impact.")
        self.bounce.edited.connect(lambda v: self.change("Bounce", restitution=v))
        self.row("Bounce", self.bounce)
        self.add = button("add", "Add rigid body", framed=True, action=self.create)
        self.form.addRow(self.add)

    def create(self):
        base = self.panel.object.component
        more = {} if base and base.collider else {"collider": Collider(type="box")}
        self.store("Add rigid body", Body(), **more)

    def refresh(self, obj):
        body, free = self.current(obj), self.panel.session.editable
        for w in (self.mass, self.line, self.friction, self.bounce):
            self.form.setRowVisible(w, body is not None)
            w.setEnabled(free)
        self.form.setRowVisible(self.add, body is None)
        self.add.setEnabled(free)
        if body:
            self.mass.setDecimals(1 if round(body.mass, 1) == body.mass else 3)
            self.friction.setDecimals(1 if round(body.friction, 1) == body.friction else 3)
            self.mass.show_value(body.mass)
            self.friction.show_value(body.friction)
            self.bounce.show_value(body.restitution)
            self.dynamic.setChecked(body.dynamic)


class ColliderSection(ComponentSection):
    part = "collider"

    def __init__(self, panel):
        super().__init__("Collider", panel)
        self.type = Choice("Collider type")
        self.type.chosen.connect(self.choose)
        self.size = Vector("Collider size", low=0.002, high=2000, suffix=" m")
        self.size.edited.connect(self.resize_)
        self.fit = button("frame", tip="Fit to the mesh",
                          action=lambda: self.change("Fit collider", size=None, center=None))
        self.row("Type", beside(self.type, self.fit, stretch=True))
        self.row("Size", self.size)
        self.problem = note(name="error")
        self.form.addRow(self.problem)

    def refresh(self, obj):
        session = self.panel.session
        collider = self.current(obj)
        body = obj.component.body if obj.component else None
        kind = collider.type if collider else ("box" if body else None)
        self.type.fill([("None", None), ("Box", "box"), ("Sphere", "sphere"), ("Convex hull", "convex")],
                       None if kind == "none" else kind)
        self.type.setEnabled(session.editable)
        problem, solid = "", None
        try:
            solid = outline(session.asset, obj) if session.asset else None
        except EngineError as exc:
            problem = str(exc)
        sized = solid is not None and solid[0] in ("box", "sphere")
        if sized:
            self.size.show_value(solid[2])
        self.size.setEnabled(session.editable)
        self.form.setRowVisible(self.size, sized)
        measured = obj.id in session.asset.buffers and collider is not None and collider.size is not None
        fitted = measured and np.allclose(solid[2], np.ptp(session.asset.buffers[obj.id][0], axis=0), atol=1e-6) if sized else True
        self.fit.setVisible(sized and measured and not fitted)
        self.fit.setEnabled(session.editable)
        self.problem.setText(problem)
        self.form.setRowVisible(self.problem, bool(problem))
        self.shown = solid

    def choose(self, kind):
        obj = self.panel.object
        body = obj.component.body if obj.component else None
        if kind is None:
            if body is not None:
                self.panel.session.noticed.emit("warning", "A rigid body needs a collider. Remove the body first.")
                self.refresh(obj)
                return
            self.store("Remove collider", None)
        else:
            size = None if obj.id in self.panel.session.asset.buffers else (0.5, 0.5, 0.5)
            self.store("Collider type", Collider(type=kind, size=None if kind == "convex" else size))

    def resize_(self, index, value):
        _, center, size, _ = self.shown
        size = [float(v) for v in size]
        if self.shown[0] == "sphere":
            size = [value] * 3
        size[index] = value
        collider = Collider(type=self.shown[0], size=tuple(size), center=tuple(map(float, center)))
        self.store("Collider size", collider)


AXES = {"X": (1.0, 0.0, 0.0), "Y": (0.0, 1.0, 0.0), "Z": (0.0, 0.0, 1.0),
        "−X": (-1.0, 0.0, 0.0), "−Y": (0.0, -1.0, 0.0), "−Z": (0.0, 0.0, -1.0)}


class JointSection(Section):
    def __init__(self, panel):
        super().__init__("Joint")
        self.panel = panel
        self.type = Choice("Joint type")
        self.type.chosen.connect(self.choose)
        self.parent_ = Choice("Joint parent")
        self.parent_.chosen.connect(self.reparent)
        self.child = Choice("Child joint")
        self.child.setToolTip("Choose a child joint to select it.")
        self.child.chosen.connect(lambda oid: oid and panel.session.select((oid,)))
        self.axis = Choice("Joint axis")
        self.axis.chosen.connect(lambda v: v and self.change("Joint axis", axis=v))
        self.value = Number("Joint value", buttons=True)
        self.value.edited.connect(self.pose)
        for text, field in (("Type", self.type), ("Parent", self.parent_), ("Child", self.child),
                            ("Axis", self.axis)):
            self.row(text, field)
        self.value_label = self.row("Angle (°)", self.value)

    def joint(self):
        info = self.panel.session.info
        return rig_editor.joint_of(info.rig, self.panel.object.id)

    def refresh(self, obj):
        session = self.panel.session
        joint, free = self.joint(), session.editable
        self.type.fill([("Not a joint", None), ("Fixed", "fixed"), ("Revolute", "revolute"), ("Prismatic", "prismatic")],
                       joint.kind if joint else None)
        below = set(session.subtree([obj.id]))
        options = [("None", None)] + [(o.name or "Unnamed", o.id) for o in session.info.objects
                                      if o.id not in below and (o.kind == "group" or o.id == obj.parent)]
        self.parent_.fill(options, obj.parent)
        joints = {j.object for j in session.info.rig.joints} if session.info.rig else set()
        level, found = [obj.id], []
        while level and not found:
            level = [c for o in level for c in session.children(o)]
            found = [o for o in level if o in joints]
        self.child.fill([(session.object(o).name, o) for o in found] or [("None", None)], found[0] if found else None)
        for w in (self.type, self.parent_):
            w.setEnabled(free)
        self.child.setEnabled(bool(found))
        moving = joint is not None and joint.kind != "fixed"
        self.form.setRowVisible(self.axis, moving)
        self.form.setRowVisible(self.value, moving)
        if moving:
            unit_axis = tuple(np.array(joint.axis) / np.linalg.norm(joint.axis))
            name = next((n for n, a in AXES.items() if np.allclose(a, unit_axis)), None)
            items = list(AXES.items())
            if name is None:
                items.append(("Custom " + ", ".join(f"{v:.2f}" for v in unit_axis), None))
            self.axis.fill(items, AXES.get(name))
            self.axis.setEnabled(free)
            turning = joint.kind == "revolute"
            scale = 180 / np.pi if turning else session.unit
            self.value_label.setText("Angle (°)" if turning else "Offset (m)")
            self.value.setRange(joint.lower * scale, joint.upper * scale)
            self.value.setSingleStep(1.0 if turning else 0.01)
            self.value.show_value(session.joint_value(obj.id) * scale)
            animated = rig_editor.joint_track(session.clip, obj.id) is not None
            self.value.setToolTip("Sets a key at the current time of the clip." if animated
                                  else "Rest pose of this joint, inside its limits.")
            self.value.setEnabled(free and session.playing is None)

    def commit(self, label, rig):
        self.panel.session.edit(label, [Animate(op="animate", value=rig)])

    def change(self, label, **values):
        rig = edit_rig(self.panel.session.info)
        try:
            self.commit(label, rig_editor.change_joint(rig, self.panel.object.id, **values))
        except EngineError as exc:
            self.panel.session.noticed.emit("warning", f"{label}: {exc}")
            self.panel.refresh()

    def choose(self, kind):
        """Make the object a joint of this kind, or no joint."""
        session, obj = self.panel.session, self.panel.object
        rig, joint = edit_rig(session.info), self.joint()
        if kind == (joint.kind if joint else None):
            return
        if kind is None:
            self.commit("Remove joint", rig_editor.remove_joint(rig, obj.id))
        else:
            if joint is None:
                rig = rig_editor.add_joint(rig, obj.id)
            self.commit("Joint type", rig_editor.change_joint(rig, obj.id, kind=kind))

    def reparent(self, value):
        obj = self.panel.object
        if value != obj.parent:
            self.panel.session.edit("Joint parent", [Reparent(op="reparent", id=obj.id, value=value)])

    def pose(self, value):
        session, joint = self.panel.session, self.joint()
        session.set_joint(joint.object, np.radians(value) if joint.kind == "revolute" else value / session.unit)


class LimitSection(Section):
    def __init__(self, panel):
        super().__init__("Limits")
        self.panel = panel
        self.lower = Vector("Minimum", False, buttons=True, step=1.0)
        self.upper = Vector("Maximum", False, buttons=True, step=1.0)
        self.names = [self.row("Min (°)", self.lower), self.row("Max (°)", self.upper)]
        self.lower.edited.connect(lambda i, v: self.commit("lower", v))
        self.upper.edited.connect(lambda i, v: self.commit("upper", v))

    def refresh(self, obj):
        session = self.panel.session
        joint = rig_editor.joint_of(session.info.rig, obj.id)
        turning = joint.kind == "revolute"
        self.scale = 180 / np.pi if turning else session.unit
        for label, text in zip(self.names, ("Min", "Max")):
            label.setText(f"{text} ({'°' if turning else 'm'})")
        active = int(np.argmax(np.abs(joint.axis)))
        for field, value in ((self.lower, joint.lower), (self.upper, joint.upper)):
            for i, box in enumerate(field.boxes):
                box.show_value(value * self.scale if i == active else 0.0)
                box.setEnabled(session.editable and i == active)
                box.setToolTip("Limit along the joint axis." if i == active else "The joint does not move on this axis.")

    def commit(self, side, value):
        self.panel.joint.change("Joint limit", **{side: value / self.scale})


class ReachSection(Section):
    """Inverse kinematics by numbers. The Reach tool does the same with the move handle."""

    def __init__(self, panel):
        super().__init__("Reach")
        self.panel = panel
        self.at = Vector("Reach", decimals=3, step=0.01)
        self.at.edited.connect(self.move)
        self.row("Position (m)", self.at)
        self.text = note()
        self.form.addRow(self.text)

    def refresh(self, obj):
        session = self.panel.session
        world = session.world_of(obj.id)
        if world is not None:
            self.at.show_value(world[:3, 3])
        self.at.setEnabled(session.editable and session.playing is None)
        names = [session.object(j.object).name for j in session.chain(obj.id)]
        self.text.setText(f"Origin in the world. Moves {', '.join(names)} inside their limits.")

    def move(self, *_):
        session, oid = self.panel.session, self.panel.object.id
        values, miss = session.reach(oid, self.at.exact())
        if miss > 0.001:
            session.noticed.emit("warning", f"Reach: the closest pose is {miss * 1000:.0f} mm away from that point.")
        if not session.set_joints("Reach", values):
            self.refresh(self.panel.object)


class ClipSection(Section):
    def __init__(self, panel):
        super().__init__("Animation clip")
        self.panel = panel
        self.clip = Choice("Animation clip")
        self.clip.chosen.connect(self.choose)
        self.row("Clip", self.clip)
        self.duration = Number("Clip duration", 0.01, 1e6, 3, 0.5, True, " s")
        self.duration.edited.connect(lambda v: self.change("Clip duration", duration=v))
        self.tools = [
            button("add", tip="New clip", action=self.create, framed=True),
            button("file", tip="Rename clip", action=self.rename, framed=True),
            button("trash", tip="Delete clip", action=self.remove, framed=True),
        ]
        self.row("Duration", beside(self.duration, *self.tools, stretch=True))

    def refresh(self, _obj):
        session = self.panel.session
        clips = session.info.rig.clips if session.info.rig else ()
        self.clip.fill([(c.name, c.id) for c in clips] or [("None", None)], session.clip_id)
        clip, free = session.clip, session.editable
        self.duration.setEnabled(free and clip is not None)
        if clip:
            self.duration.show_value(clip.duration)
        self.tools[0].setEnabled(free)
        for w in self.tools[1:]:
            w.setEnabled(free and clip is not None)

    def commit(self, label, rig):
        self.panel.session.edit(label, [Animate(op="animate", value=rig)])

    def choose(self, identity):
        """SGEO plays the active clip, so choosing one is an edit."""
        session = self.panel.session
        if identity and identity != session.clip_id:
            session.set_clip(identity)
            if session.info.rig.active != identity:
                self.commit("Active clip", rig_editor.activate(session.info.rig, identity))

    def change(self, label, **values):
        session = self.panel.session
        try:
            self.commit(label, rig_editor.change_clip(session.info.rig, session.clip_id, **values))
        except EngineError:
            session.noticed.emit("warning", f"{label}: keys lie outside the new range.")
            self.refresh(None)

    def create(self):
        session = self.panel.session
        rig, identity = rig_editor.new_clip(edit_rig(session.info))
        self.commit("New clip", rig_editor.activate(rig, identity))
        session.set_clip(identity)

    def rename(self):
        clip = self.panel.session.clip
        name, ok = QInputDialog.getText(self, "Rename clip", "Name", text=clip.name)
        if ok and name.strip() and name.strip() != clip.name:
            self.change("Rename clip", name=name.strip()[:128])

    def remove(self):
        session = self.panel.session
        self.commit("Delete clip", rig_editor.remove_clip(session.info.rig, session.clip_id))


class Properties(QScrollArea):
    locate = Signal(str)
    measure = Signal()
    look = Signal(object)

    def __init__(self, session):
        super().__init__(objectName="panel")
        self.session = session
        self.object = None
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setMinimumWidth(300)
        body = QWidget(objectName="panel")
        body.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        box = QVBoxLayout(body)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(0)
        self.empty = note("Select an object to see its properties.")
        self.empty.setContentsMargins(14, 14, 14, 14)
        self.name = NameRow(self)
        self.transform = TransformSection(self)
        self.joint = JointSection(self)
        self.limits = LimitSection(self)
        self.reach = ReachSection(self)
        self.source = SourceSection(self)
        self.material = MaterialSection(self)
        self.camera = CameraSection(self)
        self.light = LightSection(self)
        self.spatial = SpatialSection(self)
        self.body_ = BodySection(self)
        self.collider = ColliderSection(self)
        self.clip = ClipSection(self)
        for w in (self.empty, self.name, self.joint, self.reach, self.transform, self.limits, self.source, self.material,
                  self.camera, self.light, self.spatial, self.body_, self.collider, self.clip):
            box.addWidget(w)
        box.addStretch(1)
        self.setWidget(body)
        for signal in (session.changed, session.selected, session.playback, session.connection):
            signal.connect(self.refresh)
        session.posed.connect(self._posed)
        self.refresh()

    def _posed(self):
        """Follow a drag or playback without touching the other fields."""
        if self.object is not None and self.isVisible():
            self.transform.refresh(self.object)
            if self.session.workspace == "rigging":
                self.joint.refresh(self.object)
                if self.reach.isVisible():
                    self.reach.refresh(self.object)

    def refresh(self):
        session = self.session
        obj = session.object(session.selection[-1]) if session.selection else None
        self.object = obj
        name = session.workspace
        c = obj.component if obj else None
        rig = session.info.rig if session.info else None
        joint = rig_editor.joint_of(rig, obj.id) if obj else None
        scene, rigging, simulation = (name == n for n in ("scene", "rigging", "simulation"))
        solid = obj is not None and (obj.kind != "group" or bool(c and (c.body or c.collider)))
        shown = {
            self.empty: obj is None,
            self.name: obj is not None,
            self.transform: obj is not None,
            self.joint: obj is not None and rigging,
            self.reach: obj is not None and rigging and bool(session.chain(obj.id)),
            self.limits: joint is not None and rigging and joint.kind != "fixed",
            self.source: obj is not None and not simulation,
            self.material: obj is not None and scene and not (c and (c.camera or c.light)),
            self.camera: bool(c and c.camera) and not rigging,
            self.light: bool(c and c.light) and not rigging,
            self.spatial: session.info is not None and scene,
            self.body_: solid and simulation,
            self.collider: solid and simulation,
            self.clip: session.info is not None and rigging,
        }
        for widget, on in shown.items():
            widget.setVisible(on)
            if on and widget is not self.empty:
                widget.refresh(obj)
