"""Small inputs shared by the property panels."""

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import (
    QAbstractSpinBox, QComboBox, QDoubleSpinBox, QFormLayout, QHBoxLayout, QLabel, QSizePolicy,
    QToolButton, QVBoxLayout, QWidget,
)

from ..shell import theme


class Number(QDoubleSpinBox):
    """Keeps full precision. Emits only when the operator changes the value."""

    edited = Signal(float)

    def __init__(self, name, low=-1e6, high=1e6, decimals=3, step=0.01, buttons=False, suffix=""):
        super().__init__()
        self._quiet, self.exact = False, 0.0
        self.setDecimals(decimals)
        self.setRange(low, high)
        self.setSingleStep(step)
        self.setKeyboardTracking(False)
        self.setSuffix(suffix)
        self.setAccessibleName(name)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMinimumWidth(46)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        if not buttons:
            self.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
            self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.valueChanged.connect(self._changed)

    def setDecimals(self, decimals):
        if decimals != self.decimals():
            self._reshape(super().setDecimals, decimals)

    def setRange(self, low, high):
        if (low, high) != (self.minimum(), self.maximum()):
            self._reshape(super().setRange, low, high)

    def setSuffix(self, suffix):
        if suffix != self.suffix():
            self._reshape(super().setSuffix, suffix)

    def _reshape(self, change, *values):
        """Another look of the field rounds or limits what it shows. That is never an edit of the operator."""
        self._quiet = True
        change(*values)
        self._quiet = False
        self.show_value(self.exact)

    def show_value(self, value):
        """Display without reporting an edit. Text being typed is left alone."""
        self.exact = float(value)
        if self.hasFocus() and self.lineEdit().isModified():
            return
        self._quiet = True
        self.setValue(self.exact)
        self._quiet = False

    def _changed(self, value):
        if not self._quiet:
            self.exact = value
            self.edited.emit(value)

    def wheelEvent(self, event):
        if self.hasFocus():
            super().wheelEvent(event)
        else:
            event.ignore()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape:
            self.lineEdit().setModified(False)
            self.show_value(self.exact)
            self.clearFocus()
            return
        super().keyPressEvent(event)

    def sizeHint(self):
        return QSize(64, super().sizeHint().height())


class Vector(QWidget):
    """X, Y and Z inputs with coloured letters."""

    edited = Signal(int, float)

    def __init__(self, name, coloured=True, **options):
        super().__init__()
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(4)
        self.boxes = []
        for i, letter in enumerate("XYZ"):
            tag = QLabel(letter)
            if coloured:
                tag.setStyleSheet(f"color: {theme.AXIS[i]}; font-weight: 600;")
            box = Number(f"{name} {letter}", **options)
            tag.setBuddy(box)
            box.edited.connect(lambda value, i=i: self.edited.emit(i, value))
            row.addWidget(tag)
            row.addWidget(box, 1)
            self.boxes.append(box)

    def show_value(self, values):
        for box, value in zip(self.boxes, values):
            box.show_value(value)

    def exact(self):
        return [box.exact for box in self.boxes]

    def set_suffix(self, suffix):
        for box in self.boxes:
            box.setSuffix(suffix)


class Choice(QComboBox):
    """A combo that reports only operator choices and ignores stray wheel turns."""

    chosen = Signal(object)

    def __init__(self, name):
        super().__init__()
        self.setAccessibleName(name)
        self.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.setMinimumContentsLength(4)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.activated.connect(lambda i: self.chosen.emit(self.itemData(i)))

    def fill(self, items, current):
        """`items` is a list of (text, value)."""
        wanted = [(t, v) for t, v in items]
        have = [(self.itemText(i), self.itemData(i)) for i in range(self.count())]
        self.blockSignals(True)
        if wanted != have:
            self.clear()
            for text, value in wanted:
                self.addItem(text, value)
        self.setCurrentIndex(next((i for i, (_, v) in enumerate(wanted) if v == current), -1))
        self.blockSignals(False)

    def wheelEvent(self, event):
        event.ignore()


class Section(QWidget):
    """A collapsible group with a header."""

    def __init__(self, title):
        super().__init__()
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        self.header = header = QWidget(objectName="section")
        header.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        bar = QHBoxLayout(header)
        bar.setContentsMargins(6, 0, 6, 0)
        self.toggle = QToolButton()
        self.toggle.setText(title)
        self.toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.toggle.setIconSize(QSize(14, 14))
        self.toggle.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.toggle.setAccessibleName(f"{title} section")
        self.toggle.clicked.connect(lambda: self.set_open(self.body.isHidden()))
        bar.addWidget(self.toggle)
        outer.addWidget(header)
        self.body = QWidget()
        self.form = QFormLayout(self.body)
        self.form.setContentsMargins(14, 8, 10, 9)
        self.form.setHorizontalSpacing(10)
        self.form.setVerticalSpacing(7)
        self.form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        outer.addWidget(self.body)
        self.set_open(True)

    def set_title(self, title):
        self.toggle.setText(title)

    def set_open(self, on):
        self.body.setVisible(on)
        self.toggle.setIcon(theme.icon("down" if on else "right"))

    def row(self, text, field):
        name = QLabel(text)
        name.setMinimumWidth(78)
        self.form.addRow(name, field)
        return name


def button(name, text="", tip="", *, framed=False, checkable=False, action=None, icon_colour=theme.TEXT):
    out = QToolButton()
    out.setIcon(theme.icon(name, icon_colour, theme.ACCENT if checkable else None))
    out.setIconSize(QSize(18, 18))
    if text:
        out.setText(text)
        out.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
    out.setToolTip(tip or text)
    out.setAccessibleName(text or tip)
    out.setCheckable(checkable)
    out.setProperty("framed", framed)
    out.setFocusPolicy(Qt.FocusPolicy.TabFocus)
    if action:
        out.clicked.connect(lambda *_: action())
    return out


def note(text="", name="note"):
    out = QLabel(text, objectName=name)
    out.setWordWrap(True)
    out.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    return out
