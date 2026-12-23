"""Colours, stylesheet and line icons for the editor. No state."""

from functools import lru_cache
from importlib.resources import as_file, files

from PySide6.QtCore import QByteArray, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QIcon, QImageReader, QPainter, QPalette, QPixmap
from PySide6.QtSvg import QSvgRenderer

# The dark colours that every SLAI application shares: applications/tools/web/slai-ui.css, "soft" skin.
WINDOW, TITLE, BAR, PANEL, HEADER = "#181b20", "#232730", "#232730", "#262a32", "#2f343e"
FIELD, LINE, BORDER, HOVER = "#1d2026", "#39414e", "#424a58", "#39414e"
TEXT, MUTED, DIM = "#e9ebf0", "#a3abb9", "#6b7383"
ACCENT, ACCENT_INK, ON_ACCENT = "#d6b300", "#e6c93a", "#17140a"
SELECT, SELECT_LINE = "#464329", "#8a7510"  # the accent over a panel, at 18% and as a quiet line
DANGER, OK, MARK = "#ff8a80", "#6fd69a", "#7fb0ff"  # MARK sets a second thing apart from the accent
SCRIM = (24, 27, 32)  # WINDOW, for see-through labels over the 3D view
AXIS = ("#ef5350", "#4cc94f", "#3b82f6")  # X, Y and Z, as in other 3D tools

# 24-unit outlines, drawn with round joins.
PATHS = {
    "import": "M13 3H5v18h14v-6M13 3l5 5h-5zM9 13h12M17 9l4 4-4 4",
    "open": "M3 19V5h6l2 3h9v11zM3 11h18",
    "folder": "M3 19V5h6l2 3h10v11z",
    "save": "M4 4h13l3 3v13H4zM8 4v5h8V4M8 20v-6h8v6",
    "undo": "M8 5L4 9l4 4M4 9h10a5 5 0 010 10h-3",
    "redo": "M16 5l4 4-4 4M20 9H10a5 5 0 000 10h3",
    "select": "M7 3l11 11h-5.5L15 20l-2.5 1L10 15l-3 3z",
    "move": "M12 3v18M3 12h18M12 3l-2.5 3M12 3l2.5 3M12 21l-2.5-3M12 21l2.5-3M3 12l3-2.5M3 12l3 2.5M21 12l-3-2.5M21 12l-3 2.5",
    "rotate": "M19.5 9A8 8 0 104 13M19.5 9V4M19.5 9h-5M20 12a8 8 0 01-13 6",
    "scale": "M4 8V4h4M16 4h4v4M20 16v4h-4M8 20H4v-4M8 8h8v8H8z",
    "play": "M7 4l12 8-12 8z",
    "pause": "M8 4v16M16 4v16",
    "step": "M5 4l10 8-10 8zM19 4v16",
    "back": "M19 4L9 12l10 8zM5 4v16",
    "stop": "M5 5h14v14H5z",
    "reset": "M4 12a8 8 0 0114-5.3L20 9M20 4v5h-5M20 12a8 8 0 01-14 5.3L4 15M4 20v-5h5",
    "frame": "M4 8V4h4M16 4h4v4M20 16v4h-4M8 20H4v-4M12 9v6M9 12h6",
    "full": "M4 9V4h5M15 4h5v5M20 15v5h-5M9 20H4v-5",
    "cube": "M12 3l8 4.5v9L12 21l-8-4.5v-9zM4 7.5l8 4.5 8-4.5M12 12v9",
    "mesh": "M12 3l8 4.5v9L12 21l-8-4.5v-9zM4 7.5l8 4.5 8-4.5M12 12v9",
    "group": "M4 6h6v5H4zM14 13h6v5h-6zM7 11v4.5h7",
    "ground": "M4 4h16v16H4zM4 9.3h16M4 14.6h16M9.3 4v16M14.6 4v16",
    "grid": "M4 4h16v16H4zM4 9.3h16M4 14.6h16M9.3 4v16M14.6 4v16",
    "rig": "M6 18a2 2 0 100 .1M6 16l3-7M9 7a2 2 0 100 .1M11 8l5 5M18 14a2 2 0 100 .1",
    "joint": "M12 8a4 4 0 100 8 4 4 0 000-8zM12 2v6M12 16v6",
    "camera": "M3 6h12v12H3zM15 10l6-3v10l-6-3z",
    "light": "M9 18h6M10 21h4M8.5 15A6 6 0 1115.5 15L15 18H9z",
    "sun": "M12 8a4 4 0 100 8 4 4 0 000-8zM12 2v3M12 19v3M2 12h3M19 12h3M5 5l2 2M17 17l2 2M19 5l-2 2M7 17l-2 2",
    "file": "M6 3h8l4 4v14H6zM14 3v4h4",
    "measure": "M4 17l16-9M3 14l2.5 5M18.5 5.5L21 10",
    "search": "M10.5 4a6.5 6.5 0 100 13 6.5 6.5 0 000-13zM15.5 15.5L21 21",
    "close": "M5 5l14 14M19 5L5 19",
    "minimize": "M4 12h16",
    "maximize": "M5 5h14v14H5z",
    "restore": "M8 8V4h12v12h-4M4 8h12v12H4z",
    "float": "M13 4h7v7M20 4l-8 8M17 14v6H4V7h6",
    "menu": "M12 4.5v.1M12 12v.1M12 19.5v.1",
    "down": "M6 9l6 6 6-6",
    "right": "M9 6l6 6-6 6",
    "up": "M6 15l6-6 6 6",
    "add": "M12 4v16M4 12h16",
    "trash": "M4 7h16M9 7V4h6v3M6 7l1 14h10l1-14",
    "key": "M12 5l7 7-7 7-7-7z",
    "eye": "M2 12s4-7 10-7 10 7 10 7-4 7-10 7S2 12 2 12zM12 9a3 3 0 100 6 3 3 0 000-6z",
    "center": "M12 5a7 7 0 100 14 7 7 0 000-14zM12 2v6M12 16v6M2 12h6M16 12h6",
    "pin": "M9 3h6l-1 7 4 4H6l4-4zM12 14v7",
    "check": "M5 12l5 5 9-10",
    "loop": "M4 11V8h14M15 5l3 3-3 3M20 13v3H6M9 13l-3 3 3 3",
}
SOLID = {"play", "key"}


def pixmap(name, colour, size=18, ratio=2.0, fill=None):
    inside = colour if fill is None and name in SOLID else (fill or "none")
    width = 3 if name == "menu" else 1.6
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><path d="{PATHS[name]}" '
        f'fill="{inside}" stroke="{colour}" stroke-width="{width}" stroke-linecap="round" '
        'stroke-linejoin="round"/></svg>'
    )
    image = QPixmap(round(size * ratio), round(size * ratio))
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    QSvgRenderer(QByteArray(svg.encode())).render(painter, QRectF(0, 0, size * ratio, size * ratio))
    painter.end()
    image.setDevicePixelRatio(ratio)
    return image


@lru_cache(maxsize=None)
def icon(name, colour=TEXT, active=None):
    out = QIcon()
    for ratio in (1.0, 1.5, 2.0):
        out.addPixmap(pixmap(name, colour, ratio=ratio), QIcon.Mode.Normal)
        out.addPixmap(pixmap(name, DIM, ratio=ratio), QIcon.Mode.Disabled)
        out.addPixmap(pixmap(name, active or colour, ratio=ratio), QIcon.Mode.Normal, QIcon.State.On)
    return out


def logo(dark=False):
    """The product's logo. The white one is made for dark surfaces, the yellow one works on any."""
    name = "SEngine_Logo_Darkmode.ico" if dark else "SEngine_Logo.ico"
    out = QIcon()
    with as_file(files("slai_engine.editor.resources") / name) as path:
        reader = QImageReader(str(path))
        for i in range(reader.imageCount()):
            reader.jumpToImage(i)
            out.addPixmap(QPixmap.fromImage(reader.read()))
    return out


def swatch(rgb, size=30):
    """A flat chip for a linear colour."""
    image = QPixmap(size * 2, size * 2)
    image.fill(to_colour(rgb))
    image.setDevicePixelRatio(2)
    return image


def to_colour(linear):
    return QColor.fromRgbF(*(min(1.0, max(0.0, c)) ** (1 / 2.2) for c in linear[:3]))


def to_linear(colour):
    return tuple(float(c) ** 2.2 for c in (colour.redF(), colour.greenF(), colour.blueF()))


def apply(app, folder):
    """Style the application. `folder` receives the few images that styles load from files."""
    app.setStyle("Fusion")
    palette = QPalette()
    roles = QPalette.ColorRole
    for role, value in (
        (roles.Window, PANEL), (roles.WindowText, TEXT), (roles.Base, FIELD), (roles.AlternateBase, PANEL),
        (roles.Text, TEXT), (roles.Button, HEADER), (roles.ButtonText, TEXT), (roles.Highlight, SELECT),
        (roles.HighlightedText, "#ffffff"), (roles.ToolTipBase, HEADER), (roles.ToolTipText, TEXT),
        (roles.PlaceholderText, MUTED), (roles.Link, ACCENT_INK),
    ):
        palette.setColor(role, QColor(value))
    for role in (roles.Text, roles.WindowText, roles.ButtonText):
        palette.setColor(QPalette.ColorGroup.Disabled, role, QColor(DIM))
    app.setPalette(palette)
    font = QFont()
    font.setFamilies(["Inter", "Segoe UI Variable Text", "Segoe UI", "Noto Sans", "DejaVu Sans"])
    font.setPixelSize(13)
    app.setFont(font)
    app.setStyleSheet(_resources(folder))


STYLE = f"""
* {{ outline: none; }}
QMainWindow, QDialog, QMessageBox {{ background: {WINDOW}; }}
QMainWindow::separator {{ background: {WINDOW}; width: 6px; height: 6px; }}
QMainWindow::separator:hover {{ background: {SELECT_LINE}; }}
QToolTip {{ background: {HEADER}; color: {TEXT}; border: 1px solid {BORDER}; padding: 4px 6px; }}
#titleBar {{ background: {TITLE}; border-bottom: 1px solid {LINE}; }}
#product {{ font-size: 17px; font-weight: 600; color: {TEXT}; }}
#document {{ font-size: 14px; color: {TEXT}; }}
#runtimeState {{ color: {MUTED}; }}
#titleBar QToolButton {{ border: none; border-radius: 0; min-width: 46px; min-height: 36px; padding: 0; background: transparent; }}
#titleBar QToolButton:hover {{ background: {HOVER}; }}
#titleBar QToolButton#closeWindow:hover {{ background: #c33b3b; }}
QMenuBar {{ background: {BAR}; border-bottom: 1px solid {LINE}; padding: 2px 6px; }}
QMenuBar::item {{ padding: 6px 12px; background: transparent; border-radius: 3px; font-size: 14px; }}
QMenuBar::item:selected {{ background: {HOVER}; }}
QMenu {{ background: {HEADER}; border: 1px solid {BORDER}; padding: 4px; }}
QMenu::item {{ padding: 6px 28px 6px 26px; border-radius: 3px; }}
QMenu::item:selected {{ background: {SELECT}; }}
QMenu::item:disabled {{ color: {DIM}; }}
QMenu::separator {{ height: 1px; background: {LINE}; margin: 4px 8px; }}
QMenu::icon {{ padding-left: 6px; }}
#workspaces {{ background: {TITLE}; border-bottom: 1px solid {LINE}; }}
#workspaces QToolButton {{ background: transparent; border: none; border-bottom: 2px solid transparent;
  border-radius: 0; padding: 8px 24px 7px 24px; font-size: 14px; color: {TEXT}; }}
#workspaces QToolButton:hover {{ background: {HOVER}; }}
#workspaces QToolButton:checked {{ border-bottom-color: {ACCENT}; color: #ffffff; font-weight: 600; background: {BAR}; }}
#workspaces QToolButton:disabled {{ color: {DIM}; }}
#workspaces QToolButton:focus, #commands QToolButton:focus {{ border: 1px solid {SELECT_LINE}; }}
#commands {{ background: {TITLE}; border-bottom: 1px solid {LINE}; }}
QToolButton {{ background: transparent; border: 1px solid transparent; border-radius: 3px; padding: 5px 9px; color: {TEXT}; }}
QToolButton:hover {{ background: {HOVER}; }}
QToolButton:pressed {{ background: {SELECT}; }}
QToolButton:checked {{ background: {SELECT}; border-color: {ACCENT}; color: #ffffff; }}
QToolButton:disabled {{ color: {DIM}; }}
QToolButton[framed="true"] {{ background: {HEADER}; border-color: {LINE}; }}
QToolButton[framed="true"]:hover {{ background: {HOVER}; }}
QToolButton[framed="true"]:checked {{ background: {SELECT}; border-color: {ACCENT}; }}
QToolButton::menu-indicator {{ image: none; }}
#rule {{ background: {LINE}; }}
QPushButton {{ background: {HEADER}; border: 1px solid {BORDER}; border-radius: 3px; padding: 6px 14px; color: {TEXT}; }}
QPushButton:hover {{ background: {HOVER}; }}
QPushButton:pressed {{ background: {SELECT}; }}
QPushButton:default {{ background: {ACCENT}; border-color: {ACCENT}; color: {ON_ACCENT}; }}
QPushButton:default:hover {{ background: {ACCENT_INK}; }}
QPushButton#primary {{ background: {ACCENT}; border-color: {ACCENT}; color: {ON_ACCENT}; font-size: 14px; font-weight: 600; }}
QPushButton#primary:hover {{ background: {ACCENT_INK}; }}
QPushButton#primary:disabled {{ background: {HEADER}; border-color: {LINE}; color: {DIM}; }}
QPushButton:focus {{ border-color: {ACCENT}; }}
QPushButton:disabled {{ background: {HEADER}; color: {DIM}; border-color: {LINE}; }}
QDockWidget {{ background: {PANEL}; }}
#dockTitle {{ background: {HEADER}; border: 1px solid {LINE}; border-bottom: 1px solid {LINE}; }}
#dockTitle QLabel {{ font-size: 14px; font-weight: 600; }}
#dockTitle QToolButton {{ padding: 2px; }}
#panel {{ background: {PANEL}; border: 1px solid {LINE}; border-top: none; }}
#strip {{ background: {PANEL}; border-bottom: 1px solid {LINE}; }}
QTabBar {{ background: {PANEL}; font-size: 14px; }}
QTabBar::tab {{ background: {PANEL}; color: {TEXT}; padding: 8px 22px; border: none; border-bottom: 2px solid transparent;
  border-right: 1px solid {LINE}; }}
QTabBar::tab:hover {{ background: {HOVER}; }}
QTabBar::tab:selected {{ border-bottom-color: {ACCENT}; color: #ffffff; }}
QLineEdit, QAbstractSpinBox, QComboBox, QPlainTextEdit {{ background: {FIELD}; border: 1px solid {BORDER};
  border-radius: 2px; padding: 4px 6px; color: {TEXT}; selection-background-color: {SELECT_LINE}; min-height: 18px; }}
QLineEdit:hover, QComboBox:hover, QAbstractSpinBox:hover {{ border-color: {MUTED}; }}
QLineEdit:focus, QComboBox:focus, QAbstractSpinBox:focus, QPlainTextEdit:focus {{ border-color: {ACCENT}; }}
QLineEdit:disabled, QComboBox:disabled, QAbstractSpinBox:disabled {{ color: {DIM}; border-color: {LINE}; background: {PANEL}; }}
QLineEdit[invalid="true"] {{ border-color: {DANGER}; }}
QComboBox::drop-down {{ width: 22px; border: none; }}
QComboBox::down-arrow {{ image: url(@down@); width: 13px; height: 13px; }}
QComboBox QAbstractItemView {{ background: {HEADER}; border: 1px solid {BORDER}; selection-background-color: {SELECT}; }}
QAbstractSpinBox::up-button, QAbstractSpinBox::down-button {{ background: transparent; border: none; width: 18px; }}
QAbstractSpinBox::up-arrow {{ image: url(@up@); width: 10px; height: 10px; }}
QAbstractSpinBox::down-arrow {{ image: url(@down@); width: 10px; height: 10px; }}
QCheckBox {{ spacing: 8px; }}
QCheckBox::indicator {{ width: 15px; height: 15px; border: 1px solid {BORDER}; border-radius: 2px; background: {FIELD}; }}
QCheckBox::indicator:checked {{ background: {ACCENT}; border-color: {ACCENT}; image: url(@check@); }}
QCheckBox::indicator:focus {{ border-color: {ACCENT}; }}
QTreeView, QListView, QTableView {{ background: {PANEL}; border: none; font-size: 14px; }}
QTreeView::item {{ min-height: 30px; border: none; }}
QTreeView::item:hover, QListView::item:hover {{ background: {HOVER}; }}
QTreeView::item:selected {{ background: {SELECT}; color: #ffffff; }}
QTreeView::branch {{ background: transparent; }}
QTreeView::branch:selected {{ background: {SELECT}; }}
QTreeView::branch:has-children:closed {{ image: url(@right@); }}
QTreeView::branch:has-children:open {{ image: url(@down@); }}
QListView::item {{ border-radius: 3px; padding: 4px; }}
QListView::item:selected {{ background: {SELECT}; border: 1px solid {SELECT_LINE}; color: #ffffff; }}
QTableView {{ gridline-color: {LINE}; }}
QHeaderView::section {{ background: {HEADER}; color: {MUTED}; border: none; border-right: 1px solid {LINE}; padding: 5px; }}
#section {{ background: {HEADER}; border-top: 1px solid {LINE}; border-bottom: 1px solid {LINE}; }}
#section QToolButton {{ font-size: 14px; font-weight: 600; border: none; padding: 7px 6px; text-align: left; }}
#section QToolButton:hover {{ background: transparent; color: {ACCENT}; }}
#note {{ color: {MUTED}; }}
#error {{ color: {DANGER}; }}
QScrollArea {{ background: {PANEL}; border: none; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 0; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 0; }}
QScrollBar::handle {{ background: {BORDER}; border-radius: 4px; min-height: 28px; min-width: 28px; margin: 1px; }}
QScrollBar::handle:hover {{ background: {DIM}; }}
QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page {{ background: none; border: none; width: 0; height: 0; }}
#overlay QComboBox {{ background: rgba(29, 32, 38, 225); }}
#overlay QToolButton {{ background: rgba(29, 32, 38, 205); border-color: {LINE}; }}
#overlay QToolButton:checked {{ background: {SELECT}; border-color: {ACCENT}; }}
#banner {{ background: rgba(24, 27, 32, 205); border-radius: 3px; color: #ffffff; font-size: 14px; padding: 5px 12px; }}
#card {{ background: {HEADER}; border: 1px solid {DANGER}; border-radius: 6px; }}
#cardTitle {{ font-size: 17px; font-weight: 600; color: #ffffff; }}
#cardText {{ font-size: 14px; color: {TEXT}; }}
#status {{ background: {TITLE}; border-top: 1px solid {LINE}; }}
#status QLabel {{ color: {TEXT}; }}
QProgressBar {{ background: {FIELD}; border: 1px solid {BORDER}; border-radius: 2px; max-height: 8px; }}
QProgressBar::chunk {{ background: {ACCENT}; }}
QSplitter::handle {{ background: {LINE}; }}
"""


def _resources(folder):
    folder.mkdir(parents=True, exist_ok=True)
    sheet = STYLE
    for name, colour in (("down", MUTED), ("up", MUTED), ("right", MUTED), ("check", ON_ACCENT)):
        path = folder / f"{name}.png"
        pixmap(name, colour, 16).save(str(path))
        sheet = sheet.replace(f"@{name}@", path.as_posix())
    return sheet
