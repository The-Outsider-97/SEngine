"""What a workspace adds to the shared window: panels, commands and its status line."""

from dataclasses import dataclass, field

from PySide6.QtCore import Qt

LEFT, RIGHT, BOTTOM = (
    Qt.DockWidgetArea.LeftDockWidgetArea, Qt.DockWidgetArea.RightDockWidgetArea,
    Qt.DockWidgetArea.BottomDockWidgetArea,
)


@dataclass(frozen=True)
class Workspace:
    name: str
    title: str
    panels: dict = field(default_factory=dict)  # dock name -> (area, title)
    sizes: tuple = (315, 378, 156)  # left width, right width, bottom height
    side_columns: frozenset = frozenset()  # areas that keep the full height
    commands: tuple = ()  # action names, None for a separator
    framed: bool = False  # buttons have borders, as in the scene design
    header: str | None = None  # "title" or "tools" above the viewport
    lab: bool = False  # shows a task world instead of the open document
    unavailable: str | None = None

    def status(self, session):
        """Short statements for the status bar, all derived from live state."""
        return ()
