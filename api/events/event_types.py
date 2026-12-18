from typing import Literal

from ..contracts.requests import Header


class Event(Header):
    kind: Literal["event"]
    op: Literal["hello"]
    stage: Literal["verified"]
