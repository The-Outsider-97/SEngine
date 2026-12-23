"""Undo and redo republish an earlier verified checkpoint as the next revision."""

from typing import Literal
from uuid import UUID

from pydantic import Field

from ..domain.contracts.asset import Record
from ..domain.contracts.project import Handle
from ..utils.engine_errors import EngineError

DEPTH = 100


Step = tuple[Handle, Handle]


class Journal(Record):
    """Undo and redo of one document as they are kept in the project."""

    format: Literal[1] = 1
    document: UUID
    undo: tuple[Step, ...] = Field(max_length=DEPTH)
    redo: tuple[Step, ...] = Field(max_length=DEPTH)


class History:
    """Pairs of the checkpoint that must be current and the one to return to."""

    def __init__(self):
        self.undo, self.redo = [], []

    def record(self, before, after):
        self.undo.append((after, before))
        del self.undo[:-DEPTH]
        self.redo.clear()

    def next(self, stack):
        if not stack:
            raise EngineError("conflict")
        return stack[-1]

    def moved(self, stack, updated):
        """The top entry was restored as `updated`. Older entries continue from it."""
        other = self.redo if stack is self.undo else self.undo
        current, _ = stack.pop()
        document = updated.reference.artifact_id
        for i in reversed(range(len(stack))):
            if stack[i][0].reference.artifact_id == document:
                stack[i] = (updated, stack[i][1])
                break
        other.append((updated, current))

    def prune(self, artifacts):
        """Forget checkpoints that compaction removed."""
        kept = set(artifacts)
        for stack in (self.undo, self.redo):
            stack[:] = [entry for entry in stack if entry[1] in kept]

    def journal(self, document):
        return Journal(document=document, undo=tuple(self.undo[-DEPTH:]), redo=tuple(self.redo[-DEPTH:]))

    @classmethod
    def resume(cls, journal, artifacts, current):
        """The history of a document whose newest checkpoint is `current`.

        A step can only be taken back from the exact checkpoint that it made. When another program
        added a checkpoint in between, the recorded steps no longer apply and none is offered.
        """
        out = cls()
        tops = [stack[-1][0] for stack in (journal.undo, journal.redo) if stack]
        if all(top == current for top in tops):
            out.undo, out.redo = list(journal.undo), list(journal.redo)
            out.prune(artifacts)
        return out
