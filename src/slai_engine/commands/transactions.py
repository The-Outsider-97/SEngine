"""Undo and redo republish an earlier verified checkpoint as the next revision."""

from ..utils.engine_errors import EngineError

DEPTH = 100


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
