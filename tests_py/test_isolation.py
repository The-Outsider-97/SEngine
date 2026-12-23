"""Findings F01 and F02 in the real window: work of one project or document never reaches another."""

import threading
import unittest

import psutil

import test_editor
from test_editor import READY

if test_editor.TOOLKIT:
    from slai_engine.assets import library
    from slai_engine.domain.contracts.asset import Rename
    from slai_engine.editor.shell.session import QUEUE
    from slai_engine.utils.engine_helpers import atomic_write, canonical_bytes


def renamed(session, name):
    first = session.info.objects[0]
    return session.edit("Rename", [Rename(op="rename", id=first.id, value=name)])


class Offline(test_editor.EditorCase):
    """The queue alone. No worker is needed to prove who receives a result."""

    connected = False

    def setUp(self):
        super().setUp()
        self.s = self.w.session
        self.go = threading.Event()
        self.begun = threading.Event()
        self.addCleanup(self.go.set)
        self.seen = []

    def project(self, name):
        self.s.create_project(self.w.base / name, library.template("empty"))
        self.w.until(lambda: self.s.project is not None and self.s.project.root.name == name)
        self.w.settle(True)
        return self.s.project

    def slow(self, result=None, error=None, **options):
        def work():
            self.begun.set()
            self.go.wait(20)
            if error:
                raise error
            return result

        return self.s.submit("Slow", work, lambda r: self.seen.append(("done", r)),
                             lambda e: self.seen.append(("failed", e.code)), **options)

    def running(self):
        """An operation that a test wants to overtake must have left the queue of the pool first."""
        self.assertTrue(self.begun.wait(20))
        self.begun.clear()

    def test_f01_late_results_of_another_project(self):
        for error in (None, RuntimeError("late")):
            self.project(f"One {error is None}")
            self.slow("old", error)
            self.running()
            waiting = self.slow("never starts")
            two = self.project_while_busy(f"Two {error is None}")
            self.go.set()
            self.w.settle(True)
            self.go.clear()
            self.assertEqual(self.seen, [])
            self.assertEqual(waiting.error.code, "cancel")
            self.assertIs(self.s.project, two)
            self.assertFalse(any(level == "error" for level, _ in self.w.notes), self.w.notes)

    def project_while_busy(self, name):
        """Open another project while an operation of the present one still runs."""
        from slai_engine.projects.project_manager import Project

        Project.create(self.w.base / name).close()
        self.assertTrue(self.s.open_project(self.w.base / name))
        return self.s.project

    def test_a_project_reopens_while_its_last_edit_is_published(self):
        """The new session starts at the revision that the old one wrote after it was closed."""
        one = self.project("One")
        before = one.manifest.revision

        def work():
            self.begun.set()
            self.go.wait(20)
            manifest = one.manifest.model_copy(update={"revision": before + 1})
            atomic_write(one.root / "project.json", canonical_bytes(manifest.model_dump(mode="json")))
            one.manifest = manifest

        self.s.submit("Publish", work)
        self.running()
        self.assertTrue(self.s.open_project(one.root))
        self.s.cancel()  # does not skip it either
        two = self.s.project
        self.assertIsNot(two, one)
        self.go.set()
        self.w.settle(True)
        self.assertEqual(two.validate().revision, before + 1)
        self.assertFalse(any(level == "error" for level, _ in self.w.notes), self.w.notes)

    def test_f02_cleanup_runs_whatever_happens_next(self):
        one = self.project("One")
        documents = self.s.documents
        self.slow()
        self.running()
        two = self.project_while_busy("Two")
        second = self.s.documents
        self.s.epoch += 1  # another cancel before the cleanup had its turn
        three = self.project_while_busy("Three")
        self.assertEqual((one.closed, two.closed), (False, False))
        self.go.set()
        self.w.settle(True)
        self.assertEqual((one.closed, two.closed, three.closed), (True, True, False))
        for old in (documents, second):
            self.assertTrue(old.closed)
            old.close()  # once more does no harm
        self.assertIsNone(self.s.queue or None)

    def test_f01_a_closed_session_cannot_start_a_process(self):
        self.project("One")
        documents, renewal = self.s.documents, self.s._renewal()
        self.s.close_project()
        with self.assertRaises(Exception):
            renewal()
        self.assertIsNone(self.s.worker)
        self.assertTrue(documents.closed)

    def test_f01_a_cancel_still_answers_the_same_project(self):
        self.project("One")
        self.slow("late")
        self.running()
        dropped = self.slow("never starts")
        self.s.cancel()
        self.go.set()
        self.w.until(lambda: len(self.seen) == 2)
        self.assertEqual(self.seen, [("done", "late"), ("failed", "cancel")])
        self.assertEqual(dropped.error.code, "cancel")

    def test_f01_the_queue_has_an_end(self):
        self.project("One")
        jobs = [self.slow(i, quiet=True) for i in range(QUEUE + 5)]
        self.assertEqual([j is None for j in jobs].count(True), 5)
        self.go.set()
        self.w.settle(True)
        self.assertEqual(len(self.seen), QUEUE)

    def test_f01_another_document(self):
        self.project("One")
        self.slow("sheet", sheet=True)
        self.slow("project")
        self.s._clear()
        self.go.set()
        self.w.settle(True)
        self.assertEqual(self.seen, [("done", "project")])


@unittest.skipUnless(READY, "needs the SLAI worker environment")
class Online(test_editor.EditorCase):
    def test_f01_edits_stay_with_their_document(self):
        w, s = self.w, self.w.session
        w.create("geometry/crate.sgeo", "geometry/base.sgeo", name="Pair")
        paths = s.sgeo_files()
        self.assertEqual(len(paths), 2)
        before = s.documents.inspect_file(paths[1])
        s.open_document(paths[0])
        w.settle(True)
        first = s.info
        s.open_document(paths[1])  # still loading when the operator edits what is on screen
        self.assertTrue(renamed(s, "Edited too late"))
        w.settle(True)
        second = s.info
        self.assertNotEqual(first.document, second.document)
        self.assertEqual(second.revision, before.revision, "the other document was not edited")
        self.assertNotIn("Edited too late", [o.name for o in second.objects])
        self.assertFalse(s.can("undo"), "undo belongs to the first document")
        s.open_document(paths[0])
        w.settle(True)
        self.assertEqual((s.info.revision, s.info.objects[0].name), (first.revision + 1, "Edited too late"))
        self.assertTrue(s.can("undo"))
        s.undo()
        w.settle(True)
        self.assertEqual(s.info.objects[0].name, first.objects[0].name)

    def test_f02_no_process_is_left_behind(self):
        w, s = self.w, self.w.session
        me = psutil.Process()
        pids = set()
        for i in range(4):
            root = s.project.root
            pids |= {p.pid for p in me.children(recursive=True)}
            renamed(s, f"Round {i}")
            if i % 2:
                s.cancel()
            s.open_project(root)  # while the edit and its worker are busy
            w.until(lambda: s.asset is not None)
        w.settle(True)
        old = [p for p in pids if psutil.pid_exists(p) and p != s.worker.process.pid]
        self.assertEqual([p for p in old if psutil.Process(p).status() != psutil.STATUS_ZOMBIE], [])
        self.assertEqual(s.worker.state.value, "ready")
        s.close_project()
        w.settle(True)
        self.assertFalse(any("slai_engine_worker" in " ".join(p.cmdline()) for p in me.children(recursive=True)))


if __name__ == "__main__":
    unittest.main()
