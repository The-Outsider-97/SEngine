"""Append-only SGEO checkpoints. project.json is the sole commit point."""

import logging
from contextlib import contextmanager

from ..domain.contracts.asset import ArtifactRef
from ..domain.contracts.project import Handle, Manifest
from ..utils import host
from ..utils.engine_errors import EngineError
from ..utils.engine_helpers import (
    MAX_BYTES,
    atomic_write,
    canonical_bytes,
    digest,
    project_path,
)

log = logging.getLogger("sengine.project")


@contextmanager
def locked(project):
    with host.locked_directory(project.root) as info:
        if not host.protected(project.root, info, private=False):
            raise EngineError("permission")
        yield project.validate()


def head(manifest, document):
    return max(
        (h for h in manifest.artifacts if h.reference.artifact_id == document),
        key=lambda h: h.reference.revision,
        default=None,
    )


def compact(artifacts, keep=40, records=120, size=48 << 20):
    """Drop the oldest superseded checkpoints before the project quota is reached.

    The newest checkpoint of every document always stays.
    """
    total = sum(h.size for h in artifacts)
    if len(artifacts) <= records and total <= size:
        return artifacts
    heads = {}
    for h in artifacts:
        known = heads.get(h.reference.artifact_id)
        if known is None or h.reference.revision > known.reference.revision:
            heads[h.reference.artifact_id] = h
    current = set(heads.values())
    kept = list(artifacts)
    for h in sorted(artifacts, key=lambda h: h.revision):
        if len(kept) <= keep or len(kept) <= records // 2 and total <= size // 2:
            break
        if h not in current:
            kept.remove(h)
            total -= h.size
    return tuple(kept)


def publish(project, previous, info, data):
    with locked(project) as current:
        if head(current, info.document) != previous or digest(data) != info.sha256:
            raise EngineError("conflict")
        if previous:
            project.resolve(previous)
            if info.revision != previous.reference.revision + 1:
                raise EngineError("conflict")
        h = Handle(
            project=current.project,
            revision=current.revision + 1,
            producer=project.run,
            size=len(data),
            reference=ArtifactRef(
                artifact_id=info.document, revision=info.revision, sha256=info.sha256
            ),
        )
        manifest = Manifest(
            version=1,
            project=current.project,
            revision=h.revision,
            artifacts=compact(current.artifacts + (h,)),
        )
        raw = canonical_bytes(manifest.model_dump(mode="json"))
        if len(raw) > MAX_BYTES:
            raise EngineError("storage")
        root = project_path(project.root, "objects", file=True)
        host.private_directory(root, exist_ok=True)
        target = project_path(project.root, "objects/" + info.sha256, file=True)
        atomic_write(target, data)
        project.validate()
        atomic_write(project.root / "project.json", raw)
        project.manifest = manifest
        used = {a.reference.sha256 for a in manifest.artifacts}
        for old in {a.reference.sha256 for a in current.artifacts} - used:
            # The manifest no longer names these bytes, so a failure only wastes space.
            try:
                project_path(project.root, "objects/" + old, file=True).unlink()
            except (OSError, EngineError):
                log.warning("superseded checkpoint could not be removed")
        dropped = len(current.artifacts) + 1 - len(manifest.artifacts)
        if dropped:
            log.info("removed %d superseded checkpoints", dropped)
        return h


def save_as(project, handle, relative, expected):
    """Export a committed checkpoint. Never overwrite an unobserved version."""
    with locked(project) as manifest:
        if head(manifest, handle.reference.artifact_id) != handle:
            raise EngineError("conflict")
        data = project.resolve(handle)
        path = project_path(project.root, relative, file=True)
        if (
            path.suffix.lower() != ".sgeo"
            or path.relative_to(project.root).parts[0] == "objects"
        ):
            raise EngineError("permission")
        if path.exists():
            from ..utils.engine_helpers import regular_input

            with regular_input(path, limit=16 << 20) as (stream, stat):
                if (
                    stat.st_nlink != 1
                    or not host.owned(path, stat)
                    or digest(stream.read()) != expected
                ):
                    raise EngineError("conflict")
        elif expected is not None:
            raise EngineError("conflict")
        atomic_write(path, data)
        return digest(data)
