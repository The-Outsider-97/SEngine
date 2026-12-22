"""Edit authority is configured by the host and confirmed for each batch."""

from uuid import UUID

from ..api.contracts.requests import Document
from ..assets.catalog import register
from ..domain.contracts.asset import Restore
from ..geometry.document_client import exchange
from ..projects.persistence import head, publish
from ..utils.engine_errors import EngineError


def authorize(worker, approved):
    if approved is not True or not worker.edit_documents:
        raise EngineError("permission")


def commit(worker, current, changes, approved, *, other=None, other_data=None):
    """Publish one verified revision and return it with its compiled asset."""
    authorize(worker, approved)
    project = worker.project
    document: UUID = current.reference.artifact_id
    if head(project.validate(), document) != current:
        raise EngineError("conflict")
    reply = exchange(
        worker,
        Document(op="sgeo.edit", artifact=current, other=other),
        changes=changes,
        other_data=other_data,
    )
    if reply.info.document != document:
        raise EngineError("asset")
    asset = register(reply.info, reply.payload, 32, worker.hello.commit)
    asset.instantiate()
    return publish(project, current, reply.info, reply.source), asset


def restore(worker, current, target, approved):
    return commit(worker, current, (Restore(op="restore"),), approved, other=target)
