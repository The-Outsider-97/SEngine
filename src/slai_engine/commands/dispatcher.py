"""Edit authority is configured by the host and confirmed for each batch."""

from ..api.contracts.requests import Document
from ..assets.catalog import register
from ..geometry.document_client import exchange
from ..projects.persistence import head, publish
from ..utils.engine_errors import EngineError
from .transactions import inverse


def commit(worker, current, changes, approved):
    if approved is not True or not worker.edit_documents:
        raise EngineError("permission")
    project = worker.project
    if head(project.validate(), current.reference.artifact_id) != current:
        raise EngineError("conflict")
    prior = exchange(worker, Document(op="sgeo.inspect", artifact=current))[0].info
    undo = inverse(prior, changes)
    reply, data, blob = exchange(
        worker, Document(op="sgeo.edit", artifact=current, changes=changes)
    )
    asset = register(reply.info, blob, 32, worker.hello.commit)
    asset.instantiate()
    if reply.info.document != prior.document or [o.id for o in prior.objects] != [
        o.id for o in reply.info.objects
    ]:
        raise EngineError("asset")
    return publish(project, current, reply.info, data), undo
