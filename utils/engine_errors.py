"""Public messages are selected by code. Raw exceptions remain local causes."""
from asyncio import CancelledError as AsyncCancelledError
from concurrent.futures import CancelledError
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import errno
import sqlite3
from types import MappingProxyType
from typing import NamedTuple
from uuid import UUID, uuid4

from applications.tools import errors


class ErrorPolicy(NamedTuple):
    status: int
    exit_code: int
    severity: str
    retryable: bool
    message: str


POLICY = MappingProxyType({
    "configuration": ErrorPolicy(400, 2, "recoverable", False, "Check configuration schema, values and paths."),
    "validation": ErrorPolicy(400, 2, "recoverable", False, "Check command arguments."),
    "project": ErrorPolicy(404, 4, "recoverable", False, "Check the project directory."),
    "storage": ErrorPolicy(500, 4, "recoverable", False, "Check storage location and free space."),
    "conflict": ErrorPolicy(409, 4, "recoverable", True, "Resolve the conflict before retrying."),
    "dependency": ErrorPolicy(503, 3, "fatal", False, "A required dependency is unavailable."),
    "version": ErrorPolicy(400, 3, "fatal", False, "Check platform, Python and integration versions."),
    "capability": ErrorPolicy(501, 3, "fatal", False, "Requested runtime capability is unavailable."),
    "transport": ErrorPolicy(503, 5, "recoverable", True, "Check the connection."),
    "timeout": ErrorPolicy(504, 5, "recoverable", True, "Operation timed out."),
    "cancel": ErrorPolicy(499, 130, "cancelled", False, "Operation cancelled."),
    "authority": ErrorPolicy(401, 6, "recoverable", False, "Authorization is required."),
    "permission": ErrorPolicy(403, 6, "recoverable", False, "Access denied."),
    "asset": ErrorPolicy(422, 2, "recoverable", False, "Invalid asset."),
    "reference": ErrorPolicy(422, 2, "recoverable", False, "Invalid artifact reference."),
    "native": ErrorPolicy(500, 70, "fatal", False, "Native runtime failed."),
    "internal": ErrorPolicy(500, 70, "fatal", False, "Unexpected engine failure."),
})


# Keep the stable engine code and exit status, while retaining the precise cause.
class Reason(NamedTuple):
    code: str
    message: str
    status: int | None = None
    retryable: bool | None = None


REASONS = MappingProxyType({
    "missing": Reason("storage", "The requested file or parent directory does not exist.", 404),
    "not_directory": Reason("storage", "A path component is not a directory.", 400),
    "invalid_path": Reason("storage", "Check the path syntax and length.", 400),
    "disk_full": Reason("storage", "Free disk space or check your storage quota.", 507),
    "read_only": Reason("permission", "Choose a writable filesystem."),
    "permission_denied": Reason("permission", "Check access to the file and its parent directory."),
    "locked": Reason("conflict", "Another process holds the file. Retry after it releases the lock.", 423),
    "cross_volume": Reason("storage", "Atomic replacement requires a single filesystem."),
    "corrupt": Reason("storage", "Storage is damaged. Check a verified backup before continuing."),
    "resource_busy": Reason("storage", "File resources are exhausted. Close unused handles and retry.", 503, True),
    "changed": Reason("conflict", "The file or directory changed during the operation. Check it before retrying."),
    "protected": Reason("conflict", "Select an output different from all inputs.", 409, False),
    "link": Reason("permission", "This operation requires a direct path without symbolic links."),
    "non_regular": Reason("configuration", "Select a regular file."),
    "oversize": Reason("configuration", "The input exceeds its byte limit.", 413),
    "complexity": Reason("configuration", "Reduce document nesting or the number of entries.", 413),
    "duplicate": Reason("configuration", "Remove the repeated mapping key."),
    "encoding": Reason("configuration", "Use valid UTF-8 text without unpaired surrogates."),
    "syntax": Reason("configuration", "Check the document syntax and indentation."),
    "unsafe_yaml": Reason("configuration", "Remove explicit tags, anchors, aliases and merge keys."),
    "value": Reason("configuration", "Use a mapping with text keys and supported finite scalar values."),
    "schema": Reason("configuration", "Check the setting names, types and allowed ranges."),
    "training_disabled": Reason("permission", "Training is off. Allow it explicitly before starting a job."),
    "worker_limit": Reason("conflict", "The host limit for SLAI worker processes is reached. Close another one first."),
    "retired_workers": Reason("configuration", "training.workers never had an effect. Remove it, or set training.lanes."),
    "lab_busy": Reason("conflict", "Another job of this project is still running."),
    "proposal": Reason("conflict", "The proposal no longer belongs to this round. Ask for a new one."),
    "not_player": Reason("conflict", "Proposals belong to rounds that a player controls."),
    "lane_limit": Reason("configuration", "The job asks for more parallel lanes than training.lanes allows."),
    "physics_backend": Reason("capability", "This build simulates with mujoco only."),
    "rendering_backend": Reason("capability", "This build draws with opengl only."),
    "overlap": Reason("configuration", "Use separate, non-nested asset, cache and recovery directories."),
    "project_policy": Reason("permission", "Projects may set only units, asset root and simulation step."),
    "size_mismatch": Reason("asset", "The file size differs from the manifest. Check the asset revision."),
    "digest_mismatch": Reason("asset", "File content differs from the trusted manifest."),
    "durability": Reason("storage", "Replacement completed but directory sync failed. Check the destination before retrying."),
    "short_write": Reason("storage", "The complete output could not be staged. Check storage capacity."),
    "run_bodies": Reason("validation", "Give at least one object a rigid body or a collider."),
    "run_clip": Reason("validation", "Activate an animation clip with keys before running this scenario."),
    "run_joints": Reason("validation", "Add a rig with a joint that moves a collider before running this scenario."),
    "run_length": Reason("capability", "Shorten the run or use a larger fixed step."),
    "run_unavailable": Reason("conflict", "The physics run is not ready or has ended. Start a new one."),
    "run_timeout": Reason("timeout", "The physics did not answer in time. Stop the run or simplify the scene."),
    "authored_source": Reason("permission", "SPADRA Modeller owns this model. Make an independent copy before editing it here."),
    "authored_file": Reason("conflict", "This file holds the editable SPADRA model. Save the independent copy under another name.",
                            None, False),
    "body_shape": Reason("validation", "A rigid body needs a collider."),
    "body_mesh": Reason("validation", "The object has no mesh to fit. Set a box or sphere size."),
    "run_still": Reason("validation", "Nothing in this scene can move yet."),
    "body_nested": Reason("validation", "An object carried by a moving body cannot have its own collider."),
    "joint_scale": Reason("validation", "A physical joint cannot be mirrored, sheared or stretched."),
    "joint_range": Reason("validation", "A physical joint needs a range that holds its present value."),
    "joint_empty": Reason("validation", "A joint that carries another joint needs a solid of its own. Add a collider below it."),
    "part_mass": Reason("validation", "A moving solid is heavier than 100 t. Set its mass or lower the density."),
    "scene_native": Reason("validation", "The physics engine cannot build a solid of this scene. Check flat or very small colliders."),
    "scene_parts": Reason("validation", "The scene has solids or joints outside the supported range."),
    "environment_missing": Reason("reference", "The environment of this result is not in the project."),
    "environment_rules": Reason("validation", "The environment does not fit its scene. Check the joints, objects and ranges it names."),
    "environment_joint": Reason("validation", "The environment names a joint that the scene cannot move. Check its limits and colliders."),
    "environment_range": Reason("validation", "The goal range lies outside the limits of its joint."),
    "environment_still": Reason("validation", "The goal or zone object cannot move. Choose one below a joint or with a dynamic body."),
    "environment_still_scene": Reason("validation", "Nothing in this scene can move. Add a joint in Rigging, or a dynamic body in the Inspector."),
    "environment_solid": Reason("validation", "A contact rule names an object without a collider."),
    "environment_thruster": Reason("validation", "A thruster needs a moving solid."),
    "environment_wing": Reason("validation", "A wing needs a box or a convex solid that moves."),
    "environment_move": Reason("validation", "A move needs a clip that moves a joint without a motor."),
    "environment_names": Reason("validation", "Two observations would have the same name. Give the objects different names."),
    "environment_clip": Reason("reference", "The clip of the other joints is no longer in the scene. Choose another one."),
    "environment_clip_length": Reason("capability", "The clip is too long to repeat in a task. Use a shorter one or a lower physics rate."),
    "environment_quota": Reason("capability", "The limit of compiled environments is reached."),
    "environment_size": Reason("capability", "The compiled environment is too large. Use fewer or simpler convex colliders."),
    "environment_targets": Reason("validation", "No target can be reached under these rules. Widen the target box or lower the clear distance."),
    "body_scale": Reason("validation", "A collider cannot be mirrored, sheared or scaled by animation."),
    "joint_keys": Reason("validation", "Keys of this joint lie outside the new limits."),
    "editor_toolkit": Reason("capability", "Install the editor extra: pip install sengine[editor]."),
    "other_environment": Reason("asset", "The policy was made for another version of this environment."),
    "not_repeated": Reason("asset", "This build does not repeat the recorded episodes, so they are not taken as evidence."),
    "same_episodes": Reason("validation", "These runs learned from the same episodes, so they are not independent. Use other seeds."),
    "file_diverged": Reason("conflict", "The file changed outside SEngine since its last checkpoint."),
    "invalid_envelope": Reason("validation", "Invalid engine error envelope."),
})

_OPERATIONS = frozenset({"validate", "read", "write", "parse", "resolve", "runtime"})
_SOURCES = frozenset({"defaults", "lock", "user", "project", "environment", "cli",
                      "template", "manifest", "model", "report"})
_FIELDS = frozenset({"engine", "security", "simulation", "physics", "training", "rendering",
                     "asset_root", "cache_root", "recovery_root", "log_level", "units", "backend",
                     "enabled", "workers", "lanes", "max_workers", "timeout_seconds",
                     "start_seconds", "step_seconds", "schema_version"})
_source = ContextVar("engine_error_source", default=None)


@contextmanager
def diagnostic_source(source: str):
    """Attach an allowlisted input layer without sharing state across tasks."""
    if source not in _SOURCES:
        raise ValueError("Unknown diagnostic source")
    token = _source.set(source)
    try:
        yield
    except EngineError:
        raise
    except (OSError, errors.AppError) as exc:
        raise classify(exc) from exc
    finally:
        _source.reset(token)


@dataclass(frozen=True)
class _Diagnostic:
    code: str
    operation: str
    correlation_id: str
    reason: str | None
    source: str | None
    fields: tuple[str, ...]
    line: int | None
    column: int | None

    def public(self):
        policy = POLICY[self.code]
        cause = REASONS.get(self.reason)
        details = dict(operation=self.operation, correlation_id=self.correlation_id,
                       severity=policy.severity, retryable=policy.retryable)
        if cause:
            details["reason"] = self.reason
            if cause.retryable is not None:
                details["retryable"] = cause.retryable
        if self.source:
            details["source"] = self.source
        if self.fields:
            details["fields"] = list(self.fields)
        if self.line is not None:
            details.update(line=self.line, column=self.column)
        return dict(code=self.code, message=cause.message if cause else policy.message, details=details)


class EngineError(errors.AppError):
    """Only immutable, validated diagnostic data crosses the application boundary."""

    def __init__(self, code, operation="validate", correlation_id=None, *, reason=None,
                 fields=(), location=None, source=None):
        if type(code) is not str or code not in POLICY:
            code = "internal"
        if type(operation) is not str or operation not in _OPERATIONS:
            operation = "runtime"
        if type(reason) is not str or reason not in REASONS or REASONS[reason].code != code:
            reason = None
        if source is None:
            source = _source.get()
        if type(source) is not str or source not in _SOURCES:
            source = None
        try:
            identifier = UUID(str(correlation_id)) if isinstance(correlation_id, (str, UUID)) else uuid4()
        except ValueError:
            identifier = uuid4()
        safe_fields = tuple(sorted({f for f in fields if type(f) is str and f in _FIELDS}))
        line = column = None
        if (isinstance(location, tuple) and len(location) == 2
                and all(type(n) is int and 1 <= n <= 65537 for n in location)):
            line, column = location
        self._diagnostic = _Diagnostic(code, operation, str(identifier), reason, source,
                                       safe_fields, line, column)
        safe = self._diagnostic.public()
        policy = POLICY[code]
        self.code = code
        self.status = (REASONS[reason].status if reason else None) or policy.status
        self.exit_code = policy.exit_code
        self.severity = policy.severity
        self.retryable = safe["details"]["retryable"]
        self.operation = operation
        self.reason = reason
        self.correlation_id = str(identifier)
        super().__init__(safe["message"], details=safe["details"])

    def to_dict(self):
        # AppError's attributes remain mutable for upstream compatibility.
        return self._diagnostic.public()

    def envelope(self):
        return {"schema_version": 1, "ok": False, "error": self.to_dict()}

    @classmethod
    def from_envelope(cls, value):
        """Decode a parsed IPC object. Never trust remote text or retry instructions."""
        try:
            if (type(value) is not dict or type(value["schema_version"]) is not int
                    or value["schema_version"] != 1 or value["ok"] is not False):
                raise ValueError
            body = value["error"]
            details = body["details"]
            fields = details.get("fields", [])
            if (type(body) is not dict or type(details) is not dict or type(fields) is not list
                    or len(fields) > len(_FIELDS) or type(details["retryable"]) is not bool
                    or not isinstance(details["correlation_id"], str)):
                raise ValueError
            decoded = cls(body["code"], details["operation"], details["correlation_id"],
                          reason=details.get("reason"), fields=fields,
                          location=(details.get("line"), details.get("column")),
                          source=details.get("source", ""))
            if decoded.envelope() != value:
                raise ValueError
            return decoded
        except (KeyError, AttributeError, TypeError, ValueError) as exc:
            raise cls("validation", "parse", reason="invalid_envelope") from exc


_OS_REASONS = {
    errno.ENOENT: "missing", errno.ENOTDIR: "not_directory", errno.EROFS: "read_only",
    errno.ELOOP: "link", errno.EMFILE: "resource_busy", errno.ENFILE: "resource_busy",
}
_STATUS_CODES = {400: "validation", 401: "authority", 403: "permission", 404: "project",
                 405: "validation", 409: "conflict", 413: "validation", 503: "dependency"}


def classify(exc, operation="validate", correlation_id=None):
    """Translate a boundary failure once. Preserve the full local cause chain."""
    if isinstance(exc, EngineError):
        return exc
    reason = None
    if isinstance(exc, (CancelledError, AsyncCancelledError, KeyboardInterrupt)):
        code = "cancel"
    elif isinstance(exc, TimeoutError):
        code = "timeout"
    elif isinstance(exc, ConnectionError):
        code = "transport"
    elif isinstance(exc, ImportError):
        code = "dependency"
    elif isinstance(exc, FileExistsError):
        code = "conflict"
    elif isinstance(exc, (OSError, sqlite3.Error)):
        if isinstance(exc, errors.StorageError):
            reason = exc.reason
        elif isinstance(exc, sqlite3.Error):
            reason = errors.classify_sqlite(exc).reason
        else:
            reason = _OS_REASONS.get(exc.errno) or errors.classify_oserror(exc).reason
            if reason == "unexpected" and isinstance(exc, PermissionError):
                reason = "permission_denied"
        code = REASONS[reason].code if reason in REASONS else "storage"
    elif isinstance(exc, errors.AppError):
        code = _STATUS_CODES.get(exc.status, "internal")
    else:
        code = "internal"
    failure = EngineError(code, operation, correlation_id, reason=reason)
    failure.__cause__ = exc
    return failure
