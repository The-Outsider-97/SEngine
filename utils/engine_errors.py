"""Public messages are selected by code. Raw exceptions remain local causes."""
from concurrent.futures import CancelledError
from uuid import UUID, uuid4

from applications.tools import errors

# HTTP, process exit, disposition, retryable, safe message
POLICY = {
    "configuration": (400, 2, "recoverable", False, "Check configuration schema, values and paths."),
    "validation": (400, 2, "recoverable", False, "Check command arguments."),
    "project": (404, 4, "recoverable", False, "Check the project directory."),
    "storage": (500, 4, "recoverable", False, "Check storage location and free space."),
    "conflict": (409, 4, "recoverable", True, "Resolve the conflict before retrying."),
    "dependency": (503, 3, "fatal", False, "A required dependency is unavailable."),
    "version": (400, 3, "fatal", False, "Check platform, Python and integration versions."),
    "capability": (501, 3, "fatal", False, "Requested runtime capability is unavailable."),
    "transport": (503, 5, "recoverable", True, "Check the connection."),
    "timeout": (504, 5, "recoverable", True, "Operation timed out."),
    "cancel": (499, 130, "cancelled", False, "Operation cancelled."),
    "authority": (401, 6, "recoverable", False, "Authorization is required."),
    "permission": (403, 6, "recoverable", False, "Access denied."),
    "asset": (422, 2, "recoverable", False, "Invalid asset."),
    "reference": (422, 2, "recoverable", False, "Invalid artifact reference."),
    "native": (500, 70, "fatal", False, "Native runtime failed."),
    "internal": (500, 70, "fatal", False, "Unexpected engine failure."),
}


class EngineError(errors.AppError):
    def __init__(self, code, operation="validate", correlation_id=None):
        self.code = code
        self.status, self.exit_code, severity, retry, message = POLICY[code]
        if operation not in {"validate", "read", "write", "parse", "resolve", "runtime"}:
            operation = "runtime"
        super().__init__(message, details={
            "operation": operation, "correlation_id": str(UUID(str(correlation_id)) if correlation_id else uuid4()),
            "severity": severity, "retryable": retry,
        })

    def envelope(self):
        return {"schema_version": 1, "ok": False, "error": self.to_dict()}


def classify(exc, operation="validate", correlation_id=None):
    if isinstance(exc, EngineError):
        return exc
    if isinstance(exc, (TimeoutError, ConnectionError, CancelledError, KeyboardInterrupt)):
        code = ("timeout" if isinstance(exc, TimeoutError) else
                "transport" if isinstance(exc, ConnectionError) else "cancel")
    elif isinstance(exc, FileExistsError):
        code = "conflict"
    elif isinstance(exc, OSError):
        failure = exc if isinstance(exc, errors.StorageError) else errors.classify_oserror(exc)
        code = {"locked": "conflict", "permission_denied": "permission"}.get(failure.reason, "storage")
    elif isinstance(exc, errors.AppError):
        code = {400: "validation", 401: "authority", 403: "permission", 404: "project",
                405: "validation", 409: "conflict", 413: "validation", 503: "dependency"}.get(exc.status, "internal")
    else:
        code = "internal"
    failure = EngineError(code, operation, correlation_id)
    failure.__cause__ = exc
    return failure
