"""Every operating-system difference for private files, locks and the worker process.

Linux keeps descriptors, uid/mode checks and socket credentials. Windows uses the
equivalent kernel objects: SIDs and DACLs, named objects, duplicated handles and jobs.
"""
from contextlib import contextmanager
import os
from pathlib import Path
import shutil
import signal
import socket
import stat
import struct
import subprocess
import sys
import time

from .engine_errors import EngineError

WINDOWS = os.name == "nt"
WRITE = 0x500D0156  # data, append, attributes, delete, DACL, owner and generic writes

if WINDOWS:
    import ctypes
    from ctypes import wintypes as wt
    import msvcrt

    _kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    _security = ctypes.WinDLL("advapi32", use_last_error=True)
    _iphlp = ctypes.WinDLL("iphlpapi")
    _PTR = ctypes.c_void_p

    def _bind(library, name, result, *arguments):
        function = getattr(library, name)
        function.restype, function.argtypes = result, arguments
        return function

    _close = _bind(_kernel, "CloseHandle", wt.BOOL, wt.HANDLE)
    _free = _bind(_kernel, "LocalFree", _PTR, _PTR)
    _process = _bind(_kernel, "GetCurrentProcess", wt.HANDLE)
    _mutex = _bind(_kernel, "CreateMutexW", wt.HANDLE, _PTR, wt.BOOL, wt.LPCWSTR)
    _create_file = _bind(_kernel, "CreateFileW", wt.HANDLE, wt.LPCWSTR, wt.DWORD, wt.DWORD,
                         _PTR, wt.DWORD, wt.DWORD, wt.HANDLE)
    _duplicate = _bind(_kernel, "DuplicateHandle", wt.BOOL, wt.HANDLE, wt.HANDLE, wt.HANDLE,
                       ctypes.POINTER(wt.HANDLE), wt.DWORD, wt.BOOL, wt.DWORD)
    _create_job = _bind(_kernel, "CreateJobObjectW", wt.HANDLE, _PTR, wt.LPCWSTR)
    _set_job = _bind(_kernel, "SetInformationJobObject", wt.BOOL, wt.HANDLE, ctypes.c_int, _PTR, wt.DWORD)
    _assign_job = _bind(_kernel, "AssignProcessToJobObject", wt.BOOL, wt.HANDLE, wt.HANDLE)
    _open_token = _bind(_security, "OpenProcessToken", wt.BOOL, wt.HANDLE, wt.DWORD, ctypes.POINTER(wt.HANDLE))
    _token = _bind(_security, "GetTokenInformation", wt.BOOL, wt.HANDLE, ctypes.c_int, _PTR,
                   wt.DWORD, ctypes.POINTER(wt.DWORD))
    _sid_text = _bind(_security, "ConvertSidToStringSidW", wt.BOOL, _PTR, ctypes.POINTER(wt.LPWSTR))
    _get_security = _bind(_security, "GetNamedSecurityInfoW", wt.DWORD, wt.LPCWSTR, ctypes.c_int, wt.DWORD,
                          ctypes.POINTER(_PTR), _PTR, ctypes.POINTER(_PTR), _PTR, ctypes.POINTER(_PTR))
    _set_security = _bind(_security, "SetFileSecurityW", wt.BOOL, wt.LPCWSTR, wt.DWORD, _PTR)
    _descriptor = _bind(_security, "ConvertStringSecurityDescriptorToSecurityDescriptorW", wt.BOOL,
                        wt.LPCWSTR, wt.DWORD, ctypes.POINTER(_PTR), _PTR)
    _get_ace = _bind(_security, "GetAce", wt.BOOL, _PTR, wt.DWORD, ctypes.POINTER(_PTR))
    _tcp_table = _bind(_iphlp, "GetExtendedTcpTable", wt.DWORD, _PTR, ctypes.POINTER(wt.DWORD),
                       wt.BOOL, wt.ULONG, ctypes.c_int, wt.ULONG)

    def _check(value):
        if not value:
            raise ctypes.WinError(ctypes.get_last_error())
        return value

    def _sid(pointer):
        text = wt.LPWSTR()
        _check(_sid_text(pointer, ctypes.byref(text)))
        try:
            return text.value
        finally:
            _free(ctypes.cast(text, _PTR))

    def _user():
        token = wt.HANDLE()
        _check(_open_token(_process(), 8, ctypes.byref(token)))
        try:
            size = wt.DWORD()
            _token(token, 1, None, 0, ctypes.byref(size))
            buffer = ctypes.create_string_buffer(size.value)
            _check(_token(token, 1, buffer, size, ctypes.byref(size)))
            return _sid(ctypes.cast(buffer, ctypes.POINTER(_PTR))[0])
        finally:
            _close(token)

    USER = _user()
    # Administrators and SYSTEM can always take ownership, as root can on Linux.
    TRUSTED = {USER, "S-1-5-18", "S-1-5-32-544", "S-1-3-0", "S-1-3-4"}

    def _grants(path):
        """Owner and (sid, access mask) for each allow entry. Unknown entry types fail closed."""
        owner, dacl, descriptor = _PTR(), _PTR(), _PTR()
        code = _get_security(str(path), 1, 5, ctypes.byref(owner), None, ctypes.byref(dacl),
                             None, ctypes.byref(descriptor))
        if code:
            raise ctypes.WinError(code)
        try:
            if not dacl:
                raise EngineError("permission")
            count = ctypes.cast(dacl, ctypes.POINTER(wt.WORD))[2]
            grants = []
            for index in range(count):
                ace = _PTR()
                _check(_get_ace(dacl, index, ctypes.byref(ace)))
                kind = ctypes.cast(ace, ctypes.POINTER(ctypes.c_ubyte))[0]
                if kind == 1:
                    continue
                if kind != 0:
                    raise EngineError("permission")
                mask = ctypes.cast(ace.value + 4, ctypes.POINTER(wt.DWORD))[0]
                grants.append((_sid(ace.value + 8), mask))
            return _sid(owner), grants
        finally:
            _free(descriptor)


def owner() -> str:
    """Stable identity of the operating-system account that runs this process."""
    return "sid:" + USER if WINDOWS else "uid:" + str(os.getuid())


def owned(path: Path, info=None) -> bool:
    if WINDOWS:
        return _grants(path)[0] in (USER, "S-1-5-32-544")
    return (info or path.lstat()).st_uid == os.getuid()


def protected(path: Path, info=None, *, private=True) -> bool:
    """Owned here, and unreadable (or with private=False unwritable) by other accounts."""
    if WINDOWS:
        holder, grants = _grants(path)
        return holder in (USER, "S-1-5-32-544") and not any(
            sid not in TRUSTED and (private or mask & WRITE) for sid, mask in grants)
    info = info or path.lstat()
    return info.st_uid == os.getuid() and not info.st_mode & (0o077 if private else 0o022)


def private_directory(path: Path, *, parents=False, exist_ok=False):
    """Create a directory for this account only. An existing one is never re-permissioned."""
    try:
        path.mkdir(mode=0o700, parents=parents)
    except FileExistsError:
        if not exist_ok or not path.is_dir():
            raise
        return
    if WINDOWS:
        descriptor = _PTR()
        rule = f"D:P(A;OICI;FA;;;{USER})(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)"
        _check(_descriptor(rule, 1, ctypes.byref(descriptor), None))
        try:
            _check(_set_security(str(path), 0x80000004, descriptor))
        finally:
            _free(descriptor)


@contextmanager
def locked_directory(path: Path, *, wait=False):
    """Exclusive across processes and released by the kernel when the holder dies."""
    if not WINDOWS:
        import fcntl

        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
            except BlockingIOError as exc:
                raise EngineError("conflict") from exc
            yield os.fstat(fd)
        finally:
            os.close(fd)
        return
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or getattr(path, "is_junction", path.is_symlink)():
        raise EngineError("permission")
    name = f"Global\\sengine-{info.st_dev:x}-{info.st_ino:x}"
    while True:
        # Existence is the lock, so a second claim conflicts even on the same thread.
        ctypes.set_last_error(0)
        handle = _mutex(None, False, name)
        code = ctypes.get_last_error()
        if handle and code != 183:
            break
        if handle:
            _close(handle)
        elif code != 5:
            raise ctypes.WinError(code)
        if not wait:
            raise EngineError("conflict")
        time.sleep(0.01)
    try:
        yield info
    finally:
        _close(handle)


def settled(action):
    """Outlast a Windows reader or virus scanner that briefly holds the same file."""
    for remaining in range(400, -1, -1):
        try:
            return action()
        except PermissionError:
            if not WINDOWS or not remaining:
                raise
            time.sleep(0.002)


def long_path(path: Path) -> Path:
    """The same absolute path without the 260 character limit that most Windows systems keep."""
    text = str(path)
    if not WINDOWS or text.startswith("\\\\?\\"):
        return path
    return Path("\\\\?\\UNC\\" + text[2:] if text.startswith("\\\\") else "\\\\?\\" + text)


def transfer_file(directory: Path) -> int:
    """Anonymous shared storage. Never has a name that another process can open."""
    if not WINDOWS:
        return os.memfd_create("sengine-asset")
    path = directory / ("transfer-" + os.urandom(16).hex())
    # No sharing, create new, temporary and deleted when the last handle closes.
    handle = _create_file(str(path), 0xC0000000, 0, None, 1, 0x04000100, None)
    if handle in (None, wt.HANDLE(-1).value):
        raise ctypes.WinError(ctypes.get_last_error())
    return msvcrt.open_osfhandle(handle, os.O_RDWR | os.O_BINARY)


def read_at(fd, size, offset):
    if hasattr(os, "pread"):
        return os.pread(fd, size, offset)
    # Requests strictly alternate, so only one process ever moves the shared position.
    os.lseek(fd, offset, os.SEEK_SET)
    chunks = []
    while size:
        chunk = os.read(fd, min(size, 1 << 24))
        if not chunk:
            break
        chunks.append(chunk)
        size -= len(chunk)
    return b"".join(chunks)


def write_at(fd, data, offset):
    if hasattr(os, "pwrite"):
        return os.pwrite(fd, data, offset)
    os.lseek(fd, offset, os.SEEK_SET)
    view = memoryview(data)
    done = 0
    while done < len(view):
        done += os.write(fd, view[done:done + (1 << 24)])
    return done


def worker_environment(state: Path) -> dict:
    """The only variables that a worker inherits."""
    if not WINDOWS:
        return {"PATH": os.defpath, "HOME": str(state)}
    system = os.environ["SYSTEMROOT"]
    path = [str(Path(system, "System32")), system]
    git = shutil.which("git")
    if git:
        path.append(str(Path(git).parent))
    temporary = state / "tmp"
    private_directory(temporary, exist_ok=True)
    return {"SYSTEMROOT": system, "SYSTEMDRIVE": os.environ.get("SYSTEMDRIVE", system[:2]),
            "PATH": os.pathsep.join(path), "PATHEXT": ".COM;.EXE",
            "HOME": str(state), "USERPROFILE": str(state), "LOCALAPPDATA": str(state),
            "APPDATA": str(state), "TEMP": str(temporary), "TMP": str(temporary)}


def _base_interpreter(python: Path) -> str:
    """A Windows venv executable only relaunches this one, which would hide the real PID."""
    try:
        lines = (python.parent.parent / "pyvenv.cfg").read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return str(python)
    values = {key.strip().lower(): value.strip() for key, _, value in (line.partition("=") for line in lines)}
    base = Path(values.get("executable") or Path(values.get("home", ""), python.name))
    if not base.is_absolute() or not base.is_file():
        raise EngineError("dependency")
    return str(base)


# No user packages, no environment options, no bytecode. SLAI prints characters that Windows code pages lack,
# and isolated mode ignores PYTHONUTF8, so the encoding is fixed here.
ISOLATED = ("-I", "-B", "-X", "utf8")


class Child:
    """One worker process that cannot outlive this handle."""

    def __init__(self, python: Path, module: str, arguments, *, cwd, env, transfer):
        self.job = None
        channel, child = socket.socketpair()
        try:
            with child:
                if WINDOWS:
                    self._windows(python, module, arguments, cwd, env, transfer, child)
                else:
                    self.process = subprocess.Popen(
                        [str(python), *ISOLATED, "-m", module, str(child.fileno()), str(transfer), *arguments],
                        cwd=cwd, env=env, pass_fds=(child.fileno(), transfer), start_new_session=True,
                        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except BaseException:
            channel.close()
            raise
        self.channel = channel

    def _windows(self, python, module, arguments, cwd, env, transfer, child):
        class Basic(ctypes.Structure):
            _fields_ = [("process_time", ctypes.c_int64), ("job_time", ctypes.c_int64), ("flags", wt.DWORD),
                        ("minimum", ctypes.c_size_t), ("maximum", ctypes.c_size_t), ("active", wt.DWORD),
                        ("affinity", ctypes.c_size_t), ("priority", wt.DWORD), ("scheduling", wt.DWORD)]

        class Extended(ctypes.Structure):
            _fields_ = [("basic", Basic), ("io", ctypes.c_uint64 * 6), ("memory", ctypes.c_size_t * 4)]

        self.job = _check(_create_job(None, None))
        self.process = None
        try:
            limits = Extended()
            limits.basic.flags = 0x2000  # kill on close
            _check(_set_job(self.job, 9, ctypes.byref(limits), ctypes.sizeof(limits)))
            self.process = subprocess.Popen(
                [_base_interpreter(python), *ISOLATED, "-m", module, "-", "-", *arguments],
                cwd=cwd, env=dict(env, __PYVENV_LAUNCHER__=str(python)), creationflags=subprocess.CREATE_NO_WINDOW,
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            # The worker blocks on stdin, so it joins the job before it runs any request.
            _check(_assign_job(self.job, int(self.process._handle)))
            remote = wt.HANDLE()
            _check(_duplicate(_process(), msvcrt.get_osfhandle(transfer), int(self.process._handle),
                              ctypes.byref(remote), 0, False, 2))
            shared = child.share(self.process.pid)
            with self.process.stdin as pipe:
                pipe.write(struct.pack("<QI", remote.value, len(shared)) + shared)
        except BaseException:
            self.kill()
            raise

    def kill(self):
        if self.process is not None and self.process.poll() is None:
            if WINDOWS:
                self.process.kill()
            else:
                try:
                    os.killpg(self.process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        if self.job:
            job, self.job = self.job, None
            _close(job)
        if self.process is not None:
            if self.process.stdin:
                try:
                    self.process.stdin.close()
                except OSError:
                    pass
            self.process.wait(timeout=2)


def adopt(channel: str, transfer: str):
    """Worker side of Child. Returns the connection and the shared storage descriptor."""
    if not WINDOWS:
        os.umask(0o077)
        os.set_inheritable(int(transfer), False)
        return socket.socket(fileno=int(channel)), int(transfer)
    pipe = sys.stdin.buffer
    handle, size = struct.unpack("<QI", pipe.read(12))
    if not 0 < size <= 4096:
        raise EngineError("transport")
    connection = socket.fromshare(pipe.read(size))
    return connection, msvcrt.open_osfhandle(handle, os.O_RDWR | os.O_BINARY)


def _loopback_owner(local, remote):
    """PID that owns the endpoint bound to local and connected to remote."""
    size = wt.DWORD()
    for _ in range(8):
        buffer = ctypes.create_string_buffer(max(4, size.value))
        code = _tcp_table(buffer, ctypes.byref(size), False, socket.AF_INET, 5, 0)
        if code == 0:
            break
        if code != 122:
            raise ctypes.WinError(code)
    else:
        raise EngineError("authority")
    count = struct.unpack_from("<I", buffer)[0]
    wanted = tuple(socket.inet_aton(host) + struct.pack("!H", port) for host, port in (local, remote))
    owners = {row[5] for row in struct.iter_unpack("<I4s4s4s4sI", buffer.raw[4:4 + count * 24])
              if (row[1] + row[2][:2], row[3] + row[4][:2]) == wanted}
    return owners.pop() if len(owners) == 1 else None


def peer_is_parent(sock) -> bool:
    """True only for the private pair created by the process that started this one."""
    if not WINDOWS:
        if not hasattr(socket, "SO_PEERCRED") or sock.family != socket.AF_UNIX:
            return False
        pid, uid, gid = struct.unpack("3i", sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
        return pid == os.getppid() and uid == os.getuid() and gid == os.getgid()
    if sock.family != socket.AF_INET:
        return False
    here, there = sock.getsockname(), sock.getpeername()
    return (here[0] == there[0] == "127.0.0.1"
            and _loopback_owner(there, here) == os.getppid())
