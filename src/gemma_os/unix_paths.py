"""Linux filesystem socket paths for deeply nested SSD workspaces."""
import contextlib
import os

_UNIX_PATH_SAFE_LEN = 100


@contextlib.contextmanager
def _short_unix_socket_addr(full_socket_path: str):
    """Yields an AF_UNIX bind/connect path guaranteed to fit Linux's 108-byte sun_path limit.

    Uses thread-safe /proc/self/fd/<dir_fd>/<basename> indirection when deep SSD
    UUID mount paths exceed 100 bytes—never mutating process-wide cwd.
    """
    abs_path = os.path.abspath(full_socket_path)
    if len(abs_path.encode("utf-8")) <= _UNIX_PATH_SAFE_LEN or not os.path.isdir("/proc/self/fd"):
        yield abs_path
        return
    parent = os.path.dirname(abs_path)
    base = os.path.basename(abs_path)
    os.makedirs(parent, exist_ok=True)
    dir_fd = os.open(parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        yield f"/proc/self/fd/{dir_fd}/{base}"
    finally:
        os.close(dir_fd)
