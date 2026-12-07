"""Exclusive locks on dedicated local files shared by cooperating writers."""
from contextlib import contextmanager
import errno
import sys
import time


@contextmanager
def exclusive_lock(stream):
    """Wait for exclusive ownership until the context ends; the caller owns the stream."""
    fd = stream.fileno()
    if sys.platform == "win32":
        import msvcrt

        # Windows locks a byte range starting at the current offset. A range
        # beyond EOF is valid, so the lock file may remain empty.
        stream.seek(0)
        while True:
            try:
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                break
            except OSError as exc:
                if exc.errno != errno.EACCES:
                    raise
                time.sleep(0.05)
        try:
            yield
        finally:
            stream.seek(0)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
