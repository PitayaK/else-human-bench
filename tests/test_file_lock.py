import errno
import multiprocessing
from pathlib import Path
import sys
from tempfile import TemporaryDirectory, TemporaryFile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from pipeline.file_lock import exclusive_lock


def _acquire(path, ready, acquired):
    with Path(path).open("ab") as stream:
        ready.set()
        with exclusive_lock(stream):
            acquired.set()


class FileLockTests(unittest.TestCase):
    def test_competing_process_waits_and_enters_after_an_exception(self):
        context = multiprocessing.get_context("spawn")
        ready, acquired = context.Event(), context.Event()
        with TemporaryDirectory() as folder:
            path = Path(folder) / "lock"
            worker = context.Process(target=_acquire, args=(path, ready, acquired))
            try:
                with path.open("ab") as stream, self.assertRaisesRegex(RuntimeError, "release"):
                    with exclusive_lock(stream):
                        worker.start()
                        self.assertTrue(ready.wait(10))
                        self.assertFalse(acquired.wait(0.15))
                        raise RuntimeError("release")
                self.assertTrue(acquired.wait(10))
                worker.join(10)
                self.assertEqual(worker.exitcode, 0)
            finally:
                if worker.is_alive():
                    worker.terminate()
                    worker.join()

    def test_windows_contention_and_release_always_use_first_byte(self):
        with TemporaryFile("w+b") as stream:
            calls = []
            def locking(fd, mode, size):
                calls.append((mode, size, stream.tell()))
                if len(calls) == 1:
                    raise OSError(errno.EACCES, "lock is held")
            crt = SimpleNamespace(locking=locking, LK_NBLCK=2, LK_UNLCK=0)
            stream.write(b"already present")
            with patch.dict(sys.modules, msvcrt=crt), patch.object(sys, "platform", "win32"), \
                    patch("pipeline.file_lock.time.sleep") as sleep:
                with exclusive_lock(stream):
                    stream.seek(4)
                sleep.assert_called_once()
            self.assertEqual(calls, [(2, 1, 0), (2, 1, 0), (0, 1, 0)])

    def test_windows_noncontention_error_propagates_before_entering(self):
        crt = SimpleNamespace(locking=Mock(side_effect=OSError(errno.EBADF, "invalid fd")),
                              LK_NBLCK=2, LK_UNLCK=0)
        with TemporaryFile("w+b") as stream, patch.dict(sys.modules, msvcrt=crt), \
                patch.object(sys, "platform", "win32"), self.assertRaises(OSError) as error:
            with exclusive_lock(stream):
                self.fail("entered without owning the lock")
        self.assertEqual(error.exception.errno, errno.EBADF)
        self.assertEqual(crt.locking.call_count, 1)
