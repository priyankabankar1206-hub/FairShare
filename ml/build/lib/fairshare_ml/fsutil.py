"""Small file-system helpers that behave the same on Windows, Linux and macOS."""
import os
import shutil
import stat


def _retry_writable(function, path, *_):
    """Error handler: git marks its pack files read-only, which Windows will not delete; make writable and retry."""
    try:
        os.chmod(path, stat.S_IWRITE)
        function(path)
    except OSError:
        pass  # still locked (for example by a virus scanner): leave it, the caller does not depend on it


def remove_tree(path) -> None:
    """
    Delete a folder and everything in it, including git repositories on Windows. Best effort: files that
    stay locked are left behind instead of raising. A folder that does not exist is fine.
    """
    try:
        shutil.rmtree(path, onexc=_retry_writable)          # Python 3.12 and newer
    except TypeError:
        shutil.rmtree(path, onerror=_retry_writable)        # older Pythons
    except FileNotFoundError:
        pass
