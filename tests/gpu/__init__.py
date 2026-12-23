"""CUDA integration tests."""
import subprocess
import sys
from functools import wraps


def isolated_profile(test):
    """Keep Windows Kineto sessions independent of earlier compiler tests."""
    if test.__module__ == "__main__":
        return test

    @wraps(test)
    def run(self):
        module = "tests.gpu." + test.__module__.split(".")[-1]
        subprocess.run([sys.executable, "-m", module, test.__qualname__], check=True)

    return run
