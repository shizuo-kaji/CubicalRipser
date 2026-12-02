import glob
import subprocess
import sys

import pytest


@pytest.fixture(scope="session", autouse=True)
def build_python_modules():
    # Older builds made a second extension module, which Python would import
    # in place of cripser/tcripser.py.
    stale = glob.glob("cripser/tcripser*.so") + glob.glob("cripser/tcripser*.pyd")
    if stale:
        pytest.exit(f"Delete {', '.join(stale)}, left by an older build.", returncode=1)
    built = glob.glob("cripser/_cripser*.so") or glob.glob("cripser/_cripser*.pyd")
    if not built:
        subprocess.run([sys.executable, 'setup.py', 'build_ext', '--inplace'], check=True)
