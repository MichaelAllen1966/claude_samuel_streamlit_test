"""Import heavy libraries once per server process, before any page runs.

Streamlit runs each session's script in its own thread. On a cold start,
two threads can import scipy at the same time; scipy loads its submodules
lazily (stats -> spatial -> linalg), so each thread can end up holding one
submodule's import lock while waiting for the other's, and Python raises
_frozen_importlib._DeadlockError.

This module is imported from app.py. Python imports a module only once and
holds a single lock on it while doing so, so a second thread waits here for
the first to finish rather than racing it through scipy's submodules. By the
time a page runs `from scipy import stats`, it is already in sys.modules.
"""

import numpy  # noqa: F401
import pandas  # noqa: F401
import scipy.linalg  # noqa: F401
import scipy.spatial  # noqa: F401
import scipy.stats  # noqa: F401
import xgboost  # noqa: F401
import altair  # noqa: F401
import pydeck  # noqa: F401
