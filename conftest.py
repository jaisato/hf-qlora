"""Makes the project importable from the test suite.

The tests import `src.data_utils`, which only resolves when the repository root
is on sys.path. `python -m pytest` puts the working directory there implicitly,
so the suite passes locally, but the `pytest` console script - what CI runs -
does not, and collection fails with "No module named 'src'".

pytest loads the root conftest.py before collecting anything, so adding the path
here fixes both invocations without making the tests depend on how they were
started.
"""

import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))

if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
