"""Run a tool on another montage than the film's own: `with_montage MODULE TOOL [arguments]`.

    atelier tool with_montage voyage verify

Same as `atelier --montage voyage verify`. Without it the tools read the default montage
(`story.py`), so sometimes the wrong film, without saying so.
"""

import importlib
import os
import runpy
import sys

if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    os.environ["ATELIER_MONTAGE"] = sys.argv[1]
    from atelier import compat, project  # noqa: F401

    sys.modules["story"] = sys.modules["histoire"] = importlib.import_module(sys.argv[1])
    tool = sys.argv[2]
    sys.argv = [tool] + sys.argv[3:]
    runpy.run_module(compat.full_name(tool), run_name="__main__", alter_sys=True)
