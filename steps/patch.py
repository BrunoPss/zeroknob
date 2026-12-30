"""Step 1: build the study patch (assets/patch.fxp) from synth.PATCH_SETTINGS.

The patch is an input of the study, so commit it after building.
"""

import os

from zeroknob.config import ROOT, load_config
from zeroknob.synth import build_patch


def main() -> None:
    path = ROOT / load_config()["render"]["patch"]
    path.parent.mkdir(parents=True, exist_ok=True)
    build_patch(path)
    print(f"wrote {path.relative_to(ROOT)}", flush=True)
    # After savePatch, surgepy's patch-database thread prints a harmless stack trace when Python
    # shuts down normally; leaving immediately skips that shutdown.
    os._exit(0)


if __name__ == "__main__":
    main()
