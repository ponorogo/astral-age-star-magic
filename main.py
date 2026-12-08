"""Astral Age entrypoint.

The make.fun sandbox runs this file with no network and a short time
budget. The video itself was rendered beforehand by make_video.py on
the entrant's machine; the judged artifact is the sheet of eight
stills, keyframes.jpg, which this entrypoint hands in unchanged.
"""

import os
import shutil
from pathlib import Path


def entry_destination() -> Path:
    """Where the sandbox expects the judged image to appear."""
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    return Path(output_dir) / "entry.png"


def main() -> None:
    here = Path(__file__).resolve().parent
    sheet = here / "keyframes.jpg"
    destination = entry_destination()
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(sheet, destination)
    print(destination)


if __name__ == "__main__":
    main()
