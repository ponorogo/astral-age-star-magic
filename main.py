"""Astral Age entrypoint (version 2).

The make.fun sandbox runs this file with no network and a short time
budget. The video itself was rendered beforehand by make_video.py
(version 2: layered nebulae, bloom, redesigned traveller and
star-whale) on the entrant's machine; the judged artifact is the
sheet of eight stills, keyframes.jpg, which this entrypoint hands
in unchanged.
"""

import os
import shutil
from pathlib import Path


def entry_destination() -> Path:
    """Where the sandbox expects the judged image to appear."""
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    return Path(output_dir) / "entry.png"


# The make.fun gate refuses an artifact over 1 MiB, so fail loudly
# here, with the reason, instead of handing in a sheet that can
# never be judged.
MAX_SHEET_BYTES = 1_048_576


def checked_sheet(here: Path) -> Path:
    """The judged sheet, verified present and within the size cap."""
    sheet = here / "keyframes.jpg"
    if not sheet.is_file():
        raise SystemExit(f"keyframes.jpg not found next to main.py: {sheet}")
    size = sheet.stat().st_size
    if size == 0:
        raise SystemExit(f"keyframes.jpg is empty: {sheet}")
    if size > MAX_SHEET_BYTES:
        raise SystemExit(
            f"keyframes.jpg is {size} bytes, over the "
            f"{MAX_SHEET_BYTES}-byte gate cap: {sheet}")
    return sheet


def main() -> None:
    here = Path(__file__).resolve().parent
    sheet = checked_sheet(here)
    destination = entry_destination()
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(sheet, destination)
    print(destination)


if __name__ == "__main__":
    main()
