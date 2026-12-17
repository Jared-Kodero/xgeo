"""Run with: python tests/test_animate.py"""

import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")

import xgeo as xg
from era5 import load


def frame_count(path: Path) -> int:
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-count_frames",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=nb_read_frames",
            "-of",
            "csv=p=0",
            str(path),
        ]
    )
    return int(out.decode().strip().rstrip(","))


def main() -> None:
    t850 = load().t.sel(level=850)
    with TemporaryDirectory() as tmp:
        for indices, expected in ((None, t850.sizes["time"]), ([0, 2], 2)):
            anim = xg.plot.animate(
                t850,
                vmin=284,
                vmax=296,
                indices=indices,
                outfile=Path(tmp) / "t.mp4",
                dpi=1200 if indices is None else 300,
                parallel=False,
                display_inline=False,
            )
            assert frame_count(anim.outfile) == expected
            if indices is None:
                shutil.copy(anim.outfile, "t850.mp4")
            print(f"PASS animate indices={indices}")


if __name__ == "__main__":
    main()
