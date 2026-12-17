import shutil
import subprocess
from pathlib import Path

import pytest
import xarray as xr
import xgeo as xg

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")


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


def test_all_frames(t850: xr.DataArray, tmp_path) -> None:
    anim = xg.plot.animate(
        t850, outfile=tmp_path / "t.mp4", dpi=50, parallel=False, display_inline=False
    )
    assert frame_count(anim.outfile) == t850.sizes["time"]


def test_indices(t850: xr.DataArray, tmp_path) -> None:
    anim = xg.plot.animate(
        t850,
        indices=[0, 2],
        outfile=tmp_path / "t.mp4",
        dpi=50,
        parallel=False,
        display_inline=False,
    )
    assert frame_count(anim.outfile) == 2
