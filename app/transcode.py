"""Re-encode OpenCV's mp4v (MPEG-4 Part 2) output to H.264, which browsers can play.

OpenCV's 'mp4v' writer produces a file Chrome/Edge cannot decode, so the in-app player
shows a blank video. imageio-ffmpeg bundles an ffmpeg build with libx264.
"""
import os
import subprocess
from pathlib import Path

import imageio_ffmpeg


def to_h264(src):
    src = Path(src)
    tmp = src.with_suffix(".h264.tmp.mp4")
    cmd = [
        imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(src), "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp),
    ]
    subprocess.run(cmd, check=True)
    os.replace(tmp, src)
    return src


if __name__ == "__main__":
    import sys

    for p in sys.argv[1:]:
        to_h264(p)
        print("converted", p)
