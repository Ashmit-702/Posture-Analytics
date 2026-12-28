"""Video input decoded ahead in a thread, and H.264 output written directly (one encode)."""
import queue
import subprocess
import threading
from pathlib import Path

import cv2
import numpy as np


FPS_TOLERANCE = 0.1
MAX_DRIFT_S = 0.15          # frame times may differ this much from "frame number / frame rate"
MAX_RESAMPLE_FPS = 60.0


def frame_rate(header, times_ms):
    """Frames per second from the file header, checked against the frame timestamps.

    Some files (often WebM) declare 1000 or 30000 fps, or a plausible but wrong number.
    Every time rule depends on this value, so the timestamps win when they disagree.
    """
    measured = None
    if len(times_ms) >= 10 and times_ms[-1] > times_ms[0]:
        measured = 1000.0 * (len(times_ms) - 1) / (times_ms[-1] - times_ms[0])
        measured = measured if 1 <= measured <= 480 else None
    usable = 1 <= header <= 480
    if measured and (not usable or abs(header - measured) / measured > FPS_TOLERANCE):
        return float(measured)
    return float(header) if usable else 30.0


def frame_times(path):
    """(header fps, [timestamp in ms of every frame])."""
    cap = cv2.VideoCapture(str(path))
    try:
        header, times = cap.get(cv2.CAP_PROP_FPS), []
        while cap.grab():
            times.append(cap.get(cv2.CAP_PROP_POS_MSEC))
    finally:
        cap.release()
    return header, times


def video_fps(path):
    return frame_rate(*frame_times(path))


def variable_rate(times_ms):
    """The constant rate to resample to when the frame times are uneven, else None.

    Every speed and event time assumes evenly spaced frames. Phone and screen recordings can
    slow down part way, which shifts events by a second or more.
    """
    t = np.asarray(times_ms, float) / 1000.0
    if len(t) < 10:
        return None
    gaps = np.diff(t)
    if not t[-1] > t[0] or (gaps <= 0).mean() > 0.02:       # unusable timestamps: leave the file alone
        return None
    even = np.linspace(t[0], t[-1], len(t))
    if np.abs(t - even).max() <= MAX_DRIFT_S:
        return None
    return float(min(MAX_RESAMPLE_FPS, 1.0 / np.percentile(gaps[gaps > 0], 10)))


def constant_rate(src, folder):
    """A constant-frame-rate copy of src in folder when src needs one, else None."""
    rate = variable_rate(frame_times(src)[1])
    if rate is None:
        return None
    try:
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError):
        return None
    out = Path(folder) / "constant_rate.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", str(src), "-an",
                           "-vf", f"fps={rate:.6f},pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264",
                           "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", str(out)],
                          capture_output=True)
    return out if done.returncode == 0 and out.is_file() else None


def read_frames(path, ahead=8):
    """Yield the frames of a video. Decoding runs in a thread while the caller works."""
    q, stop = queue.Queue(ahead), threading.Event()

    def put(item):
        while not stop.is_set():
            try:
                q.put(item, timeout=0.2)
                return
            except queue.Full:
                pass

    def decode():
        cap = cv2.VideoCapture(str(path))
        try:
            while not stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    break
                put(frame)
        except Exception as e:      # raise it in the caller, never end the video silently
            put(e)
        finally:
            cap.release()
            put(None)

    thread = threading.Thread(target=decode, daemon=True)
    thread.start()
    try:
        while (item := q.get()) is not None:
            if isinstance(item, Exception):
                raise item
            yield item
    finally:
        stop.set()
        thread.join(5)


class VideoOut:
    """H.264 through imageio-ffmpeg; falls back to OpenCV's mp4v. `codec` says which was used."""

    def __init__(self, path, width, height, fps):
        self.proc = self.cv = None
        try:
            import imageio_ffmpeg
            self.proc = subprocess.Popen(
                [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
                 "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", f"{fps:.6f}", "-i", "-",
                 "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                 "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)],
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            self.codec = "h264"
        except (ImportError, OSError, RuntimeError):
            self.cv = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
            self.codec = "mp4v"

    def write(self, frame):
        if self.proc:
            self.proc.stdin.write(frame.tobytes())
        else:
            self.cv.write(frame)

    def close(self):
        if self.proc:
            self.proc.stdin.close()
            if self.proc.wait() != 0:
                raise RuntimeError("ffmpeg could not write the annotated video")
        else:
            self.cv.release()
