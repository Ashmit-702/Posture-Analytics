"""Video input decoded ahead in a thread, and H.264 output written directly (one encode)."""
import queue
import subprocess
import threading

import cv2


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
