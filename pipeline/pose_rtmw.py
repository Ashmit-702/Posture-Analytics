"""Whole-body 2D pose (133 COCO-WholeBody keypoints) with RTMW via rtmlib."""
import cv2
import onnxruntime
from rtmlib import Wholebody


def build_model(device="cuda", mode="lightweight"):
    # Without this, ORT silently falls back to CPU when CUDA/cuDNN DLLs aren't on PATH.
    if device == "cuda":
        onnxruntime.preload_dlls()
    # mode: performance | balanced | lightweight (rtmlib presets)
    return Wholebody(mode=mode, backend="onnxruntime", device=device)


def run_video(path, model):
    """Yield (frame, keypoints[N,133,2], scores[N,133]) per frame."""
    cap = cv2.VideoCapture(path)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        kpts, scores = model(frame)
        yield frame, kpts, scores
    cap.release()


if __name__ == "__main__":
    import sys

    m = build_model()
    for i, (_, k, s) in enumerate(run_video(sys.argv[1], m)):
        print(i, k.shape)
