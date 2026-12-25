"""Whole-body 2D pose (133 COCO-WholeBody keypoints) with RTMW via rtmlib."""
import os

import cv2
import numpy as np
import onnxruntime
from rtmlib import Wholebody

# Same values person_lock.person_box already uses to trust a person's keypoints.
MIN_JOINT_CONF = 0.3
MIN_BODY_JOINTS = 4
BATCH_SIZES = (2, 4, 8)
GPU_PROVIDERS = {"CUDAExecutionProvider", "TensorrtExecutionProvider"}


def is_person(scores):
    """Per person: enough confident body joints to be real, not a detector false positive."""
    return (scores[:, :17] >= MIN_JOINT_CONF).sum(axis=1) >= MIN_BODY_JOINTS


def poses_for_boxes(model, frame, boxes, batch=True):
    """(keypoints[N,133,2], scores[N,133]) for the given boxes; N=0 when there are none.

    rtmlib runs one inference per person. The model accepts a batch, so everyone in the
    frame goes through together. rtmlib also poses the whole frame when given no boxes,
    which invents a person, so that case never reaches it.

    On CUDA the batch size changes the raw scores by about 0.002. Where the two best positions
    of a joint are practically tied, that can pick the other one: usually 0.5-1 px apart, rarely
    more. batch=False gives exactly rtmlib's own result, whoever else is in the frame.
    """
    if len(boxes) == 0:
        return np.zeros((0, 133, 2)), np.zeros((0, 133))
    pose = model.pose_model
    if not batch or len(boxes) == 1 or not hasattr(pose, "session"):
        return pose(frame, bboxes=boxes)
    crops, centres, scales = zip(*(pose.preprocess(frame, b) for b in boxes))
    # CUDA tunes itself again for every new batch size, so only a few sizes are used
    size = next((n for n in BATCH_SIZES if n >= len(crops)), len(crops))
    crops = list(crops) + [np.zeros_like(crops[0])] * (size - len(crops))
    batch = np.ascontiguousarray(np.stack(crops).transpose(0, 3, 1, 2), dtype=np.float32)
    simcc_x, simcc_y = pose.session.run(None, {pose.session.get_inputs()[0].name: batch})
    out = [pose.postprocess((simcc_x[i:i + 1], simcc_y[i:i + 1]), centres[i], scales[i])
           for i in range(len(boxes))]
    return np.concatenate([k for k, _ in out]), np.concatenate([s for _, s in out])


def detect_people(model, frame):
    """(keypoints[N,133,2], scores[N,133]) for real people only; N may be 0.

    One inference per person: football and athletics measurements must not depend on batching.
    """
    kpts, scores = poses_for_boxes(model, frame, model.det_model(frame), batch=False)
    keep = is_person(scores)
    return kpts[keep], scores[keep]


def inference_device(model):
    """What the models really run on: 'cuda', 'cpu', or 'unknown' (not an ONNX Runtime model)."""
    sessions = [getattr(getattr(model, part, None), "session", None) for part in ("det_model", "pose_model")]
    if not all(hasattr(s, "get_providers") for s in sessions):
        return "unknown"
    return "cuda" if all(GPU_PROVIDERS & set(s.get_providers()) for s in sessions) else "cpu"


def build_model(device="cuda", mode="lightweight", log=None):
    """Load the detector and pose models and check which device they really use.

    ONNX Runtime falls back to the CPU without failing when CUDA is missing. That is now
    always reported, and is an error when POSTURE_REQUIRE_GPU=1.
    """
    if device == "cuda":
        onnxruntime.preload_dlls()
    # mode: performance | balanced | lightweight (rtmlib presets)
    model = Wholebody(mode=mode, backend="onnxruntime", device=device)
    actual = inference_device(model)
    if device == "cuda" and actual != "cuda":
        message = ("GPU requested but inference is running on the CPU "
                   f"(available providers: {', '.join(onnxruntime.get_available_providers())}). "
                   "See docs/basketball.md, section GPU.")
        if os.environ.get("POSTURE_REQUIRE_GPU") == "1":
            raise RuntimeError(message)
        (log or print)(f"warning: {message}")
    return model


def run_video(path, model):
    """Yield (frame, keypoints[N,133,2], scores[N,133]) per frame."""
    cap = cv2.VideoCapture(path)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        kpts, scores = detect_people(model, frame)
        yield frame, kpts, scores
    cap.release()


if __name__ == "__main__":
    import sys

    m = build_model()
    for i, (_, k, s) in enumerate(run_video(sys.argv[1], m)):
        print(i, k.shape)
