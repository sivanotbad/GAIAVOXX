"""Object detection pipeline with explicit 3-tier fallback and upload validation.

Fallback chain (always reported transparently to the UI):
1. YOLOv8n ONNX via onnxruntime + OpenCV NMS (downloaded to temp cache on demand,
   never committed to repository) targeting flood-relevant COCO classes:
   person, car, motorcycle, bus, truck, boat.
2. OpenCV built-in HOG person detector (`cv2.HOGDescriptor_getDefaultPeopleDetector`).
3. Clearly labelled SIMULATED sample detections (only used for the built-in sample
   image when neither ONNX nor HOG yields detections).
"""

from __future__ import annotations

import io
import os
import tempfile
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps, UnidentifiedImageError

MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
ALLOWED_FORMATS = {"JPEG", "PNG"}
MAX_IMAGE_PIXELS = 25_000_000

# Verified reachable YOLOv8n ONNX model URL (~12.7 MB, cached in OS temp dir)
YOLO_ONNX_URL = "https://huggingface.co/s1777/yolo-v8n-onnx/resolve/main/yolov8n.onnx"

# Relevant COCO classes for disaster assessment
TARGET_COCO_CLASSES: dict[int, str] = {
    0: "person",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
    8: "boat",
}

# Colour-blind-safe RGB annotation palette per class
CLASS_COLORS_RGB: dict[str, tuple[int, int, int]] = {
    "person": (155, 34, 38),       # Deep crimson
    "boat": (14, 116, 144),        # Slate teal
    "car": (180, 83, 9),           # Earthy amber
    "truck": (63, 98, 18),         # Dark olive
    "bus": (109, 40, 217),         # Muted violet
    "motorcycle": (71, 85, 105),   # Slate
}


class UploadValidationError(ValueError):
    """Raised when an uploaded image fails security or format validation."""


@dataclass(frozen=True)
class DetectionResult:
    """Complete output of running the detection fallback chain on one image."""

    detections: list[dict[str, Any]]
    annotated_rgb: np.ndarray
    model_id: str
    fallback_tier: str  # "yolo_onnx" | "opencv_hog" | "simulated_sample"
    data_provenance: str  # "real" | "simulated"
    status_note: str


def validate_uploaded_image(
    file_bytes: bytes,
    filename: str,
    max_bytes: int = MAX_UPLOAD_BYTES,
) -> np.ndarray:
    """Validate uploaded file extension, byte size, and decode safely to RGB numpy array.

    Never writes uploaded bytes to persistent storage.
    """
    if not filename:
        raise UploadValidationError("Missing filename.")
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise UploadValidationError(
            f"Unsupported file extension '{ext}'. Allowed: .jpg, .jpeg, .png."
        )
    if not file_bytes:
        raise UploadValidationError("Uploaded file is empty.")
    if len(file_bytes) > max_bytes:
        raise UploadValidationError(
            f"File exceeds {max_bytes // (1024 * 1024)} MB limit "
            f"({len(file_bytes) / (1024 * 1024):.1f} MB received)."
        )

    Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
    try:
        with Image.open(io.BytesIO(file_bytes)) as img:
            if img.format not in ALLOWED_FORMATS:
                raise UploadValidationError(
                    f"Unsupported image format '{img.format}'. Only JPEG and PNG are accepted."
                )
            img.verify()
        with Image.open(io.BytesIO(file_bytes)) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
            arr = np.asarray(img, dtype=np.uint8)
    except UploadValidationError:
        raise
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, ValueError) as exc:
        raise UploadValidationError(f"Could not decode image safely: {exc}") from exc

    if arr.ndim != 3 or arr.shape[2] != 3 or arr.shape[0] < 16 or arr.shape[1] < 16:
        raise UploadValidationError("Decoded image dimensions are invalid or too small.")
    return arr


def resize_for_inference(image_rgb: np.ndarray, max_dim: int = 960) -> np.ndarray:
    """Downscale large frames to stay within Streamlit Cloud memory/CPU budgets."""
    h, w = image_rgb.shape[:2]
    scale = min(1.0, max_dim / float(max(h, w)))
    if scale >= 1.0:
        return image_rgb
    return cv2.resize(
        image_rgb,
        (max(1, int(w * scale)), max(1, int(h * scale))),
        interpolation=cv2.INTER_AREA,
    )


def get_cached_yolo_session(
    model_url: str = YOLO_ONNX_URL,
    timeout_s: float = 12.0,
) -> tuple[ort.InferenceSession | None, str]:
    """Download YOLOv8n ONNX to OS temp directory if needed and create CPU ONNX session."""
    cache_dir = Path(tempfile.gettempdir()) / "gaiavox_models"
    cache_dir.mkdir(parents=True, exist_ok=True)
    model_path = cache_dir / "yolov8n.onnx"

    if not model_path.exists() or model_path.stat().st_size < 1_000_000:
        tmp_path = cache_dir / "yolov8n.onnx.part"
        try:
            req = urllib.request.Request(
                model_url,
                headers={"User-Agent": "GAIAVOX-DisasterDashboard/1.0"},
            )
            with urllib.request.urlopen(req, timeout=timeout_s) as resp, open(tmp_path, "wb") as out:
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    out.write(chunk)
            os.replace(tmp_path, model_path)
        except (OSError, urllib.error.URLError, ValueError) as exc:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            return None, f"YOLO ONNX download unavailable ({exc})"

    try:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        session = ort.InferenceSession(
            str(model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        return session, "Loaded YOLOv8n ONNX (CPUExecutionProvider)"
    except (OSError, RuntimeError, ValueError) as exc:
        return None, f"YOLO ONNX initialisation failed ({exc})"


def _letterbox(image_rgb: np.ndarray, target: int = 640) -> tuple[np.ndarray, float, int, int]:
    """Resize with aspect ratio preserved and pad to square `target x target`."""
    h, w = image_rgb.shape[:2]
    scale = min(target / float(w), target / float(h))
    nw, nh = round(w * scale), round(h * scale)
    resized = cv2.resize(image_rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    pad_w = (target - nw) // 2
    pad_h = (target - nh) // 2
    canvas = np.full((target, target, 3), 114, dtype=np.uint8)
    canvas[pad_h : pad_h + nh, pad_w : pad_w + nw] = resized
    return canvas, scale, pad_w, pad_h


def run_yolo_onnx(
    image_rgb: np.ndarray,
    session: ort.InferenceSession,
    conf_threshold: float = 0.28,
    iou_threshold: float = 0.45,
) -> list[dict[str, Any]]:
    """Run YOLOv8n ONNX inference and apply OpenCV NMS on disaster-relevant classes."""
    img_h, img_w = image_rgb.shape[:2]
    input_meta = session.get_inputs()[0]
    input_size = int(input_meta.shape[2]) if isinstance(input_meta.shape[2], int) else 640

    padded, scale, pad_w, pad_h = _letterbox(image_rgb, target=input_size)
    blob = padded.astype(np.float32) / 255.0
    blob = np.transpose(blob, (2, 0, 1))[np.newaxis, ...]

    outputs = session.run(None, {input_meta.name: blob})
    preds = np.squeeze(outputs[0])
    # Handle [84, 8400] vs [8400, 84]
    if preds.ndim == 2 and preds.shape[0] < preds.shape[1]:
        preds = preds.T

    boxes_xywh: list[list[int]] = []
    scores: list[float] = []
    class_ids: list[int] = []

    for row in preds:
        class_scores = row[4:]
        cls_id = int(np.argmax(class_scores))
        if cls_id not in TARGET_COCO_CLASSES:
            continue
        conf = float(class_scores[cls_id])
        if conf < conf_threshold:
            continue

        cx, cy, bw, bh = row[:4]
        x1 = (cx - bw / 2.0 - pad_w) / scale
        y1 = (cy - bh / 2.0 - pad_h) / scale
        w_box = bw / scale
        h_box = bh / scale

        x1_i = max(0, min(img_w - 1, round(x1)))
        y1_i = max(0, min(img_h - 1, round(y1)))
        w_i = max(1, min(img_w - x1_i, round(w_box)))
        h_i = max(1, min(img_h - y1_i, round(h_box)))

        boxes_xywh.append([x1_i, y1_i, w_i, h_i])
        scores.append(conf)
        class_ids.append(cls_id)

    if not boxes_xywh:
        return []

    indices = cv2.dnn.NMSBoxes(boxes_xywh, scores, conf_threshold, iou_threshold)
    detections: list[dict[str, Any]] = []
    for idx in np.array(indices).flatten():
        x, y, w_box, h_box = boxes_xywh[int(idx)]
        cls_name = TARGET_COCO_CLASSES[class_ids[int(idx)]]
        detections.append(
            {
                "class": cls_name,
                "confidence": round(float(scores[int(idx)]), 3),
                "bbox": [x, y, x + w_box, y + h_box],
            }
        )
    return detections


def run_hog_person_detector(
    image_rgb: np.ndarray,
    conf_threshold: float = 0.25,
) -> list[dict[str, Any]]:
    """Run OpenCV built-in HOG person detector as CPU-only fallback."""
    h, w = image_rgb.shape[:2]
    if h < 128 or w < 64 or not hasattr(cv2, "HOGDescriptor"):
        return []

    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    rects, weights = hog.detectMultiScale(
        bgr,
        winStride=(8, 8),
        padding=(8, 8),
        scale=1.05,
    )
    if len(rects) == 0:
        return []

    boxes_xywh = [[int(x), int(y), int(bw), int(bh)] for (x, y, bw, bh) in rects]
    # Normalise SVM margin weights into [0, 1] heuristic confidence
    confs = [min(0.99, max(0.05, float(w_val) / 2.2)) for w_val in np.array(weights).flatten()]

    indices = cv2.dnn.NMSBoxes(boxes_xywh, confs, conf_threshold, 0.45)
    detections: list[dict[str, Any]] = []
    for idx in np.array(indices).flatten():
        x, y, bw, bh = boxes_xywh[int(idx)]
        detections.append(
            {
                "class": "person",
                "confidence": round(float(confs[int(idx)]), 3),
                "bbox": [x, y, min(w - 1, x + bw), min(h - 1, y + bh)],
            }
        )
    return detections


def get_simulated_sample_detections(image_width: int, image_height: int) -> list[dict[str, Any]]:
    """Return clearly labelled SIMULATED detections aligned to the built-in sample frame."""
    templates = [
        ("person", 0.89, (0.16, 0.20, 0.22, 0.34)),
        ("person", 0.84, (0.23, 0.22, 0.29, 0.36)),
        ("boat", 0.91, (0.48, 0.22, 0.62, 0.33)),
        ("person", 0.79, (0.53, 0.20, 0.58, 0.31)),
        ("car", 0.86, (0.18, 0.50, 0.32, 0.62)),
        ("truck", 0.82, (0.64, 0.47, 0.82, 0.61)),
        ("person", 0.77, (0.72, 0.74, 0.78, 0.88)),
        ("motorcycle", 0.74, (0.58, 0.76, 0.67, 0.87)),
    ]
    detections: list[dict[str, Any]] = []
    for cls_name, conf, (x1n, y1n, x2n, y2n) in templates:
        detections.append(
            {
                "class": cls_name,
                "confidence": conf,
                "bbox": [
                    int(x1n * image_width),
                    int(y1n * image_height),
                    int(x2n * image_width),
                    int(y2n * image_height),
                ],
            }
        )
    return detections


def draw_detections(
    image_rgb: np.ndarray,
    detections: list[dict[str, Any]],
    is_simulated: bool = False,
) -> np.ndarray:
    """Draw accessible bounding boxes and readable labels on an RGB image copy."""
    canvas = image_rgb.copy()
    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det["bbox"]]
        cls_name = str(det["class"])
        conf = float(det["confidence"])
        color = CLASS_COLORS_RGB.get(cls_name, (30, 41, 59))

        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        tag = f"{cls_name} {conf:.2f}" + (" [SIM]" if is_simulated else "")
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        y_text = max(th + 6, y1)
        cv2.rectangle(canvas, (x1, y_text - th - 6), (x1 + tw + 8, y_text), color, -1)
        cv2.putText(
            canvas,
            tag,
            (x1 + 4, y_text - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return canvas


def run_detection_pipeline(
    image_rgb: np.ndarray,
    yolo_session: ort.InferenceSession | None,
    yolo_status: str,
    conf_threshold: float = 0.28,
    is_sample_image: bool = False,
    force_simulated_fallback: bool = False,
) -> DetectionResult:
    """Execute the 3-tier fallback detection chain and report the active path."""
    resized = resize_for_inference(image_rgb, max_dim=960)
    h, w = resized.shape[:2]

    if not force_simulated_fallback and yolo_session is not None:
        dets = run_yolo_onnx(resized, yolo_session, conf_threshold=conf_threshold)
        if dets or not is_sample_image:
            annotated = draw_detections(resized, dets, is_simulated=False)
            return DetectionResult(
                detections=dets,
                annotated_rgb=annotated,
                model_id="yolov8n-onnx (cpu)",
                fallback_tier="yolo_onnx",
                data_provenance="real",
                status_note=(
                    f"Tier 1 active: {yolo_status}. Found {len(dets)} object(s) at "
                    f"confidence >= {conf_threshold:.2f}."
                ),
            )

    if not force_simulated_fallback:
        hog_dets = run_hog_person_detector(resized, conf_threshold=max(0.20, conf_threshold))
        if hog_dets or not is_sample_image:
            annotated = draw_detections(resized, hog_dets, is_simulated=False)
            return DetectionResult(
                detections=hog_dets,
                annotated_rgb=annotated,
                model_id="opencv-hog-people",
                fallback_tier="opencv_hog",
                data_provenance="real",
                status_note=(
                    f"Tier 2 fallback active ({yolo_status}). Ran OpenCV HOG person detector; "
                    f"found {len(hog_dets)} person detection(s)."
                ),
            )

    # Tier 3: Clearly labelled SIMULATED sample detections
    sim_dets = get_simulated_sample_detections(w, h)
    annotated = draw_detections(resized, sim_dets, is_simulated=True)
    return DetectionResult(
        detections=sim_dets,
        annotated_rgb=annotated,
        model_id="simulated-sample-v1",
        fallback_tier="simulated_sample",
        data_provenance="simulated",
        status_note=(
            "Tier 3 fallback active: SIMULATED sample detections generated for demo scene "
            "(not real model inference)."
        ),
    )
