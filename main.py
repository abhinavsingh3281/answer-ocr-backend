"""
Answer OCR Backend
Supports:
- Google Vision OCR
- PaddleOCR (CPU self-hosted)
"""

import os
import io

# # Google Vision credentials (set before importing google.cloud.vision)
# if not os.environ.get("GOOGLE_APPLICATION_CREDENTIALS"):
#     _gcp_path = os.path.join(os.path.dirname(__file__), "gcp.json")
#     if os.path.exists(_gcp_path):
#         os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = _gcp_path
import re
import cv2
import numpy as np
from PIL import Image
from fastapi import FastAPI, UploadFile, File, Form, Query, HTTPException
from fastapi.responses import JSONResponse

# Optional HEIC support
try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:
    pass

# # Google Vision (disabled for safety)
# from google.cloud import vision

# PaddleOCR (CPU)
from paddleocr import PaddleOCR

app = FastAPI(title="Answer OCR API")

# ==============================
# INIT MODELS (LOAD ONCE)
# ==============================

# vision_client = vision.ImageAnnotatorClient()

paddle_ocr = PaddleOCR(
    use_angle_cls=False,  # We rotate image; skip ~8s
    lang='en',
)

# ==============================
# IMAGE VALIDATION
# ==============================

def validate_image(pil_image: Image.Image):
    img = np.array(pil_image)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()

    if blur_score < 20:
        raise HTTPException(status_code=400, detail="Image too blurry.")

    if pil_image.width < 600 or pil_image.height < 600:
        raise HTTPException(status_code=400, detail="Resolution too low.")

    return blur_score


# ==============================
# PREPROCESS
# ==============================

def preprocess_image(pil_image: Image.Image):
    """Resize if needed. Used for Vision."""
    img = np.array(pil_image)
    img = _maybe_rotate_for_text(img)
    max_width = 1600
    if img.shape[1] > max_width:
        scale = max_width / img.shape[1]
        new_w = int(img.shape[1] * scale)
        new_h = int(img.shape[0] * scale)
        img = cv2.resize(img, (new_w, new_h))

    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)


def _maybe_rotate_for_text(img: np.ndarray) -> np.ndarray:
    """If image is portrait (h>w), rotate 90° so text is horizontal for OCR."""
    h, w = img.shape[:2]
    if h > w * 1.2:  # Portrait - likely rotated phone photo
        img = np.rot90(img, k=-1)  # Rotate 90° clockwise
    return img


def preprocess_for_paddle(pil_image: Image.Image):
    """Optimize for handwriting: upright, even lighting, balanced res/speed."""
    img = np.array(pil_image)
    img = _maybe_rotate_for_text(img)
    h, w = img.shape[:2]
    max_dim = 1500  # Balances accuracy vs speed (~12s vs 25s)
    if max(w, h) > max_dim:
        scale = max_dim / max(w, h)
        img = cv2.resize(img, (int(w * scale), int(h * scale)))
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(clipLimit=1.2, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)  # Fast denoise vs bilateral
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
# # ==============================
# # GOOGLE VISION OCR (disabled for safety)
# # ==============================
#
# def extract_text_vision(pil_image: Image.Image):
#     img_byte_arr = io.BytesIO()
#     pil_image.save(img_byte_arr, format="PNG")
#     content = img_byte_arr.getvalue()
#     image = vision.Image(content=content)
#     response = vision_client.document_text_detection(image=image)
#     if response.error.message:
#         raise HTTPException(status_code=500, detail=response.error.message)
#     if response.full_text_annotation:
#         return response.full_text_annotation.text.strip()
#     return ""


# ==============================
# PADDLE OCR (CPU)
# ==============================

def _parse_paddle_item(item):
    """Parse single detection: dict, [box, (text, conf)], or [box, text, conf]. Returns (y, x, text) or None."""
    try:
        if isinstance(item, dict):
            box = item.get("dt_poly") or item.get("box") or item.get("poly")
            text = item.get("rec_text") or item.get("text") or ""
            conf = item.get("rec_score") or item.get("score") or item.get("confidence") or 1.0
            if not text:
                return None
            if not box:
                return (0, 0, text)  # No coords, keep order
        else:
            box = item[0]
            if len(item) == 2:
                text, conf = item[1]
            else:
                text, conf = item[1], item[2] if len(item) > 2 else 1.0
        text = str(text).strip()
        conf = float(conf) if conf is not None else 1.0
        if not text:
            return None
        pts = list(box)
        y_top = min(p[1] for p in pts)
        x_left = min(p[0] for p in pts)
        return (y_top, x_left, text)
    except (IndexError, KeyError, TypeError, ValueError):
        return None


def _collect_text_from_result(obj, texts: list, seen: set = None):
    """Recursively collect non-empty strings from nested result structure (no duplicates)."""
    if seen is None:
        seen = set()
    if isinstance(obj, str) and obj.strip():
        s = obj.strip()
        if s not in seen:
            seen.add(s)
            texts.append(s)
    elif isinstance(obj, dict):
        for k in ("rec_text", "rec_texts", "text", "transcription"):
            v = obj.get(k)
            if isinstance(v, str) and v.strip():
                s = v.strip()
                if s not in seen:
                    seen.add(s)
                    texts.append(s)
            elif isinstance(v, list):
                for x in v:
                    if isinstance(x, str) and x.strip():
                        s = x.strip()
                        if s not in seen:
                            seen.add(s)
                            texts.append(s)
        for v in obj.values():
            _collect_text_from_result(v, texts, seen)
    elif isinstance(obj, (list, tuple)):
        for x in obj:
            _collect_text_from_result(x, texts, seen)


def extract_text_paddle(processed_image_np, result=None):
    if result is None:
        result = paddle_ocr.ocr(processed_image_np)

    if result is None:
        return ""

    # Try dict rec_texts first (PaddleOCR v3+)
    if isinstance(result, dict):
        rec_texts = result.get("rec_texts")
        if isinstance(rec_texts, list) and rec_texts:
            return "\n".join(str(t).strip() for t in rec_texts if t)
        rec = result.get("rec_text")
        if isinstance(rec, str) and rec.strip():
            return rec.strip()

    # Recursively collect any text strings (fallback for unknown structure)
    collected = []
    _collect_text_from_result(result, collected)
    if collected:
        return "\n".join(collected)

    # Legacy list format [[det1, det2, ...]]
    detections = []
    if isinstance(result, list):
        for page in result:
            items = page if isinstance(page, list) else [page]
            for item in items:
                parsed = _parse_paddle_item(item)
                if parsed:
                    detections.append(parsed)

    if not detections:
        return ""

    detections.sort(key=lambda t: (t[0], t[1]))

    # Group into lines
    lines, current_line = [], []
    prev_y = -999
    for y, x, text in detections:
        if current_line and y - prev_y > 25:
            lines.append(" ".join(t[2] for t in current_line))
            current_line = []
        current_line.append((y, x, text))
        prev_y = y
    if current_line:
        lines.append(" ".join(t[2] for t in current_line))

    return "\n".join(lines)


# ==============================
# CLEAN TEXT
# ==============================

# Trailing artifacts from notebook/UI - strip from end of OCR output
TRAILING_ARTIFACTS = {"min", "general", "nmin", "nin"}

def clean_text(text: str):
    text = text.replace("\r", "\n")
    text = re.sub(r"\n+", "\n", text)
    text = text.strip()
    # Strip trailing lines that are notebook/layout artifacts
    lines = text.split("\n")
    while lines and lines[-1].strip().lower() in TRAILING_ARTIFACTS:
        lines.pop()
    return "\n".join(lines).strip()


# ==============================
# API 1 — GOOGLE VISION (disabled for safety)
# ==============================

@app.post("/upload-answer")
async def upload_answer_vision(
    question_number: int = Form(...),
    file: UploadFile = File(...)
):
    raise HTTPException(
        status_code=503,
        detail="Google Vision is disabled. Use /upload-answer-cpu (PaddleOCR) instead.",
    )


# ==============================
# API 2 — PADDLE OCR (CPU)
# ==============================

@app.post("/upload-answer-cpu")
async def upload_answer_cpu(
    question_number: int = Form(...),
    file: UploadFile = File(...),
    debug: bool = Query(False),
):
    contents = await file.read()
    pil_image = Image.open(io.BytesIO(contents)).convert("RGB")

    blur_score = validate_image(pil_image)
    processed = preprocess_for_paddle(pil_image)

    raw_result = paddle_ocr.ocr(processed)
    text = extract_text_paddle(processed, result=raw_result)
    text = clean_text(text)

    resp = {
        "engine": "paddle_cpu",
        "question_number": question_number,
        "blur_score": round(blur_score, 2),
        "answer_text": text,
    }
    if debug:
        resp["debug_raw_type"] = str(type(raw_result).__name__)
        resp["debug_raw"] = str(raw_result)[:3000]
    return JSONResponse(resp)


# ==============================
# HEALTH
# ==============================

@app.get("/")
def health():
    return {"status": "OCR API Running"}


@app.get("/health/ready")
def health_ready():
    """Readiness: instance can accept traffic."""
    return {"status": "ready"}


@app.get("/health/live")
def health_live():
    """Liveness: instance is alive."""
    return {"status": "live"}


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 9000))
    uvicorn.run(app, host="0.0.0.0", port=port)