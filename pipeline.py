import os
import cv2
from paddleocr import PaddleOCR
from preprocess import preprocess


# Disable slow connectivity check
os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"

# Reduce CPU thread explosion
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["FLAGS_use_mkldnn"] = "0"


print("Loading PaddleOCR...")

ocr_detector = PaddleOCR(
    lang="en",
    use_angle_cls=True,
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    enable_mkldnn=False,
    cpu_threads=1
)

print("PaddleOCR loaded")


def run_pipeline(image_path):

    img, processed = preprocess(image_path)

    result = ocr_detector.ocr(processed)

    if not result:
        return ""

    lines = []

    # classic Paddle format
    if isinstance(result[0], list):

        for line in result[0]:
            box = line[0]
            text = line[1][0]

            y = box[0][1]   # top Y coordinate

            lines.append((y, text))

        # sort by vertical position
        lines = sorted(lines, key=lambda x: x[0])

        texts = [t[1] for t in lines]

    # pipeline format
    else:
        texts = result[0].get("rec_texts", [])

    return "\n".join(texts)