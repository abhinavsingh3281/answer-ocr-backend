import cv2

def preprocess(image_path):

    img = cv2.imread(image_path)

    if img is None:
        raise Exception("Image failed to load")

    h, w = img.shape[:2]

    # resize large mobile images
    if max(h, w) > 1200:
        scale = 1200 / max(h, w)
        img = cv2.resize(img, None, fx=scale, fy=scale)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    blur = cv2.GaussianBlur(gray, (5,5), 0)

    thresh = cv2.adaptiveThreshold(
        blur,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        11,
        2
    )

    processed = cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR)

    return img, processed