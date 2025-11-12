import pytesseract
import cv2
from config import TESSERACT_CMD

# Configure tesseract path if available on system
try:
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD
except Exception:
    pass

def extract_text(image_path):
    try:
        img = cv2.imread(image_path)
        if img is None:
            return ""
        text = pytesseract.image_to_string(img)
        return text.strip()
    except Exception:
        return ""

def extract_text_frame(frame):
    try:
        if frame is None:
            return ""
        text = pytesseract.image_to_string(frame)
        return text.strip()
    except Exception:
        return ""
