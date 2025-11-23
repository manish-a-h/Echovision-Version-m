import cv2
import time
from config import CAMERA_SOURCE, CAMERA_FRAME_WIDTH, CAMERA_FRAME_HEIGHT, DISPLAY_SCALE
from vision.detector import detect_objects_frame
from vision.ocr import extract_text_frame
from speech.tts import speak

from vision.utils import position_label, estimate_distance, ObjectTracker

def main():
    cap = cv2.VideoCapture(CAMERA_SOURCE)
    # Try to set a wider FOV by using a standard 16:9 resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_FRAME_HEIGHT)
    last_state = ""
    cooldown_time = 2  # seconds between spoken updates
    last_spoken_time = 0
    
    tracker = ObjectTracker()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Detect objects with positions and tracking
        objects_with_pos, boxes = detect_objects_frame(frame, return_positions=True, track=True)

        # OCR (optional, always runs here)
        detected_text = extract_text_frame(frame).strip()

        # Build description
        description_parts = []
        current_time = time.time()
        
        for i, item in enumerate(objects_with_pos):
            # Support both (label, x_center) and (label, x_center, conf, id)
            if isinstance(item, tuple) and len(item) >= 2:
                obj = item[0]
                x_center = int(item[1])
                obj_id = item[3] if len(item) >= 4 else None
                
                # Calculate height from box
                box = boxes[i]
                height = box[3] - box[1]
                
                dist = estimate_distance(height, frame.shape[0])
                pos = position_label(x_center, frame.shape[1])
                
                motion = ""
                if obj_id is not None:
                    motion_state = tracker.update(obj_id, height, current_time)
                    if motion_state:
                        motion = f", {motion_state}"
                
                description_parts.append(f"{obj} {dist}{motion} {pos}")
            else:
                # Fallback for legacy format if any
                obj = str(item)
                x_center = frame.shape[1] // 2
                pos = position_label(x_center, frame.shape[1])
                description_parts.append(f"{obj} {pos}")

        if detected_text:
            description_parts.append(f"Text reads: {detected_text}")

        description = ". ".join(description_parts)

        # Speak only if scene changed & cooldown passed
        if description and description != last_state and (time.time() - last_spoken_time) > cooldown_time:
            print(description)
            speak(description)
            last_state = description
            last_spoken_time = time.time()

        # Optionally scale display to reduce perceived zoom
        if DISPLAY_SCALE != 1.0:
            frame = cv2.resize(frame, (int(frame.shape[1] * DISPLAY_SCALE), int(frame.shape[0] * DISPLAY_SCALE)))
        cv2.imshow("Conversational Glasses", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
