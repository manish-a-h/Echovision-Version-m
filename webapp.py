import threading
import time
import os
import sys
from typing import Generator, List, Dict, Any

import cv2
from flask import Flask, Response, render_template, jsonify

from config import CAMERA_SOURCE, CAMERA_FRAME_WIDTH, CAMERA_FRAME_HEIGHT, DISPLAY_SCALE
from vision.detector import detect_objects_frame
from speech.tts import speak, clear_queue


def resource_path(relative_path: str) -> str:
    base_path = getattr(sys, "_MEIPASS", None)
    if base_path and os.path.exists(base_path):
        return os.path.join(base_path, relative_path)
    return os.path.abspath(relative_path)


app = Flask(
    __name__,
    template_folder=resource_path("templates"),
    static_folder=resource_path("static"),
)


from vision.utils import position_label, estimate_distance, ObjectTracker

# Shared state
_detection_enabled = False
_speech_enabled = True
_state_lock = threading.Lock()
_last_state = ""
_last_spoken_time = 0.0
_last_signature = ""
_cooldown_time = 1.0  # seconds between spoken updates (real-time)
_debounce_delay = 0.0  # near-instant speech after scene change
_refresh_time = 5.0  # seconds to repeat same scene description
_pending_description = ""
_pending_signature = ""
_speak_timer: threading.Timer | None = None
_last_detections: List[Dict[str, Any]] = []  # [{'label': str, 'conf': float, 'bbox': [xmin,ymin,xmax,ymax]}]
_max_infer_fps = 8.0  # throttle inference to improve responsiveness
_last_infer_time = 0.0
_recent_speech: List[tuple[str, float]] = []
_recent_window = 5.0  # seconds to suppress repeats of same phrase

# Global tracker
_tracker = ObjectTracker()


def set_detection_enabled(enabled: bool) -> None:
    global _detection_enabled
    with _state_lock:
        _detection_enabled = enabled


def is_detection_enabled() -> bool:
    with _state_lock:
        return _detection_enabled


def set_speech_enabled(enabled: bool) -> None:
    global _speech_enabled
    with _state_lock:
        _speech_enabled = enabled


def is_speech_enabled() -> bool:
    with _state_lock:
        return _speech_enabled


def _speak_pending_if_still_relevant() -> None:
    # Called on a timer; speak latest pending description if cooldown still OK
    global _last_state, _last_spoken_time, _pending_description, _last_signature, _pending_signature
    desc = _pending_description
    if not desc:
        return
    if is_speech_enabled():
        print(f"[TTS] Enqueue: {desc}")
        _last_state = desc
        _last_spoken_time = time.time()
        _last_signature = _pending_signature
        threading.Thread(target=speak, args=(desc,), daemon=True).start()


def generate_frames() -> Generator[bytes, None, None]:
    global _last_infer_time
    cap = cv2.VideoCapture(CAMERA_SOURCE)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_FRAME_HEIGHT)
    try:
        # Reduce buffering where supported
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass

    try:
        while True:
            success, frame = cap.read()
            if not success:
                time.sleep(0.05)
                continue

            frame_h, frame_w = frame.shape[:2]
            current_detections: List[Dict[str, Any]] = []
            if is_detection_enabled():
                try:
                    now = time.time()
                    # Throttle heavy inference to at most _max_infer_fps
                    run_infer = (now - _last_infer_time) >= (1.0 / max(_max_infer_fps, 0.1))
                    if run_infer:
                        # Enable tracking
                        detected_with_pos, boxes = detect_objects_frame(frame, return_positions=True, track=True)
                        _last_infer_time = now
                    else:
                        detected_with_pos, boxes = [], []
                except Exception as e:
                    # Keep stream alive even if detector fails; log and continue
                    detected_with_pos, boxes = [], []
                    # Optional: print for server logs
                    print(f"[Detect] error: {e}")
                # Build human-readable description and draw boxes
                description_parts = []
                # Build signature components for change detection
                signature_parts = []
                # Aggregate by side to avoid repetitive phrasing
                side_to_labels: Dict[str, set] = {"left": set(), "center": set(), "right": set()}
                
                for idx, item in enumerate(detected_with_pos):
                    # Parse item
                    obj_id = None
                    conf = None
                    if isinstance(item, tuple) and len(item) >= 2:
                        obj = item[0]
                        x_center = int(item[1])
                        if len(item) >= 3:
                            conf = item[2]
                        if len(item) >= 4:
                            obj_id = item[3]
                    else:
                        obj = str(item)
                        x_center = frame_w // 2

                    if idx < len(boxes):
                        xmin, ymin, xmax, ymax = boxes[idx]
                        box_h = max(0, ymax - ymin)
                        
                        # Calculate distance and motion
                        dist = estimate_distance(box_h, frame_h)
                        motion = ""
                        if obj_id is not None:
                            motion_state = _tracker.update(obj_id, box_h, time.time())
                            if motion_state:
                                motion = f", {motion_state}"

                        # Draw box
                        cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), (0, 255, 0), 2)
                        label_text = f"{obj} {dist}{motion}"
                        if conf is not None:
                            label_text += f" {conf*100:.0f}%"
                        
                        (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                        cv2.rectangle(frame, (xmin, max(0, ymin - th - 6)), (xmin + tw + 6, ymin), (0, 255, 0), -1)
                        cv2.putText(frame, label_text, (xmin + 3, max(0, ymin - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

                        # Track detections for UI
                        current_detections.append({
                            "label": obj,
                            "confidence": float(conf) if conf is not None else None,
                            "bbox": [int(xmin), int(ymin), int(xmax), int(ymax)],
                            "distance": dist,
                            "motion": motion.strip(", ") if motion else None
                        })
                        
                        x_center_for_pos = x_center
                    else:
                        x_center_for_pos = frame_w // 2
                        dist = "unknown"
                        motion = ""

                    # Append verbal description (aggregate labels per side)
                    # We will simplify the spoken description to avoid too much verbosity
                    # Just speak object and position for now, or maybe include distance if critical
                    # For now, keeping it similar to original but maybe adding distance if very close?
                    # Let's stick to the original aggregation logic but maybe add "approaching" if critical
                    
                    pos = position_label(x_center_for_pos, frame.shape[1])
                    
                    # Add to side buckets
                    # If approaching, maybe prioritize?
                    # For now, just add object name to bucket
                    full_label = obj
                    if "near" in dist:
                        full_label += " (near)"
                    if "approaching" in motion:
                        full_label += " (approaching)"
                        
                    if pos == "on the left":
                        side_to_labels["left"].add(full_label)
                    elif pos == "on the right":
                        side_to_labels["right"].add(full_label)
                    else:
                        side_to_labels["center"].add(full_label)

                    signature_parts.append(f"{obj}:{pos}:{dist}:{motion}")

                # Create concise, de-duplicated description with caps per side
                def _cap_join(items: set, cap: int) -> str:
                    arr = list(items)
                    arr.sort()
                    if len(arr) > cap:
                        arr = arr[:cap]
                    return ", ".join(arr)
                phrases = []
                if side_to_labels["left"]:
                    phrases.append(f"{_cap_join(side_to_labels['left'], 2)} on the left")
                if side_to_labels["center"]:
                    phrases.append(f"{_cap_join(side_to_labels['center'], 2)} in the center")
                if side_to_labels["right"]:
                    phrases.append(f"{_cap_join(side_to_labels['right'], 2)} on the right")
                description = ". ".join([p for p in phrases if p])
                signature = "|".join(sorted(signature_parts))

                # Save last detections for UI
                with _state_lock:
                    _last_detections[:] = current_detections

                # Speak only if description text changed (not just signature) & cooldown passed
                global _last_state, _last_spoken_time, _pending_description, _speak_timer, _last_signature, _pending_signature
                now = time.time()
                
                # Use lock to ensure thread-safe comparison and update
                should_speak = False
                desc_to_speak = ""
                with _state_lock:
                    # Primary check: only speak if the actual description text is different from last spoken
                    description_changed = (description != _last_state and description)
                    # Also suppress if identical phrase was spoken very recently
                    recent_same = any((d == description and (now - t) < _recent_window) for d, t in _recent_speech)
                    time_since_last_speech = (now - _last_spoken_time)
                    
                    # Trigger only if description changed AND cooldown passed
                    if description_changed and (not recent_same) and time_since_last_speech > _cooldown_time:
                        # CRITICAL: Update _last_state IMMEDIATELY (synchronously) to prevent duplicate enqueues
                        # This prevents race conditions where multiple frames see the old _last_state
                        _last_state = description
                        _last_signature = signature
                        _last_spoken_time = now
                        
                        # Cancel previous timer if any, to debounce rapid changes
                        if _speak_timer is not None:
                            _speak_timer.cancel()
                        
                        # Store description to speak (check speech enabled outside lock)
                        should_speak = True
                        desc_to_speak = description
                        # Track recent speech phrases (prune old)
                        _recent_speech.append((description, now))
                        cutoff = now - _recent_window
                        while _recent_speech and _recent_speech[0][1] < cutoff:
                            _recent_speech.pop(0)
                
                # Execute speech outside the lock to avoid blocking frame generation and prevent deadlock
                if should_speak and is_speech_enabled():
                    print(f"[TTS] Enqueue: {desc_to_speak}")
                    threading.Thread(target=speak, args=(desc_to_speak,), daemon=True).start()
                # Note: Removed automatic refresh of same description to avoid speech spam
                # Speech only triggers when description text actually changes
            else:
                with _state_lock:
                    _last_detections[:] = []

            if DISPLAY_SCALE != 1.0:
                frame = cv2.resize(frame, (int(frame.shape[1] * DISPLAY_SCALE), int(frame.shape[0] * DISPLAY_SCALE)))

            # Lower JPEG quality to reduce latency/bandwidth
            ret, buffer = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
            if not ret:
                continue
            jpg_bytes = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + jpg_bytes + b'\r\n')
    finally:
        cap.release()


@app.route('/')
def index():
    return render_template('index.html', detection_enabled=is_detection_enabled(), speech_enabled=is_speech_enabled())


@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/start', methods=['POST'])
def start_detection():
    set_detection_enabled(True)
    return jsonify({"status": "started"})


@app.route('/stop', methods=['POST'])
def stop_detection():
    set_detection_enabled(False)
    return jsonify({"status": "stopped"})


@app.route('/speech_on', methods=['POST'])
def speech_on():
    set_speech_enabled(True)
    return jsonify({"speech": "on"})


@app.route('/speech_off', methods=['POST'])
def speech_off():
    set_speech_enabled(False)
    # Cancel any pending speech and clear queue
    global _speak_timer, _pending_description, _pending_signature
    with _state_lock:
        if _speak_timer is not None:
            _speak_timer.cancel()
            _speak_timer = None
        _pending_description = ""
        _pending_signature = ""
    try:
        clear_queue()
    except Exception:
        pass
    return jsonify({"speech": "off"})


@app.route('/detections')
def detections():
    with _state_lock:
        return jsonify({
            "detection_enabled": _detection_enabled,
            "speech_enabled": _speech_enabled,
            "items": [
                {
                    "label": d.get("label"),
                    "confidence": d.get("confidence"),
                    "bbox": d.get("bbox"),
                    "distance": d.get("distance"),
                    "motion": d.get("motion"),
                } for d in _last_detections
            ]
        })


@app.route('/test_speech')
def test_speech():
    threading.Thread(target=speak, args=("Speech test: system is working",), daemon=True).start()
    return jsonify({"ok": True})


if __name__ == '__main__':
    # Start with detection off
    set_detection_enabled(False)
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)


