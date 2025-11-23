import cv2
import numpy as np
from vision.detector import detect_objects_frame
from main import estimate_distance, ObjectTracker
import time

def test_tracking_and_distance():
    print("Testing tracking and distance estimation...")
    
    # Create a dummy frame (black image)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    
    # Draw a rectangle to simulate an object
    # Frame 1: Object at medium distance
    cv2.rectangle(frame, (100, 100), (200, 300), (0, 255, 0), -1) # Height = 200
    
    print("Running detection on Frame 1...")
    objects, boxes = detect_objects_frame(frame, return_positions=True, track=True)
    
    if not objects:
        print("No objects detected. This might be expected if using a dummy image with a real model.")
        # For the purpose of this test, we might need a real image or just verify the logic if detection fails on dummy data.
        # However, let's assume we can at least verify the helper functions.
    else:
        print(f"Detected: {objects}")
        
    # Test estimate_distance
    print("\nTesting estimate_distance:")
    h1 = 100
    frame_h = 480
    print(f"Height {h1}/{frame_h} -> {estimate_distance(h1, frame_h)}") # Should be "far" or "medium" depending on threshold
    
    h2 = 300
    print(f"Height {h2}/{frame_h} -> {estimate_distance(h2, frame_h)}") # Should be "near"
    
    # Test ObjectTracker
    print("\nTesting ObjectTracker:")
    tracker = ObjectTracker()
    obj_id = 1
    t0 = time.time()
    
    # Initial detection
    motion = tracker.update(obj_id, 100, t0)
    print(f"T0: Height 100 -> Motion: {motion}")
    
    # Approaching (height increases)
    t1 = t0 + 1.0
    motion = tracker.update(obj_id, 120, t1) # 20% increase
    print(f"T1: Height 120 -> Motion: {motion}") # Should be "approaching"
    
    # Moving away (height decreases)
    t2 = t1 + 1.0
    motion = tracker.update(obj_id, 100, t2)
    print(f"T2: Height 100 -> Motion: {motion}") # Should be "moving away"

if __name__ == "__main__":
    test_tracking_and_distance()
