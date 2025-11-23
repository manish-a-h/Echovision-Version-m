import time
from vision.utils import ObjectTracker, estimate_distance, position_label
from webapp import _tracker, is_detection_enabled, set_detection_enabled

def test_webapp_logic():
    print("Testing webapp logic...")
    
    # Verify shared tracker is initialized
    if not isinstance(_tracker, ObjectTracker):
        print("FAIL: Global tracker not initialized.")
        return
    print("PASS: Global tracker initialized.")
    
    # Verify detection state
    set_detection_enabled(True)
    if not is_detection_enabled():
        print("FAIL: Detection state not updated.")
        return
    print("PASS: Detection state updated.")
    
    # Verify utils import
    dist = estimate_distance(100, 480)
    print(f"Distance check: {dist}")
    
    pos = position_label(100, 640)
    print(f"Position check: {pos}")
    
    print("Webapp logic verification complete.")

if __name__ == "__main__":
    test_webapp_logic()
