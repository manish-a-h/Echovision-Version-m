import time

def position_label(x_center, frame_width):
    """Return position label based on object's x center."""
    if x_center < frame_width / 3:
        return "on the left"
    elif x_center > (2 * frame_width / 3):
        return "on the right"
    else:
        return "in the center"

def estimate_distance(height, frame_height):
    """Estimate distance based on object height relative to frame height."""
    ratio = height / frame_height
    if ratio > 0.5:
        return "near"
    elif ratio > 0.2:
        return "at medium distance"
    else:
        return "far"

class ObjectTracker:
    def __init__(self):
        self.history = {}  # id -> (timestamp, height)

    def update(self, obj_id, height, current_time):
        motion = None
        if obj_id in self.history:
            prev_time, prev_height = self.history[obj_id]
            time_diff = current_time - prev_time
            if time_diff > 0.5: # Check every 0.5 seconds
                height_diff = height - prev_height
                if height_diff > 0.1 * prev_height: # 10% increase
                    motion = "approaching"
                elif height_diff < -0.1 * prev_height: # 10% decrease
                    motion = "moving away"
                self.history[obj_id] = (current_time, height)
        else:
            self.history[obj_id] = (current_time, height)
        return motion
