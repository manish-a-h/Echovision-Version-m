from ultralytics import YOLO
import os
import torch
from config import MODEL_PATH as CONFIG_MODEL_PATH

_model = None

def _resolve_model_path() -> str:
    candidate = CONFIG_MODEL_PATH or "yolov8n.pt"
    if os.path.isabs(candidate):
        return candidate
    # Prefer file relative to current working directory if exists
    if os.path.exists(candidate):
        return os.path.abspath(candidate)
    # As a fallback, try path next to the executable (PyInstaller)
    base_path = getattr(__import__('sys'), '_MEIPASS', None)
    if base_path:
        alt = os.path.join(base_path, candidate)
        if os.path.exists(alt):
            return alt
    return candidate

def _get_model():
    global _model
    if _model is None:
        # Work around PyTorch 2.6 weights_only=True default by allowlisting
        # common modules used by Ultralytics checkpoints.
        try:
            import ultralytics.nn.tasks as ut
            import ultralytics.nn.modules as um
            from ultralytics.nn.modules.conv import Conv
            # Common Ultralytics head/blocks often found in YOLOv8n
            try:
                from ultralytics.nn.modules.block import C2f, Bottleneck
            except Exception:
                C2f = Bottleneck = type("_Missing", (), {})
            try:
                from ultralytics.nn.modules.head import Detect
            except Exception:
                Detect = type("_Missing", (), {})
            import torch.nn as nn
            from torch.nn.modules.container import Sequential, ModuleList, ModuleDict, ParameterList, ParameterDict
            from torch.nn.modules.activation import SiLU, ReLU
            from torch.nn.modules.conv import Conv2d
            from torch.nn.modules.pooling import MaxPool2d
            from torch.nn.modules.upsampling import Upsample
            from torch.nn.modules.batchnorm import BatchNorm2d
            from torch.nn.modules.linear import Linear
            from torch.nn.modules.dropout import Dropout
            safe = [
                ut.DetectionModel,
                Detect,
                Conv,
                C2f,
                Bottleneck,
                Sequential,
                ModuleList,
                ModuleDict,
                ParameterList,
                ParameterDict,
                SiLU, ReLU,
                Conv2d,
                MaxPool2d,
                Upsample,
                BatchNorm2d,
                Linear,
                Dropout,
            ]
            try:
                # torch >=2.6
                torch.serialization.add_safe_globals(safe)
            except Exception:
                # Older torch versions may not have add_safe_globals
                pass
        except Exception:
            pass
        
        # Try loading the model; if it fails due to weights_only, try with weights_only=False
        try:
            _model = YOLO(_resolve_model_path())
        except Exception as e:
            error_msg = str(e)
            if "Weights only load failed" in error_msg or "weights_only" in error_msg.lower():
                # Fallback: temporarily patch torch.load to allow loading trusted checkpoints
                import torch.serialization as ts
                original_load = torch.load
                def patched_load(*args, **kwargs):
                    kwargs['weights_only'] = False
                    return original_load(*args, **kwargs)
                torch.load = patched_load
                try:
                    _model = YOLO(_resolve_model_path())
                finally:
                    # Restore original torch.load
                    torch.load = original_load
            else:
                raise
    return _model

def detect_objects_frame(frame, return_positions=False, min_conf: float = 0.35, track: bool = False):
    model = _get_model()
    # Use smaller inference size and quiet logs for faster CPU performance
    if track:
        results = model.track(frame, imgsz=480, conf=max(0.0, min_conf), iou=0.45, verbose=False, persist=True)
    else:
        results = model.predict(frame, imgsz=480, conf=max(0.0, min_conf), iou=0.45, verbose=False)
    
    detected = []
    boxes = []
    for result in results:
        for box in result.boxes:
            cls_id = int(box.cls[0])
            label = model.names[cls_id]
            # Get bounding box coordinates (xyxy format: xmin, ymin, xmax, ymax)
            xyxy = box.xyxy[0].cpu().numpy()  # convert to NumPy array
            
            xmin, ymin, xmax, ymax = map(int, xyxy)
            conf = float(box.conf[0]) if hasattr(box, 'conf') else None
            if conf is not None and conf < min_conf:
                continue
            
            obj_id = int(box.id[0]) if box.id is not None else None

            if return_positions:
                # Append label and box center x-coordinate (optional)
                x_center = int(box.xywh[0][0])
                # Include confidence as third element for richer downstream usage
                # Return tuple: (label, x_center, conf, id)
                detected.append((label, x_center, conf, obj_id))
                boxes.append((xmin, ymin, xmax, ymax))
            else:
                detected.append(label)
                boxes.append((xmin, ymin, xmax, ymax))
    return detected, boxes
