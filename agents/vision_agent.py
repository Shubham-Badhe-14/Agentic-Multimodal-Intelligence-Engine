
from ultralytics import YOLO
import cv2
import json
import os
import sys

# Add parent dir to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from config import config

class VisionAgent:
    def __init__(self):
        print("Initializing Vision Agent (YOLOv8)...")
        self.model = YOLO(config.YOLO_MODEL_PATH)

    def detect(self, image_path: str):
        """
        """
        print(f"Vision Agent analyzing: {image_path}")
        # Standard model (yolov8m) works better for mixed Ground/Aerial generic scenes
        results = self.model(image_path, conf=0.25, imgsz=1280)
        
        detections = []
        result = results[0] # Single image
        
        # Ensure output dir for crops
        base_name = os.path.basename(image_path).split('.')[0]
        crop_dir = os.path.join("output", base_name, "crops")
        os.makedirs(crop_dir, exist_ok=True)
        
        # Save annotated image
        annotated_path = os.path.join("output", base_name, "annotated.jpg")
        result.save(filename=annotated_path)

        # Process Standard Detections (Boxes)
        if result.boxes:
            for box in result.boxes:
                cls_id = int(box.cls[0])
                label = result.names[cls_id]
                conf = float(box.conf[0])
                xyxy = box.xyxy[0].tolist()
                x1, y1, x2, y2 = map(int, xyxy)
                
                # Check for valid crop dimensions
                h, w, _ = result.orig_img.shape
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)

                self._save_crop_and_log(image_path, x1, y1, x2, y2, label, conf, crop_dir, detections)
        
        summary = {
            "image_path": image_path,
            "annotated_path": annotated_path,
            "detection_count": len(detections),
            "detections": detections
        }
        
        return summary

    def _save_crop_and_log(self, image_path, x1, y1, x2, y2, label, conf, crop_dir, detections):
        try:
            img = cv2.imread(image_path)
            # Check for valid crop
            if x2 > x1 and y2 > y1:
                crop = img[y1:y2, x1:x2]
                if crop.size > 0:
                    crop_filename = f"{label}_{x1}_{y1}.jpg"
                    crop_path = os.path.join(crop_dir, crop_filename)
                    cv2.imwrite(crop_path, crop)
                    
                    detections.append({
                        "label": label,
                        "confidence": round(conf, 2),
                        "bbox": [x1, y1, x2, y2],
                        "crop_path": crop_path
                    })
        except Exception as e:
            print(f"Error saving crop {label}: {e}")

if __name__ == "__main__":
    # Test
    agent = VisionAgent()
    # Mock run, needs real image
    print("Vision Agent Initialized.")
