import torch
from ultralytics import YOLO
from PIL import Image
import cv2
import numpy as np
import streamlit as st
import os

class ObjectDetector:
    def __init__(self):
        self.model = None
        self.model_loaded = False
        self.model_name = None
        
    def load_model(self, model_type="yolov8n.pt"):
        """Load YOLO model - will auto-download if not present"""
        try:
            st.info(f"🔄 Loading {model_type}...")
            
            # This will automatically download the model if not present
            self.model = YOLO(model_type)
            
            # Test the model with a small image to verify it works
            test_image = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
            results = self.model(test_image, verbose=False)
            
            self.model_loaded = True
            self.model_name = model_type
            st.success(f"✅ {model_type} loaded successfully!")
            return True
            
        except Exception as e:
            st.error(f"❌ Failed to load model: {str(e)}")
            st.info("🔧 Falling back to demo mode")
            self.model_loaded = False
            return False

    def detect_image(self, image, confidence_threshold=0.5):
        """Perform REAL object detection using YOLO"""
        # If model not loaded, try to load default
        if not self.model_loaded:
            success = self.load_model("yolov8n.pt")
            if not success:
                return self._get_mock_detections()
        
        try:
            # Convert PIL to numpy array (RGB)
            image_np = np.array(image)
            
            # Run YOLO inference
            results = self.model(image_np, conf=confidence_threshold, verbose=False)
            
            detections = []
            for result in results:
                if result.boxes is not None:
                    for box in result.boxes:
                        # Get bounding box coordinates
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        confidence = box.conf[0].cpu().numpy()
                        class_id = int(box.cls[0].cpu().numpy())
                        
                        # Get class name from YOLO
                        class_name = result.names[class_id]
                        
                        detections.append({
                            'label': class_name,
                            'confidence': float(confidence),
                            'bbox': [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                            'class_id': class_id
                        })
            
            return {
                'detections': detections,
                'model': self.model_name,
                'image_size': image.size,
                'success': True
            }
            
        except Exception as e:
            st.error(f"❌ Detection error: {str(e)}")
            return self._get_mock_detections()

    def _get_mock_detections(self):
        """Fallback to mock data only if real detection fails"""
        return {
            'detections': [],
            'model': 'Mock',
            'image_size': (640, 480),
            'success': False
        }

    def get_available_models(self):
        """Return available YOLO models"""
        return {
            "YOLOv8n (Fastest)": "yolov8n.pt",
            "YOLOv8s (Balanced)": "yolov8s.pt", 
            "YOLOv8m (Accurate)": "yolov8m.pt",
            "YOLOv8l (More Accurate)": "yolov8l.pt"
        }