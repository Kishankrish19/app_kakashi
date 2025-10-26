import torch
import cv2
import numpy as np
from ultralytics import YOLO
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

class YOLOv8Detector:
    def __init__(self, model_name='yolov8n.pt', conf_threshold=0.4, device=None):
        self.model_name = model_name
        self.conf_threshold = conf_threshold
        
        # Auto-detect device: GPU (CUDA) if available, else CPU
        if device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
            
        logger.info(f"Initializing YOLOv8 with model: {model_name} on device: {self.device}")
        
        try:
            self.model = YOLO(model_name)
            self.model.to(self.device)
            logger.info(f"✓ Model loaded successfully on {self.device}")
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
    
    def detect(self, frame):
        """
        Perform detection on a single frame
        Returns: list of detections [x1, y1, x2, y2, confidence, class_id, class_name]
        """
        try:
            results = self.model(frame, conf=self.conf_threshold, verbose=False)
            detections = []
            
            for result in results:
                boxes = result.boxes
                for box in boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = float(box.conf[0].cpu().numpy())
                    cls_id = int(box.cls[0].cpu().numpy())
                    cls_name = result.names[cls_id]
                    
                    detections.append({
                        'bbox': [float(x1), float(y1), float(x2), float(y2)],
                        'confidence': conf,
                        'class_id': cls_id,
                        'class_name': cls_name
                    })
            
            return detections
        except Exception as e:
            logger.error(f"Detection error: {e}")
            return []
    
    def get_device_info(self):
        """Return device information"""
        if self.device == 'cuda':
            return {
                'device': 'GPU (CUDA)',
                'name': torch.cuda.get_device_name(0),
                'available': True
            }
        else:
            return {
                'device': 'CPU',
                'name': 'CPU',
                'available': False
            }
