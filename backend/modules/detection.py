import torch
import cv2
import numpy as np
from ultralytics import YOLO
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

class YOLODetector:
    def __init__(self, model_name="yolov8n.pt", conf_threshold=0.4, device="auto"):
        """
        Initialize YOLOv8 detector with GPU auto-detection
        
        Args:
            model_name: Model file (yolov8n.pt, yolov8s.pt, etc.)
            conf_threshold: Confidence threshold for detections
            device: 'auto', 'cpu', or 'cuda'
        """
        self.model_name = model_name
        self.conf_threshold = conf_threshold
        
        # Auto-detect GPU availability
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            if self.device == "cuda":
                logger.info(f"GPU detected: {torch.cuda.get_device_name(0)}")
                # Upgrade to yolov8s if GPU available and using yolov8n
                if model_name == "yolov8n.pt":
                    self.model_name = "yolov8s.pt"
                    logger.info("Upgrading to yolov8s for GPU inference")
            else:
                logger.info("No GPU detected, using CPU with yolov8n")
        else:
            self.device = device
        
        logger.info(f"Loading {self.model_name} on {self.device}...")
        try:
            self.model = YOLO(self.model_name)
            self.model.to(self.device)
            logger.info(f"Model loaded successfully on {self.device}")
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
    
    def detect(self, frame, img_size=640):
        """
        Run detection on a frame
        
        Args:
            frame: Input frame (numpy array)
            img_size: Input size for model
            
        Returns:
            results: YOLO results object
        """
        try:
            results = self.model.predict(
                frame,
                conf=self.conf_threshold,
                imgsz=img_size,
                device=self.device,
                verbose=False
            )
            return results[0] if results else None
        except Exception as e:
            logger.error(f"Detection failed: {e}")
            return None
    
    def get_detections(self, results):
        """
        Extract detection information from YOLO results
        
        Returns:
            List of detections: [{class_id, class_name, confidence, bbox, bbox_xyxy}]
        """
        if results is None or results.boxes is None:
            return []
        
        detections = []
        boxes = results.boxes
        
        for i in range(len(boxes)):
            bbox = boxes.xywh[i].cpu().numpy()  # [x_center, y_center, width, height]
            bbox_xyxy = boxes.xyxy[i].cpu().numpy()  # [x1, y1, x2, y2]
            conf = float(boxes.conf[i].cpu().numpy())
            cls_id = int(boxes.cls[i].cpu().numpy())
            cls_name = results.names[cls_id]
            
            detections.append({
                'class_id': cls_id,
                'class_name': cls_name,
                'confidence': conf,
                'bbox': bbox.tolist(),  # [x_center, y_center, width, height]
                'bbox_xyxy': bbox_xyxy.tolist(),  # [x1, y1, x2, y2]
            })
        
        return detections
