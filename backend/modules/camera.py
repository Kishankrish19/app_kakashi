import cv2
import logging
import numpy as np
from threading import Thread, Lock
import time

logger = logging.getLogger(__name__)

class CameraManager:
    def __init__(self):
        """
        Manage camera capture from different sources
        """
        self.cap = None
        self.current_source = None
        self.is_running = False
        self.frame = None
        self.frame_lock = Lock()
        self.capture_thread = None
        self.fps = 0
        self.last_frame_time = time.time()
    
    def start_camera(self, source=0):
        """
        Start camera capture
        
        Args:
            source: Camera index (0 for default webcam) or IP stream URL
            
        Returns:
            success (bool)
        """
        self.stop_camera()
        
        try:
            logger.info(f"Starting camera: {source}")
            self.cap = cv2.VideoCapture(source)
            
            # Set buffer size to 1 to reduce latency
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            
            # Test read
            ret, frame = self.cap.read()
            if not ret or frame is None:
                logger.error(f"Failed to read from camera: {source}")
                self.cap.release()
                return False
            
            self.current_source = source
            self.is_running = True
            self.frame = frame
            
            # Start capture thread
            self.capture_thread = Thread(target=self._capture_loop, daemon=True)
            self.capture_thread.start()
            
            logger.info(f"Camera started successfully: {source}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to start camera: {e}")
            if self.cap:
                self.cap.release()
            return False
    
    def _capture_loop(self):
        """Continuous capture loop in separate thread"""
        while self.is_running:
            try:
                ret, frame = self.cap.read()
                if ret and frame is not None:
                    with self.frame_lock:
                        self.frame = frame
                        
                        # Calculate FPS
                        current_time = time.time()
                        self.fps = 1.0 / (current_time - self.last_frame_time + 1e-6)
                        self.last_frame_time = current_time
                else:
                    logger.warning("Failed to read frame")
                    time.sleep(0.1)
            except Exception as e:
                logger.error(f"Error in capture loop: {e}")
                time.sleep(0.1)
    
    def get_frame(self):
        """Get latest frame (thread-safe)"""
        with self.frame_lock:
            if self.frame is not None:
                return self.frame.copy()
        return None
    
    def stop_camera(self):
        """Stop camera capture"""
        self.is_running = False
        
        if self.capture_thread:
            self.capture_thread.join(timeout=2)
        
        if self.cap:
            self.cap.release()
            self.cap = None
        
        self.current_source = None
        logger.info("Camera stopped")
    
    def list_available_cameras(self, max_test=5):
        """
        List available camera indices
        
        Args:
            max_test: Maximum number of indices to test
            
        Returns:
            List of available camera indices
        """
        available = []
        for i in range(max_test):
            cap = cv2.VideoCapture(i)
            if cap.isOpened():
                ret, _ = cap.read()
                if ret:
                    available.append(i)
                cap.release()
        return available
    
    def is_active(self):
        """Check if camera is active"""
        return self.is_running and self.cap is not None
    
    def get_fps(self):
        """Get current FPS"""
        return self.fps
