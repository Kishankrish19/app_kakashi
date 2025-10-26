import cv2
import numpy as np
import logging
from pathlib import Path
import time

logger = logging.getLogger(__name__)

class DemoCamera:
    """
    Demo camera that uses a test image for realistic YOLOv8 detection
    when no physical camera is available
    """
    def __init__(self):
        self.frame_count = 0
        self.width = 640
        self.height = 480
        
        # Try to load test image
        test_image_path = Path(__file__).parent.parent / 'demo_assets' / 'test_image.jpg'
        if test_image_path.exists():
            self.base_frame = cv2.imread(str(test_image_path))
            if self.base_frame is not None:
                self.base_frame = cv2.resize(self.base_frame, (self.width, self.height))
                logger.info(f"Demo camera initialized with test image: {test_image_path}")
            else:
                self.base_frame = None
                logger.warning("Failed to load test image, using synthetic frames")
        else:
            self.base_frame = None
            logger.warning(f"Test image not found at {test_image_path}, using synthetic frames")
    
    def generate_demo_frame(self):
        """
        Generate a demo frame - either from test image or synthetic
        """
        if self.base_frame is not None:
            # Use real test image with slight variations
            frame = self.base_frame.copy()
            
            # Add moving text to show animation
            offset_x = int((self.frame_count * 2) % 100)
            cv2.putText(frame, "DEMO MODE", (10 + offset_x, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            
            # Add frame counter
            cv2.putText(frame, f"Frame: {self.frame_count}", (10, self.height - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        else:
            # Fallback to synthetic scene
            frame = self._generate_synthetic_frame()
        
        self.frame_count += 1
        return frame
    
    def _generate_synthetic_frame(self):
        \"\"\"Generate synthetic frame as fallback\"\"\"
        frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        
        # Sky gradient
        for i in range(200):
            color = int(135 + i * 0.3)
            cv2.rectangle(frame, (0, i), (self.width, i+1), (color, color-20, 100), -1)
        
        # Road
        cv2.rectangle(frame, (0, 200), (self.width, self.height), (80, 80, 80), -1)
        
        # Road lines
        for i in range(0, self.width, 60):
            x = (i + self.frame_count * 5) % self.width
            cv2.rectangle(frame, (x, self.height//2 - 2), (x + 30, self.height//2 + 2), (255, 255, 255), -1)
        
        # Add moving "cars" (rectangles)
        car_positions = [
            (150 + (self.frame_count * 2) % 300, 280, 80, 50, (200, 50, 50)),
            (400 - (self.frame_count * 3) % 400, 320, 70, 45, (50, 50, 200)),
            (250 + (self.frame_count) % 200, 350, 60, 40, (50, 200, 50))
        ]
        
        for x, y, w, h, color in car_positions:
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, -1)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 255, 255), 2)
            cv2.rectangle(frame, (x + 10, y + 5), (x + 30, y + 20), (100, 150, 200), -1)
            cv2.rectangle(frame, (x + w - 30, y + 5), (x + w - 10, y + 20), (100, 150, 200), -1)
        
        # Add text
        cv2.putText(frame, "DEMO MODE - Synthetic Scene", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        
        return frame
    
    def isOpened(self):
        return True
    
    def read(self):
        frame = self.generate_demo_frame()
        time.sleep(0.03)  # Simulate camera delay
        return True, frame
    
    def release(self):
        logger.info("Demo camera released")
    
    def set(self, prop, value):
        pass
    
    def get(self, prop):
        if prop == cv2.CAP_PROP_FRAME_WIDTH:
            return self.width
        elif prop == cv2.CAP_PROP_FRAME_HEIGHT:
            return self.height
        return 0
