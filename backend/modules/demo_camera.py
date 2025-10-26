import cv2
import numpy as np
import logging
from pathlib import Path
import time

logger = logging.getLogger(__name__)

class DemoCamera:
    """
    Demo camera that generates synthetic frames for testing
    when no physical camera is available
    """
    def __init__(self):
        self.frame_count = 0
        self.width = 640
        self.height = 480
        
        logger.info("Demo camera initialized (synthetic frames)")
    
    def generate_demo_frame(self):
        """
        Generate a demo frame with moving objects
        """
        # Create a road scene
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
            (150 + (self.frame_count * 2) % 300, 280, 80, 50, (200, 50, 50)),  # Red car
            (400 - (self.frame_count * 3) % 400, 320, 70, 45, (50, 50, 200)),  # Blue car
            (250 + (self.frame_count) % 200, 350, 60, 40, (50, 200, 50))       # Green car
        ]
        
        for x, y, w, h, color in car_positions:
            # Car body
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, -1)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 255, 255), 2)
            
            # Windows
            cv2.rectangle(frame, (x + 10, y + 5), (x + 30, y + 20), (100, 150, 200), -1)
            cv2.rectangle(frame, (x + w - 30, y + 5), (x + w - 10, y + 20), (100, 150, 200), -1)
        
        # Add a "person"
        person_x = 320 + int(np.sin(self.frame_count * 0.05) * 100)
        person_y = 250
        
        # Head
        cv2.circle(frame, (person_x, person_y), 15, (220, 180, 150), -1)
        # Body
        cv2.rectangle(frame, (person_x - 12, person_y + 15), (person_x + 12, person_y + 50), (100, 100, 200), -1)
        # Arms
        cv2.line(frame, (person_x - 12, person_y + 25), (person_x - 25, person_y + 40), (220, 180, 150), 3)
        cv2.line(frame, (person_x + 12, person_y + 25), (person_x + 25, person_y + 40), (220, 180, 150), 3)
        # Legs
        cv2.line(frame, (person_x - 5, person_y + 50), (person_x - 10, person_y + 80), (50, 50, 100), 4)
        cv2.line(frame, (person_x + 5, person_y + 50), (person_x + 10, person_y + 80), (50, 50, 100), 4)
        
        # Add text
        cv2.putText(frame, "DEMO MODE - Synthetic Scene", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        
        self.frame_count += 1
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
