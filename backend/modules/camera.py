import cv2
import numpy as np
import logging
import threading
import time
from queue import Queue
from modules.demo_camera import DemoCamera

logger = logging.getLogger(__name__)

class CameraManager:
    def __init__(self):
        self.current_camera = None
        self.camera_sources = {
            'local': 0,  # Default webcam
            'usb': 1,
            'mobile': None
        }
        self.active_source = None
        self.frame_queue = Queue(maxsize=2)
        self.capture_thread = None
        self.running = False
        
        logger.info("Camera manager initialized")
    
    def list_available_cameras(self):
        """List all available camera devices"""
        available = []
        
        # Test local cameras (0-4)
        for i in range(5):
            cap = cv2.VideoCapture(i)
            if cap.isOpened():
                available.append({'id': i, 'name': f'Camera {i}', 'type': 'local'})
                cap.release()
        
        return available
    
    def connect_camera(self, source_type='local', ip_url=None):
        """
        Connect to a camera source
        source_type: 'local', 'usb', 'mobile', 'demo'
        ip_url: for mobile camera (e.g., 'http://192.168.1.100:8080/video')
        """
        # Release current camera if any
        self.disconnect_camera()
        
        try:
            if source_type == 'mobile' and ip_url:
                logger.info(f"Connecting to mobile camera: {ip_url}")
                self.current_camera = cv2.VideoCapture(ip_url)
                time.sleep(2)  # Wait for connection
            elif source_type == 'local':
                logger.info("Connecting to local webcam")
                self.current_camera = cv2.VideoCapture(0)
            elif source_type == 'usb':
                logger.info("Connecting to USB camera")
                self.current_camera = cv2.VideoCapture(1)
            elif source_type == 'demo':
                logger.info("Connecting to demo camera (synthetic frames)")
                self.current_camera = DemoCamera()
            else:
                raise ValueError(f"Invalid source type: {source_type}")
            
            if not self.current_camera.isOpened():
                logger.warning(f"Failed to open {source_type} camera, falling back to demo mode")
                self.current_camera = DemoCamera()
                source_type = 'demo'
            
            # Set camera properties (skip for demo camera)
            if source_type != 'demo':
                self.current_camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                self.current_camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                self.current_camera.set(cv2.CAP_PROP_FPS, 30)
            
            self.active_source = source_type
            self.start_capture_thread()
            
            logger.info(f"✓ Connected to {source_type} camera")
            return True
            
        except Exception as e:
            logger.error(f"Camera connection failed: {e}")
            # Fallback to demo camera
            try:
                self.current_camera = DemoCamera()
                self.active_source = 'demo'
                self.start_capture_thread()
                logger.info("✓ Fallback to demo camera successful")
                return True
            except:
                self.disconnect_camera()
                return False
    
    def start_capture_thread(self):
        """Start background thread for frame capture"""
        self.running = True
        self.capture_thread = threading.Thread(target=self._capture_frames, daemon=True)
        self.capture_thread.start()
    
    def _capture_frames(self):
        """Background thread that continuously captures frames"""
        while self.running:
            if self.current_camera and self.current_camera.isOpened():
                ret, frame = self.current_camera.read()
                if ret:
                    # Clear queue if full and add new frame
                    if self.frame_queue.full():
                        try:
                            self.frame_queue.get_nowait()
                        except:
                            pass
                    
                    try:
                        self.frame_queue.put_nowait(frame)
                    except:
                        pass
                else:
                    logger.warning("Failed to read frame")
                    time.sleep(0.1)
            else:
                time.sleep(0.1)
    
    def get_frame(self):
        """Get the latest frame"""
        try:
            if not self.frame_queue.empty():
                return self.frame_queue.get_nowait()
        except:
            pass
        return None
    
    def disconnect_camera(self):
        """Disconnect current camera"""
        self.running = False
        
        if self.capture_thread:
            self.capture_thread.join(timeout=1)
        
        if self.current_camera:
            self.current_camera.release()
            self.current_camera = None
        
        self.active_source = None
        logger.info("Camera disconnected")
    
    def is_connected(self):
        """Check if camera is connected"""
        return self.current_camera is not None and self.current_camera.isOpened()
    
    def get_frame_dimensions(self):
        """Get current frame dimensions"""
        if self.current_camera and self.current_camera.isOpened():
            width = int(self.current_camera.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(self.current_camera.get(cv2.CAP_PROP_FRAME_HEIGHT))
            return width, height
        return None, None
