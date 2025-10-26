from fastapi import FastAPI, APIRouter, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.responses import StreamingResponse, FileResponse
from dotenv import load_dotenv
from starlette.middleware.cors import CORSMiddleware
from motor.motor_asyncio import AsyncIOMotorClient
import os
import logging
from pathlib import Path
from pydantic import BaseModel, Field, ConfigDict
from typing import List, Optional
import uuid
from datetime import datetime, timezone
import json
import cv2
import numpy as np
import asyncio
import base64

# Import custom modules
from modules.detection import YOLOv8Detector
from modules.tracking import ObjectTracker
from modules.distance import DistanceEstimator
from modules.alerts import AlertSystem
from modules.camera import CameraManager
from modules.gps import GPSManager
from modules.logger import EventLogger

ROOT_DIR = Path(__file__).parent
load_dotenv(ROOT_DIR / '.env')

# MongoDB connection
mongo_url = os.environ['MONGO_URL']
client = AsyncIOMotorClient(mongo_url)
db = client[os.environ['DB_NAME']]

# Create the main app without a prefix
app = FastAPI()

# Create a router with the /api prefix
api_router = APIRouter(prefix="/api")

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Load configuration
config_path = ROOT_DIR / 'config.json'
with open(config_path, 'r') as f:
    config = json.load(f)

# Initialize modules
detector = None
tracker = None
distance_estimator = None
alert_system = None
camera_manager = CameraManager()
gps_manager = GPSManager(simulated=True)
event_logger = EventLogger(log_dir=str(ROOT_DIR / 'logs'))

# System state
system_state = {
    'running': False,
    'current_model': config['model'],
    'camera_source': 'local',
    'fps': 0,
    'detection_count': 0,
    'alert_level': 'none'
}

def initialize_system():
    """Initialize detection system with current config"""
    global detector, tracker, distance_estimator, alert_system
    
    try:
        logger.info(f"Initializing system with model: {config['model']}")
        
        detector = YOLOv8Detector(
            model_name=config['model'],
            conf_threshold=config['conf_threshold']
        )
        
        tracker = ObjectTracker(tracker_type=config['tracker'])
        
        distance_estimator = DistanceEstimator(
            focal_length_px=config['focal_length_px'],
            class_heights_m=config['class_heights_m']
        )
        
        alert_system = AlertSystem(
            critical_distance=config['critical_distance_m'],
            caution_distance=config['caution_distance_m'],
            cooldown_seconds=config['alert_cooldown_s']
        )
        
        logger.info("System initialized successfully")
        return True
    except Exception as e:
        logger.error(f"System initialization failed: {e}")
        return False

# Initialize on startup
initialize_system()

# Define Models
class SettingsUpdate(BaseModel):
    model: Optional[str] = None
    conf_threshold: Optional[float] = None
    focal_length_px: Optional[int] = None
    critical_distance_m: Optional[float] = None
    caution_distance_m: Optional[float] = None
    alert_cooldown_s: Optional[int] = None

class CameraConnect(BaseModel):
    source_type: str  # 'local', 'usb', 'mobile'
    ip_url: Optional[str] = None

# API Routes
@api_router.get("/")
async def root():
    return {"message": "YOLOv8 Driver Assistance System API"}

@api_router.get("/config")
async def get_config():
    """Get current system configuration"""
    return config

@api_router.post("/config")
async def update_config(settings: SettingsUpdate):
    """Update system configuration"""
    global config, detector, distance_estimator, alert_system
    
    try:
        # Update config
        if settings.model:
            config['model'] = settings.model
            # Reinitialize detector
            detector = YOLOv8Detector(
                model_name=settings.model,
                conf_threshold=config['conf_threshold']
            )
        
        if settings.conf_threshold:
            config['conf_threshold'] = settings.conf_threshold
        
        if settings.focal_length_px:
            config['focal_length_px'] = settings.focal_length_px
            distance_estimator.update_focal_length(settings.focal_length_px)
        
        if settings.critical_distance_m or settings.caution_distance_m or settings.alert_cooldown_s:
            alert_system.update_thresholds(
                critical=settings.critical_distance_m,
                caution=settings.caution_distance_m,
                cooldown=settings.alert_cooldown_s
            )
            if settings.critical_distance_m:
                config['critical_distance_m'] = settings.critical_distance_m
            if settings.caution_distance_m:
                config['caution_distance_m'] = settings.caution_distance_m
            if settings.alert_cooldown_s:
                config['alert_cooldown_s'] = settings.alert_cooldown_s
        
        # Save config
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)
        
        return {"success": True, "message": "Configuration updated"}
    except Exception as e:
        logger.error(f"Config update failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@api_router.get("/status")
async def get_status():
    """Get current system status"""
    return {
        **system_state,
        'camera_connected': camera_manager.is_connected(),
        'device_info': detector.get_device_info() if detector else None,
        'gps': gps_manager.get_coordinates()
    }

@api_router.post("/camera/connect")
async def connect_camera(camera_info: CameraConnect):
    """Connect to a camera source"""
    success = camera_manager.connect_camera(
        source_type=camera_info.source_type,
        ip_url=camera_info.ip_url
    )
    
    if success:
        system_state['camera_source'] = camera_info.source_type
        return {"success": True, "message": f"Connected to {camera_info.source_type} camera"}
    else:
        raise HTTPException(status_code=500, detail="Failed to connect to camera")

@api_router.post("/camera/disconnect")
async def disconnect_camera():
    """Disconnect current camera"""
    camera_manager.disconnect_camera()
    return {"success": True, "message": "Camera disconnected"}

@api_router.get("/cameras/available")
async def list_cameras():
    """List available cameras"""
    return camera_manager.list_available_cameras()

@api_router.get("/events")
async def get_events(limit: int = 100):
    """Get recent events"""
    return event_logger.get_events(limit=limit)

@api_router.get("/events/download")
async def download_events():
    """Download events CSV"""
    csv_path = event_logger.export_events_csv()
    return FileResponse(csv_path, filename="events.csv", media_type="text/csv")

@api_router.websocket("/ws/video-feed")
async def video_feed_websocket(websocket: WebSocket):
    """WebSocket endpoint for real-time video feed with detections"""
    await websocket.accept()
    logger.info("WebSocket client connected")
    
    system_state['running'] = True
    frame_count = 0
    start_time = asyncio.get_event_loop().time()
    
    try:
        # Ensure camera is connected
        if not camera_manager.is_connected():
            camera_manager.connect_camera('local')
        
        while True:
            frame = camera_manager.get_frame()
            
            if frame is None:
                await asyncio.sleep(0.01)
                continue
            
            # Run detection
            detections = detector.detect(frame)
            
            # Update tracking
            h, w = frame.shape[:2]
            detections = tracker.update(detections, w, h)
            
            # Calculate distance and velocity
            gps_coords = gps_manager.get_coordinates()
            alerts = []
            
            for det in detections:
                bbox = det['bbox']
                class_name = det['class_name']
                track_id = det.get('track_id', -1)
                
                # Estimate distance
                distance = distance_estimator.estimate_distance(bbox, class_name)
                det['distance'] = distance
                
                # Calculate center position
                center_x = (bbox[0] + bbox[2]) / 2
                center_y = (bbox[1] + bbox[3]) / 2
                
                # Estimate velocity
                velocity = distance_estimator.estimate_velocity(
                    track_id, (center_x, center_y), distance
                )
                det['velocity'] = velocity
                
                # Check for alerts
                alert = alert_system.evaluate_alert(
                    track_id, class_name, distance, velocity
                )
                
                if alert:
                    alerts.append(alert)
                    # Log event
                    event_logger.log_event({
                        'timestamp': datetime.now(timezone.utc).isoformat(),
                        'class_name': class_name,
                        'confidence': det['confidence'],
                        'distance': distance,
                        'velocity': velocity,
                        'alert_level': alert['level'],
                        'latitude': gps_coords['latitude'],
                        'longitude': gps_coords['longitude'],
                        'camera_source': system_state['camera_source'],
                        'track_id': track_id
                    })
                
                # Draw on frame
                x1, y1, x2, y2 = [int(c) for c in bbox]
                
                # Color based on alert
                if distance and distance < config['critical_distance_m']:
                    color = (0, 0, 255)  # Red
                elif distance and distance < config['caution_distance_m']:
                    color = (0, 255, 255)  # Yellow
                else:
                    color = (0, 255, 0)  # Green
                
                # Draw box
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                
                # Draw label
                label = f"{class_name} - {distance}m [ID: {track_id}] ({det['confidence']:.2f})"
                label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                cv2.rectangle(frame, (x1, y1 - label_size[1] - 10), (x1 + label_size[0], y1), color, -1)
                cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Add GPS overlay
            gps_text = f"GPS: {gps_coords['latitude']:.6f}, {gps_coords['longitude']:.6f}"
            cv2.putText(frame, gps_text, (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Update system state
            frame_count += 1
            current_time = asyncio.get_event_loop().time()
            if current_time - start_time >= 1.0:
                system_state['fps'] = frame_count / (current_time - start_time)
                frame_count = 0
                start_time = current_time
            
            system_state['detection_count'] = len(detections)
            system_state['alert_level'] = alert_system.get_current_alert_level(detections)
            
            # Encode frame
            _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            frame_base64 = base64.b64encode(buffer).decode('utf-8')
            
            # Send data
            data = {
                'frame': frame_base64,
                'detections': detections,
                'alerts': alerts,
                'gps': gps_coords,
                'fps': system_state['fps'],
                'alert_level': system_state['alert_level']
            }
            
            await websocket.send_json(data)
            await asyncio.sleep(0.03)  # ~30 FPS
            
    except WebSocketDisconnect:
        logger.info("WebSocket client disconnected")
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
    finally:
        system_state['running'] = False

# Include the router in the main app
app.include_router(api_router)

app.add_middleware(
    CORSMiddleware,
    allow_credentials=True,
    allow_origins=os.environ.get('CORS_ORIGINS', '*').split(','),
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("shutdown")
async def shutdown_db_client():
    client.close()
    camera_manager.disconnect_camera()