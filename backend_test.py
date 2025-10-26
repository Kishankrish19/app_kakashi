import requests
import websocket
import json
import time
import sys
from datetime import datetime
import threading

class YOLOv8DriverAssistanceAPITester:
    def __init__(self, base_url="https://smartdrive-vision.preview.emergentagent.com"):
        self.base_url = base_url
        self.api_url = f"{base_url}/api"
        self.ws_url = base_url.replace('https://', 'wss://').replace('http://', 'ws://') + "/api/ws/video-feed"
        self.tests_run = 0
        self.tests_passed = 0
        self.ws_data_received = False
        self.ws_connection_successful = False

    def run_test(self, name, method, endpoint, expected_status, data=None, timeout=10):
        """Run a single API test"""
        url = f"{self.api_url}/{endpoint}" if endpoint else self.api_url
        headers = {'Content-Type': 'application/json'}

        self.tests_run += 1
        print(f"\n🔍 Testing {name}...")
        
        try:
            if method == 'GET':
                response = requests.get(url, headers=headers, timeout=timeout)
            elif method == 'POST':
                response = requests.post(url, json=data, headers=headers, timeout=timeout)

            success = response.status_code == expected_status
            if success:
                self.tests_passed += 1
                print(f"✅ Passed - Status: {response.status_code}")
                try:
                    response_data = response.json()
                    print(f"   Response: {json.dumps(response_data, indent=2)[:200]}...")
                    return True, response_data
                except:
                    return True, response.text
            else:
                print(f"❌ Failed - Expected {expected_status}, got {response.status_code}")
                print(f"   Response: {response.text[:200]}...")
                return False, {}

        except Exception as e:
            print(f"❌ Failed - Error: {str(e)}")
            return False, {}

    def test_websocket_connection(self):
        """Test WebSocket video feed connection"""
        print(f"\n🔍 Testing WebSocket Video Feed Connection...")
        self.tests_run += 1
        
        def on_message(ws, message):
            try:
                data = json.loads(message)
                if 'frame' in data:
                    self.ws_data_received = True
                    print(f"✅ WebSocket data received - Frame: {len(data.get('frame', ''))}, Detections: {len(data.get('detections', []))}")
                    print(f"   FPS: {data.get('fps', 0)}, Alert Level: {data.get('alert_level', 'none')}")
                    ws.close()
            except Exception as e:
                print(f"❌ WebSocket message error: {e}")

        def on_error(ws, error):
            print(f"❌ WebSocket error: {error}")

        def on_close(ws, close_status_code, close_msg):
            print("🔌 WebSocket connection closed")

        def on_open(ws):
            print("✅ WebSocket connection opened")
            self.ws_connection_successful = True

        try:
            ws = websocket.WebSocketApp(self.ws_url,
                                      on_open=on_open,
                                      on_message=on_message,
                                      on_error=on_error,
                                      on_close=on_close)
            
            # Run WebSocket in a separate thread with timeout
            ws_thread = threading.Thread(target=ws.run_forever)
            ws_thread.daemon = True
            ws_thread.start()
            
            # Wait for connection and data
            time.sleep(8)  # Give time for connection and data
            
            if self.ws_connection_successful and self.ws_data_received:
                self.tests_passed += 1
                print("✅ WebSocket test passed - Connection and data received")
                return True
            elif self.ws_connection_successful:
                print("⚠️  WebSocket connected but no data received")
                return False
            else:
                print("❌ WebSocket connection failed")
                return False
                
        except Exception as e:
            print(f"❌ WebSocket test failed: {e}")
            return False

    def test_camera_connection(self):
        """Test camera connection endpoints"""
        print(f"\n🔍 Testing Camera Connection...")
        
        # Test demo camera connection (should work in container)
        success, response = self.run_test(
            "Connect Demo Camera",
            "POST",
            "camera/connect",
            200,
            data={"source_type": "demo"}
        )
        
        if success:
            # Test camera status
            time.sleep(1)
            status_success, status_data = self.run_test(
                "Check Camera Status",
                "GET",
                "status",
                200
            )
            
            if status_success and status_data.get('camera_connected'):
                print("✅ Camera connection verified in status")
            else:
                print("⚠️  Camera status not reflecting connection")
        
        return success

    def test_model_configuration(self):
        """Test model configuration updates"""
        print(f"\n🔍 Testing Model Configuration...")
        
        # Test updating to different models
        models_to_test = ["yolov8n.pt", "yolov8s.pt"]
        
        for model in models_to_test:
            success, response = self.run_test(
                f"Update Model to {model}",
                "POST",
                "config",
                200,
                data={"model": model}
            )
            
            if success:
                # Verify config was updated
                time.sleep(1)
                config_success, config_data = self.run_test(
                    f"Verify {model} Config",
                    "GET",
                    "config",
                    200
                )
                
                if config_success and config_data.get('model') == model:
                    print(f"✅ Model {model} configuration verified")
                else:
                    print(f"⚠️  Model {model} configuration not verified")
        
        return True

    def test_advanced_settings(self):
        """Test advanced settings configuration"""
        print(f"\n🔍 Testing Advanced Settings...")
        
        # Test updating distance thresholds
        settings = {
            "focal_length_px": 1000,
            "critical_distance_m": 4.0,
            "caution_distance_m": 7.0,
            "alert_cooldown_s": 3
        }
        
        success, response = self.run_test(
            "Update Advanced Settings",
            "POST",
            "config",
            200,
            data=settings
        )
        
        if success:
            # Verify settings were applied
            time.sleep(1)
            config_success, config_data = self.run_test(
                "Verify Advanced Settings",
                "GET",
                "config",
                200
            )
            
            if config_success:
                for key, value in settings.items():
                    if config_data.get(key) == value:
                        print(f"✅ Setting {key} = {value} verified")
                    else:
                        print(f"⚠️  Setting {key} not verified: expected {value}, got {config_data.get(key)}")
        
        return success

def main():
    print("🚗 YOLOv8 Driver Assistance System - API Testing")
    print("=" * 60)
    
    # Setup
    tester = YOLOv8DriverAssistanceAPITester()
    
    # Test basic API endpoints
    print("\n📡 Testing Basic API Endpoints...")
    
    # Test root endpoint
    tester.run_test("Root API", "GET", "", 200)
    
    # Test configuration endpoints
    tester.run_test("Get Config", "GET", "config", 200)
    
    # Test status endpoint
    tester.run_test("Get Status", "GET", "status", 200)
    
    # Test available cameras
    tester.run_test("List Available Cameras", "GET", "cameras/available", 200)
    
    # Test events endpoint
    tester.run_test("Get Events", "GET", "events", 200)
    
    # Test camera connection
    tester.test_camera_connection()
    
    # Test model configuration
    tester.test_model_configuration()
    
    # Test advanced settings
    tester.test_advanced_settings()
    
    # Test WebSocket connection (most important for real-time features)
    tester.test_websocket_connection()
    
    # Test camera disconnect
    tester.run_test("Disconnect Camera", "POST", "camera/disconnect", 200)
    
    # Print results
    print(f"\n📊 Test Results:")
    print(f"Tests passed: {tester.tests_passed}/{tester.tests_run}")
    success_rate = (tester.tests_passed / tester.tests_run) * 100 if tester.tests_run > 0 else 0
    print(f"Success rate: {success_rate:.1f}%")
    
    if success_rate >= 80:
        print("✅ Backend API testing completed successfully!")
        return 0
    else:
        print("❌ Backend API testing failed - multiple issues found")
        return 1

if __name__ == "__main__":
    sys.exit(main())