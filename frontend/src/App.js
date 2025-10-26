import React, { useState, useEffect, useRef } from 'react';
import { Camera, Settings, AlertTriangle, Activity, MapPin, Video, X } from 'lucide-react';
import { Button } from './components/ui/button';
import { Card, CardContent, CardHeader, CardTitle } from './components/ui/card';
import { Badge } from './components/ui/badge';
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from './components/ui/select';
import { Switch } from './components/ui/switch';
import { Label } from './components/ui/label';
import { Dialog, DialogContent, DialogHeader, DialogTitle, DialogTrigger } from './components/ui/dialog';
import { Input } from './components/ui/input';
import { toast } from 'sonner';
import axios from 'axios';
import './App.css';

const BACKEND_URL = process.env.REACT_APP_BACKEND_URL;
const API = `${BACKEND_URL}/api`;
const WS_URL = BACKEND_URL.replace('https://', 'wss://').replace('http://', 'ws://');

function App() {
  const [isConnected, setIsConnected] = useState(false);
  const [videoFrame, setVideoFrame] = useState(null);
  const [detections, setDetections] = useState([]);
  const [alerts, setAlerts] = useState([]);
  const [gpsData, setGpsData] = useState({ latitude: 0, longitude: 0 });
  const [fps, setFps] = useState(0);
  const [alertLevel, setAlertLevel] = useState('none');
  const [cameraSource, setCameraSource] = useState('local');
  const [modelName, setModelName] = useState('yolov8n.pt');
  const [voiceEnabled, setVoiceEnabled] = useState(true);
  const [ipStreamUrl, setIpStreamUrl] = useState('');
  const [config, setConfig] = useState(null);
  const [deviceInfo, setDeviceInfo] = useState(null);
  
  const wsRef = useRef(null);
  const canvasRef = useRef(null);
  const speechQueue = useRef([]);
  const lastSpeechTime = useRef(0);

  // Load config on mount
  useEffect(() => {
    loadConfig();
    loadStatus();
  }, []);

  const loadConfig = async () => {
    try {
      const response = await axios.get(`${API}/config`);
      setConfig(response.data);
      setModelName(response.data.model);
    } catch (error) {
      console.error('Failed to load config:', error);
    }
  };

  const loadStatus = async () => {
    try {
      const response = await axios.get(`${API}/status`);
      setDeviceInfo(response.data.device_info);
      setGpsData(response.data.gps);
    } catch (error) {
      console.error('Failed to load status:', error);
    }
  };

  const connectWebSocket = () => {
    if (wsRef.current?.readyState === WebSocket.OPEN) return;

    const ws = new WebSocket(`${WS_URL}/api/ws/video-feed`);

    ws.onopen = () => {
      console.log('WebSocket connected');
      setIsConnected(true);
      toast.success('Connected to video feed');
    };

    ws.onmessage = (event) => {
      const data = JSON.parse(event.data);
      
      setVideoFrame(data.frame);
      setDetections(data.detections || []);
      setGpsData(data.gps || {});
      setFps(data.fps || 0);
      setAlertLevel(data.alert_level || 'none');

      // Handle alerts
      if (data.alerts && data.alerts.length > 0) {
        data.alerts.forEach(alert => {
          setAlerts(prev => [...prev, alert]);
          
          // Voice alert
          if (voiceEnabled) {
            speakAlert(alert.message);
          }

          // Visual notification
          if (alert.level === 'critical') {
            toast.error(alert.message, { duration: 3000 });
          } else {
            toast.warning(alert.message, { duration: 2000 });
          }
        });
      }
    };

    ws.onerror = (error) => {
      console.error('WebSocket error:', error);
      toast.error('Connection error');
    };

    ws.onclose = () => {
      console.log('WebSocket disconnected');
      setIsConnected(false);
      setTimeout(connectWebSocket, 3000); // Reconnect after 3s
    };

    wsRef.current = ws;
  };

  const speakAlert = (message) => {
    const now = Date.now();
    if (now - lastSpeechTime.current < 5000) return; // Cooldown

    if ('speechSynthesis' in window) {
      const utterance = new SpeechSynthesisUtterance(message);
      utterance.rate = 1.2;
      utterance.pitch = 1.0;
      window.speechSynthesis.speak(utterance);
      lastSpeechTime.current = now;
    }
  };

  const handleCameraConnect = async (source) => {
    try {
      const response = await axios.post(`${API}/camera/connect`, {
        source_type: source,
        ip_url: source === 'mobile' ? ipStreamUrl : null
      });
      
      setCameraSource(source);
      toast.success(response.data.message);
      
      // Connect WebSocket after camera connection
      setTimeout(connectWebSocket, 500);
    } catch (error) {
      toast.error('Failed to connect camera');
      console.error(error);
    }
  };

  const handleModelChange = async (model) => {
    try {
      await axios.post(`${API}/config`, { model });
      setModelName(model);
      toast.success(`Model changed to ${model}`);
      
      // Reconnect
      if (wsRef.current) {
        wsRef.current.close();
      }
      setTimeout(connectWebSocket, 1000);
    } catch (error) {
      toast.error('Failed to change model');
    }
  };

  const handleSettingsUpdate = async (settings) => {
    try {
      await axios.post(`${API}/config`, settings);
      toast.success('Settings updated');
      loadConfig();
    } catch (error) {
      toast.error('Failed to update settings');
    }
  };

  const downloadEvents = async () => {
    try {
      window.open(`${API}/events/download`, '_blank');
      toast.success('Downloading events...');
    } catch (error) {
      toast.error('Failed to download events');
    }
  };

  const getAlertColor = () => {
    if (alertLevel === 'critical') return 'bg-red-500';
    if (alertLevel === 'caution') return 'bg-yellow-500';
    return 'bg-green-500';
  };

  return (
    <div className="app-container" data-testid="driver-assistance-dashboard">
      {/* Header */}
      <header className="app-header">
        <div className="header-content">
          <div className="logo-section">
            <Activity className="logo-icon" />
            <h1 className="app-title">YOLOv8 Driver Assistance</h1>
          </div>
          
          <div className="header-controls">
            <Badge className={`status-badge ${getAlertColor()}`} data-testid="alert-status-badge">
              {alertLevel.toUpperCase()}
            </Badge>
            
            {deviceInfo && (
              <Badge variant="outline" className="device-badge">
                {deviceInfo.device}
              </Badge>
            )}
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="main-content">
        <div className="content-grid">
          {/* Video Feed */}
          <div className="video-section">
            <Card className="video-card">
              <CardContent className="video-content">
                {videoFrame ? (
                  <img 
                    src={`data:image/jpeg;base64,${videoFrame}`}
                    alt="Video feed"
                    className="video-frame"
                    data-testid="video-frame"
                  />
                ) : (
                  <div className="video-placeholder" data-testid="video-placeholder">
                    <Camera className="placeholder-icon" />
                    <p>No video feed</p>
                    <Button onClick={connectWebSocket} data-testid="connect-btn">
                      Connect Camera
                    </Button>
                  </div>
                )}
                
                {/* Alert Overlay */}
                {alertLevel !== 'none' && (
                  <div className={`alert-overlay alert-${alertLevel}`} data-testid="alert-overlay">
                    <AlertTriangle size={48} />
                    <span>{alertLevel === 'critical' ? 'COLLISION RISK!' : 'CAUTION'}</span>
                  </div>
                )}
                
                {/* GPS Overlay */}
                {gpsData.latitude !== 0 && (
                  <div className="gps-overlay" data-testid="gps-overlay">
                    <MapPin size={16} />
                    <span>{gpsData.latitude.toFixed(6)}, {gpsData.longitude.toFixed(6)}</span>
                  </div>
                )}
                
                {/* FPS Counter */}
                {isConnected && (
                  <div className="fps-counter" data-testid="fps-counter">
                    {fps.toFixed(1)} FPS
                  </div>
                )}
              </CardContent>
            </Card>
          </div>

          {/* Control Panel */}
          <div className="control-section">
            {/* Camera Selection */}
            <Card className="control-card">
              <CardHeader>
                <CardTitle className="control-title">
                  <Camera size={20} />
                  Camera Source
                </CardTitle>
              </CardHeader>
              <CardContent className="control-content">
                <Select value={cameraSource} onValueChange={handleCameraConnect}>
                  <SelectTrigger data-testid="camera-selector">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="local">Local Webcam</SelectItem>
                    <SelectItem value="usb">USB Camera</SelectItem>
                    <SelectItem value="mobile">Mobile IP Stream</SelectItem>
                  </SelectContent>
                </Select>
                
                {cameraSource === 'mobile' && (
                  <div className="ip-input-group">
                    <Input
                      placeholder="http://192.168.1.100:8080/video"
                      value={ipStreamUrl}
                      onChange={(e) => setIpStreamUrl(e.target.value)}
                      data-testid="ip-stream-input"
                    />
                    <Button onClick={() => handleCameraConnect('mobile')} data-testid="connect-ip-btn">
                      Connect
                    </Button>
                  </div>
                )}
              </CardContent>
            </Card>

            {/* Model Selection */}
            <Card className="control-card">
              <CardHeader>
                <CardTitle className="control-title">
                  <Activity size={20} />
                  Detection Model
                </CardTitle>
              </CardHeader>
              <CardContent className="control-content">
                <Select value={modelName} onValueChange={handleModelChange}>
                  <SelectTrigger data-testid="model-selector">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="yolov8n.pt">YOLOv8n (Fast)</SelectItem>
                    <SelectItem value="yolov8s.pt">YOLOv8s (Balanced)</SelectItem>
                    <SelectItem value="yolov8m.pt">YOLOv8m (Accurate)</SelectItem>
                    <SelectItem value="yolov8l.pt">YOLOv8l (High Accuracy)</SelectItem>
                  </SelectContent>
                </Select>
              </CardContent>
            </Card>

            {/* Settings */}
            <Card className="control-card">
              <CardHeader>
                <CardTitle className="control-title">
                  <Settings size={20} />
                  Options
                </CardTitle>
              </CardHeader>
              <CardContent className="control-content">
                <div className="option-row">
                  <Label htmlFor="voice-alerts">Voice Alerts</Label>
                  <Switch
                    id="voice-alerts"
                    checked={voiceEnabled}
                    onCheckedChange={setVoiceEnabled}
                    data-testid="voice-alerts-toggle"
                  />
                </div>
                
                <Dialog>
                  <DialogTrigger asChild>
                    <Button variant="outline" className="w-full" data-testid="advanced-settings-btn">
                      Advanced Settings
                    </Button>
                  </DialogTrigger>
                  <DialogContent>
                    <DialogHeader>
                      <DialogTitle>Advanced Settings</DialogTitle>
                    </DialogHeader>
                    <SettingsForm config={config} onUpdate={handleSettingsUpdate} />
                  </DialogContent>
                </Dialog>
              </CardContent>
            </Card>

            {/* Detection Stats */}
            <Card className="control-card">
              <CardHeader>
                <CardTitle className="control-title">
                  <Activity size={20} />
                  Detection Stats
                </CardTitle>
              </CardHeader>
              <CardContent className="control-content">
                <div className="stat-row">
                  <span>Objects Detected:</span>
                  <span className="stat-value" data-testid="detection-count">{detections.length}</span>
                </div>
                <div className="stat-row">
                  <span>Alert Level:</span>
                  <Badge className={getAlertColor()} data-testid="current-alert-level">
                    {alertLevel}
                  </Badge>
                </div>
                <Button 
                  variant="outline" 
                  className="w-full mt-4" 
                  onClick={downloadEvents}
                  data-testid="download-events-btn"
                >
                  Download Event Log
                </Button>
              </CardContent>
            </Card>
          </div>
        </div>
      </main>
    </div>
  );
}

function SettingsForm({ config, onUpdate }) {
  const [focal, setFocal] = useState(config?.focal_length_px || 1200);
  const [critical, setCritical] = useState(config?.critical_distance_m || 5);
  const [caution, setCaution] = useState(config?.caution_distance_m || 8);
  const [cooldown, setCooldown] = useState(config?.alert_cooldown_s || 5);

  const handleSubmit = (e) => {
    e.preventDefault();
    onUpdate({
      focal_length_px: parseInt(focal),
      critical_distance_m: parseFloat(critical),
      caution_distance_m: parseFloat(caution),
      alert_cooldown_s: parseInt(cooldown)
    });
  };

  return (
    <form onSubmit={handleSubmit} className="settings-form">
      <div className="form-group">
        <Label>Focal Length (px)</Label>
        <Input
          type="number"
          value={focal}
          onChange={(e) => setFocal(e.target.value)}
          data-testid="focal-length-input"
        />
      </div>
      
      <div className="form-group">
        <Label>Critical Distance (m)</Label>
        <Input
          type="number"
          step="0.1"
          value={critical}
          onChange={(e) => setCritical(e.target.value)}
          data-testid="critical-distance-input"
        />
      </div>
      
      <div className="form-group">
        <Label>Caution Distance (m)</Label>
        <Input
          type="number"
          step="0.1"
          value={caution}
          onChange={(e) => setCaution(e.target.value)}
          data-testid="caution-distance-input"
        />
      </div>
      
      <div className="form-group">
        <Label>Alert Cooldown (s)</Label>
        <Input
          type="number"
          value={cooldown}
          onChange={(e) => setCooldown(e.target.value)}
          data-testid="cooldown-input"
        />
      </div>
      
      <Button type="submit" className="w-full" data-testid="save-settings-btn">
        Save Settings
      </Button>
    </form>
  );
}

export default App;