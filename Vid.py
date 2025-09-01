import os
import cv2
import numpy as np
import tempfile
from PyQt5.QtCore import QThread, pyqtSignal, QObject
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import QApplication
from ultralytics import YOLO
import time
import pygame.mixer

class VideoThread(QThread):
    
    update_frame = pyqtSignal(np.ndarray)
    update_detections = pyqtSignal(list)
    update_fps = pyqtSignal(float)

    def __init__(self, model_path, target_classes, confidence_threshold):
        super().__init__()
        self.model_path = model_path
        self.target_classes = target_classes
        self.confidence_threshold = confidence_threshold
        self.running = False
        self.mode = "webcam"  # or "image"
        self.image = None

    def load_model(self):
        try:
            self.model = YOLO(self.model_path)
            return True
        except Exception as e:
            print(f"Error loading model: {str(e)}")
            return False

    def update_settings(self, target_classes, confidence_threshold):
        self.target_classes = target_classes
        self.confidence_threshold = confidence_threshold

    def set_image(self, image):
        self.image = image
        self.mode = "image"
        if not self.running:
            self.start()

    def set_webcam(self):
        self.mode = "webcam"
        if not self.running:
            self.start()

    def run(self):
        if not self.load_model():
            return

        self.running = True

        
        if self.mode == "webcam":
            cap = cv2.VideoCapture(0)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

            while self.running and self.mode == "webcam":
                ret, frame = cap.read()
                if not ret:
                    break

                start_time = time.time()
                processed_frame, detections = self.process_frame(frame)
                fps = 1.0 / (time.time() - start_time)

                self.update_frame.emit(processed_frame)
                self.update_detections.emit(detections)
                self.update_fps.emit(fps)

                
                time.sleep(0.01)

            if cap.isOpened():
                cap.release()

        
        elif self.mode == "image" and self.image is not None:
            start_time = time.time()
            processed_frame, detections = self.process_frame(self.image)
            process_time = time.time() - start_time

            self.update_frame.emit(processed_frame)
            self.update_detections.emit(detections)
            

    def process_frame(self, frame):
        """Process a single frame for object detection."""
        
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        start_time = time.time()
        results = self.model(frame_rgb)
        detections = []
        boxes = results[0].boxes if hasattr(results[0], 'boxes') else []

        for box in boxes:
            
            conf = float(box.conf[0])
            
            cls_id = int(box.cls[0])
            cls_name = self.model.names[cls_id].lower()

            
            if conf > self.confidence_threshold and cls_name in self.target_classes:
                
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                detections.append({
                    'class': cls_name,
                    'confidence': conf,
                    'bbox': (x1, y1, x2, y2)
                })

        
        frame_copy = frame.copy()
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            cls_name = det['class']
            conf = det['confidence']

           
            color_map = {
                'car': (0, 255, 0),      # Green
                'cat': (255, 0, 0),      # Blue
                'person': (0, 0, 255),   # Red
                'dog': (255, 255, 0)     # Cyan
            }
            color = color_map.get(cls_name, (255, 255, 255))

            
            cv2.rectangle(frame_copy, (x1, y1), (x2, y2), color, 2)

            
            label = f"{cls_name.title()}: {conf:.2f}"
            (text_width, text_height), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
            )
            cv2.rectangle(
                frame_copy,
                (x1, y1 - text_height - 10),
                (x1 + text_width, y1),
                color,
                -1
            )
            cv2.putText(
                frame_copy, label, (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (0, 0, 0), 1, cv2.LINE_AA
            )

        return frame_copy, detections

    def stop(self):
        self.running = False
        self.wait()


class SoundManager:
    

    def __init__(self, target_classes=None, custom_alert_path=None):
        pygame.mixer.init()
        self.target_classes = target_classes or ["car", "cat", "person", "dog"]
        self.target_classes = [cls.lower() for cls in self.target_classes]
        self.custom_alert_path = custom_alert_path
        self.last_alert_time = {cls: 0 for cls in self.target_classes}
        self.alert_cooldown = 3 
        self.is_alert_playing = False
        self.temp_dir = tempfile.mkdtemp()
        self.setup_sounds()

    def setup_sounds(self):
        """Set up alert sounds for each target class."""
        self.sounds = {}
        
        if self.custom_alert_path and os.path.exists(self.custom_alert_path):
            try:
                
                custom_sound = pygame.mixer.Sound(self.custom_alert_path)
                for cls in self.target_classes:
                    self.sounds[cls] = custom_sound
                print(f"Custom alert sound loaded from: {self.custom_alert_path}")
                return
            except Exception as e:
                print(f"Error loading custom alert sound: {str(e)}")
        

from PyQt5.QtWidgets import QLabel, QWidget, QVBoxLayout

class MainWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Object Detection Demo")
        self.image_label = QLabel()
        self.image_label.setFixedSize(640, 480)
        layout = QVBoxLayout()
        layout.addWidget(self.image_label)
        self.setLayout(layout)

        
        model_path = "yolov8n.pt"  
        target_classes = ["car", "cat", "person", "dog"]
        confidence_threshold = 0.5

        self.thread = VideoThread(model_path, target_classes, confidence_threshold)
        self.thread.update_frame.connect(self.display_frame)
        self.thread.start()

    def display_frame(self, frame):
        
        rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w
        qt_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qt_image)
        self.image_label.setPixmap(pixmap)

if __name__ == "__main__":
    import sys
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())
