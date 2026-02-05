#!/usr/bin/env python3
"""
Simple Face Recognition using face detection and basic feature matching
Works without external embedding models by using facial landmarks and basic features
"""

import cv2
import numpy as np
import json
import os
import time
from face_detection_app import SCRFDDetector
from typing import Tuple, List, Optional, Dict


class SimpleFaceEmbedder:
    """Simple face feature extractor using basic image features"""
    
    def __init__(self):
        """Initialize simple embedder"""
        self.feature_size = 128
        print("Simple face embedder initialized")
    
    def extract_features(self, face_image: np.ndarray, landmarks: np.ndarray = None) -> np.ndarray:
        """
        Extract simple features from face image
        
        Args:
            face_image: Cropped face image (BGR)
            landmarks: Facial landmarks (5 points)
            
        Returns:
            Feature vector
        """
        # Resize to standard size
        face = cv2.resize(face_image, (112, 112))
        
        # Convert to grayscale
        gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
        
        # Extract features using different methods
        features = []
        
        # 1. Histogram features
        hist = cv2.calcHist([gray], [0], None, [32], [0, 256])
        features.extend(hist.flatten())
        
        # 2. LBP-like features (simplified)
        lbp_features = self._extract_lbp_features(gray)
        features.extend(lbp_features)
        
        # 3. Gradient features
        grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        grad_features = [np.mean(np.abs(grad_x)), np.mean(np.abs(grad_y)), 
                        np.std(grad_x), np.std(grad_y)]
        features.extend(grad_features)
        
        # 4. Landmark-based features if available
        if landmarks is not None and len(landmarks) == 10:  # 5 points * 2 coordinates
            landmark_features = self._extract_landmark_features(landmarks)
            features.extend(landmark_features)
        else:
            # Pad with zeros if no landmarks
            features.extend([0] * 20)
        
        # Convert to numpy array and normalize
        features = np.array(features[:self.feature_size])
        
        # Pad or truncate to fixed size
        if len(features) < self.feature_size:
            features = np.pad(features, (0, self.feature_size - len(features)))
        else:
            features = features[:self.feature_size]
        
        # Normalize
        features = features / (np.linalg.norm(features) + 1e-8)
        
        return features
    
    def _extract_lbp_features(self, gray: np.ndarray) -> List[float]:
        """Extract simplified LBP-like features"""
        features = []
        
        # Divide image into regions and extract local patterns
        h, w = gray.shape
        regions = [
            gray[0:h//2, 0:w//2],      # Top-left
            gray[0:h//2, w//2:w],      # Top-right
            gray[h//2:h, 0:w//2],      # Bottom-left
            gray[h//2:h, w//2:w]       # Bottom-right
        ]
        
        for region in regions:
            if region.size > 0:
                features.extend([
                    np.mean(region),
                    np.std(region),
                    np.median(region)
                ])
            else:
                features.extend([0, 0, 0])
        
        return features
    
    def _extract_landmark_features(self, landmarks: np.ndarray) -> List[float]:
        """Extract features from facial landmarks"""
        if len(landmarks) != 10:
            return [0] * 20
        
        # Reshape to 5 points
        points = landmarks.reshape(5, 2)
        
        features = []
        
        # Distance features between key points
        left_eye = points[0]
        right_eye = points[1]
        nose = points[2]
        left_mouth = points[3]
        right_mouth = points[4]
        
        # Eye distance
        eye_dist = np.linalg.norm(right_eye - left_eye)
        features.append(eye_dist)
        
        # Eye to nose distances
        features.append(np.linalg.norm(nose - left_eye))
        features.append(np.linalg.norm(nose - right_eye))
        
        # Mouth width
        mouth_width = np.linalg.norm(right_mouth - left_mouth)
        features.append(mouth_width)
        
        # Nose to mouth distance
        mouth_center = (left_mouth + right_mouth) / 2
        features.append(np.linalg.norm(nose - mouth_center))
        
        # Ratios (more robust to scale)
        if eye_dist > 0:
            features.append(mouth_width / eye_dist)
            features.append(np.linalg.norm(nose - mouth_center) / eye_dist)
        else:
            features.extend([0, 0])
        
        # Add normalized coordinates
        features.extend(landmarks.tolist())
        
        return features


class SimpleFaceDatabase:
    """Simple face database for storing and matching faces"""
    
    def __init__(self, db_path: str = "simple_face_database.json"):
        """Initialize database"""
        self.db_path = db_path
        self.faces = {}  # {name: {'features': [feature1, feature2, ...], 'count': int}}
        self.load_database()
    
    def load_database(self):
        """Load database from file"""
        if os.path.exists(self.db_path):
            try:
                with open(self.db_path, 'r') as f:
                    data = json.load(f)
                    for name, info in data.items():
                        self.faces[name] = {
                            'features': [np.array(feat) for feat in info['features']],
                            'count': info['count']
                        }
                print(f"Loaded {len(self.faces)} identities from simple database")
            except Exception as e:
                print(f"Error loading database: {e}")
                self.faces = {}
        else:
            print("No existing database found, starting fresh")
    
    def save_database(self):
        """Save database to file"""
        try:
            data = {}
            for name, info in self.faces.items():
                data[name] = {
                    'features': [feat.tolist() for feat in info['features']],
                    'count': info['count']
                }
            
            with open(self.db_path, 'w') as f:
                json.dump(data, f, indent=2)
            print(f"Simple database saved with {len(self.faces)} identities")
        except Exception as e:
            print(f"Error saving database: {e}")
    
    def add_face(self, name: str, features: np.ndarray):
        """Add face features to database"""
        if name not in self.faces:
            self.faces[name] = {'features': [], 'count': 0}
        
        self.faces[name]['features'].append(features)
        self.faces[name]['count'] += 1
        
        # Keep only recent features
        if len(self.faces[name]['features']) > 8:
            self.faces[name]['features'] = self.faces[name]['features'][-8:]
        
        print(f"Added face features for {name} (total: {self.faces[name]['count']})")
        self.save_database()
    
    def recognize_face(self, features: np.ndarray, threshold: float = 0.7) -> Tuple[Optional[str], float]:
        """Recognize face by comparing features"""
        if not self.faces:
            return None, 0.0
        
        best_match = None
        best_similarity = 0.0
        
        for name, info in self.faces.items():
            similarities = []
            for stored_features in info['features']:
                # Use cosine similarity
                similarity = np.dot(features, stored_features)
                similarities.append(similarity)
            
            max_similarity = max(similarities) if similarities else 0.0
            
            if max_similarity > best_similarity:
                best_similarity = max_similarity
                best_match = name
        
        if best_similarity >= threshold:
            return best_match, best_similarity
        else:
            return None, best_similarity
    
    def list_faces(self):
        """List all faces in database"""
        print("\n=== Simple Face Database ===")
        if not self.faces:
            print("No faces in database")
        else:
            for name, info in self.faces.items():
                print(f"  {name}: {info['count']} samples")
        print("============================\n")
    
    def remove_face(self, name: str):
        """Remove face from database"""
        if name in self.faces:
            del self.faces[name]
            self.save_database()
            print(f"Removed {name} from database")
        else:
            print(f"{name} not found in database")


class SimpleFaceRecognitionApp:
    """Simple Face Recognition Application"""
    
    def __init__(self, detection_model_path: str):
        """Initialize the application"""
        self.detector = SCRFDDetector(detection_model_path)
        self.embedder = SimpleFaceEmbedder()
        self.database = SimpleFaceDatabase()
        
        self.cap = None
        self.running = False
        self.learning_mode = False
        self.learning_name = ""
        self.learning_samples = 0
        self.learning_target = 8  # More samples for better accuracy
        self.last_learning_time = 0
        
        print("Simple face recognition initialized")
    
    def crop_face(self, image: np.ndarray, box: np.ndarray, margin: float = 0.3) -> np.ndarray:
        """Crop face from image with margin"""
        h, w = image.shape[:2]
        x1, y1, x2, y2 = box.astype(int)
        
        # Add margin
        face_w = x2 - x1
        face_h = y2 - y1
        margin_w = int(face_w * margin)
        margin_h = int(face_h * margin)
        
        # Expand box with margin
        x1 = max(0, x1 - margin_w)
        y1 = max(0, y1 - margin_h)
        x2 = min(w, x2 + margin_w)
        y2 = min(h, y2 + margin_h)
        
        return image[y1:y2, x1:x2]
    
    def draw_detections(self, image: np.ndarray, boxes: np.ndarray, 
                       scores: np.ndarray, landmarks: np.ndarray,
                       names: List[str] = None) -> np.ndarray:
        """Draw bounding boxes, landmarks, and names on image"""
        output = image.copy()
        
        for i in range(len(boxes)):
            box = boxes[i].astype(int)
            score = scores[i][0]
            
            # Determine color based on recognition
            if names and names[i] and not names[i].startswith("Learning"):
                color = (0, 255, 0)  # Green for recognized faces
                label = f'{names[i]}: {score:.2f}'
            elif names and names[i] and names[i].startswith("Learning"):
                color = (0, 255, 255)  # Yellow for learning mode
                label = names[i]
            else:
                color = (0, 165, 255)  # Orange for unknown faces
                label = f'Unknown: {score:.2f}'
            
            # Draw bounding box
            cv2.rectangle(output, (box[0], box[1]), (box[2], box[3]), color, 2)
            
            # Draw label
            cv2.putText(output, label, (box[0], box[1] - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            # Draw landmarks if available
            if landmarks is not None and len(landmarks) > i:
                landmark = landmarks[i].reshape(5, 2).astype(int)
                for point in landmark:
                    cv2.circle(output, tuple(point), 2, (0, 0, 255), -1)
        
        return output
    
    def run(self, camera_id: int = 0):
        """Run the face recognition application"""
        # Open webcam
        self.cap = cv2.VideoCapture(camera_id)
        
        if not self.cap.isOpened():
            print(f"Error: Could not open camera {camera_id}")
            return
        
        # Set camera resolution
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        
        print("\n=== Simple Face Recognition ===")
        print("Controls:")
        print("  'q' - Quit application")
        print("  's' - Save current frame")
        print("  'l' - Enter learning mode (add new face)")
        print("  'r' - Recognition mode (default)")
        print("  'd' - Show database")
        print("  'c' - Clear database")
        print("===============================\n")
        
        self.database.list_faces()
        
        self.running = True
        frame_count = 0
        fps_start_time = time.time()
        fps = 0
        
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                print("Error: Failed to capture frame")
                break
            
            # Detect faces
            start_time = time.time()
            boxes, scores, landmarks = self.detector.detect(frame)
            
            names = []
            if len(boxes) > 0:
                # Extract features and recognize faces
                for i, box in enumerate(boxes):
                    face_crop = self.crop_face(frame, box)
                    if face_crop.size > 0:
                        # Get landmarks for this face
                        face_landmarks = landmarks[i] if landmarks is not None and len(landmarks) > i else None
                        
                        # Extract features
                        features = self.embedder.extract_features(face_crop, face_landmarks)
                        
                        if self.learning_mode and self.learning_name:
                            # Add face to database with timing control
                            current_time = time.time()
                            if current_time - self.last_learning_time > 1.5:  # Wait 1.5 seconds between samples
                                self.database.add_face(self.learning_name, features)
                                self.learning_samples += 1
                                self.last_learning_time = current_time
                                print(f"Sample {self.learning_samples}/{self.learning_target} collected for {self.learning_name}")
                                
                                if self.learning_samples >= self.learning_target:
                                    print(f"Learning complete for {self.learning_name}!")
                                    print("Press 'r' to return to recognition mode or 'l' to learn another person")
                            
                            names.append(f"Learning: {self.learning_name} ({self.learning_samples}/{self.learning_target})")
                        else:
                            # Recognize face
                            name, confidence = self.database.recognize_face(features)
                            if name:
                                names.append(f"{name} ({confidence:.2f})")
                            else:
                                names.append(None)
                    else:
                        names.append(None)
            
            inference_time = time.time() - start_time
            
            # Draw detections
            output = self.draw_detections(frame, boxes, scores, landmarks, names)
            
            # Calculate FPS
            frame_count += 1
            if frame_count >= 30:
                fps = frame_count / (time.time() - fps_start_time)
                frame_count = 0
                fps_start_time = time.time()
            
            # Draw info overlay
            info_text = [
                f"FPS: {fps:.1f}",
                f"Inference: {inference_time*1000:.1f}ms",
                f"Faces: {len(boxes)}",
                f"Mode: {'LEARNING' if self.learning_mode else 'RECOGNITION'}"
            ]
            
            if self.learning_mode:
                info_text.append(f"Learning: {self.learning_name}")
            
            y_offset = 30
            for i, text in enumerate(info_text):
                # Use different colors for different info
                if "Mode:" in text and self.learning_mode:
                    color = (0, 255, 255)  # Yellow for learning mode
                elif "Learning:" in text:
                    color = (0, 255, 255)  # Yellow for learning name
                else:
                    color = (255, 255, 255)  # White for other info
                    
                cv2.putText(output, text, (10, y_offset),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                y_offset += 30
            
            # Add learning mode banner if active
            if self.learning_mode and self.learning_name:
                banner_text = f"LEARNING MODE: {self.learning_name.upper()}"
                text_size = cv2.getTextSize(banner_text, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 3)[0]
                banner_x = (output.shape[1] - text_size[0]) // 2
                banner_y = 50
                
                # Draw background rectangle
                cv2.rectangle(output, (banner_x - 10, banner_y - 35), 
                             (banner_x + text_size[0] + 10, banner_y + 10), 
                             (0, 255, 255), -1)
                cv2.rectangle(output, (banner_x - 10, banner_y - 35), 
                             (banner_x + text_size[0] + 10, banner_y + 10), 
                             (0, 0, 0), 2)
                
                # Draw text
                cv2.putText(output, banner_text, (banner_x, banner_y),
                           cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 3)
            
            # Show frame
            cv2.imshow('Simple Face Recognition', output)
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                timestamp = time.strftime("%Y%m%d_%H%M%S")
                filename = f"simple_face_recognition_{timestamp}.jpg"
                cv2.imwrite(filename, output)
                print(f"Saved: {filename}")
            elif key == ord('l'):
                # Pause the video feed and get name input
                cv2.destroyWindow('Simple Face Recognition')
                print("\n" + "="*40)
                print("LEARNING MODE")
                print("="*40)
                name = input("Enter name for learning: ").strip()
                if name:
                    self.learning_mode = True
                    self.learning_name = name
                    self.learning_samples = 0  # Reset sample counter
                    self.last_learning_time = 0
                    print(f"Learning mode ON for: {name}")
                    print(f"Will collect {self.learning_target} samples automatically")
                    print("Show your face to the camera from different angles")
                    print("Press 'r' to return to recognition mode")
                else:
                    print("No name entered, staying in recognition mode")
                print("="*40 + "\n")
            elif key == ord('r'):
                self.learning_mode = False
                self.learning_name = ""
                self.learning_samples = 0
                print("Recognition mode ON")
            elif key == ord('d'):
                # Pause video and show database
                cv2.destroyWindow('Simple Face Recognition')
                self.database.list_faces()
                input("Press Enter to continue...")
            elif key == ord('c'):
                # Pause video and confirm database clear
                cv2.destroyWindow('Simple Face Recognition')
                print("\n" + "="*40)
                print("CLEAR DATABASE")
                print("="*40)
                confirm = input("Clear database? (y/N): ").strip().lower()
                if confirm == 'y':
                    self.database.faces = {}
                    self.database.save_database()
                    print("Database cleared")
                else:
                    print("Database not cleared")
                print("="*40 + "\n")
        
        # Cleanup
        self.cap.release()
        cv2.destroyAllWindows()
        print("\nApplication closed.")


def main():
    """Main function"""
    import sys
    
    # Check arguments
    if len(sys.argv) < 2:
        print("Simple Face Recognition Application")
        print("\nUsage:")
        print("  python simple_face_recognition.py <detection_model>")
        print("\nExample:")
        print("  python simple_face_recognition.py scrfd_10g_bnkps.onnx")
        return
    
    detection_model = sys.argv[1]
    
    # Check if detection model exists
    if not os.path.exists(detection_model):
        print(f"Error: Detection model not found: {detection_model}")
        return
    
    # Create and run application
    try:
        app = SimpleFaceRecognitionApp(detection_model)
        app.run(camera_id=0)
    except KeyboardInterrupt:
        print("\nInterrupted by user")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()