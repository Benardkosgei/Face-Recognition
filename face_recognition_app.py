#!/usr/bin/env python3
"""
Real-time Face Recognition Application
Combines SCRFD face detection with face recognition capabilities
"""

import cv2
import numpy as np
import onnxruntime as ort
from typing import Tuple, List, Dict, Optional
import time
import os
import pickle
import json
from pathlib import Path
from face_detection_app import SCRFDDetector


class FaceEmbedder:
    """Face embedding extractor using ArcFace or similar model"""
    
    def __init__(self, model_path: str):
        """
        Initialize face embedder
        
        Args:
            model_path: Path to face embedding ONNX model
        """
        self.session = ort.InferenceSession(
            model_path,
            providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
        )
        
        self.input_name = self.session.get_inputs()[0].name
        self.input_shape = self.session.get_inputs()[0].shape
        self.input_size = (112, 112)  # Standard size for face embedding models
        
        print(f"Face embedder loaded: {model_path}")
        print(f"Input shape: {self.input_shape}")
    
    def preprocess_face(self, face_image: np.ndarray) -> np.ndarray:
        """
        Preprocess face image for embedding extraction
        
        Args:
            face_image: Cropped face image (BGR)
            
        Returns:
            Preprocessed face tensor
        """
        # Resize to model input size
        face = cv2.resize(face_image, self.input_size)
        
        # Convert to RGB
        face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
        
        # Normalize
        face = face.astype(np.float32)
        face = (face - 127.5) / 128.0
        
        # Transpose to CHW format
        face = face.transpose(2, 0, 1)
        face = np.expand_dims(face, axis=0)
        
        return face
    
    def extract_embedding(self, face_image: np.ndarray) -> np.ndarray:
        """
        Extract face embedding
        
        Args:
            face_image: Cropped face image (BGR)
            
        Returns:
            Face embedding vector
        """
        # Preprocess
        input_tensor = self.preprocess_face(face_image)
        
        # Run inference
        embedding = self.session.run(None, {self.input_name: input_tensor})[0]
        
        # Normalize embedding
        embedding = embedding / np.linalg.norm(embedding)
        
        return embedding.flatten()


class FaceDatabase:
    """Face database for storing and matching known faces"""
    
    def __init__(self, db_path: str = "face_database.json"):
        """
        Initialize face database
        
        Args:
            db_path: Path to database file
        """
        self.db_path = db_path
        self.faces = {}  # {name: {'embeddings': [embedding1, embedding2, ...], 'count': int}}
        self.load_database()
    
    def load_database(self):
        """Load face database from file"""
        if os.path.exists(self.db_path):
            try:
                with open(self.db_path, 'r') as f:
                    data = json.load(f)
                    # Convert embeddings back to numpy arrays
                    for name, info in data.items():
                        self.faces[name] = {
                            'embeddings': [np.array(emb) for emb in info['embeddings']],
                            'count': info['count']
                        }
                print(f"Loaded {len(self.faces)} identities from database")
            except Exception as e:
                print(f"Error loading database: {e}")
                self.faces = {}
        else:
            print("No existing database found, starting fresh")
    
    def save_database(self):
        """Save face database to file"""
        try:
            # Convert numpy arrays to lists for JSON serialization
            data = {}
            for name, info in self.faces.items():
                data[name] = {
                    'embeddings': [emb.tolist() for emb in info['embeddings']],
                    'count': info['count']
                }
            
            with open(self.db_path, 'w') as f:
                json.dump(data, f, indent=2)
            print(f"Database saved with {len(self.faces)} identities")
        except Exception as e:
            print(f"Error saving database: {e}")
    
    def add_face(self, name: str, embedding: np.ndarray):
        """
        Add a face to the database
        
        Args:
            name: Person's name
            embedding: Face embedding vector
        """
        if name not in self.faces:
            self.faces[name] = {'embeddings': [], 'count': 0}
        
        self.faces[name]['embeddings'].append(embedding)
        self.faces[name]['count'] += 1
        
        # Keep only the most recent 5 embeddings per person
        if len(self.faces[name]['embeddings']) > 5:
            self.faces[name]['embeddings'] = self.faces[name]['embeddings'][-5:]
        
        print(f"Added face for {name} (total: {self.faces[name]['count']})")
        self.save_database()
    
    def recognize_face(self, embedding: np.ndarray, threshold: float = 0.6) -> Tuple[Optional[str], float]:
        """
        Recognize a face by comparing with database
        
        Args:
            embedding: Face embedding to match
            threshold: Similarity threshold for recognition
            
        Returns:
            (name, confidence) or (None, 0) if no match
        """
        if not self.faces:
            return None, 0.0
        
        best_match = None
        best_similarity = 0.0
        
        for name, info in self.faces.items():
            # Calculate similarity with all stored embeddings for this person
            similarities = []
            for stored_embedding in info['embeddings']:
                similarity = np.dot(embedding, stored_embedding)
                similarities.append(similarity)
            
            # Use the maximum similarity
            max_similarity = max(similarities)
            
            if max_similarity > best_similarity:
                best_similarity = max_similarity
                best_match = name
        
        if best_similarity >= threshold:
            return best_match, best_similarity
        else:
            return None, best_similarity
    
    def list_faces(self):
        """List all faces in database"""
        print("\n=== Face Database ===")
        if not self.faces:
            print("No faces in database")
        else:
            for name, info in self.faces.items():
                print(f"  {name}: {info['count']} samples")
        print("====================\n")
    
    def remove_face(self, name: str):
        """Remove a face from database"""
        if name in self.faces:
            del self.faces[name]
            self.save_database()
            print(f"Removed {name} from database")
        else:
            print(f"{name} not found in database")


class FaceRecognitionApp:
    """Real-time Face Recognition Application"""
    
    def __init__(self, detection_model_path: str, embedding_model_path: str = None):
        """
        Initialize the application
        
        Args:
            detection_model_path: Path to SCRFD detection model
            embedding_model_path: Path to face embedding model (optional)
        """
        self.detector = SCRFDDetector(detection_model_path)
        
        # Initialize embedder if model is provided
        self.embedder = None
        if embedding_model_path and os.path.exists(embedding_model_path):
            try:
                self.embedder = FaceEmbedder(embedding_model_path)
                self.database = FaceDatabase()
                print("Face recognition enabled")
            except Exception as e:
                print(f"Could not load embedding model: {e}")
                print("Running in detection-only mode")
        else:
            print("No embedding model provided, running in detection-only mode")
        
        self.cap = None
        self.running = False
        self.learning_mode = False
        self.learning_name = ""
        self.learning_samples = 0
        self.learning_target = 5  # Number of samples to collect
        self.last_learning_time = 0  # To space out sample collection
    
    def crop_face(self, image: np.ndarray, box: np.ndarray, margin: float = 0.2) -> np.ndarray:
        """
        Crop face from image with margin
        
        Args:
            image: Full image
            box: Face bounding box [x1, y1, x2, y2]
            margin: Margin around face (0.2 = 20%)
            
        Returns:
            Cropped face image
        """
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
            if names and names[i]:
                color = (0, 255, 0)  # Green for recognized faces
                label = f'{names[i]}: {score:.2f}'
            else:
                color = (0, 255, 255)  # Yellow for unknown faces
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
        
        print("\n=== Real-time Face Recognition ===")
        print("Controls:")
        print("  'q' - Quit application")
        print("  's' - Save current frame")
        if self.embedder:
            print("  'l' - Enter learning mode (add new face)")
            print("  'r' - Recognize mode (default)")
            print("  'd' - Show database")
            print("  'c' - Clear database")
        print("===================================\n")
        
        if self.embedder:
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
            if self.embedder and len(boxes) > 0:
                # Extract embeddings and recognize faces
                for box in boxes:
                    face_crop = self.crop_face(frame, box)
                    if face_crop.size > 0:
                        embedding = self.embedder.extract_embedding(face_crop)
                        
                        if self.learning_mode and self.learning_name:
                            # Add face to database with timing control
                            current_time = time.time()
                            if current_time - self.last_learning_time > 1.0:  # Wait 1 second between samples
                                self.database.add_face(self.learning_name, embedding)
                                self.learning_samples += 1
                                self.last_learning_time = current_time
                                print(f"Sample {self.learning_samples}/{self.learning_target} collected for {self.learning_name}")
                                
                                if self.learning_samples >= self.learning_target:
                                    print(f"Learning complete for {self.learning_name}!")
                                    print("Press 'r' to return to recognition mode or 'l' to learn another person")
                            
                            names.append(f"Learning: {self.learning_name} ({self.learning_samples}/{self.learning_target})")
                        else:
                            # Recognize face
                            name, confidence = self.database.recognize_face(embedding)
                            names.append(name)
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
                f"Faces: {len(boxes)}"
            ]
            
            if self.embedder:
                mode = "LEARNING" if self.learning_mode else "RECOGNITION"
                info_text.append(f"Mode: {mode}")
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
            cv2.imshow('Face Recognition', output)
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                timestamp = time.strftime("%Y%m%d_%H%M%S")
                filename = f"face_recognition_{timestamp}.jpg"
                cv2.imwrite(filename, output)
                print(f"Saved: {filename}")
            elif self.embedder:
                if key == ord('l'):
                    # Pause the video feed and get name input
                    cv2.destroyWindow('Face Recognition')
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
                    cv2.destroyWindow('Face Recognition')
                    self.database.list_faces()
                    input("Press Enter to continue...")
                elif key == ord('c'):
                    # Pause video and confirm database clear
                    cv2.destroyWindow('Face Recognition')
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


def download_arcface_model():
    """Download ArcFace model for face recognition"""
    print("To enable face recognition, you need a face embedding model.")
    print("You can download ArcFace models from:")
    print("1. https://github.com/deepinsight/insightface/tree/master/model_zoo")
    print("2. https://drive.google.com/drive/folders/1omzvXV_djVIW2A7I09DWMe9JR-9o_MYh")
    print("\nRecommended models:")
    print("- arcface_r100_v1.onnx (best accuracy)")
    print("- arcface_r50_v1.onnx (good balance)")
    print("- arcface_r18_v1.onnx (fastest)")


def main():
    """Main function"""
    import sys
    
    # Check arguments
    if len(sys.argv) < 2:
        print("Face Recognition Application")
        print("\nUsage:")
        print("  python face_recognition_app.py <detection_model> [embedding_model]")
        print("\nExamples:")
        print("  python face_recognition_app.py scrfd_10g_bnkps.onnx")
        print("  python face_recognition_app.py scrfd_10g_bnkps.onnx arcface_r50_v1.onnx")
        print()
        download_arcface_model()
        return
    
    detection_model = sys.argv[1]
    embedding_model = sys.argv[2] if len(sys.argv) > 2 else None
    
    # Check if detection model exists
    if not os.path.exists(detection_model):
        print(f"Error: Detection model not found: {detection_model}")
        return
    
    # Check embedding model
    if embedding_model and not os.path.exists(embedding_model):
        print(f"Warning: Embedding model not found: {embedding_model}")
        print("Running in detection-only mode")
        embedding_model = None
    
    if not embedding_model:
        print("No embedding model provided.")
        download_arcface_model()
        print("\nContinuing in detection-only mode...")
    
    # Create and run application
    try:
        app = FaceRecognitionApp(detection_model, embedding_model)
        app.run(camera_id=0)
    except KeyboardInterrupt:
        print("\nInterrupted by user")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()