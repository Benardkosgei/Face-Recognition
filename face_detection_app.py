#!/usr/bin/env python3
"""
Real-time Face Detection Application using SCRFD_10G_BNKPS
A complete webcam-based face detection app with bounding boxes and landmarks
"""

import cv2
import numpy as np
import onnxruntime as ort
from typing import Tuple, List
import time


class SCRFDDetector:
    """SCRFD Face Detector using ONNX Runtime"""
    
    def __init__(self, model_path: str, conf_thresh: float = 0.5, nms_thresh: float = 0.4):
        """
        Initialize SCRFD detector
        
        Args:
            model_path: Path to the ONNX model file
            conf_thresh: Confidence threshold for detections
            nms_thresh: NMS IoU threshold
        """
        self.conf_thresh = conf_thresh
        self.nms_thresh = nms_thresh
        
        # Initialize ONNX Runtime session
        self.session = ort.InferenceSession(
            model_path,
            providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
        )
        
        # Get model input details
        self.input_name = self.session.get_inputs()[0].name
        self.input_shape = self.session.get_inputs()[0].shape
        
        # Handle dynamic input dimensions (marked as '?' in ONNX)
        # Set default input size for SCRFD_10G model
        if isinstance(self.input_shape[2], str) or self.input_shape[2] is None:
            self.input_height = 640  # Default height for SCRFD_10G
        else:
            self.input_height = self.input_shape[2]
            
        if isinstance(self.input_shape[3], str) or self.input_shape[3] is None:
            self.input_width = 640   # Default width for SCRFD_10G
        else:
            self.input_width = self.input_shape[3]
        
        # Get output names
        self.output_names = [output.name for output in self.session.get_outputs()]
        
        print(f"Model loaded: {model_path}")
        print(f"Input shape: {self.input_shape}")
        print(f"Device: {self.session.get_providers()[0]}")
    
    def preprocess(self, image: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Preprocess image for model input
        
        Args:
            image: Input image (BGR)
            
        Returns:
            Preprocessed image tensor and scale factor
        """
        # Get original dimensions
        height, width = image.shape[:2]
        
        # Calculate scale to fit input size while maintaining aspect ratio
        scale = min(self.input_height / height, self.input_width / width)
        new_height = int(height * scale)
        new_width = int(width * scale)
        
        # Resize image
        resized = cv2.resize(image, (new_width, new_height))
        
        # Create padded image
        padded = np.zeros((self.input_height, self.input_width, 3), dtype=np.uint8)
        padded[:new_height, :new_width] = resized
        
        # Convert to RGB and normalize
        padded = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        padded = padded.astype(np.float32)
        
        # Normalize (mean and std for ImageNet)
        padded = (padded - 127.5) / 128.0
        
        # Transpose to NCHW format
        padded = padded.transpose(2, 0, 1)
        padded = np.expand_dims(padded, axis=0)
        
        return padded, scale
    
    def postprocess(self, outputs: List[np.ndarray], scale: float, 
                    img_height: int, img_width: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Postprocess model outputs to get bounding boxes, scores, and landmarks
        
        Args:
            outputs: Model outputs
            scale: Scale factor from preprocessing
            img_height: Original image height
            img_width: Original image width
            
        Returns:
            boxes, scores, landmarks
        """
        boxes_list = []
        scores_list = []
        landmarks_list = []
        
        # SCRFD outputs: scores and bboxes at different scales
        # Typical output format for SCRFD_10G
        fmc = 3  # number of feature map levels
        feat_stride_fpn = [8, 16, 32]
        num_anchors = 2
        
        for idx, stride in enumerate(feat_stride_fpn):
            # Get scores and bbox predictions for this level
            scores = outputs[idx]
            bbox_preds = outputs[idx + fmc]
            
            height = self.input_height // stride
            width = self.input_width // stride
            
            # Generate anchor points
            anchor_centers = np.stack(np.mgrid[:height, :width][::-1], axis=-1).astype(np.float32)
            anchor_centers = (anchor_centers * stride).reshape((-1, 2))
            
            if num_anchors > 1:
                anchor_centers = np.stack([anchor_centers] * num_anchors, axis=1).reshape((-1, 2))
            
            # Process scores
            scores = scores.reshape(-1, 1)
            
            # Process bboxes
            bbox_preds = bbox_preds.reshape(-1, 4)
            
            # Decode bboxes from distance format
            x1 = anchor_centers[:, 0] - bbox_preds[:, 0] * stride
            y1 = anchor_centers[:, 1] - bbox_preds[:, 1] * stride
            x2 = anchor_centers[:, 0] + bbox_preds[:, 2] * stride
            y2 = anchor_centers[:, 1] + bbox_preds[:, 3] * stride
            
            boxes = np.stack([x1, y1, x2, y2], axis=-1)
            
            # Filter by confidence
            keep = scores[:, 0] > self.conf_thresh
            boxes = boxes[keep]
            scores = scores[keep]
            
            boxes_list.append(boxes)
            scores_list.append(scores)
            
            # Handle landmarks if present
            if len(outputs) > fmc * 2:
                kps = outputs[idx + fmc * 2]
                kps = kps.reshape(-1, 10)
                kps = kps[keep]
                
                # Decode landmarks
                for i in range(5):
                    kps[:, i*2] = anchor_centers[keep, 0] + kps[:, i*2] * stride
                    kps[:, i*2+1] = anchor_centers[keep, 1] + kps[:, i*2+1] * stride
                
                landmarks_list.append(kps)
        
        if len(boxes_list) == 0:
            return np.array([]), np.array([]), np.array([])
        
        # Concatenate all levels
        boxes = np.vstack(boxes_list)
        scores = np.vstack(scores_list)
        
        # Scale boxes back to original image size
        boxes /= scale
        boxes[:, 0] = np.clip(boxes[:, 0], 0, img_width)
        boxes[:, 1] = np.clip(boxes[:, 1], 0, img_height)
        boxes[:, 2] = np.clip(boxes[:, 2], 0, img_width)
        boxes[:, 3] = np.clip(boxes[:, 3], 0, img_height)
        
        # Apply NMS
        keep_indices = self.nms(boxes, scores[:, 0], self.nms_thresh)
        boxes = boxes[keep_indices]
        scores = scores[keep_indices]
        
        landmarks = None
        if len(landmarks_list) > 0:
            landmarks = np.vstack(landmarks_list)
            landmarks /= scale
            landmarks = landmarks[keep_indices]
        
        return boxes, scores, landmarks
    
    @staticmethod
    def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> List[int]:
        """Non-Maximum Suppression"""
        x1 = boxes[:, 0]
        y1 = boxes[:, 1]
        x2 = boxes[:, 2]
        y2 = boxes[:, 3]
        
        areas = (x2 - x1) * (y2 - y1)
        order = scores.argsort()[::-1]
        
        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)
            
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            
            w = np.maximum(0.0, xx2 - xx1)
            h = np.maximum(0.0, yy2 - yy1)
            inter = w * h
            
            iou = inter / (areas[i] + areas[order[1:]] - inter)
            
            inds = np.where(iou <= iou_threshold)[0]
            order = order[inds + 1]
        
        return keep
    
    def detect(self, image: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Detect faces in image
        
        Args:
            image: Input image (BGR)
            
        Returns:
            boxes, scores, landmarks
        """
        height, width = image.shape[:2]
        
        # Preprocess
        input_tensor, scale = self.preprocess(image)
        
        # Run inference
        outputs = self.session.run(self.output_names, {self.input_name: input_tensor})
        
        # Postprocess
        boxes, scores, landmarks = self.postprocess(outputs, scale, height, width)
        
        return boxes, scores, landmarks


class FaceDetectionApp:
    """Real-time Face Detection Application"""
    
    def __init__(self, model_path: str):
        """Initialize the application"""
        self.detector = SCRFDDetector(model_path)
        self.cap = None
        self.running = False
        
    def draw_detections(self, image: np.ndarray, boxes: np.ndarray, 
                       scores: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
        """Draw bounding boxes and landmarks on image"""
        output = image.copy()
        
        for i in range(len(boxes)):
            box = boxes[i].astype(int)
            score = scores[i][0]
            
            # Draw bounding box
            cv2.rectangle(output, (box[0], box[1]), (box[2], box[3]), (0, 255, 0), 2)
            
            # Draw confidence score
            label = f'{score:.2f}'
            cv2.putText(output, label, (box[0], box[1] - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            # Draw landmarks if available
            if landmarks is not None and len(landmarks) > i:
                landmark = landmarks[i].reshape(5, 2).astype(int)
                for point in landmark:
                    cv2.circle(output, tuple(point), 2, (0, 0, 255), -1)
        
        return output
    
    def run(self, camera_id: int = 0):
        """Run the face detection application"""
        # Open webcam
        self.cap = cv2.VideoCapture(camera_id)
        
        if not self.cap.isOpened():
            print(f"Error: Could not open camera {camera_id}")
            return
        
        # Set camera resolution
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        
        print("\n=== Real-time Face Detection ===")
        print("Press 'q' to quit")
        print("Press 's' to save current frame")
        print("================================\n")
        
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
            inference_time = time.time() - start_time
            
            # Draw detections
            output = self.draw_detections(frame, boxes, scores, landmarks)
            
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
            
            y_offset = 30
            for text in info_text:
                cv2.putText(output, text, (10, y_offset),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                y_offset += 30
            
            # Show frame
            cv2.imshow('SCRFD Face Detection', output)
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                timestamp = time.strftime("%Y%m%d_%H%M%S")
                filename = f"face_detection_{timestamp}.jpg"
                cv2.imwrite(filename, output)
                print(f"Saved: {filename}")
        
        # Cleanup
        self.cap.release()
        cv2.destroyAllWindows()
        print("\nApplication closed.")


def main():
    """Main function"""
    import sys
    
    # Check if model path is provided
    if len(sys.argv) > 1:
        model_path = sys.argv[1]
    else:
        model_path = "scrfd_10g_bnkps.onnx"
    
    # Check if model file exists
    import os
    if not os.path.exists(model_path):
        print(f"Error: Model file not found: {model_path}")
        print(f"Please provide the path to scrfd_10g_bnkps.onnx")
        print(f"Usage: python {sys.argv[0]} <path_to_model>")
        return
    
    # Create and run application
    try:
        app = FaceDetectionApp(model_path)
        app.run(camera_id=0)
    except KeyboardInterrupt:
        print("\nInterrupted by user")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
