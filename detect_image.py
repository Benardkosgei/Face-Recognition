#!/usr/bin/env python3
"""
Simple Face Detection on Images using SCRFD
Detect faces in a single image or batch process multiple images
"""

import cv2
import sys
import os
from face_detection_app import SCRFDDetector


def detect_faces_in_image(model_path: str, image_path: str, output_path: str = None):
    """
    Detect faces in a single image
    
    Args:
        model_path: Path to SCRFD model
        image_path: Path to input image
        output_path: Path to save output image (optional)
    """
    # Initialize detector
    print(f"Loading model: {model_path}")
    detector = SCRFDDetector(model_path, conf_thresh=0.5, nms_thresh=0.4)
    
    # Load image
    print(f"Loading image: {image_path}")
    image = cv2.imread(image_path)
    
    if image is None:
        print(f"Error: Could not load image {image_path}")
        return
    
    # Detect faces
    print("Detecting faces...")
    boxes, scores, landmarks = detector.detect(image)
    
    print(f"\nFound {len(boxes)} face(s)")
    
    # Print detection details
    for i, (box, score) in enumerate(zip(boxes, scores)):
        x1, y1, x2, y2 = box.astype(int)
        conf = score[0]
        print(f"  Face {i+1}: Position=({x1}, {y1}, {x2}, {y2}), Confidence={conf:.3f}")
    
    # Draw detections
    output = image.copy()
    for i in range(len(boxes)):
        box = boxes[i].astype(int)
        score = scores[i][0]
        
        # Draw bounding box
        cv2.rectangle(output, (box[0], box[1]), (box[2], box[3]), (0, 255, 0), 2)
        
        # Draw confidence score
        label = f'Face {i+1}: {score:.2f}'
        cv2.putText(output, label, (box[0], box[1] - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        # Draw landmarks if available
        if landmarks is not None and len(landmarks) > i:
            landmark = landmarks[i].reshape(5, 2).astype(int)
            for j, point in enumerate(landmark):
                cv2.circle(output, tuple(point), 3, (0, 0, 255), -1)
    
    # Save or display
    if output_path:
        cv2.imwrite(output_path, output)
        print(f"\nOutput saved to: {output_path}")
    else:
        # Display image
        cv2.imshow('Face Detection Result', output)
        print("\nPress any key to close the window...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def batch_process_images(model_path: str, input_dir: str, output_dir: str):
    """
    Batch process multiple images in a directory
    
    Args:
        model_path: Path to SCRFD model
        input_dir: Directory containing input images
        output_dir: Directory to save output images
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Initialize detector once for all images
    print(f"Loading model: {model_path}")
    detector = SCRFDDetector(model_path, conf_thresh=0.5, nms_thresh=0.4)
    
    # Supported image formats
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.webp']
    
    # Find all images
    image_files = []
    for file in os.listdir(input_dir):
        if any(file.lower().endswith(ext) for ext in image_extensions):
            image_files.append(file)
    
    if not image_files:
        print(f"No images found in {input_dir}")
        return
    
    print(f"\nProcessing {len(image_files)} images...")
    print("=" * 50)
    
    total_faces = 0
    
    for i, filename in enumerate(image_files, 1):
        input_path = os.path.join(input_dir, filename)
        output_path = os.path.join(output_dir, f"detected_{filename}")
        
        print(f"\n[{i}/{len(image_files)}] {filename}")
        
        # Load image
        image = cv2.imread(input_path)
        if image is None:
            print(f"  ⚠ Could not load image, skipping...")
            continue
        
        # Detect faces
        boxes, scores, landmarks = detector.detect(image)
        num_faces = len(boxes)
        total_faces += num_faces
        
        print(f"  ✓ Detected {num_faces} face(s)")
        
        # Draw detections
        output = image.copy()
        for j in range(num_faces):
            box = boxes[j].astype(int)
            score = scores[j][0]
            
            cv2.rectangle(output, (box[0], box[1]), (box[2], box[3]), (0, 255, 0), 2)
            label = f'{score:.2f}'
            cv2.putText(output, label, (box[0], box[1] - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            if landmarks is not None and len(landmarks) > j:
                landmark = landmarks[j].reshape(5, 2).astype(int)
                for point in landmark:
                    cv2.circle(output, tuple(point), 2, (0, 0, 255), -1)
        
        # Save output
        cv2.imwrite(output_path, output)
        print(f"  💾 Saved to: {output_path}")
    
    print("\n" + "=" * 50)
    print(f"Processing complete!")
    print(f"Total images processed: {len(image_files)}")
    print(f"Total faces detected: {total_faces}")
    print(f"Average faces per image: {total_faces/len(image_files):.1f}")


def main():
    """Main function"""
    if len(sys.argv) < 3:
        print("Face Detection with SCRFD")
        print("\nUsage:")
        print("  Single image:")
        print("    python detect_image.py <model_path> <image_path> [output_path]")
        print("\n  Batch process:")
        print("    python detect_image.py <model_path> --batch <input_dir> <output_dir>")
        print("\nExamples:")
        print("  python detect_image.py scrfd_10g_bnkps.onnx photo.jpg")
        print("  python detect_image.py scrfd_10g_bnkps.onnx photo.jpg result.jpg")
        print("  python detect_image.py scrfd_10g_bnkps.onnx --batch ./images ./results")
        return
    
    model_path = sys.argv[1]
    
    # Check if model exists
    if not os.path.exists(model_path):
        print(f"Error: Model file not found: {model_path}")
        return
    
    # Batch processing mode
    if len(sys.argv) >= 5 and sys.argv[2] == '--batch':
        input_dir = sys.argv[3]
        output_dir = sys.argv[4]
        
        if not os.path.isdir(input_dir):
            print(f"Error: Input directory not found: {input_dir}")
            return
        
        batch_process_images(model_path, input_dir, output_dir)
    
    # Single image mode
    else:
        image_path = sys.argv[2]
        output_path = sys.argv[3] if len(sys.argv) > 3 else None
        
        if not os.path.exists(image_path):
            print(f"Error: Image file not found: {image_path}")
            return
        
        detect_faces_in_image(model_path, image_path, output_path)


if __name__ == "__main__":
    main()
