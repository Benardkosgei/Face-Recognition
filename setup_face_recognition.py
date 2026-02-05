#!/usr/bin/env python3
"""
Setup script for face recognition models
Downloads and sets up required models for face recognition
"""

import os
import requests
from pathlib import Path
import sys


def download_file(url: str, filename: str, description: str = ""):
    """Download a file with progress bar"""
    print(f"Downloading {description or filename}...")
    
    try:
        response = requests.get(url, stream=True)
        response.raise_for_status()
        
        total_size = int(response.headers.get('content-length', 0))
        downloaded = 0
        
        with open(filename, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    
                    if total_size > 0:
                        progress = (downloaded / total_size) * 100
                        print(f"\rProgress: {progress:.1f}% ({downloaded}/{total_size} bytes)", end='')
        
        print(f"\n✓ Downloaded: {filename}")
        return True
        
    except Exception as e:
        print(f"\n✗ Error downloading {filename}: {e}")
        return False


def setup_models():
    """Setup face recognition models"""
    print("=== Face Recognition Model Setup ===\n")
    
    models = {
        "ArcFace R50": {
            "url": "https://github.com/deepinsight/insightface/releases/download/v0.7/arcface_r50_v1.onnx",
            "filename": "arcface_r50_v1.onnx",
            "description": "ArcFace R50 - Good balance of speed and accuracy"
        },
        "ArcFace R18": {
            "url": "https://github.com/deepinsight/insightface/releases/download/v0.7/arcface_r18_v1.onnx", 
            "filename": "arcface_r18_v1.onnx",
            "description": "ArcFace R18 - Fastest, lower accuracy"
        }
    }
    
    print("Available models:")
    for i, (name, info) in enumerate(models.items(), 1):
        print(f"  {i}. {name}: {info['description']}")
    
    print("\nWhich model would you like to download?")
    choice = input("Enter number (1-2) or 'all' for all models: ").strip().lower()
    
    if choice == 'all':
        selected_models = list(models.values())
    elif choice in ['1', '2']:
        selected_models = [list(models.values())[int(choice) - 1]]
    else:
        print("Invalid choice")
        return
    
    print()
    success_count = 0
    
    for model in selected_models:
        if os.path.exists(model['filename']):
            print(f"✓ {model['filename']} already exists, skipping")
            success_count += 1
        else:
            if download_file(model['url'], model['filename'], model['description']):
                success_count += 1
    
    print(f"\n=== Setup Complete ===")
    print(f"Successfully set up {success_count}/{len(selected_models)} models")
    
    if success_count > 0:
        print("\nYou can now run face recognition with:")
        for model in selected_models:
            if os.path.exists(model['filename']):
                print(f"  python face_recognition_app.py scrfd_10g_bnkps.onnx {model['filename']}")


def check_requirements():
    """Check if required packages are installed"""
    required_packages = ['requests', 'opencv-python', 'numpy', 'onnxruntime']
    missing_packages = []
    
    for package in required_packages:
        try:
            if package == 'opencv-python':
                import cv2
            elif package == 'onnxruntime':
                import onnxruntime
            elif package == 'requests':
                import requests
            elif package == 'numpy':
                import numpy
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        print("Missing required packages:")
        for package in missing_packages:
            print(f"  - {package}")
        print(f"\nInstall them with: pip install {' '.join(missing_packages)}")
        return False
    
    return True


def main():
    """Main function"""
    print("Face Recognition Setup Tool\n")
    
    # Check requirements
    if not check_requirements():
        return
    
    # Check if detection model exists
    if not os.path.exists("scrfd_10g_bnkps.onnx"):
        print("Warning: scrfd_10g_bnkps.onnx not found in current directory")
        print("Make sure you have the face detection model first")
        print()
    
    # Setup models
    setup_models()


if __name__ == "__main__":
    main()