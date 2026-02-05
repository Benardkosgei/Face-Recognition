# Real-time Face Detection and Recognition with SCRFD

A complete real-time face detection and recognition application using the SCRFD_10G_BNKPS model with ONNX Runtime and ArcFace embeddings.

## 🌐 Django Web Interface (NEW!)

This project now includes a modern web interface built with Django! Access face recognition through your browser with:

- 📱 **Responsive web UI** - Works on desktop and mobile
- 🎥 **Real-time camera feed** - Live face detection in browser
- 👤 **Face learning interface** - Add new people via web form
- 📊 **Live statistics** - FPS counter and face count
- 🎨 **Modern design** - Beautiful gradient UI with smooth animations
- 🔌 **REST API** - Full API for integration with other applications

### Quick Start (Web Interface)
```bash
# Install Django dependencies
pip install -r django_requirements.txt

# Run database migrations
python manage.py migrate

# Start the web server
python manage.py runserver

# Open browser to http://127.0.0.1:8000/
```

## Features

### Face Detection
- ✨ Real-time face detection from webcam
- 📦 Bounding boxes around detected faces
- 🎯 Facial landmark detection (5 key points)
- ⚡ Optimized inference with ONNX Runtime
- 💾 Screenshot capture functionality
- 📊 Live FPS and performance metrics

### Face Recognition (NEW!)
- 🔍 Real-time face recognition and identification
- 👤 Learn and store new faces in database
- 🎨 Visual distinction between known and unknown faces
- 💾 Persistent face database with JSON storage
- 🔄 Multiple embedding samples per person for better accuracy
- ⚙️ Adjustable recognition threshold

## Requirements

- Python 3.8 or higher
- Webcam/camera device
- SCRFD_10G_BNKPS.onnx model file
- ArcFace model file (for recognition features)

## Installation

1. **Clone or download this project**

2. **Install dependencies:**
```bash
pip install -r requirements.txt
```

3. **For GPU acceleration (optional but recommended):**
```bash
pip uninstall onnxruntime
pip install onnxruntime-gpu
```

4. **Download models:**

**Face Detection Model (Required):**
- Download `scrfd_10g_bnkps.onnx` from [InsightFace Model Zoo](https://github.com/deepinsight/insightface/tree/master/model_zoo)

**Face Recognition Model (Optional):**
- Use the setup script: `python setup_face_recognition.py`
- Or manually download ArcFace models from [InsightFace Releases](https://github.com/deepinsight/insightface/releases)

## Usage

### Face Detection Only

```bash
python face_detection_app.py
```

### Face Recognition (Recommended)

```bash
python face_recognition_app.py scrfd_10g_bnkps.onnx arcface_r50_v1.onnx
```

### Setup Face Recognition Models

```bash
python setup_face_recognition.py
```

### Single Image Detection

```bash
python detect_image.py scrfd_10g_bnkps.onnx photo.jpg
```

### Batch Image Processing

```bash
python detect_image.py scrfd_10g_bnkps.onnx --batch ./input_images ./output_images
```

## Controls

### Face Detection App
- **Press 'q'**: Quit the application
- **Press 's'**: Save current frame as image

### Face Recognition App
- **Press 'q'**: Quit the application
- **Press 's'**: Save current frame as image
- **Press 'l'**: Enter learning mode (add new face)
- **Press 'r'**: Recognition mode (default)
- **Press 'd'**: Show face database
- **Press 'c'**: Clear face database

## How It Works

### Face Detection Pipeline

1. **Preprocessing**: Resize and normalize input frame
2. **Inference**: Run SCRFD model to detect faces
3. **Postprocessing**: Apply NMS and scale boxes back to original size
4. **Visualization**: Draw boxes and landmarks on frame

### Face Recognition Pipeline

1. **Face Detection**: Detect faces using SCRFD
2. **Face Cropping**: Extract face regions with margin
3. **Embedding Extraction**: Generate face embeddings using ArcFace
4. **Face Matching**: Compare embeddings with database
5. **Identification**: Display recognized names or "Unknown"

### Visual Indicators

- **Green boxes**: Recognized faces with names
- **Yellow boxes**: Unknown faces
- **Red dots**: Facial landmarks (5 keypoints)
- **Confidence scores**: Detection confidence

## Face Database

The face recognition system maintains a JSON database (`face_database.json`) that stores:
- Person names
- Face embeddings (up to 5 per person)
- Sample counts

### Adding New Faces

1. Press 'l' to enter learning mode
2. Enter the person's name
3. Show face to camera (multiple angles recommended)
4. Press 'r' to return to recognition mode

### Database Management

- View database: Press 'd' during runtime
- Clear database: Press 'c' during runtime
- Manual editing: Edit `face_database.json` file

## Performance

Expected performance on different hardware:

| Hardware | Detection FPS | Recognition FPS |
|----------|---------------|-----------------|
| CPU (Intel i7) | 15-25 | 8-15 |
| GPU (NVIDIA RTX 3060) | 60+ | 30+ |
| GPU (NVIDIA RTX 4090) | 100+ | 60+ |

## Configuration

### Detection Parameters

```python
detector = SCRFDDetector(
    model_path="scrfd_10g_bnkps.onnx",
    conf_thresh=0.5,  # Confidence threshold (0.0-1.0)
    nms_thresh=0.4    # NMS IoU threshold
)
```

### Recognition Parameters

```python
# In FaceDatabase.recognize_face()
threshold=0.6  # Recognition similarity threshold (0.0-1.0)
```

- **Higher threshold**: More strict recognition (fewer false positives)
- **Lower threshold**: More lenient recognition (may include false positives)

## Troubleshooting

### Camera Issues
- Check if another application is using the webcam
- Try different camera IDs: `app.run(camera_id=1)`
- Verify camera permissions

### Performance Issues
- Install GPU version: `pip install onnxruntime-gpu`
- Reduce camera resolution
- Use lighter ArcFace model (R18 instead of R50)

### Recognition Issues
- Ensure good lighting conditions
- Add multiple face samples per person
- Adjust recognition threshold
- Check face database with 'd' key

### Model Issues
- Verify model files exist and are not corrupted
- Check model compatibility with ONNX Runtime version
- Download models using the setup script

## Advanced Usage

### Custom Integration

```python
from face_recognition_app import FaceRecognitionApp, FaceDatabase, FaceEmbedder
import cv2

# Initialize components
app = FaceRecognitionApp("scrfd_10g_bnkps.onnx", "arcface_r50_v1.onnx")

# Process single image
image = cv2.imread("photo.jpg")
boxes, scores, landmarks = app.detector.detect(image)

# Extract embeddings
for box in boxes:
    face_crop = app.crop_face(image, box)
    embedding = app.embedder.extract_embedding(face_crop)
    name, confidence = app.database.recognize_face(embedding)
    print(f"Recognized: {name} (confidence: {confidence:.2f})")
```

### Batch Face Recognition

```python
import glob
from face_recognition_app import FaceRecognitionApp

app = FaceRecognitionApp("scrfd_10g_bnkps.onnx", "arcface_r50_v1.onnx")

for image_path in glob.glob("photos/*.jpg"):
    image = cv2.imread(image_path)
    boxes, scores, landmarks = app.detector.detect(image)
    
    for box in boxes:
        face_crop = app.crop_face(image, box)
        embedding = app.embedder.extract_embedding(face_crop)
        name, conf = app.database.recognize_face(embedding)
        print(f"{image_path}: {name or 'Unknown'} ({conf:.2f})")
```

## Model Information

### SCRFD Detection Model
- **Name**: SCRFD_10G_BNKPS
- **Input Size**: 640x640 (dynamic, auto-scaled)
- **Outputs**: Bounding boxes, confidence scores, facial landmarks

### ArcFace Recognition Models
- **ArcFace R50**: Best accuracy, moderate speed
- **ArcFace R18**: Good speed, lower accuracy
- **Input Size**: 112x112
- **Output**: 512-dimensional face embedding

## File Structure

```
face_recognition/
├── face_detection_app.py      # Basic face detection
├── face_recognition_app.py    # Face recognition with database
├── detect_image.py           # Single/batch image processing
├── setup_face_recognition.py # Model download helper
├── requirements.txt          # Python dependencies
├── README.md                # This file
├── scrfd_10g_bnkps.onnx     # Detection model (download)
├── arcface_r50_v1.onnx      # Recognition model (download)
└── face_database.json       # Face database (auto-created)
```

## License

This code is provided as-is for educational and research purposes. The SCRFD and ArcFace models have their own licenses from InsightFace.

## Credits

- SCRFD Model: [InsightFace](https://github.com/deepinsight/insightface)
- ArcFace Model: [InsightFace](https://github.com/deepinsight/insightface)
- ONNX Runtime: [Microsoft](https://onnxruntime.ai/)

## Support

For issues or questions:
1. Check the troubleshooting section
2. Verify all dependencies and models are installed
3. Test with face detection only first
4. Check face database integrity

Enjoy real-time face recognition! 🎯👤

## 🔄 Git Setup

This project is ready for version control with Git. A comprehensive `.gitignore` file is included.

### Initialize Repository
```bash
git init
git add .
git commit -m "Initial commit: Django Face Recognition Web Application"
```

### What's Tracked
- ✅ All Python source code
- ✅ Django configuration and templates  
- ✅ Documentation and requirements
- ❌ Virtual environment (venv/)
- ❌ Database files (db.sqlite3)
- ❌ ONNX model files (too large)
- ❌ Generated images and cache files

### Model Files Note
ONNX model files are excluded from Git due to size. After cloning:
1. Download `scrfd_10g_bnkps.onnx` from [InsightFace Model Zoo](https://github.com/deepinsight/insightface/tree/master/model_zoo)
2. Place in project root directory
3. Optionally download ArcFace models for advanced recognition

See `git_setup.md` for detailed Git configuration instructions.

## 🚀 Deployment

### Development
- Use `python manage.py runserver` for development
- Access at `http://127.0.0.1:8000/`

### Production
- Configure proper WSGI server (Gunicorn, uWSGI)
- Set up reverse proxy (Nginx)
- Use PostgreSQL or MySQL database
- Configure static file serving
- Set up SSL certificates

## 📁 Project Structure

```
face-recognition-django/
├── manage.py                 # Django management script
├── face_recognition_web/     # Django project settings
├── face_recognition/         # Django app for face recognition
│   ├── models.py            # Database models
│   ├── views.py             # API endpoints and web views
│   ├── templates/           # HTML templates
│   └── admin.py             # Django admin configuration
├── face_detection_app.py     # Original face detection script
├── simple_face_recognition.py # Simple face recognition implementation
├── requirements.txt          # Core Python dependencies
├── django_requirements.txt   # Django-specific dependencies
└── .gitignore               # Git ignore rules
```