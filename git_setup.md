# Git Setup Guide

## 🚀 Initialize Git Repository

Follow these steps to set up your Git repository:

### 1. Initialize Git Repository
```bash
git init
```

### 2. Add All Files
```bash
git add .
```

### 3. Create Initial Commit
```bash
git commit -m "Initial commit: Django Face Recognition Web Application

- Added Django web interface for face recognition
- Integrated SCRFD face detection model
- Added real-time camera feed with face detection
- Implemented face learning and recognition features
- Created responsive web UI with modern design
- Added database models for face storage
- Implemented REST API endpoints
- Added CORS support for web interface"
```

### 4. Add Remote Repository (Optional)
```bash
# Replace with your actual repository URL
git remote add origin https://github.com/yourusername/face-recognition-django.git
```

### 5. Push to Remote Repository (Optional)
```bash
git branch -M main
git push -u origin main
```

## 📁 What's Included in Git

### ✅ **Files that WILL be tracked:**
- All Python source code (.py files)
- Django configuration files
- HTML templates
- Requirements files
- README and documentation
- Database migrations
- Static file configurations

### ❌ **Files that will be IGNORED:**
- Virtual environment (venv/)
- Python cache files (__pycache__/)
- Database files (db.sqlite3)
- ONNX model files (*.onnx) - too large for Git
- Generated media files (*.jpg, *.png, etc.)
- Log files
- IDE configuration files
- Temporary files

## 🔧 **Important Notes:**

### **Model Files:**
The ONNX model files are ignored because they're too large for Git. You'll need to:
1. Download the SCRFD model separately
2. Place it in the project root
3. Update the README with download instructions

### **Face Database:**
The `simple_face_database.json` file is currently tracked. If you want to keep face data private, uncomment this line in .gitignore:
```
# simple_face_database.json
```

### **Environment Variables:**
For production, create a `.env` file for sensitive settings (it's already ignored).

## 📋 **Recommended Repository Structure:**

```
face-recognition-django/
├── .gitignore
├── README.md
├── requirements.txt
├── django_requirements.txt
├── manage.py
├── face_recognition_web/
│   ├── settings.py
│   ├── urls.py
│   └── wsgi.py
├── face_recognition/
│   ├── models.py
│   ├── views.py
│   ├── urls.py
│   ├── admin.py
│   └── templates/
└── docs/
    └── setup_instructions.md
```

## 🎯 **Next Steps After Git Setup:**

1. **Update README.md** with model download instructions
2. **Create documentation** for deployment
3. **Add CI/CD pipeline** (GitHub Actions)
4. **Set up environment variables** for production
5. **Add comprehensive tests**

## 🔒 **Security Reminders:**

- Never commit API keys or secrets
- Use environment variables for sensitive data
- Keep model files in separate storage (Git LFS or cloud storage)
- Review commits before pushing to ensure no sensitive data is included