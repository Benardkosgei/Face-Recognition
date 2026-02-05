from django.shortcuts import render
from django.http import StreamingHttpResponse
from django.views.decorators.csrf import csrf_exempt
from django.conf import settings
from rest_framework.decorators import api_view
from rest_framework.response import Response
from rest_framework import status
import json
import cv2
import numpy as np
import base64
import os
from io import BytesIO
from PIL import Image

# Import our existing face recognition modules
from face_recognition_app import FaceRecognitionApp
from simple_face_recognition import SimpleFaceRecognitionApp
from .models import Person, FaceEmbedding, RecognitionSession, DetectionResult


class WebFaceRecognitionApp:
    """Web-based Face Recognition Application"""
    
    def __init__(self):
        """Initialize the web face recognition app"""
        detection_model = getattr(settings, 'FACE_RECOGNITION_MODELS', {}).get('DETECTION_MODEL', 'scrfd_10g_bnkps.onnx')
        embedding_model = getattr(settings, 'FACE_RECOGNITION_MODELS', {}).get('EMBEDDING_MODEL', None)
        
        if embedding_model and os.path.exists(embedding_model):
            self.app = FaceRecognitionApp(detection_model, embedding_model)
            self.use_advanced = True
        else:
            self.app = SimpleFaceRecognitionApp(detection_model)
            self.use_advanced = False
        
        self.current_session = None
        print(f"Web Face Recognition initialized (Advanced: {self.use_advanced})")
    
    def process_image(self, image_data, learn_mode=False, person_name=None):
        """Process a single image for face detection/recognition"""
        try:
            # Decode base64 image
            if isinstance(image_data, str):
                if image_data.startswith('data:image'):
                    image_data = image_data.split(',')[1]
                image_bytes = base64.b64decode(image_data)
                image = Image.open(BytesIO(image_bytes))
                image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
            else:
                image = image_data
            
            # Detect faces
            boxes, scores, landmarks = self.app.detector.detect(image)
            
            results = []
            for i, box in enumerate(boxes):
                result = {
                    'box': box.tolist(),
                    'score': float(scores[i][0]) if len(scores) > i else 0.0,
                    'landmarks': landmarks[i].tolist() if landmarks is not None and len(landmarks) > i else None,
                    'person': None,
                    'confidence': 0.0
                }
                
                try:
                    if len(boxes) > 0:
                        # Crop face
                        face_crop = self.app.crop_face(image, box)
                        
                        if face_crop is not None and face_crop.shape[0] > 0 and face_crop.shape[1] > 0:
                            if learn_mode and person_name:
                                # Add face to database
                                if self.use_advanced:
                                    embedding = self.app.embedder.extract_embedding(face_crop)
                                    self.app.database.add_face(person_name, embedding)
                                else:
                                    face_landmarks = landmarks[i] if landmarks is not None and len(landmarks) > i else None
                                    features = self.app.embedder.extract_features(face_crop, face_landmarks)
                                    self.app.database.add_face(person_name, features)
                                
                                result['person'] = person_name
                                result['confidence'] = 1.0
                                result['status'] = 'learned'
                            else:
                                # Recognize face
                                if self.use_advanced:
                                    embedding = self.app.embedder.extract_embedding(face_crop)
                                    name, confidence = self.app.database.recognize_face(embedding)
                                else:
                                    face_landmarks = landmarks[i] if landmarks is not None and len(landmarks) > i else None
                                    features = self.app.embedder.extract_features(face_crop, face_landmarks)
                                    name, confidence = self.app.database.recognize_face(features)
                                
                                result['person'] = name
                                result['confidence'] = float(confidence) if confidence else 0.0
                                result['status'] = 'recognized' if name else 'unknown'
                except Exception as face_error:
                    print(f"Error processing face {i}: {face_error}")
                    result['status'] = 'error'
                
                results.append(result)
            
            return {
                'success': True,
                'faces': results,
                'total_faces': len(boxes)
            }
            
        except Exception as e:
            print(f"Process image error: {e}")
            import traceback
            traceback.print_exc()
            return {
                'success': False,
                'error': str(e)
            }


# Global app instance
web_app = WebFaceRecognitionApp()


@api_view(['GET'])
def index(request):
    """Main page view"""
    return render(request, 'face_recognition/index.html')


@csrf_exempt
@api_view(['POST'])
def detect_faces(request):
    """API endpoint to detect faces in an image"""
    try:
        data = json.loads(request.body)
        image_data = data.get('image')
        
        if not image_data:
            return Response({'error': 'No image data provided'}, status=status.HTTP_400_BAD_REQUEST)
        
        result = web_app.process_image(image_data)
        return Response(result)
        
    except Exception as e:
        return Response({'error': str(e)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)


@csrf_exempt
@api_view(['POST'])
def learn_face(request):
    """API endpoint to learn a new face"""
    try:
        data = json.loads(request.body)
        image_data = data.get('image')
        person_name = data.get('name')
        
        if not image_data or not person_name:
            return Response({'error': 'Image data and person name required'}, status=status.HTTP_400_BAD_REQUEST)
        
        result = web_app.process_image(image_data, learn_mode=True, person_name=person_name)
        
        # Also save to Django models
        if result.get('success') and result.get('faces'):
            try:
                person, created = Person.objects.get_or_create(name=person_name)
                
                for face_data in result['faces']:
                    if face_data.get('status') == 'learned':
                        detection = DetectionResult.objects.create(
                            person=person,
                            confidence_score=face_data.get('confidence', 1.0),
                            is_recognized=True
                        )
                        if 'box' in face_data:
                            detection.set_bounding_box(np.array(face_data['box']))
                            detection.save()
            except Exception as db_error:
                print(f"Database error (non-critical): {db_error}")
                # Continue even if database save fails
        
        return Response(result)
        
    except json.JSONDecodeError:
        return Response({'error': 'Invalid JSON data'}, status=status.HTTP_400_BAD_REQUEST)
    except Exception as e:
        print(f"Learn face error: {e}")
        import traceback
        traceback.print_exc()
        return Response({'error': str(e)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)


@api_view(['GET'])
def list_people(request):
    """API endpoint to list all known people"""
    try:
        # Get from Django models
        people = Person.objects.filter(is_active=True)
        people_data = []
        
        for person in people:
            people_data.append({
                'id': person.id,
                'name': person.name,
                'created_at': person.created_at.isoformat(),
                'embedding_count': person.embeddings.count()
            })
        
        # Also get from face database
        if hasattr(web_app.app, 'database'):
            database_people = web_app.app.database.faces
            for name, info in database_people.items():
                # Check if already in Django models
                if not any(p['name'] == name for p in people_data):
                    people_data.append({
                        'id': None,
                        'name': name,
                        'created_at': None,
                        'embedding_count': info['count']
                    })
        
        return Response({
            'success': True,
            'people': people_data,
            'total': len(people_data)
        })
        
    except Exception as e:
        return Response({'error': str(e)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)


@api_view(['DELETE'])
def delete_person(request, person_id):
    """API endpoint to delete a person"""
    try:
        person = Person.objects.get(id=person_id)
        person_name = person.name
        
        # Remove from Django models
        person.delete()
        
        # Remove from face database
        if hasattr(web_app.app, 'database'):
            web_app.app.database.remove_face(person_name)
        
        return Response({
            'success': True,
            'message': f'Person {person_name} deleted successfully'
        })
        
    except Person.DoesNotExist:
        return Response({'error': 'Person not found'}, status=status.HTTP_404_NOT_FOUND)
    except Exception as e:
        return Response({'error': str(e)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)


@csrf_exempt
@api_view(['POST'])
def clear_database(request):
    """API endpoint to clear the face database"""
    try:
        # Clear Django models
        Person.objects.all().delete()
        
        # Clear face database
        if hasattr(web_app.app, 'database'):
            web_app.app.database.faces = {}
            web_app.app.database.save_database()
        
        return Response({
            'success': True,
            'message': 'Database cleared successfully'
        })
        
    except Exception as e:
        return Response({'error': str(e)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)


@api_view(['GET'])
def get_stats(request):
    """API endpoint to get recognition statistics"""
    try:
        stats = {
            'total_people': Person.objects.filter(is_active=True).count(),
            'total_embeddings': FaceEmbedding.objects.count(),
            'total_sessions': RecognitionSession.objects.count(),
            'total_detections': DetectionResult.objects.count(),
            'recent_detections': [],
            'recognition_accuracy': 0.0
        }
        
        # Get recent detections
        recent = DetectionResult.objects.order_by('-timestamp')[:10]
        for detection in recent:
            stats['recent_detections'].append({
                'person': detection.person.name if detection.person else 'Unknown',
                'confidence': detection.confidence_score,
                'timestamp': detection.timestamp.isoformat(),
                'is_recognized': detection.is_recognized
            })
        
        # Calculate recognition accuracy
        total_detections = DetectionResult.objects.count()
        recognized_detections = DetectionResult.objects.filter(is_recognized=True).count()
        
        if total_detections > 0:
            stats['recognition_accuracy'] = (recognized_detections / total_detections) * 100
        
        return Response({
            'success': True,
            'stats': stats
        })
        
    except Exception as e:
        print(f"Stats error: {e}")
        import traceback
        traceback.print_exc()
        return Response({'error': str(e)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)


def video_stream(request):
    """Video streaming endpoint (placeholder for future implementation)"""
    def generate():
        # This would implement real-time video streaming
        # For now, return a placeholder
        yield b'--frame\r\n'
        yield b'Content-Type: image/jpeg\r\n\r\n'
        yield b'\r\n'
    
    return StreamingHttpResponse(generate(), content_type='multipart/x-mixed-replace; boundary=frame')