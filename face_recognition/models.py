from django.db import models
from django.contrib.auth.models import User
import json


class Person(models.Model):
    """Model to store person information"""
    name = models.CharField(max_length=100, unique=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)
    is_active = models.BooleanField(default=True)
    
    def __str__(self):
        return self.name
    
    class Meta:
        ordering = ['name']


class FaceEmbedding(models.Model):
    """Model to store face embeddings for each person"""
    person = models.ForeignKey(Person, on_delete=models.CASCADE, related_name='embeddings')
    embedding_data = models.TextField()  # JSON string of the embedding array
    confidence_score = models.FloatField(default=0.0)
    created_at = models.DateTimeField(auto_now_add=True)
    
    def set_embedding(self, embedding_array):
        """Store embedding array as JSON string"""
        self.embedding_data = json.dumps(embedding_array.tolist())
    
    def get_embedding(self):
        """Retrieve embedding array from JSON string"""
        import numpy as np
        return np.array(json.loads(self.embedding_data))
    
    def __str__(self):
        return f"{self.person.name} - Embedding {self.id}"
    
    class Meta:
        ordering = ['-created_at']


class RecognitionSession(models.Model):
    """Model to track recognition sessions"""
    session_id = models.CharField(max_length=100, unique=True)
    started_at = models.DateTimeField(auto_now_add=True)
    ended_at = models.DateTimeField(null=True, blank=True)
    total_detections = models.IntegerField(default=0)
    total_recognitions = models.IntegerField(default=0)
    
    def __str__(self):
        return f"Session {self.session_id}"
    
    class Meta:
        ordering = ['-started_at']


class DetectionResult(models.Model):
    """Model to store individual detection results"""
    session = models.ForeignKey(RecognitionSession, on_delete=models.CASCADE, related_name='detections')
    person = models.ForeignKey(Person, on_delete=models.SET_NULL, null=True, blank=True)
    confidence_score = models.FloatField()
    bounding_box = models.TextField()  # JSON string of [x1, y1, x2, y2]
    timestamp = models.DateTimeField(auto_now_add=True)
    is_recognized = models.BooleanField(default=False)
    
    def set_bounding_box(self, box_array):
        """Store bounding box as JSON string"""
        self.bounding_box = json.dumps(box_array.tolist())
    
    def get_bounding_box(self):
        """Retrieve bounding box from JSON string"""
        import numpy as np
        return np.array(json.loads(self.bounding_box))
    
    def __str__(self):
        person_name = self.person.name if self.person else "Unknown"
        return f"{person_name} - {self.confidence_score:.2f}"
    
    class Meta:
        ordering = ['-timestamp']