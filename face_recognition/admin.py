from django.contrib import admin
from .models import Person, FaceEmbedding, RecognitionSession, DetectionResult


@admin.register(Person)
class PersonAdmin(admin.ModelAdmin):
    list_display = ['name', 'created_at', 'is_active', 'embedding_count']
    list_filter = ['is_active', 'created_at']
    search_fields = ['name']
    readonly_fields = ['created_at', 'updated_at']
    
    def embedding_count(self, obj):
        return obj.embeddings.count()
    embedding_count.short_description = 'Embeddings'


@admin.register(FaceEmbedding)
class FaceEmbeddingAdmin(admin.ModelAdmin):
    list_display = ['person', 'confidence_score', 'created_at']
    list_filter = ['created_at', 'person']
    readonly_fields = ['created_at', 'embedding_data']


@admin.register(RecognitionSession)
class RecognitionSessionAdmin(admin.ModelAdmin):
    list_display = ['session_id', 'started_at', 'ended_at', 'total_detections', 'total_recognitions']
    list_filter = ['started_at', 'ended_at']
    readonly_fields = ['started_at']


@admin.register(DetectionResult)
class DetectionResultAdmin(admin.ModelAdmin):
    list_display = ['person', 'confidence_score', 'is_recognized', 'timestamp']
    list_filter = ['is_recognized', 'timestamp', 'person']
    readonly_fields = ['timestamp', 'bounding_box']