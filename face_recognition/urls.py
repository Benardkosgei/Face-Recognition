from django.urls import path
from . import views

app_name = 'face_recognition'

urlpatterns = [
    path('', views.index, name='index'),
    path('api/detect/', views.detect_faces, name='detect_faces'),
    path('api/learn/', views.learn_face, name='learn_face'),
    path('api/people/', views.list_people, name='list_people'),
    path('api/people/<int:person_id>/', views.delete_person, name='delete_person'),
    path('api/clear/', views.clear_database, name='clear_database'),
    path('api/stats/', views.get_stats, name='get_stats'),
    path('api/video/', views.video_stream, name='video_stream'),
]