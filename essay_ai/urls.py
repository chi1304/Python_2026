from django.urls import path
from . import views
from django.contrib.auth import views as auth_views

urlpatterns = [
    path('dashboard/', views.dashboard, name='dashboard'),
    path('guide/', views.guide, name='guide'),
    path('', views.upload_essay, name='upload'),
    path('register/', views.register_view, name='register'), #
    path('login/', views.login_view, name='login'),          #
    path('logout/', views.logout_view, name='logout'),        #
    path('password-reset/', auth_views.PasswordResetView.as_view(), name='password_reset'),
    path('password-reset/done/', auth_views.PasswordResetDoneView.as_view(), name='password_reset_done'),
    path('chatbot-api/', views.chatbot_response, name='chatbot_api'),
]