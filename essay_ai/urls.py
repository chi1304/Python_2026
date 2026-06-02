from django.urls import path
from . import views
from django.contrib.auth import views as auth_views

urlpatterns = [
    # -------------------------------------------------------------------------
    # TRANG CHÍNH (HTML Views)
    # -------------------------------------------------------------------------
    path('',          views.upload_essay,  name='upload'),
    path('dashboard/', views.dashboard,    name='dashboard'),
    path('profile/',   views.profile_view, name='profile'),
    path('guide/',     views.guide,        name='guide'),

    # -------------------------------------------------------------------------
    # XÁC THỰC (Auth)
    # -------------------------------------------------------------------------
    path('register/',         views.register_view,  name='register'),
    path('login/',            views.login_view,      name='login'),
    path('logout/',           views.logout_view,     name='logout'),
    path('password-reset/',   auth_views.PasswordResetView.as_view(),  name='password_reset'),
    path('password-reset/done/', auth_views.PasswordResetDoneView.as_view(), name='password_reset_done'),

    # -------------------------------------------------------------------------
    # API — LLM (essay_assistant_adapter)
    # POST /api/grade-essay/     → { essay_text: "..." }  → chấm điểm text
    # POST /api/chatbox/         → { message: "..." }      → chat tư vấn
    # POST /api/chatbox/clear/   → {}                      → xóa lịch sử
    # -------------------------------------------------------------------------
    path('api/grade-essay/',    views.api_grade_essay, name='api_grade_essay'),
    path('api/chatbox/',        views.api_chatbox,     name='api_chatbox'),
    path('api/chatbox/clear/',  views.api_clear_chat,  name='api_clear_chat'),
]