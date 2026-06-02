import json
import logging

import PyPDF2
from django.db.models import Avg
from django.shortcuts import render, redirect
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_POST, require_http_methods
from django.contrib.auth import login, authenticate, logout
from django.contrib.auth.decorators import login_required

from .models import Essay
from .forms import EssayForm, ExtendedUserCreationForm, VietnameseAuthenticationForm
from .ai_service import (
    classify_category,
    score_essay_structured,
    score_essay       as llm_score_essay,
    chat_about_essay,
)

logger = logging.getLogger(__name__)

CATEGORY_LABELS = {
    'Cong_nghe': 'Công nghệ',
    'Kinh_te':   'Kinh tế',
    'Giao_duc':  'Giáo dục',
}


def get_category_label(category_code: str) -> str:
    return CATEGORY_LABELS.get(category_code, category_code)


# ---------------------------------------------------------------------------
# VIEWS XỬ LÝ BÀI LUẬN
# ---------------------------------------------------------------------------

@login_required(login_url='login')
def upload_essay(request):
    if request.method == "POST":
        form = EssayForm(request.POST, request.FILES)
        if form.is_valid():
            instance = form.save(commit=False)
            instance.user = request.user
            file = request.FILES['file']

            # Đọc nội dung file
            if file.name.endswith('.pdf'):
                pdf = PyPDF2.PdfReader(file)
                content = " ".join([p.extract_text() for p in pdf.pages if p.extract_text()])
            else:
                content = file.read().decode('utf-8', errors='ignore')

            try:
                # Phân loại danh mục bằng sklearn (nhanh, không tốn RAM GPU)
                instance.category = classify_category(content)
                instance.display_category = get_category_label(instance.category)

                # Chấm điểm bằng LLM (essay_assistant_adapter)
                score_result = score_essay_structured(content, instance.display_category)
                instance.score = round(max(0.0, min(10.0, float(score_result.get('score', 0.0)))), 2)
                ai_feedback    = score_result.get('feedback') or ""
                ai_suggestions = score_result.get('suggestions') or []

            except Exception as exc:
                form.add_error(None, f"Không thể chấm điểm: {exc}")
                return render(request, 'essay_ai/upload.html', {'form': form})

            instance.save()
            return render(
                request,
                'essay_ai/result.html',
                {
                    'essay':          instance,
                    'ai_feedback':    ai_feedback,
                    'ai_suggestions': ai_suggestions,
                    'model_source':   "Essay Assistant (AI)",
                },
            )
    else:
        form = EssayForm()
    return render(request, 'essay_ai/upload.html', {'form': form})


@login_required(login_url='login')
def dashboard(request):
    user_essays = Essay.objects.filter(user=request.user).order_by('-created_at')
    for essay in user_essays:
        essay.display_category = get_category_label(essay.category)
    return render(request, 'essay_ai/dashboard.html', {'essays': user_essays})


@login_required(login_url='login')
def profile_view(request):
    user_essays = Essay.objects.filter(user=request.user).order_by('-created_at')
    for essay in user_essays:
        essay.display_category = get_category_label(essay.category)
    essay_count  = user_essays.count()
    average_score = user_essays.aggregate(avg_score=Avg('score'))['avg_score']

    context = {
        'essay_count':   essay_count,
        'average_score': round(average_score, 2) if average_score is not None else None,
        'latest_essay':  user_essays.first(),
        'recent_essays': user_essays[:5],
    }
    return render(request, 'essay_ai/profile.html', context)


@login_required(login_url='login')
def guide(request):
    return render(request, 'essay_ai/guide.html')


# ---------------------------------------------------------------------------
# HỆ THỐNG XÁC THỰC (AUTH)
# ---------------------------------------------------------------------------

def register_view(request):
    if request.method == "POST":
        form = ExtendedUserCreationForm(request.POST)
        if form.is_valid():
            user = form.save()
            login(request, user)
            return redirect('upload')
    else:
        form = ExtendedUserCreationForm()
    return render(request, 'essay_ai/register.html', {'form': form})


def login_view(request):
    if request.method == "POST":
        form = VietnameseAuthenticationForm(request, data=request.POST)
        if form.is_valid():
            user = form.get_user()
            login(request, user)
            if user.is_superuser:
                return redirect('/admin/')
            else:
                return redirect('upload')
    else:
        form = VietnameseAuthenticationForm()
    return render(request, 'essay_ai/login.html', {'form': form})


def logout_view(request):
    logout(request)
    return redirect('login')


# ---------------------------------------------------------------------------
# API 1: CHẤM ĐIỂM LLM — POST /api/grade-essay/
# ---------------------------------------------------------------------------

@csrf_exempt
@require_POST
def api_grade_essay(request):
    """
    Chấm điểm bài luận bằng LLM (essay_assistant_adapter).

    Request body (JSON):
        { "essay_text": "Nội dung bài luận..." }

    Response (JSON):
        { "status": "success", "evaluation": "Nhận xét..." }
    """
    try:
        body = json.loads(request.body.decode('utf-8'))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        logger.warning('[api_grade_essay] JSON parse error: %s', exc)
        return JsonResponse(
            {'status': 'error', 'message': 'Request body không hợp lệ. Cần gửi JSON.'},
            status=400,
        )

    essay_text = str(body.get('essay_text', '')).strip()
    if not essay_text:
        return JsonResponse(
            {'status': 'error', 'message': 'Trường "essay_text" không được để trống.'},
            status=400,
        )
    if len(essay_text) < 30:
        return JsonResponse(
            {'status': 'error', 'message': 'Bài luận quá ngắn (tối thiểu 30 ký tự).'},
            status=400,
        )

    try:
        evaluation = llm_score_essay(essay_text)
        return JsonResponse({'status': 'success', 'evaluation': evaluation})
    except ValueError as exc:
        logger.warning('[api_grade_essay] Validation error: %s', exc)
        return JsonResponse({'status': 'error', 'message': str(exc)}, status=400)
    except RuntimeError as exc:
        logger.error('[api_grade_essay] RuntimeError: %s', exc)
        return JsonResponse(
            {'status': 'error', 'message': f'AI chưa sẵn sàng hoặc gặp lỗi: {exc}'},
            status=503,
        )
    except Exception as exc:
        logger.exception('[api_grade_essay] Unexpected error: %s', exc)
        return JsonResponse(
            {'status': 'error', 'message': 'Lỗi hệ thống. Vui lòng thử lại sau.'},
            status=500,
        )


# ---------------------------------------------------------------------------
# API 2: CHATBOX TƯ VẤN — POST /api/chatbox/
# ---------------------------------------------------------------------------

@csrf_exempt
@require_POST
def api_chatbox(request):
    """
    Chat tư vấn viết luận. Lịch sử hội thoại lưu trong Django Session.

    Request body (JSON):
        { "message": "Làm thế nào để viết phần mở đầu?" }

    Response (JSON):
        { "status": "success", "reply": "...", "history": [...] }
    """
    try:
        body = json.loads(request.body.decode('utf-8'))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        logger.warning('[api_chatbox] JSON parse error: %s', exc)
        return JsonResponse(
            {'status': 'error', 'message': 'Request body không hợp lệ. Cần gửi JSON.'},
            status=400,
        )

    user_message = str(body.get('message', '')).strip()
    if not user_message:
        return JsonResponse(
            {'status': 'error', 'message': 'Trường "message" không được để trống.'},
            status=400,
        )
    if len(user_message) > 2000:
        return JsonResponse(
            {'status': 'error', 'message': 'Tin nhắn quá dài (tối đa 2000 ký tự).'},
            status=400,
        )

    # Lấy lịch sử từ Session
    chat_history: list = request.session.get('essay_chat_history', [])
    if not isinstance(chat_history, list):
        chat_history = []

    try:
        ai_reply = chat_about_essay(user_message, chat_history)
    except ValueError as exc:
        logger.warning('[api_chatbox] Validation error: %s', exc)
        return JsonResponse({'status': 'error', 'message': str(exc)}, status=400)
    except RuntimeError as exc:
        logger.error('[api_chatbox] RuntimeError: %s', exc)
        # Trả về 200 với thông báo thân thiện thay vì 503 (503 gây lỗi broken pipe trên browser)
        return JsonResponse(
            {'status': 'error', 'message': '🌸 AI đang khởi động, vui lòng thử lại sau vài giây...'},
            status=200,
        )
    except Exception as exc:
        logger.exception('[api_chatbox] Unexpected error: %s', exc)
        return JsonResponse(
            {'status': 'error', 'message': 'Lỗi hệ thống. Vui lòng thử lại sau.'},
            status=500,
        )

    # Cập nhật lịch sử vào Session
    chat_history.append({'role': 'user',      'content': user_message})
    chat_history.append({'role': 'assistant', 'content': ai_reply})

    # Giữ tối đa 24 phần tử (12 cặp) để tránh session quá lớn
    if len(chat_history) > 24:
        chat_history = chat_history[-24:]

    request.session['essay_chat_history'] = chat_history
    request.session.modified = True

    return JsonResponse({
        'status':  'success',
        'reply':   ai_reply,
        'history': chat_history,
    })


# ---------------------------------------------------------------------------
# API 3: XÓA LỊCH SỬ CHAT — POST /api/chatbox/clear/
# ---------------------------------------------------------------------------

@csrf_exempt
@require_http_methods(['POST', 'DELETE'])
def api_clear_chat(request):
    """
    Xóa toàn bộ lịch sử chat của phiên làm việc hiện tại.

    Response (JSON):
        { "status": "success", "message": "Đã xóa lịch sử chat." }
    """
    try:
        if 'essay_chat_history' in request.session:
            del request.session['essay_chat_history']
            request.session.modified = True
            logger.info('[api_clear_chat] Đã xóa lịch sử chat — session %s.',
                        request.session.session_key)
        return JsonResponse({
            'status':  'success',
            'message': 'Đã xóa lịch sử chat thành công.',
        })
    except Exception as exc:
        logger.exception('[api_clear_chat] Unexpected error: %s', exc)
        return JsonResponse(
            {'status': 'error', 'message': 'Không thể xóa lịch sử chat. Thử lại sau.'},
            status=500,
        )