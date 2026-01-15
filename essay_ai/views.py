import joblib, os, PyPDF2, random
from django.shortcuts import render, redirect
from django.http import JsonResponse # Cần thêm dòng này để Chatbot hoạt động
from django.contrib.auth import login, authenticate, logout
from django.contrib.auth.forms import AuthenticationForm
from django.contrib.auth.decorators import login_required
from django.contrib import messages

from .models import Essay
from .forms import EssayForm, ExtendedUserCreationForm

# --- LOAD AI MODELS ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model = joblib.load(os.path.join(BASE_DIR, 'essay_classifier_model.pkl'))
vectorizer = joblib.load(os.path.join(BASE_DIR, 'essay_vectorizer.pkl'))

# --- VIEWS XỬ LÝ BÀI LUẬN ---

@login_required(login_url='login')
def upload_essay(request):
    if request.method == "POST":
        form = EssayForm(request.POST, request.FILES)
        if form.is_valid():
            instance = form.save(commit=False)
            instance.user = request.user # Gắn bài luận cho User đang đăng nhập
            file = request.FILES['file']
            
            # Đọc nội dung file
            if file.name.endswith('.pdf'):
                pdf = PyPDF2.PdfReader(file)
                content = " ".join([p.extract_text() for p in pdf.pages if p.extract_text()])
            else:
                content = file.read().decode('utf-8', errors='ignore')

            # AI phân loại và chấm điểm dựa trên độ dài
            input_vec = vectorizer.transform([content])
            instance.category = model.predict(input_vec)[0]
            instance.score = min(10.0, len(content.split()) / 25)

            instance.save()
            return render(request, 'essay_ai/result.html', {'essay': instance})
    else:
        form = EssayForm()
    return render(request, 'essay_ai/upload.html', {'form': form})

@login_required(login_url='login')
def dashboard(request):
    # Lấy lịch sử bài nộp của riêng User này
    user_essays = Essay.objects.filter(user=request.user).order_by('-created_at')
    return render(request, 'essay_ai/dashboard.html', {'essays': user_essays})

def guide(request):
    return render(request, 'essay_ai/guide.html')

# --- HỆ THỐNG XÁC THỰC (AUTH) ---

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
        form = AuthenticationForm(request, data=request.POST)
        if form.is_valid():
            user = form.get_user()
            login(request, user)
            
            # KIỂM TRA QUYỀN TRUY CẬP
            if user.is_superuser:
                # Nếu là Admin, chuyển thẳng vào trang Quản lý Giảng viên
                return redirect('/admin/') 
            else:
                # Nếu là Sinh viên, chuyển vào trang Nộp bài/Dashboard
                return redirect('upload')
    else:
        form = AuthenticationForm()
    return render(request, 'essay_ai/login.html', {'form': form})

def logout_view(request):
    logout(request)
    return redirect('login')

# --- AI CHATBOT API ---

def get_top_keywords(category):
    # Lấy danh sách các từ mà vectorizer đã học được
    feature_names = vectorizer.get_feature_names_out()
    
    # Tìm index của chủ đề (Cong_nghe, Kinh_te, Giao_duc) trong model
    category_index = list(model.classes_).index(category)
    
    # Lấy trọng số (độ quan trọng) của các từ đối với chủ đề này
    # Lưu ý: model của bạn phải là MultinomialNB hoặc LogisticRegression
    weights = model.feature_log_prob_[category_index] 
    
    # Sắp xếp và lấy 5 từ khóa có trọng số cao nhất
    top_indices = weights.argsort()[-5:][::-1]
    keywords = [feature_names[i] for i in top_indices]
    
    return keywords

def chatbot_response(request):
    user_message = request.GET.get('message', '')
    user_vec = vectorizer.transform([user_message.lower()])
    predicted_category = model.predict(user_vec)[0]
    
    # Lấy từ khóa "xịn" từ não bộ của AI
    key_words = get_top_keywords(predicted_category)
    
    # Tự động dựng dàn ý từ các từ khóa này
    reply = f"""
        🤖 <b>AI Insights (Dựa trên {len(vectorizer.get_feature_names_out())} từ vựng đã học):</b><br>
        Hệ thống nhận diện chủ đề: <b>{predicted_category}</b>.<br><br>
        📌 <b>Dàn ý đề xuất dựa trên từ khóa trọng tâm:</b><br>
        1. <b>Mở bài:</b> Dẫn dắt vấn đề liên quan đến <i>{key_words[0]}</i> và <i>{key_words[1]}</i>.<br>
        2. <b>Thân bài:</b><br>
           - Phân tích sâu về vai trò của <b>{key_words[2]}</b>.<br>
           - Liên hệ thực tiễn với các yếu tố <b>{key_words[3]}</b> và <b>{key_words[4]}</b>.<br>
        3. <b>Kết luận:</b> Tóm lược tầm ảnh hưởng của các yếu tố trên.<br><br>
        ✨ <b>Bí kíp điểm 10:</b> Hãy đảm bảo bài viết của bạn có ít nhất 3 trong 5 từ khóa trên!
    """
    return JsonResponse({'reply': reply})