from django import forms
from django.contrib.auth.models import User
from django.contrib.auth.forms import UserCreationForm
from .models import Essay

# Form dùng cho trang Đăng ký (Có thêm trường Email)
class ExtendedUserCreationForm(UserCreationForm):
    email = forms.EmailField(
        required=True, 
        help_text="Nhập email để có thể khôi phục mật khẩu sau này."
    )

    class Meta(UserCreationForm.Meta):
        model = User
        fields = UserCreationForm.Meta.fields + ('email',)

# Form dùng cho trang Nộp bài luận
class EssayForm(forms.ModelForm):
    class Meta:
        model = Essay
        fields = ['student_name', 'file']