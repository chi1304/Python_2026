from django import forms
from django.contrib.auth.models import User
from django.contrib.auth.forms import AuthenticationForm, UserCreationForm
from django.core.exceptions import ValidationError
from django.utils.translation import gettext_lazy as _

from .models import Essay


class VietnameseAuthenticationForm(AuthenticationForm):
    error_messages = {
        'invalid_login': 'Tên đăng nhập hoặc mật khẩu không đúng. Vui lòng kiểm tra lại.',
        'inactive': 'Tài khoản này hiện đang bị khóa.',
    }

    username = forms.CharField(
        label='Tên đăng nhập',
        widget=forms.TextInput(attrs={'autofocus': True}),
        error_messages={'required': 'Vui lòng nhập tên đăng nhập.'},
    )
    password = forms.CharField(
        label='Mật khẩu',
        strip=False,
        widget=forms.PasswordInput,
        error_messages={'required': 'Vui lòng nhập mật khẩu.'},
    )


# Form dùng cho trang Đăng ký (Có thêm trường Email)
class ExtendedUserCreationForm(UserCreationForm):
    email = forms.EmailField(
        required=True,
        label='Địa chỉ email',
        help_text='Nhập email để có thể khôi phục mật khẩu sau này.',
        error_messages={
            'required': 'Vui lòng nhập email.',
            'invalid': 'Email không đúng định dạng.',
        }
    )

    error_messages = {
        'password_mismatch': 'Mật khẩu xác nhận không khớp.',
    }

    class Meta(UserCreationForm.Meta):
        model = User
        fields = UserCreationForm.Meta.fields + ('email',)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fields['username'].label = 'Tên đăng nhập'
        self.fields['username'].help_text = 'Tối đa 150 ký tự. Chỉ gồm chữ cái, số và các ký tự @/./+/-/_.'
        self.fields['username'].error_messages['required'] = 'Vui lòng nhập tên đăng nhập.'
        self.fields['email'].label = 'Địa chỉ email'
        self.fields['password1'].label = 'Mật khẩu'
        self.fields['password1'].help_text = (
            '<ul>'
            '<li>Mật khẩu không được quá giống thông tin cá nhân của bạn.</li>'
            '<li>Mật khẩu phải có ít nhất 8 ký tự.</li>'
            '<li>Mật khẩu không được quá phổ biến.</li>'
            '<li>Mật khẩu không được chỉ chứa toàn số.</li>'
            '</ul>'
        )
        self.fields['password1'].error_messages['required'] = 'Vui lòng nhập mật khẩu.'
        self.fields['password2'].label = 'Xác nhận mật khẩu'
        self.fields['password2'].help_text = 'Nhập lại mật khẩu để xác nhận.'
        self.fields['password2'].error_messages['required'] = 'Vui lòng xác nhận mật khẩu.'

    def clean_username(self):
        username = self.cleaned_data.get('username', '').strip()
        if User.objects.filter(username=username).exists():
            raise ValidationError('Tên đăng nhập này đã tồn tại. Vui lòng chọn tên khác.')
        return username

# Form dùng cho trang Nộp bài luận
class EssayForm(forms.ModelForm):
    class Meta:
        model = Essay
        fields = ['student_name', 'file']