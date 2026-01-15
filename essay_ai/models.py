from django.db import models
from django.contrib.auth.models import User

# Lưu dữ liệu để train AI ngay trên web
class TrainingSource(models.Model):
    category_choices = [('Cong_nghe', 'Công nghệ'), ('Kinh_te', 'Kinh tế'), ('Giao_duc', 'Giáo dục')]
    category = models.CharField(max_length=50, choices=category_choices)
    content = models.TextField()
    source_url = models.URLField(blank=True)
    def __str__(self):
        return f"Dữ liệu {self.get_category_display()}"

# Cập nhật bài luận để gắn với từng User
class Essay(models.Model):
    user = models.ForeignKey(User, on_delete=models.CASCADE, null=True) # Link tới tài khoản sinh viên
    student_name = models.CharField(max_length=100)
    file = models.FileField(upload_to='essays/')
    category = models.CharField(max_length=100)
    score = models.FloatField()
    created_at = models.DateTimeField(auto_now_add=True)
    def __str__(self):
        return f"{self.student_name} - {self.category} ({self.score}đ)"