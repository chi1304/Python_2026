from django.contrib import admin
from .models import Essay, TrainingSource

# Cấu hình chung cho toàn bộ giao diện Admin
class BaseAdminPink(admin.ModelAdmin):
    class Media:
        css = {
            'all': ('admin/css/custom_admin.css',) # Đảm bảo file này tồn tại
        }

@admin.register(Essay)
class EssayAdmin(BaseAdminPink): # Kế thừa từ BaseAdminPink để có màu hồng
    list_display = ('student_name', 'user', 'category', 'score', 'created_at')
    list_filter = ('category', 'created_at')
    search_fields = ('student_name', 'category')

@admin.register(TrainingSource)
class TrainingSourceAdmin(BaseAdminPink): # Kế thừa để đồng bộ màu sắc
    list_display = ('category', 'source_url')

# Đổi tên hệ thống
admin.site.site_header = "Hệ thống Quản lý Essay AI 🌸"
admin.site.site_title = "Admin Essay AI"
admin.site.index_title = "Bảng điều khiển dành cho Giảng viên"