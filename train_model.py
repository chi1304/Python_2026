import os
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
import joblib

def load_data(base_path):
    texts = []
    labels = []
    # Quét qua 3 thư mục: Cong_nghe, Kinh_te, Giao_duc
    for category in os.listdir(base_path):
        category_path = os.path.join(base_path, category)
        if os.path.isdir(category_path):
            for filename in os.listdir(category_path):
                file_path = os.path.join(category_path, filename)
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        texts.append(f.read())
                        labels.append(category)
                except Exception as e:
                    print(f"Lỗi đọc file {file_path}: {e}")
    return texts, labels

# --- THỰC THI HUẤN LUYỆN ---
print(" đang bắt đầu quá trình huấn luyện AI... 🌸")

try:
    base_path = 'data_train'
    X_raw, y = load_data(base_path)

    if not X_raw:
        print("❌ Lỗi: Thư mục data_train trống rỗng! Hãy bỏ file .txt vào đi bạn.")
    else:
        # 1. Chuyển đổi văn bản thành Vector số (TF-IDF)
        vectorizer = TfidfVectorizer(ngram_range=(1, 2)) # Học cả từ đơn và từ ghép
        X = vectorizer.fit_transform(X_raw)

        # 2. Huấn luyện thuật toán Naive Bayes
        model = MultinomialNB()
        model.fit(X, y)

        # 3. Lưu trữ bộ não AI để Django sử dụng
        joblib.dump(model, 'essay_classifier_model.pkl')
        joblib.dump(vectorizer, 'essay_vectorizer.pkl')

        print(f"✅ Chúc mừng! Đã huấn luyện xong với {len(X_raw)} tài liệu.")
        print(f"📁 Các chủ đề đã học: {set(y)}")

except Exception as e:
    print(f"❌ Có lỗi xảy ra: {e}")