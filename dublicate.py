import os
import numpy as np
import face_recognition
import faiss
from datetime import datetime
import shutil

# تنظیمات
UNKNOWN_FACES_DIR = "unknown_faces"
BACKUP_DIR = "unknown_backup"  # پوشه پشتیبان قبل از حذف
TOLERANCE = 0.4  # هرچه کمتر، سخت‌گیرانه‌تر
BATCH_SIZE = 100  # مدیریت حافظه برای حجم زیاد عکس

def get_face_encodings(image_path):
    """استخراج امبدینگ چهره از عکس"""
    image = face_recognition.load_image_file(image_path)
    encodings = face_recognition.face_encodings(image)
    return encodings[0] if len(encodings) > 0 else None

def find_duplicates():
    # ساخت پوشه پشتیبان
    if not os.path.exists(BACKUP_DIR):
        os.makedirs(BACKUP_DIR)
    
    # لیست تمام عکس‌ها
    all_files = [f for f in os.listdir(UNKNOWN_FACES_DIR) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    print(f"🔍 تعداد عکس‌ها برای بررسی: {len(all_files)}")

    # استخراج امبدینگ‌ها
    encodings = []
    valid_files = []
    for file in all_files:
        file_path = os.path.join(UNKNOWN_FACES_DIR, file)
        encoding = get_face_encodings(file_path)
        if encoding is not None:
            encodings.append(encoding)
            valid_files.append(file)
        else:
            print(f"⚠️ چهره‌ای در {file} شناسایی نشد!")

    if len(encodings) == 0:
        print("❌ هیچ امبدینگی برای مقایسه یافت نشد!")
        return

    # ساخت ایندکس FAISS
    dimension = 128
    index = faiss.IndexFlatL2(dimension)
    encodings = np.array(encodings).astype('float32')
    index.add(encodings)

    # شناسایی تکراری‌ها
    duplicates = set()
    for i in range(len(valid_files)):
        if valid_files[i] in duplicates:
            continue
        # جستجو در ایندکس
        distances, indices = index.search(encodings[i:i+1], k=len(valid_files))
        # پیدا کردن عکس‌های مشابه
        for j in indices[0]:
            if i != j and distances[0][j] < (1 - TOLERANCE):
                duplicates.add(valid_files[j])

    # جابجایی به پوشه پشتیبان قبل از حذف
    if duplicates:
        print(f"♻️ تعداد عکس‌های تکراری: {len(duplicates)}")
        for file in duplicates:
            src = os.path.join(UNKNOWN_FACES_DIR, file)
            dst = os.path.join(BACKUP_DIR, file)
            shutil.move(src, dst)
        print("✅ عکس‌های تکراری به پوشه پشتیبان منتقل شدند!")
    else:
        print("✅ هیچ عکس تکراری یافت نشد!")

if __name__ == "__main__":
    find_duplicates()