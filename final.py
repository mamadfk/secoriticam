# نصب کتابخانه های ضروری
# pip install face-recognition opencv-python numpy faiss-cpu
# conda install -c conda-forge dlib cudatoolkit=11.8
import os
import cv2
import numpy as np
import face_recognition
import faiss
from datetime import datetime
# تنظیمات
KNOWN_FACES_DIR = "known_faces"
UNKNOWN_FACES_DIR = "unknown_faces"
TOLERANCE = 0.4
FRAME_RESIZE = 1
USE_GPU = True  # برای فعال سازی GPU به faiss-gpu نیاز دارید

# بارگذاری چهره ها با FAISS برای جستجوی سریع
print("در حال بارگذاری و ساخت ایندکس...")
known_encodings = []
known_names = []

for filename in os.listdir(KNOWN_FACES_DIR):
    if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
        image = face_recognition.load_image_file(os.path.join(KNOWN_FACES_DIR, filename))
        encoding = face_recognition.face_encodings(image)[0]
        known_encodings.append(encoding)
        known_names.append(os.path.splitext(filename)[0])

# تبدیل به آرایه numpy
known_encodings = np.array(known_encodings).astype('float32')

# ساخت ایندکس FAISS
dimension = 128  # بعد امبدینگ های face_recognition
index = faiss.IndexFlatL2(dimension)
if USE_GPU:
    res = faiss.StandardGpuResources()
    index = faiss.index_cpu_to_gpu(res, 0, index)
index.add(known_encodings)

print(f"{len(known_names)} چهره با موفقیت ایندکس شدند!")

# شروع وبکم
video_capture = cv2.VideoCapture(0)

while True:
    ret, frame = video_capture.read()
    if not ret:
        continue

    # پردازش سریع
    small_frame = cv2.resize(frame, (0, 0), fx=FRAME_RESIZE, fy=FRAME_RESIZE)
    face_locations = face_recognition.face_locations(small_frame, model="cnn")  # سریعترین مدل
    face_encodings = face_recognition.face_encodings(small_frame, face_locations)

    for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
        # جستجوی سریع با FAISS
        query = np.array([face_encoding]).astype('float32')
        distances, indices = index.search(query, k=1)
        
        similarity = 1 - distances[0][0]
        if similarity > (1 - TOLERANCE):
            name = known_names[indices[0][0]]
            color = (0, 255, 0)
        else:
            name = "Unknown"
            color = (0, 0, 255)
            # ذخیره چهره ناشناس
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            cv2.imwrite(os.path.join(UNKNOWN_FACES_DIR, f"unknown_{timestamp}.jpg"), frame)

        # مختصات واقعی
        top = int(top * (1/FRAME_RESIZE))
        right = int(right * (1/FRAME_RESIZE))
        bottom = int(bottom * (1/FRAME_RESIZE))
        left = int(left * (1/FRAME_RESIZE))

        # نمایش نتایج
        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
        cv2.putText(frame, f"{name} ({similarity:.2%})", 
                   (left + 6, bottom - 6), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1)

    cv2.imshow('Face Recognition', frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

video_capture.release()
cv2.destroyAllWindows()