import json
import os
import sys
import cv2
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt


# Klasör ve dosya yolları
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "best_emotion_model.keras")
CLASS_NAMES_PATH = os.path.join(BASE_DIR, "models", "class_names.json")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

IMG_SIZE = (48, 48)

DEFAULT_CLASS_NAMES = [
    "angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"
]

TR_LABELS = {
    "angry": "Öfkeli",
    "disgust": "Tiksinmiş",
    "fear": "Korkmuş",
    "happy": "Mutlu",
    "neutral": "Nötr",
    "sad": "Üzgün",
    "surprise": "Şaşkın",
}


def load_class_names():
    """Sınıf isimlerini JSON dosyasından yükler, yoksa varsayılan listeyi döner."""
    if os.path.isfile(CLASS_NAMES_PATH):
        with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return DEFAULT_CLASS_NAMES


def read_image_safe(image_path):
    """Türkçe karakter içeren dosya yollarında da sorunsuz görüntü okur."""
    data = np.fromfile(image_path, dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Görüntü okunamadı: {image_path}")
    return image


def prepare_face(gray_face):
    """Kırpılmış gri yüz görüntüsünü modelin beklediği (1, 48, 48, 1) biçimine getirir."""
    resized = cv2.resize(gray_face, IMG_SIZE, interpolation=cv2.INTER_AREA)
    normalized = resized.astype("float32") / 255.0
    return np.expand_dims(normalized, axis=(0, -1))


def predict_image(image_path):
    if not os.path.isfile(MODEL_PATH):
        raise FileNotFoundError(f"Eğitilmiş model bulunamadı: {MODEL_PATH}")

    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"Görüntü dosyası bulunamadı: {image_path}")

    os.makedirs(RESULTS_DIR, exist_ok=True)

    # Model ve sınıf isimlerini yükle
    class_names = load_class_names()
    model = tf.keras.models.load_model(MODEL_PATH)

    # Görüntüyü oku ve gri tonlamaya çevir
    bgr_img = read_image_safe(image_path)
    rgb_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
    gray_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)

        # Yüz tespiti (OpenCV 4'te Haar Cascade kullan, OpenCV 5'te hata vermeden devam et)
    faces = []
    if hasattr(cv2, "CascadeClassifier"):
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        face_cascade = cv2.CascadeClassifier(cascade_path)
        if not face_cascade.empty():
            faces = face_cascade.detectMultiScale(
                gray_img,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(30, 30),
            )

    results = []

    if len(faces) > 0:
        # En büyük yüzü ilk sıraya al
        faces = sorted(faces, key=lambda box: box[2] * box[3], reverse=True)
        print(f"\n{len(faces)} yüz tespit edildi.")

        for idx, (x, y, w, h) in enumerate(faces, start=1):
            face_roi = gray_img[y:y + h, x:x + w]
            model_input = prepare_face(face_roi)
            probs = model(model_input, training=False).numpy()[0]

            pred_idx = int(np.argmax(probs))
            emotion = class_names[pred_idx]
            confidence = float(probs[pred_idx]) * 100.0

            results.append((emotion, confidence, probs))

            # Görüntü üzerine kutu ve etiket çiz
            cv2.rectangle(rgb_img, (x, y), (x + w, y + h), (0, 220, 0), 2)
            label_text = f"{emotion} ({confidence:.1f}%)"
            text_y = max(y - 10, 20)
            cv2.putText(
                rgb_img,
                label_text,
                (x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 220, 0),
                2,
            )

            print(f"\n--- Yüz {idx} ---")
            print(f"Tahmin: {emotion} ({TR_LABELS.get(emotion, emotion)}) - %{confidence:.2f}")
            for cls, prob in sorted(
                zip(class_names, probs), key=lambda item: item[1], reverse=True
            ):
                print(f"  {cls:<10} ({TR_LABELS.get(cls, cls):<10}): %{prob * 100:5.2f}")
    else:
        # Yüz tespit edilmezse (ör. zaten kırpılmış 48x48 FER-2013 görseli) tüm görüntüyü kullan
        print("\nYüz kutusu tespit edilmedi; görüntünün tamamı üzerinden tahmin yapılıyor.")
        model_input = prepare_face(gray_img)
        probs = model(model_input, training=False).numpy()[0]

        pred_idx = int(np.argmax(probs))
        emotion = class_names[pred_idx]
        confidence = float(probs[pred_idx]) * 100.0
        results.append((emotion, confidence, probs))

        print(f"\nTahmin: {emotion} ({TR_LABELS.get(emotion, emotion)}) - %{confidence:.2f}")
        for cls, prob in sorted(
            zip(class_names, probs), key=lambda item: item[1], reverse=True
        ):
            print(f"  {cls:<10} ({TR_LABELS.get(cls, cls):<10}): %{prob * 100:5.2f}")

    # Birincil (en büyük) yüz için görsel + olasılık grafiği
    main_emotion, main_conf, main_probs = results[0]
    tr_main = TR_LABELS.get(main_emotion, main_emotion)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].imshow(rgb_img)
    axes[0].set_title(f"Tahmin: {main_emotion} ({tr_main}) - %{main_conf:.1f}")
    axes[0].axis("off")

    labels_display = [f"{c} ({TR_LABELS.get(c, c)})" for c in class_names]
    colors = [
        "#2e86ab" if c == main_emotion else "#b0bec5"
        for c in class_names
    ]
    axes[1].barh(labels_display, main_probs * 100.0, color=colors)
    axes[1].set_xlim(0, 100)
    axes[1].set_xlabel("Olasılık (%)")
    axes[1].set_title("Duygu Olasılık Dağılımı")
    axes[1].invert_yaxis()

    for idx, prob in enumerate(main_probs * 100.0):
        axes[1].text(prob + 1.0, idx, f"%{prob:.1f}", va="center", fontsize=9)

    plt.tight_layout()
    output_path = os.path.join(RESULTS_DIR, "prediction_output.png")
    plt.savefig(output_path, dpi=150)
    print(f"\nTahmin görseli kaydedildi: {output_path}")
    plt.show()


if __name__ == "__main__":
    if len(sys.argv) > 1:
        img_path = sys.argv[1]
    else:
        img_path = input("Tahmin edilecek görüntünün yolunu girin: ").strip().strip('"').strip("'")

    predict_image(img_path)
