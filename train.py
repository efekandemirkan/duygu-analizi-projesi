import json
import os
import tensorflow as tf
import matplotlib.pyplot as plt

from preprocess import load_data, compute_class_weights
from model import build_cnn_model


# Eğitim parametreleri
EPOCHS = 50
NUM_CLASSES = 7

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


# GPU kontrolü
print("Kullanılabilir GPU'lar:")
print(tf.config.list_physical_devices("GPU"))


# Verileri veri artırma (augmentation) ile yükle
train_ds, val_ds, test_ds, class_names = load_data(augment=True)

# Sınıf isimlerini sonraki tahmin (predict.py) aşaması için kaydet
class_names_path = os.path.join(MODEL_DIR, "class_names.json")
with open(class_names_path, "w", encoding="utf-8") as f:
    json.dump(class_names, f, ensure_ascii=False, indent=2)

# Yumuşatılmış sınıf ağırlıklarını hesapla
class_weights = compute_class_weights(class_names, power=0.5)
print("Kullanılan sınıf ağırlıkları:", {class_names[i]: w for i, w in class_weights.items()})


# Geliştirilmiş CNN modelini oluştur
model = build_cnn_model(NUM_CLASSES)


# Modeli derle
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
    metrics=["accuracy"]
)


# Model mimarisini göster
model.summary()


# Callback işlemleri
callbacks = [
    # En başarılı modeli kaydet
    tf.keras.callbacks.ModelCheckpoint(
        filepath=os.path.join(MODEL_DIR, "best_emotion_model.keras"),
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    ),

    # Aşırı öğrenme durumunda eğitimi durdur
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=8,
        restore_best_weights=True,
        verbose=1
    ),

    # Öğrenme oranını gerektiğinde azalt
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3,
        min_lr=1e-6,
        verbose=1
    )
]


# Model eğitimi
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    class_weight=class_weights,
    callbacks=callbacks
)


# Eğitim grafiklerini çiz
plt.figure(figsize=(12, 5))

# Accuracy grafiği
plt.subplot(1, 2, 1)
plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
plt.title("Model Accuracy (İyileştirilmiş CNN)")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()

# Loss grafiği
plt.subplot(1, 2, 2)
plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.title("Model Loss (İyileştirilmiş CNN)")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()

plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "training_curves.png"), dpi=150)
plt.show()

print("\nİYİLEŞTİRİLMİŞ MODEL EĞİTİMİ TAMAMLANDI!")
