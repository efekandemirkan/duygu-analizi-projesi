import os
import tensorflow as tf
import matplotlib.pyplot as plt

from preprocess import load_data
from model import build_cnn_model


# Eğitim parametreleri
EPOCHS = 30
NUM_CLASSES = 7

MODEL_DIR = "models"
RESULTS_DIR = "results"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


# GPU kontrolü
print("Kullanılabilir GPU'lar:")
print(tf.config.list_physical_devices("GPU"))


# Verileri yükle
train_ds, val_ds, test_ds, class_names = load_data()


# CNN modelini oluştur
model = build_cnn_model(NUM_CLASSES)


# Modeli derle
model.compile(

    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),

    loss="categorical_crossentropy",

    metrics=["accuracy"]

)


# Model mimarisini göster
model.summary()


# Callback işlemleri
callbacks = [

    # En başarılı modeli kaydet
    tf.keras.callbacks.ModelCheckpoint(
        filepath=os.path.join(
            MODEL_DIR, "best_emotion_model.keras"
        ),
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    ),

    # Aşırı öğrenme durumunda eğitimi durdur
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    ),

    # Öğrenme oranını gerektiğinde azalt
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=0.000001,
        verbose=1
    )

]


# Model eğitimi
history = model.fit(

    train_ds,

    validation_data=val_ds,

    epochs=EPOCHS,

    callbacks=callbacks

)


# Eğitim grafiklerini çiz
plt.figure(figsize=(12, 5))

# Accuracy grafiği
plt.subplot(1, 2, 1)

plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")

plt.title("Model Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()


# Loss grafiği
plt.subplot(1, 2, 2)

plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")

plt.title("Model Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()


plt.tight_layout()

plt.savefig(
    os.path.join(RESULTS_DIR, "training_curves.png")
)

plt.show()


print("\nMODEL EĞİTİMİ TAMAMLANDI!")
