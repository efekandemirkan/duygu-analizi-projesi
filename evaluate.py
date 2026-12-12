import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix

from preprocess import load_data


# Klasör ve dosya yolları
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "best_emotion_model.keras")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

os.makedirs(RESULTS_DIR, exist_ok=True)


def plot_confusion_matrix(cm, class_names, save_path):
    """Karışıklık matrisini sayı ve satır yüzdesiyle birlikte çizer ve kaydeder."""
    cm_percent = cm.astype("float") / np.maximum(cm.sum(axis=1, keepdims=True), 1) * 100

    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        title="Confusion Matrix (Test Seti)",
        ylabel="Gerçek Sınıf",
        xlabel="Tahmin Edilen Sınıf",
    )

    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            text = f"{cm[i, j]}\n({cm_percent[i, j]:.1f}%)"
            ax.text(
                j,
                i,
                text,
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=8,
            )

    fig.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()


def evaluate_model():
    if not os.path.isfile(MODEL_PATH):
        raise FileNotFoundError(f"Eğitilmiş model bulunamadı: {MODEL_PATH}")

    # Test verisini yükle
    _, _, test_ds, class_names = load_data()

    # En iyi modeli yükle
    print(f"\nModel yükleniyor: {MODEL_PATH}")
    model = tf.keras.models.load_model(MODEL_PATH)

    # Genel test loss ve accuracy
    print("\nTest seti değerlendiriliyor...")
    test_loss, test_acc = model.evaluate(test_ds, verbose=1)

    # Tahminleri ve gerçek etiketleri aynı akışta topla
    y_true = []
    y_pred = []

    for images, labels in test_ds:
        preds = model(images, training=False).numpy()
        y_pred.extend(np.argmax(preds, axis=1))
        y_true.extend(np.argmax(labels.numpy(), axis=1))

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    # Sınıflandırma raporu (Precision, Recall, F1-Score)
    report = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        digits=4,
        zero_division=0,
    )

    summary_text = (
        f"Test Loss: {test_loss:.4f}\n"
        f"Test Accuracy: {test_acc:.4f} (%{test_acc * 100:.2f})\n\n"
        f"--- Sınıflandırma Raporu ---\n"
        f"{report}"
    )

    print("\n" + summary_text)

    # Raporu metin dosyasına kaydet
    report_path = os.path.join(RESULTS_DIR, "classification_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(summary_text)
    print(f"Rapor kaydedildi: {report_path}")

    # Karışıklık matrisini oluştur ve kaydet
    cm = confusion_matrix(y_true, y_pred)
    cm_path = os.path.join(RESULTS_DIR, "confusion_matrix.png")
    plot_confusion_matrix(cm, class_names, cm_path)
    print(f"Karışıklık matrisi kaydedildi: {cm_path}")


if __name__ == "__main__":
    evaluate_model()
