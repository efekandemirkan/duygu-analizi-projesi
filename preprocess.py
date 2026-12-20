import os
import tensorflow as tf

# Temel parametreler
IMG_HEIGHT = 48
IMG_WIDTH = 48
BATCH_SIZE = 64
VALIDATION_SPLIT = 0.20
SEED = 42

# Proje klasörünün yolu
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Veri setinin klasör yolları
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
TRAIN_DIR = os.path.join(DATASET_DIR, "train")
TEST_DIR = os.path.join(DATASET_DIR, "test")


def build_data_augmentation():
    """Yalnızca eğitim verisi için hafif yüz-dostu veri artırma katmanları."""
    return tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.04),
        tf.keras.layers.RandomZoom(0.10),
        tf.keras.layers.RandomTranslation(0.08, 0.08),
    ], name="data_augmentation")


def normalize_images(images, labels):
    # Piksel değerlerini 0-1 aralığına dönüştür
    images = tf.cast(images, tf.float32) / 255.0
    return images, labels


def compute_class_weights(class_names, power=0.5):
    """
    Sınıf dengesizliğini yumuşak biçimde dengelemek için sınıf ağırlıkları hesaplar.
    power=0.5 (karekök yumuşatma), disgust gibi çok az örnekli sınıfları desteklerken
    genel doğruluğun bozulmasını önler.
    """
    counts = []
    for cls in class_names:
        cls_dir = os.path.join(TRAIN_DIR, cls)
        n_files = sum(
            1 for f in os.listdir(cls_dir)
            if os.path.isfile(os.path.join(cls_dir, f))
        )
        counts.append(max(n_files, 1))

    total = sum(counts)
    num_classes = len(class_names)

    raw_weights = [
        (total / (num_classes * c)) ** power
        for c in counts
    ]
    mean_w = sum(raw_weights) / num_classes
    class_weights = {
        idx: round(w / mean_w, 4)
        for idx, w in enumerate(raw_weights)
    }
    return class_weights


def load_data(augment=False):

    print("Veri seti yükleniyor...")

    # Klasör kontrolü
    if not os.path.isdir(TRAIN_DIR):
        raise FileNotFoundError(f"Eğitim klasörü bulunamadı: {TRAIN_DIR}")

    if not os.path.isdir(TEST_DIR):
        raise FileNotFoundError(f"Test klasörü bulunamadı: {TEST_DIR}")

    # Eğitim verisinin %80'i
    train_raw = tf.keras.utils.image_dataset_from_directory(
        TRAIN_DIR,
        image_size=(IMG_HEIGHT, IMG_WIDTH),
        color_mode="grayscale",
        batch_size=BATCH_SIZE,
        label_mode="categorical",
        validation_split=VALIDATION_SPLIT,
        subset="training",
        seed=SEED,
        shuffle=True
    )

    # Eğitim verisinin %20'si: doğrulama
    val_raw = tf.keras.utils.image_dataset_from_directory(
        TRAIN_DIR,
        image_size=(IMG_HEIGHT, IMG_WIDTH),
        color_mode="grayscale",
        batch_size=BATCH_SIZE,
        label_mode="categorical",
        validation_split=VALIDATION_SPLIT,
        subset="validation",
        seed=SEED,
        shuffle=True
    )

    # Sınıf isimlerini al
    class_names = train_raw.class_names

    if len(class_names) != 7:
        raise ValueError(
            f"7 sınıf bekleniyor ancak {len(class_names)} sınıf bulundu: "
            f"{class_names}"
        )

    # Test verisini ayrı yükle
    test_raw = tf.keras.utils.image_dataset_from_directory(
        TEST_DIR,
        image_size=(IMG_HEIGHT, IMG_WIDTH),
        color_mode="grayscale",
        batch_size=BATCH_SIZE,
        label_mode="categorical",
        class_names=class_names,
        shuffle=False
    )

    # Normalizasyon
    train_ds = train_raw.map(
        normalize_images,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    # Veri artırma (sadece eğitim setine uygulanır)
    if augment:
        augmentation = build_data_augmentation()
        train_ds = train_ds.map(
            lambda x, y: (augmentation(x, training=True), y),
            num_parallel_calls=tf.data.AUTOTUNE
        )

    val_ds = val_raw.map(
        normalize_images,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    test_ds = test_raw.map(
        normalize_images,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    # Veri yükleme performansını iyileştir
    train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
    val_ds = val_ds.prefetch(tf.data.AUTOTUNE)
    test_ds = test_ds.prefetch(tf.data.AUTOTUNE)

    return train_ds, val_ds, test_ds, class_names


if __name__ == "__main__":

    train_data, val_data, test_data, classes = load_data(augment=True)
    weights = compute_class_weights(classes)

    print("\n--- VERİ HAZIRLAMA BAŞARILI ---")
    print("Sınıf sayısı:", len(classes))
    print("Sınıflar:", classes)
    print("Sınıf ağırlıkları:", {classes[i]: w for i, w in weights.items()})

    print("Eğitim batch sayısı:",
          tf.data.experimental.cardinality(train_data).numpy())

    print("Doğrulama batch sayısı:",
          tf.data.experimental.cardinality(val_data).numpy())

    print("Test batch sayısı:",
          tf.data.experimental.cardinality(test_data).numpy())
