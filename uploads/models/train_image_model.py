import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import os
import matplotlib.pyplot as plt

# Dataset directory must contain: dataset/images/real and dataset/images/fake
DATASET_DIR = "dataset/images"

# Count number of images
fake_path = "dataset/images/fake"
real_path = "dataset/images/real"

print(" Fake images:", len(os.listdir(fake_path)))
print(" Real images:", len(os.listdir(real_path)))


def create_model():
    # Use MobileNetV2 as feature extractor
    base_model = keras.applications.MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights="imagenet"
    )

    # Fine-tune last 30 layers
    for layer in base_model.layers[:-30]:
        layer.trainable = False
    for layer in base_model.layers[-30:]:
        layer.trainable = True

    x = layers.GlobalAveragePooling2D()(base_model.output)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.4)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)

    output = layers.Dense(1, activation="sigmoid")(x)

    model = keras.Model(inputs=base_model.input, outputs=output)

    # For M4, regular Adam is correct & fast
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-5),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    return model


def train():
    print("\n Loading dataset...\n")

    # Data Augmentation
    data_aug = keras.Sequential([
        layers.Rescaling(1./255),
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.30),
        layers.RandomZoom(0.30),
        layers.RandomContrast(0.4),
    ])

    # Load Dataset
    full_ds = keras.preprocessing.image_dataset_from_directory(
        DATASET_DIR,
        label_mode="binary",
        image_size=(224, 224),
        batch_size=32,
        shuffle=True,
        seed=42
    )

    total_batches = len(full_ds)
    train_size = int(total_batches * 0.85)

    train_ds = full_ds.take(train_size).map(lambda x, y: (data_aug(x), y))
    val_ds = full_ds.skip(train_size).map(lambda x, y: (layers.Rescaling(1./255)(x), y))

    train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
    val_ds = val_ds.prefetch(tf.data.AUTOTUNE)

    model = create_model()
    print(model.summary())

    os.makedirs("models", exist_ok=True)

    # Save as HDF5 to avoid .keras saving errors
    checkpoint = keras.callbacks.ModelCheckpoint(
        "models/best_model_v2.h5",
        monitor="val_accuracy",
        save_best_only=True,
        mode="max",
        verbose=1
    )

    lr_reduce = keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.3,
        patience=3,
        min_lr=1e-7,
        verbose=1
    )

    early_stop = keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=7,
        restore_best_weights=True,
        verbose=1
    )

    print("Training started!")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=15,
        callbacks=[checkpoint, lr_reduce, early_stop],
        verbose=1
    )

    print(" Best model saved → models/best_model_v2.h5")

    # Accuracy graph
    plt.figure()
    plt.plot(history.history['accuracy'], label="Train Acc")
    plt.plot(history.history['val_accuracy'], label="Val Acc")
    plt.title("Accuracy Graph")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.savefig("models/accuracy_plot_v2.png")
    plt.show()

    # Loss graph
    plt.figure()
    plt.plot(history.history['loss'], label="Train Loss")
    plt.plot(history.history['val_loss'], label="Val Loss")
    plt.title("Loss Graph")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.savefig("models/loss_plot_v2.png")
    plt.show()

    return history


if __name__ == "__main__":
    train()
