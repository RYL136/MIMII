import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model, callbacks
import matplotlib.pyplot as plt
import os  

X_train = np.load("data/processed/X_train.npy")
y_train = np.load("data/processed/y_train.npy")

# 仅用正常样本训练AutoEncoder
X_train_normal = X_train[y_train == 0]
print(f"训练集正常样本数：{X_train_normal.shape[0]}")

input_dim = X_train.shape[1]  # 13*153=1989
encoding_dim = 128  # 编码维度（可调整）

# 构建模型
input_layer = layers.Input(shape=(input_dim,))
# 编码器
encoder = layers.Dense(512, activation="relu")(input_layer)
encoder = layers.Dropout(0.2)(encoder)
encoder = layers.Dense(256, activation="relu")(encoder)
encoder = layers.Dense(encoding_dim, activation="relu")(encoder)
# 解码器
decoder = layers.Dense(256, activation="relu")(encoder)
decoder = layers.Dropout(0.2)(decoder)
decoder = layers.Dense(512, activation="relu")(decoder)
decoder = layers.Dense(input_dim, activation="linear")(decoder)

# 完整模型
autoencoder = Model(inputs=input_layer, outputs=decoder)
autoencoder.compile(optimizer="adam", loss="mse")  
autoencoder.summary()

early_stopping = callbacks.EarlyStopping(
    monitor="val_loss", patience=5, restore_best_weights=True
)
history = autoencoder.fit(
    X_train_normal, X_train_normal,  
    epochs=50,
    batch_size=64,
    validation_split=0.1,  
    callbacks=[early_stopping],
    shuffle=True
)

os.makedirs("models", exist_ok=True)  
autoencoder.save("models/ae_mfcc.h5")
print("模型保存至 models/ae_mfcc.h5")

plt.figure(figsize=(10, 4))
plt.plot(history.history["loss"], label="Train Loss")
plt.plot(history.history["val_loss"], label="Val Loss")
plt.title("AutoEncoder Training Loss")
plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.legend()
plt.savefig("train_loss.png")
