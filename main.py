# lab5_elections_mlp.py
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import tensorflow as tf
from tensorflow import keras

# 1. Загрузка данных
print("Загрузка данных...")
X = np.loadtxt('dataIn.txt', dtype=int)      # ← БЕЗ .T !!!
y = np.loadtxt('dataOut.txt', dtype=int)     # ← БЕЗ .T !!!

print(f"Размер входных данных: {X.shape}")   # должно быть (200, 12)
print(f"Размер выходных данных: {y.shape}")  # должно быть (200, 2)

# Преобразуем one-hot в метки классов (0 или 1)
y_labels = np.argmax(y, axis=1)  # 0 — правящая партия, 1 — оппозиция

# 2. Разделение на обучающую и тестовую выборки
X_train, X_test, y_train, y_test = train_test_split(
    X, y_labels, test_size=0.3, random_state=42, stratify=y_labels
)

# 3. Нормализация входных данных (важно для нейронных сетей!)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 4. Создание MLP строго по заданию:
#    — один скрытый слой
#    — функция активации logsig (логистическая сигмоида)
#    — выходной слой с softmax (так как два класса)
model = keras.Sequential([
    keras.layers.Dense(
        units=20,                    # можно подобрать, в примере часто 10–30
        activation='sigmoid',        # logsig = sigmoid
        input_shape=(12,),
        name='hidden_layer'
    ),
    keras.layers.Dense(
        units=2,
        activation='softmax',        # для многоклассовой классификации
        name='output_layer'
    )
])

# Компиляция модели
model.compile(
    optimizer='adam',                    # современный и надёжный
    loss='sparse_categorical_crossentropy',  # потому что y — это метки 0/1, а не one-hot
    metrics=['accuracy']
)

model.summary()

# 5. Обучение модели
history = model.fit(
    X_train, y_train,
    epochs=100,
    batch_size=16,
    validation_data=(X_test, y_test),
    verbose=1
)

# 6. Оценка на тестовой выборке
test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"\nТочность на тестовой выборке: {test_accuracy:.4f}")

# Предсказания
y_pred_prob = model.predict(X_test)
y_pred = np.argmax(y_pred_prob, axis=1)

print("Classification Report:")
print(classification_report(y_test, y_pred, target_names=['Правящая партия', 'Оппозиция']))

# Матрица ошибок
cm = confusion_matrix(y_test, y_pred)
print("Матрица ошибок:")
print(cm)

# 7. Визуализация результатов

# График функции потерь
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='Обучающая выборка')
plt.plot(history.history['val_loss'], label='Валидационная выборка')
plt.title('Функция потерь')
plt.xlabel('Эпоха')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)

# График точности
plt.subplot(1, 2, 2)
plt.plot(history.history['accuracy'], label='Обучающая выборка')
plt.plot(history.history['val_accuracy'], label='Валидационная выборка')
plt.title('Точность')
plt.xlabel('Эпоха')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()

# 8. Визуализация предсказаний (проекция на 2D через PCA — опционально, но красиво)
from sklearn.decomposition import PCA

pca = PCA(n_components=2)
X_test_pca = pca.fit_transform(X_test)

plt.figure(figsize=(8, 6))
scatter = plt.scatter(X_test_pca[:, 0], X_test_pca[:, 1], c=y_pred, cmap='bwr', alpha=0.7)
plt.colorbar(scatter, ticks=[0, 1], label='Предсказанный класс')
plt.title('Предсказания модели (проекция PCA)')
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.show()