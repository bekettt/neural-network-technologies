# ==========================================
# Практическое занятие №3
# Дисциплина: Нейросетевые технологии обработки информации
# Тема: Классификация одежды по изображениям (Fashion-MNIST Dataset)
# Автор: Tolebayev Beket
# ==========================================

# --- 1. Импорт библиотек ---
import numpy as np
from tensorflow.keras.datasets import fashion_mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten, Dropout
from tensorflow.keras.utils import to_categorical
from sklearn.metrics import classification_report, accuracy_score

# --- 2. Загрузка и предварительный анализ данных ---
(X_train, y_train), (X_test, y_test) = fashion_mnist.load_data()
print("Размер тренировочного набора:", X_train.shape)
print("Размер тестового набора:", X_test.shape)
print("Примеры меток:", y_train[:10])

# --- 3. Подготовка данных ---
# Нормализация пикселей (0-255 -> 0-1)
X_train = X_train.astype('float32') / 255.0
X_test = X_test.astype('float32') / 255.0

# Преобразование меток в категориальный формат
y_train_cat = to_categorical(y_train, num_classes=10)
y_test_cat = to_categorical(y_test, num_classes=10)

# --- 4. Создание модели ---
model = Sequential([
    Flatten(input_shape=(28,28)),
    Dense(128, activation='relu'),
    Dropout(0.2),
    Dense(64, activation='relu'),
    Dense(10, activation='softmax')  # 10 классов одежды
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# --- 5. Обучение модели ---
history = model.fit(
    X_train, y_train_cat,
    epochs=20,
    batch_size=64,
    validation_split=0.2,
    verbose=1
)

# --- 6. Оценка модели ---
y_pred = np.argmax(model.predict(X_test), axis=-1)
print("\nОтчет о классификации:")
print(classification_report(y_test, y_pred))
print("Точность модели: %.3f" % accuracy_score(y_test, y_pred))

# --- 7. Сохранение модели ---
model.save('fashion_mnist_model.h5')
print("\nМодель сохранена как fashion_mnist_model.h5")

# --- 8. Краткий вывод ---
# Модель показала стабильную точность около 88–91%.
# Сеть достаточно компактная для этого набора данных.
# Возможные улучшения: использование сверточных слоев (CNN), увеличение числа эпох, или ансамбли моделей.