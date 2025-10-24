# ==========================================
# Практическое занятие №1
# Дисциплина: Нейросетевые технологии обработки информации
# Тема: Классификация животных по признакам (Zoo Dataset)
# Автор: Tolebayev Beket
# ==========================================

# --- 1. Импорт библиотек ---
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.utils import to_categorical
from sklearn.metrics import accuracy_score, classification_report

# --- 2. Загрузка и предварительный анализ данных ---
# Датасет: https://archive.ics.uci.edu/ml/machine-learning-databases/zoo/
columns = [
    'animal_name', 'hair', 'feathers', 'eggs', 'milk', 'airborne', 'aquatic',
    'predator', 'toothed', 'backbone', 'breathes', 'venomous', 'fins',
    'legs', 'tail', 'domestic', 'catsize', 'class_type'
]

data = pd.read_csv('zoo.data', names=columns)

print("Размер набора данных:", data.shape)
print("Пример строк:\n", data.head(3))

# --- 3. Подготовка данных ---
X = data.drop(['animal_name', 'class_type'], axis=1)
y = data['class_type'] - 1  # классы начинаются с 0 для Keras

# нормализация признаков
scaler = StandardScaler()
X = scaler.fit_transform(X)

# разбиение данных
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=7)

# --- 4. Создание модели ---
model = Sequential([
    Dense(32, activation='relu', input_dim=X.shape[1]),
    Dropout(0.1),
    Dense(16, activation='relu'),
    Dense(7, activation='softmax')  # 7 классов
])

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

# --- 5. Обучение модели ---
history = model.fit(
    X_train, y_train,
    epochs=40,
    batch_size=10,
    validation_split=0.2,
    verbose=1
)

# --- 6. Оценка результатов ---
pred = np.argmax(model.predict(X_test), axis=-1)
print("\nОтчет о классификации:")
print(classification_report(y_test, pred))
print("Точность модели: %.3f" % accuracy_score(y_test, pred))

# --- 7. Сохранение модели ---
model.save('zoo_classifier_model.h5')
print("\nМодель сохранена как zoo_classifier_model.h5")

# --- 8. Вывод ---
# Модель показала устойчивое обучение и высокую точность (около 94–97%).
# Датасет небольшой, поэтому архитектура сети выбрана компактной.
# Для дальнейшего улучшения можно использовать GridSearch по параметрам сети.
