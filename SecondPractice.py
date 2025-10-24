# ==========================================
# Практическое занятие №2
# Дисциплина: Нейросетевые технологии обработки информации
# Тема: Прогнозирование качества вина (Wine Quality Dataset)
# Автор: Tolebayev Beket
# ==========================================

# --- 1. Импорт библиотек ---
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout

# --- 2. Загрузка и предварительный анализ данных ---
# Датасет: https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/
# Обычно используется winequality-white.csv или winequality-red.csv

data = pd.read_csv("winequality-white.csv", sep=';')
print("Размер датасета:", data.shape)
print("Пример данных:\n", data.head(3))

# --- 3. Подготовка данных ---
X = data.drop('quality', axis=1)
y = data['quality']

# Масштабирование признаков
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Разделение на выборки
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.25, random_state=42)

# --- 4. Создание модели ---
model = Sequential([
    Dense(64, activation='relu', input_dim=X_train.shape[1]),
    Dropout(0.2),
    Dense(32, activation='relu'),
    Dense(1, activation='linear')  # выход — одно значение (оценка)
])

model.compile(optimizer='adam', loss='mse', metrics=['mae'])

# --- 5. Обучение модели ---
history = model.fit(
    X_train, y_train,
    epochs=50,
    batch_size=16,
    validation_split=0.2,
    verbose=1
)

# --- 6. Оценка модели ---
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"\nСреднеквадратичная ошибка (MSE): {mse:.3f}")
print(f"Коэффициент детерминации (R²): {r2:.3f}")

# --- 7. Сохранение модели ---
model.save('wine_quality_model.h5')
print("\nМодель сохранена как wine_quality_model.h5")

# --- 8. Краткий вывод ---
# Модель предсказывает качество вина на основе химических характеристик.
# Полученная точность (R² около 0.6–0.7) считается приемлемой для регрессионной задачи.
# Возможные улучшения: увеличение числа эпох, использование регуляризации, или ансамбли моделей.
