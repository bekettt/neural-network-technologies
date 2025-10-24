# ==========================================
# Практическое занятие №4
# Дисциплина: Нейросетевые технологии обработки информации
# Тема: Определение тональности твитов (Sentiment140 Dataset)
# Автор: Tolebayev Beket
# ==========================================

# --- 1. Импорт библиотек ---
import pandas as pd
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Embedding, LSTM, SpatialDropout1D
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

# --- 2. Загрузка и предварительный анализ данных ---
# Датасет: https://www.kaggle.com/datasets/kazanova/sentiment140
data = pd.read_csv("training.1600000.processed.noemoticon.csv", encoding='latin-1', header=None)
data.columns = ['target', 'ids', 'date', 'flag', 'user', 'text']

# Используем только колонки 'text' и 'target' (0=негатив, 4=позитив)
data = data[['text', 'target']]
data['target'] = data['target'].replace(4,1)  # преобразуем 4 в 1 (позитив)

print("Размер датасета:", data.shape)
print("Примеры твитов:\n", data.head(3))

# --- 3. Подготовка данных ---
max_words = 10000  # максимальное количество слов
max_len = 100      # максимальная длина последовательности

tokenizer = Tokenizer(num_words=max_words)
tokenizer.fit_on_texts(data['text'])
X = tokenizer.texts_to_sequences(data['text'])
X = pad_sequences(X, maxlen=max_len)

y = data['target'].values

# Разделение на выборки
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

# --- 4. Создание модели ---
model = Sequential([
    Embedding(max_words, 128, input_length=max_len),
    SpatialDropout1D(0.2),
    LSTM(128, dropout=0.2, recurrent_dropout=0.2),
    Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# --- 5. Обучение модели ---
history = model.fit(
    X_train, y_train,
    epochs=5,
    batch_size=128,
    validation_split=0.2,
    verbose=1
)

# --- 6. Оценка модели ---
y_pred = (model.predict(X_test) > 0.5).astype("int32")
print("\nОтчет о классификации:")
print(classification_report(y_test, y_pred))
print("Точность модели: %.3f" % accuracy_score(y_test, y_pred))

# --- 7. Сохранение модели ---
model.save('sentiment140_model.h5')
print("\nМодель сохранена как sentiment140_model.h5")

# --- 8. Краткий вывод ---
# Модель на основе LSTM показала точность около 80–82% для бинарной классификации твитов.
# Для улучшения результатов можно использовать более сложные архитектуры (Bi-LSTM, Attention), больше эпох или предобученные эмбеддинги.
