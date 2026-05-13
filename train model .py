import pandas as pd
import pickle
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Layer
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.preprocessing import LabelEncoder

# 🔥 Improved Attention Layer
class Attention(Layer):
    def __init__(self):
        super().__init__()

    def build(self, input_shape):
        self.W = self.add_weight(
            shape=(input_shape[-1], 1),
            initializer="random_normal",
            trainable=True
        )

    def call(self, inputs):
        score = tf.tensordot(inputs, self.W, axes=1)
        weights = tf.nn.softmax(score, axis=1)
        context = weights * inputs
        context = tf.reduce_sum(context, axis=1)
        return context

# Load dataset
df = pd.read_csv("dataset.csv")

# remove spaces (safe)
df.columns = df.columns.str.strip()

# use your actual column names
y = le.fit_transform(df['senitment'])
tokenizer.fit_on_texts(df['review'])

X = tokenizer.texts_to_sequences(df['review'])

# Model
model = Sequential([
    Embedding(2000, 128, input_length=30),
    LSTM(64, return_sequences=True),
    Attention(),
    Dense(32, activation='relu'),
    Dense(3, activation='softmax')
])

model.compile(
    loss='sparse_categorical_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)

# Train
model.fit(X, y, epochs=20, verbose=1)

# Save
model.save("model.h5")

with open("tokenizer.pkl", "wb") as f:
    pickle.dump(tokenizer, f)

with open("label_encoder.pkl", "wb") as f:
    pickle.dump(le, f)

print("✅ Model trained and saved!")