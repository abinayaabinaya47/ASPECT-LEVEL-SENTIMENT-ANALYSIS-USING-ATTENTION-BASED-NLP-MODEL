import pickle
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.layers import Layer

# 🔥 COPY Attention HERE (IMPORTANT)
class Attention(Layer):
    def call(self, inputs):
        score = tf.nn.tanh(inputs)
        weights = tf.nn.softmax(score, axis=1)
        context = weights * inputs
        context = tf.reduce_sum(context, axis=1)
        return context

# Load model
model = load_model("model.h5", custom_objects={"Attention": Attention})

# Load tokenizer
with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

# Load label encoder
with open("label_encoder.pkl", "rb") as f:
    le = pickle.load(f)

def rule_based(text):
    text = text.lower()

    # Positive words
    positive_words = ["good", "tasty", "nice", "excellent", "delicious"]

    # Negative words
    negative_words = ["bad", "slow", "low", "poor", "expensive", "not affordable"]

    # Neutral words 🔥
    neutral_words = ["average", "okay", "ok", "fine"]

    for word in positive_words:
        if word in text:
            return "positive"

    for word in negative_words:
        if word in text:
            return "negative"

    for word in neutral_words:
        if word in text:
            return "neutral"

    return None

def predict(text):
    rule = rule_based(text)

    if rule is not None:   # 🔥 important change
        return rule

    seq = tokenizer.texts_to_sequences([text])
    padded = pad_sequences(seq, maxlen=20)

    pred = model.predict(padded)
    return le.inverse_transform([pred.argmax()])[0]