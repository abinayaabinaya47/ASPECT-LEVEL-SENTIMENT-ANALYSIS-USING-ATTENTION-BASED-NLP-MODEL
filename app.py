
import streamlit as st
from model import predict
from aspects import aspects
import re

st.set_page_config(page_title="Aspect Sentiment", layout="wide")

st.title("🍽️ Multi-Aspect Sentiment Analysis")

text = st.text_area("Enter Review")


# ✅ Rule-based correction
def rule_based(text):
    text = text.lower()

    # 🔥 Handle negation first
    if "not good" in text or "not tasty" in text or "not nice" in text:
        return "negative"

    positive_words = ["good", "tasty", "nice", "excellent", "delicious"]

    negative_words = [
        "bad", "slow", "low", "poor", "expensive",
        "worst", "terrible", "horrible", "dirty"
    ]

    neutral_words = ["average", "okay", "ok", "fine"]

    # 🔥 Check negative first
    for word in negative_words:
        if word in text:
            return "negative"

    for word in positive_words:
        if word in text:
            return "positive"

    for word in neutral_words:
        if word in text:
            return "neutral"

    return None


# ✅ Main analysis function
def analyze(text):
    result = {}

    # 🔥 Improved sentence splitting
    sentences = re.split(r'\bbut\b|\band\b|,', text.lower())

    for aspect, keywords in aspects.items():
        for sentence in sentences:
            for word in keywords:
                if word in sentence:

                    # 🔥 Apply rule-based first
                    rule = rule_based(sentence)

                    if rule is not None:
                        result[aspect] = rule
                    else:
                        result[aspect] = predict(sentence)

                    break
            if aspect in result:
                break

    return result


# ✅ UI button action
if st.button("Analyze"):
    if text.strip() == "":
        st.warning("Enter review")
    else:
        results = analyze(text)

        if not results:
            st.write("No aspects detected")
        else:
            for k, v in results.items():
                st.write(f"**{k.capitalize()} → {v.capitalize()}**")
                