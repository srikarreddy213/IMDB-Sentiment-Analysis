import streamlit as st
import tensorflow as tf
import numpy as np
import re
import string

model = tf.keras.models.load_model(
    "best_sentiment_model.keras"
)

word_index = tf.keras.datasets.imdb.get_word_index()

max_length = 200

def encode_review(text):

    text = text.lower()

    text = re.sub(r'<.*?>', ' ', text)

    text = text.translate(
        str.maketrans(
            '',
            '',
            string.punctuation
        )
    )

    words = text.split()

    encoded = []

    for word in words:

        index = word_index.get(word)

        if index is not None and index < 9997:
            encoded.append(index + 3)

    encoded = tf.keras.preprocessing.sequence.pad_sequences(
        [encoded],
        maxlen=max_length,
        padding='post',
        truncating='post'
    )

    return encoded

st.title("Movie Review Sentiment Analysis")

review = st.text_area(
    "Enter Movie Review"
)

if st.button("Predict"):

    seq = encode_review(review)

    prediction = float(
        model.predict(seq)[0][0]
    )

    sentiment = (
        "Positive"
        if prediction >= 0.5
        else "Negative"
    )

    confidence = round(
        max(prediction, 1-prediction) * 100,
        2
    )

    st.success(
        f"Sentiment: {sentiment}"
    )

    st.info(
        f"Confidence: {confidence}%"
    )
