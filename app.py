import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences

model = load_model("lstm_imdb.h5")

word_index = imdb.get_word_index()

max_len = 200

def preprocess_text(text):
    words = text.lower().split()
    seq = []

    for word in words:
        if word in word_index:
            seq.append(word_index[word] + 3)  # +3 for reserved tokens
        else:
            seq.append(2)  # unknown token

    padded = pad_sequences([seq], maxlen=max_len)
    return padded

st.set_page_config(page_title="IMDB Sentiment Analysis (LSTM)", layout="centered")

st.title("IMDB Sentiment Analysis using LSTM")
st.write("Enter a movie review and the LSTM model will predict **Positive** or **Negative** sentiment.")

review = st.text_area("Enter your review:", height=150)

if st.button("Predict Sentiment"):
    if review.strip() == "":
        st.warning("Please enter some text.")
    else:
        input_data = preprocess_text(review)

        prediction = model.predict(input_data)
        score = prediction[0][0]

        sentiment = "Positive" if score > 0.5 else "Negative"

        st.subheader("Result")
        if score > 0.5:
            st.success(f"Sentiment: **{sentiment}**")
        else:
            st.error(f"Sentiment: **{sentiment}**")

        st.write(f"Prediction Score: **{score:.4f}**")
        st.progress(float(score))
