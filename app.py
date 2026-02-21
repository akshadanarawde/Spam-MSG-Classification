
import streamlit as st
import joblib
import time

# -------------------- Page Config --------------------
st.set_page_config(
    page_title="SMS Spam Detection",
    page_icon="📩",
    layout="centered"
)

# -------------------- Custom CSS --------------------
st.markdown("""
    <style>
    .main {
        background-color: #f5f7fa;
    }
    .stButton>button {
        width: 100%;
        border-radius: 10px;
        height: 3em;
        font-size: 18px;
    }
    .result-box {
        padding: 15px;
        border-radius: 10px;
        font-size: 20px;
        text-align: center;
        font-weight: bold;
    }
    </style>
""", unsafe_allow_html=True)

# -------------------- Load Model --------------------
@st.cache_resource
def load_files():
    model = joblib.load("model.joblib")
    vectorizer = joblib.load("scaled.joblib")
    return model, vectorizer

model, scaled = load_files()

# -------------------- Title Section --------------------
st.markdown("<h1 style='text-align: center;'>📩 SMS Spam Detection App</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center;'>Check whether your message is <b>Spam</b> or <b>Ham</b> instantly 🚀</p>", unsafe_allow_html=True)

st.divider()

# -------------------- Input Section --------------------
message = st.text_area("✍️ Enter your message below:", height=150)

col1, col2 = st.columns(2)

with col1:
    predict_btn = st.button("🔍 Predict")

with col2:
    clear_btn = st.button("🗑 Clear")

if clear_btn:
    st.rerun()

# -------------------- Prediction --------------------
if predict_btn:

    if message.strip() == "":
        st.warning("⚠️ Please enter a message first.")
    else:
        with st.spinner("Analyzing message..."):
            time.sleep(1)

            try:
                message_transformed = scaled.transform([message])
                prediction = model.predict(message_transformed)
                probability = model.predict_proba(message_transformed)

                spam_prob = probability[0][1]
                ham_prob = probability[0][0]

                st.divider()

                if prediction[0] == 1:
                    st.markdown(f"""
                        <div class="result-box" style="background-color:#ffe6e6; color:#b30000;">
                        🚨 SPAM DETECTED!
                        </div>
                    """, unsafe_allow_html=True)
                    st.progress(float(spam_prob))
                    st.write(f"**Spam Confidence:** {spam_prob*100:.2f}%")

                else:
                    st.markdown(f"""
                        <div class="result-box" style="background-color:#e6ffe6; color:#006600;">
                        ✅ HAM (Not Spam)
                        </div>
                    """, unsafe_allow_html=True)
                    st.progress(float(ham_prob))
                    st.write(f"**Ham Confidence:** {ham_prob*100:.2f}%")

            except Exception as e:
                st.error("❌ Something went wrong!")
                st.write(e)

st.divider()

# -------------------- Footer --------------------
st.markdown(
    "<p style='text-align:center; font-size:14px;'>Built with ❤️ using Streamlit</p>",
    unsafe_allow_html=True
)