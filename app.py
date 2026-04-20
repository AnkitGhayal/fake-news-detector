import streamlit as st
import pickle
import re
import time

# ---------------- CONFIG ----------------
st.set_page_config(page_title="AI News Assistant", page_icon="🧠", layout="centered")

# ---------------- LOAD MODEL ----------------
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# ---------------- STYLE ----------------
st.markdown("""
<style>
.stChatMessage {
    animation: fadeIn 0.4s ease-in;
}
@keyframes fadeIn {
    from {opacity: 0;}
    to {opacity: 1;}
}
.title {
    text-align:center;
    font-size:32px;
    font-weight:bold;
}
.subtitle {
    text-align:center;
    color:gray;
    margin-bottom:20px;
}
</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------
st.markdown('<div class="title">🧠 AI Fake News Assistant</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Smart detection with explanation</div>', unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------
st.sidebar.markdown("## ⚙️ Control Panel")

if st.sidebar.button("🔄 Reset Chat"):
    st.session_state.messages = []

st.sidebar.markdown("---")
st.sidebar.markdown("### Model")
st.sidebar.write("TF-IDF + Logistic Regression")

st.sidebar.markdown("---")
st.sidebar.markdown("### Try Example")

col1, col2 = st.sidebar.columns(2)

if col1.button("Fake"):
    st.session_state.sample = "Miracle cure drink burns fat instantly!"

if col2.button("Real"):
    st.session_state.sample = "Government announces new education policy"

# ---------------- CHAT MEMORY ----------------
if "messages" not in st.session_state:
    st.session_state.messages = []

# ---------------- DISPLAY CHAT ----------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ---------------- FUNCTIONS ----------------

def type_text(text):
    placeholder = st.empty()
    typed = ""
    for char in text:
        typed += char
        placeholder.markdown(typed)
        time.sleep(0.01)

# suspicious highlight words
suspicious_words = ["shocking", "breaking", "miracle", "secret", "exposed", "alert"]

def highlight_words(text):
    for word in suspicious_words:
        text = re.sub(f"(?i){word}", f"🔴 **{word.upper()}**", text)
    return text

# strong fake rules
strong_fake_words = ["miracle", "100% cure", "guaranteed", "instant", "secret formula", "diet drink"]

def is_strong_fake(text):
    text_lower = text.lower()
    return any(word in text_lower for word in strong_fake_words)

# ---------------- INPUT ----------------
user_input = st.chat_input("Type or paste news here...")

# sample auto-fill
if "sample" in st.session_state:
    user_input = st.session_state.sample
    del st.session_state.sample

# ---------------- PROCESS ----------------
if user_input:

    st.session_state.messages.append({"role": "user", "content": user_input})

    with st.chat_message("user"):
        st.write(user_input)

    with st.spinner("🧠 AI analyzing..."):
        time.sleep(1)

        vec = vectorizer.transform([user_input])
        pred = model.predict(vec)
        prob = model.predict_proba(vec)
        confidence = max(prob[0]) * 100

    highlighted = highlight_words(user_input)

    # ---------------- FINAL DECISION ----------------

    # Rule-based override (VERY IMPORTANT)
    if is_strong_fake(user_input):
        reply = f"""
🛑 **FAKE NEWS DETECTED**

Confidence: High (Rule-based detection)

**Why?**
- Contains strong fake indicators like miracle / instant / guaranteed

**Text Analysis:**
{highlighted}
"""

    elif pred[0] == 0:
        reply = f"""
🛑 **FAKE NEWS DETECTED**

Confidence: {confidence:.2f}%

**Why?**
- Matches fake news patterns from dataset

**Text Analysis:**
{highlighted}
"""

    else:
        reply = f"""
✅ **LIKELY REAL NEWS**

Confidence: {confidence:.2f}%

**Why?**
- Language appears credible
- No strong misleading signals detected

**Text Analysis:**
{highlighted}
"""

    # save response
    st.session_state.messages.append({"role": "assistant", "content": reply})

    # show typing effect
    with st.chat_message("assistant"):
        type_text(reply)

    st.progress(int(confidence))
    st.markdown("---")