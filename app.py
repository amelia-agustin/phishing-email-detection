import streamlit as st, torch, numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from lime.lime_text import LimeTextExplainer


MODELS = {
    "Skenario 1 (Baseline)": "models/skenario1",
    "Skenario 2 (Augmentasi Qwen)": "models/skenario2",
    "Skenario 3 (Preprocessing + Augmentasi)": "models/skenario3",
}
MAX_LEN = 256
CLASS_NAMES = ["Legitimate", "Phishing"]
device = "cuda" if torch.cuda.is_available() else "cpu"

@st.cache_resource
def load(path):
    tok = AutoTokenizer.from_pretrained(path)
    mdl = AutoModelForSequenceClassification.from_pretrained(path).to(device).eval()
    return tok, mdl

def predict_proba(texts, tok, mdl, bs=16):
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            enc = tok(list(texts[i:i+bs]), truncation=True, max_length=MAX_LEN,
                      padding=True, return_tensors="pt").to(device)
            out.append(torch.softmax(mdl(**enc).logits, -1).cpu().numpy())
    return np.concatenate(out)

st.title("Deteksi Phishing Email")
subject = st.text_input("Subject")
body = st.text_area("Body", height=250)
choice = st.multiselect("Model", list(MODELS), default=list(MODELS))
use_lime = st.checkbox("Tampilkan penjelasan LIME (lebih lambat)")

if st.button("Analisis") and (subject or body):
    text = (subject + "\n" + body).strip()
    for name in choice:
        tok, mdl = load(MODELS[name])
        p = predict_proba([text], tok, mdl)[0]
        st.subheader(name)
        st.metric("P(Phishing)", f"{p[1]:.3f}")
        st.write("Prediksi:", CLASS_NAMES[int(p[1] >= 0.5)])
        if use_lime:
            exp = LimeTextExplainer(class_names=CLASS_NAMES, random_state=42)
            e = exp.explain_instance(text, lambda t: predict_proba(t, tok, mdl),
                                     num_features=10, num_samples=500, labels=(1,))
            fig = e.as_pyplot_figure(label=1)
            for bar in fig.axes[0].patches:
                bar.set_facecolor("red" if bar.get_width() > 0 else "green")
            st.pyplot(fig)