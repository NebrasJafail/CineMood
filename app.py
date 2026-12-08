import pandas as pd
import streamlit as st
from transformers import pipeline

st.set_page_config(page_title="CineMood by Nebras", page_icon="🍿", layout="centered")

# ---------- style (burgundy + gold) ----------
st.markdown("""
<style>
.stApp { background: linear-gradient(180deg, #2B0A14 0%, #4A1024 100%); color: #F5E6C8; }
h1, h2, h3 { color: #D4AF37 !important; font-family: Georgia, serif; }
p, label, .stMarkdown { color: #F5E6C8 !important; }
.stButton > button { background: #D4AF37; color: #2B0A14; border: none; border-radius: 20px;
                     font-weight: bold; padding: 0.5rem 2rem; }
.stButton > button:hover { background: #F0D77A; color: #2B0A14; }
.result-card { background: rgba(212, 175, 55, 0.12); border: 1px solid #D4AF37;
               border-radius: 16px; padding: 1.2rem; text-align: center; margin-bottom: 1rem; }
.big { font-size: 3rem; margin: 0; }
.label { font-size: 1.4rem; color: #D4AF37; font-weight: bold; margin: 0; }
.small { font-size: 0.9rem; opacity: 0.8; margin: 0; }
/* text you type: dark text on a light box so it is readable */
    .stTextArea textarea, .stTextInput input {
        color: #2B0A14 !important; background: #FFF8E7 !important; caret-color: #2B0A14;
    }
    .stTextArea textarea::placeholder { color: #9C7B6B !important; opacity: 1; }
    .stButton > button p, .stDownloadButton > button p { color: #2B0A14 !important; font-weight: bold; }
    .result-card p { color: #F5E6C8 !important; }
    .result-card .label { color: #D4AF37 !important; }
    
</style>
""", unsafe_allow_html=True)

SENTIMENT_MODELS = {
    "Twitter RoBERTa (fast)": "cardiffnlp/twitter-roberta-base-sentiment-latest",
    "SiEBERT (most accurate, slower)": "siebert/sentiment-roberta-large-english",
    "NLPTown (1-5 stars)": "nlptown/bert-base-multilingual-uncased-sentiment",
}
ZERO_SHOT_MODEL = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
TOPICS = ["Acting", "Story", "Visuals", "Music", "Directing", "Emotions", "Comparison"]
TOPIC_EMOJI = {"Acting": "🎭", "Story": "📖", "Visuals": "🎨", "Music": "🎵",
               "Directing": "🎬", "Emotions": "💔", "Comparison": "⚖️"}
MOOD = {"positive": ("🌟", "Loved it"), "negative": ("🍅", "Not a fan"), "neutral": ("😶", "Mixed feelings")}


def to_sentiment(label):
    label = label.lower()
    if label.startswith(("4", "5")) or "pos" in label:
        return "positive"
    if label.startswith(("1", "2")) or "neg" in label:
        return "negative"
    return "neutral"


@st.cache_resource(max_entries=1)   # keep one sentiment model in memory (Streamlit Cloud has limited RAM)
def load_sentiment(model_name):
    return pipeline("text-classification", model=model_name)


@st.cache_resource
def load_zero_shot():
    return pipeline("zero-shot-classification", model=ZERO_SHOT_MODEL)


def analyze(text, model_name):
    sent = load_sentiment(model_name)(text, truncation=True, max_length=512)[0]
    topic = load_zero_shot()(text, candidate_labels=TOPICS, truncation=True,
                             hypothesis_template="This movie review is mainly about {}.")
    return sent, topic


st.title("🍿 CineMood")
st.write("Paste a movie review and find out the **mood** and what the review is **mainly about**, "
         "using pretrained Hugging Face models.")

model_choice = st.selectbox("Choose a sentiment model", list(SENTIMENT_MODELS.keys()))
model_name = SENTIMENT_MODELS[model_choice]

tab1, tab2 = st.tabs(["🎟️ One review", "📂 Many reviews (CSV)"])

with tab1:
    review = st.text_area("Your review", height=150,
                          placeholder="The acting was brilliant, but the ending felt rushed...")
    if st.button("Analyze 🎬"):
        if not review.strip():
            st.warning("Please write a review first.")
        else:
            with st.spinner("Rolling the film... 🎞️"):
                sent, topic = analyze(review, model_name)

            mood = to_sentiment(sent["label"])
            emoji, text = MOOD[mood]
            top = topic["labels"][0]

            col1, col2 = st.columns(2)
            col1.markdown(f"""<div class="result-card"><p class="big">{emoji}</p>
                <p class="label">{text}</p>
                <p class="small">{sent['label']} · {sent['score']:.0%} sure</p></div>""",
                          unsafe_allow_html=True)
            col2.markdown(f"""<div class="result-card"><p class="big">{TOPIC_EMOJI[top]}</p>
                <p class="label">{top}</p>
                <p class="small">main topic · {topic['scores'][0]:.0%}</p></div>""",
                          unsafe_allow_html=True)

            st.subheader("Topic scores")
            st.bar_chart(pd.Series(topic["scores"], index=topic["labels"]), color="#D4AF37")

with tab2:
    st.write("Upload a CSV file with a column named **text**.")
    file = st.file_uploader("CSV file", type="csv")
    if file is not None:
        data = pd.read_csv(file)
        if "text" not in data.columns:
            st.error("The file needs a column named 'text'.")
        else:
            data = data.head(50)
            if st.button("Analyze all 🎬"):
                moods, scores, topics = [], [], []
                bar = st.progress(0)
                for i, t in enumerate(data["text"].astype(str)):
                    sent, topic = analyze(t, model_name)
                    moods.append(to_sentiment(sent["label"]))
                    scores.append(round(sent["score"], 2))
                    topics.append(topic["labels"][0])
                    bar.progress((i + 1) / len(data))
                data["mood"], data["confidence"], data["topic"] = moods, scores, topics

                c1, c2 = st.columns(2)
                c1.subheader("Mood")
                c1.bar_chart(data["mood"].value_counts(), color="#7B1E3A")
                c2.subheader("Topics")
                c2.bar_chart(data["topic"].value_counts(), color="#D4AF37")
                st.dataframe(data)
                st.download_button("Download results", data.to_csv(index=False), "cinemood_results.csv")

st.caption("Made by Nebras Jafail · Pretrained models can be wrong with sarcasm, mixed opinions and very long reviews.")
