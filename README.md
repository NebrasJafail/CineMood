# 🍿 CineMood: Pretrained Model Challenge (Movie Reviews)

**Nebras Jafail** | GA Data Science Bootcamp | Hugging Face Lab

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Try%20CineMood-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://cinemood-nebras.streamlit.app)

Files:
- `Nebras_Jafail_Movie_Reviews_Pretrained.ipynb`: the complete experiment
- `zero_shot_labeled.csv`: 40 reviews labeled by topic (labeled with AI assistance, then reviewed by me)
- `app.py`: Streamlit app (`streamlit run app.py`), live at https://cinemood-nebras.streamlit.app
- `requirements.txt`: libraries

## 1. Problem Definition
Decide if a movie review is positive or negative, and what it mainly talks about (acting, story, visuals...). Users: streaming platforms and cinemas. Success: accuracy and F1 above 0.85.

## 2. Data Collection
- Public Hugging Face dataset `jahjinx/IMDb_movie_reviews`.
- Balanced random sample of 100 reviews (50 positive, 50 negative) from the test split.
- For zero-shot, 40 reviews were labeled by topic (7 topics).

## 3. Data Preparation
- Labels 0/1 mapped to negative/positive.
- Reviews longer than 512 tokens are truncated: **19 out of 100** reviews were longer than 512 tokens.
- All model outputs (POSITIVE, neutral, 1-5 stars) mapped to positive / negative / neutral.

## 4. Model Selection
| Task | Model | Output |
|---|---|---|
| Sentiment | siebert/sentiment-roberta-large-english | pos / neg |
| Sentiment | cardiffnlp/twitter-roberta-base-sentiment-latest | pos / neu / neg |
| Sentiment | nlptown/bert-base-multilingual-uncased-sentiment | 1-5 stars |
| Zero-shot | facebook/bart-large-mnli | 7 topics |
| Zero-shot | MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli | 7 topics |

## 5. Model Card Investigation
Different training domains: siebert (many English review datasets, possible overlap with IMDb), twitter-roberta (tweets), nlptown (product reviews, 6 languages). Licenses read in the notebook.

## 6. Initial Inference Results
- A clearly positive review ("A quick, funny coming-of-age matinée romp...") was labeled **negative** in the dataset, and SiEBERT said **POSITIVE (1.00)**. The text itself sounds positive, so the dataset label may be the problem, not the model.
- "The Ator series is a shining example of what B-movies should be... they fail in every aspect" is labeled **positive** (the writer enjoys it as a "so bad it's funny" film), but SiEBERT said **NEGATIVE (1.00)**. The model reads the words, not the irony.
- A review that only tells the plot (Bela Lugosi, Dr. Lorenz) has **no opinion words**, so the model guessed POSITIVE (0.99) when the true label was negative.

## 7. Evaluation
**Sentiment (100 reviews)**

| Model | Accuracy | Macro F1 | Neutral answers | sec/review | Size (M params) |
|---|---|---|---|---|---|
| SiEBERT | **0.97** | **0.970** | 0 | 2.36 | 355 |
| Twitter RoBERTa | 0.70 | 0.777 | 20 | 0.62 | 125 |
| NLPTown | 0.73 | 0.815 | 21 | 0.68 | 167 |

**Zero-shot topics (40 reviews, 7 topics)**

| Model | Accuracy | Macro F1 | sec/review |
|---|---|---|---|
| BART-MNLI | **0.375** | **0.340** | 18.0 |
| DeBERTa-MNLI | 0.300 | 0.296 | 46.5* |

\* DeBERTa was run on the first 800 characters of each review to save time on CPU (the laptop ran out of memory), so its speed and accuracy are not a fully fair comparison.

## 8. Error Analysis
**Sentiment:** SiEBERT made only 3 mistakes. Two reviews were wrong for **all three** models. Error rate by length: SiEBERT 0% on long reviews and 6% on short ones, while Twitter RoBERTa (40% long / 20% short) and NLPTown (34% / 20%) failed much more on long reviews, mostly because they answer "neutral" or 3 stars.

**10 failure cases:**

| # | Review (start) | Expected | Predicted | Reason |
|---|---|---|---|---|
| 1 | "The Ator series is a shining example..." | positive | NEGATIVE (1.00) | Irony: "so bad it's good". Negative words, positive feeling |
| 2 | "Bela Lugosi plays Dr. Lorenz..." | negative | POSITIVE (0.99) | Only plot summary, no opinion words |
| 3 | "A quick, funny coming-of-age matinée romp..." | negative | POSITIVE (1.00) | Text sounds positive; the dataset label may be wrong |
| 4 | "I don't go for that many heist comedies..." | Acting | Comparison | Talks about actors but also compares with *The Happening* (two topics) |
| 5 | "I had read a few positive reviews of this film..." | Story | Emotions (0.49) | Plot about death and feelings, so the model sees "Emotions" |
| 6 | "I thought this movie was fantastic... 70's rock" | Acting | Music (0.46) | Praises an actor, but the film is about a rock band |
| 7 | "I saw the second part of this beautiful period piece..." | Visuals | Emotions | Talks about atmosphere and feelings of being on the ship |
| 8 | "Jimmy Stewart was a real life pilot..." | Acting | Emotions | Short review about bravery; the actor is not described with acting words |
| 9 | "This film has to be the worst I have ever seen..." | Story | Acting | Criticizes story **and** acting in the same sentence |
| 10 | "Ok, so it's not a masterpiece like the Godfather..." | Emotions | Story | Mentions another film, and "laugh" is not clearly an emotion topic |

**Patterns:** many reviews talk about **several topics**, the model over-uses **Comparison** and **Emotions**, and no review was predicted as Acting correctly (recall 0.00). Top scores were low (around 0.2-0.3), so the model was rarely confident.

## 9. Model Comparison
- **Sentiment winner: SiEBERT.** Best accuracy (0.97) and no neutral answers, and it handled long reviews well. Trade-off: it is the biggest and slowest model (355M parameters, about 4x slower). Possible data leakage: its model card says it was trained on review datasets that may include IMDb, so the score may be a bit optimistic.
- Twitter RoBERTa and NLPTown are faster but give many "neutral" / 3-star answers, which count as errors here.
- **Zero-shot winner: BART-MNLI**, but both models are far below the 0.85 goal.

## 10. Limitations
- Only 100 reviews for sentiment and 40 for topics.
- One person labeled the topics, and many reviews talk about more than one topic.
- Long reviews are truncated (19% are longer than 512 tokens).
- DeBERTa was tested on shortened text because of limited memory on CPU.
- Everything ran on CPU, so the speed numbers are slow.

## 11. Final Recommendation
- **Sentiment: use SiEBERT as-is.** It already passes the goal (0.97 > 0.85). Check the data-leakage risk with reviews from another source before using it in a real product.
- **Topics: adapt, do not use as-is.** Zero-shot is too weak (0.375). Next steps: allow more than one topic per review (multi-label), use clearer topic names, label more reviews, and fine-tune a small model on them.
