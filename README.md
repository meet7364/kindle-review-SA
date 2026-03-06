# 📚 Kindle Review Sentiment Analysis

Binary sentiment classification of Amazon Kindle book reviews using traditional NLP and machine learning.

## Overview

This project classifies Kindle reviews as **positive** or **negative** using a classic NLP pipeline:

1. **Text Preprocessing** — lowercasing, URL/HTML removal, stopword removal, lemmatization
2. **Feature Extraction** — Bag-of-Words (BoW) and TF-IDF vectorization
3. **Model Training** — Multinomial Naive Bayes and Logistic Regression
4. **Evaluation** — accuracy, classification reports, confusion matrices

## ⚠️ Important Note

**This analysis has been run on only 30% of the dataset** to reduce computation time. The full dataset contains ~982K reviews, and this notebook uses ~295K reviews.

**To run on the full dataset:** Comment out the data sampling code in Section 4 of `kindle_SA.ipynb`:
```python
# indexes = np.random.choice(data.index, size=int(0.3*len(data)), replace=False)
# data = data.iloc[indexes]
```

## Dataset

- **Source:** [Kaggle – Kindle Reviews](https://www.kaggle.com/datasets/bharadwaj6/kindle-reviews)
- **Size:** ~982K reviews (30% sample used → ~295K)
- **Key columns:** `reviewText` (input), `overall` (1–5 star rating → binary label)
- **Binary mapping:** rating > 3 → Positive (1), rating ≤ 3 → Negative (0)

### About the Dataset

**Context:** A small subset of product reviews from the Amazon Kindle Store category.

**Content:** 5-core dataset of product reviews from Amazon Kindle Store category from **May 1996 – July 2014**. Contains a total of **982,619 entries**. Each reviewer has at least 5 reviews and each product has at least 5 reviews in this dataset.

### Columns

| Column | Description |
|---|---|
| `asin` | ID of the product (e.g., `B000FA64PK`) |
| `helpful` | Helpfulness rating of the review (e.g., 2/3) |
| `overall` | Rating of the product (1–5) |
| `reviewText` | Text of the review (heading) |
| `reviewTime` | Time of the review (raw) |
| `reviewerID` | ID of the reviewer (e.g., `A3SPTOKDG7WBLN`) |
| `reviewerName` | Name of the reviewer |
| `summary` | Summary of the review (description) |
| `unixReviewTime` | Unix timestamp |

> **Which file to use?** The dataset originally contained a JSON file of the reviews, but a CSV file is also available with the same data. You can use whichever one is easier to work with.

### Acknowledgements

This dataset is taken from [Amazon Product Data](http://jmcauley.ucsd.edu/data/amazon/), Julian McAuley, UCSD. License to the data files belongs to them.

### Inspiration

- Sentiment analysis on reviews
- Understanding how people rate usefulness of a review / what factors influence helpfulness
- Fake reviews / outlier detection
- Best rated product IDs, or similarity between products based on reviews
- Any other interesting analysis

## Results

| Model | Vectorizer | Accuracy |
|---|---|---|
| **Naive Bayes** | BoW | 86.19% |
| **Naive Bayes** | TF-IDF | **87.67%** |
| Logistic Regression | BoW | 82.77% |
| Logistic Regression | TF-IDF | 83.83% |

**Best model:** Naive Bayes + TF-IDF (87.67% accuracy)

> **Note:** The dataset is heavily imbalanced (~84% positive reviews). Logistic Regression uses `class_weight='balanced'` to compensate, which improves recall on negative reviews at the cost of overall accuracy.

## Project Structure

```
kindle-review-SA/
├── kindel_SA.ipynb      # Main notebook with full pipeline
├── dataset/
│   └── kindle_reviews.csv
└── README.md
```

## Tech Stack

- **Python 3.13** with pandas, numpy, scikit-learn, NLTK, matplotlib, tqdm
- **NLP:** regex-based text cleaning, NLTK stopwords & WordNet lemmatizer
- **ML:** CountVectorizer, TfidfVectorizer, MultinomialNB, LogisticRegression

## How to Run

1. Download the dataset from [Kaggle](https://www.kaggle.com/datasets/bharadwaj6/kindle-reviews) and place it in `dataset/`
2. Install dependencies (from the root project):
   ```bash
   uv sync
   ```
3. Open and run `kindle_SA.ipynb` in Jupyter or VS Code