# Sentiment Analysis of Persian Product Reviews (Digikala)

An introductory NLP project: predicting the 1–5 sentiment label of Persian customer reviews from Digikala using TF-IDF features and a Multinomial Naive Bayes classifier.

## Data

9,537 reviews, each with a sentiment label from 1 (most negative) to 5 (most positive).

| Label | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Reviews | 1,116 | 1,726 | 1,331 | 2,178 | 3,186 |

The dataset file (`dataset_ml_final.csv`) is not included in this repository.

## Pipeline

1. **Class balancing:** every class is resampled to 1,907 reviews.
2. **Preprocessing:** normalization with [Hazm](https://github.com/roshan-research/hazm), removal of punctuation, Latin characters and repeated letters, and stop-word filtering.
3. **Features:** TF-IDF (unigrams).
4. **Model:** Multinomial Naive Bayes, 80/20 train–test split.

## Result

Test accuracy: **69.95%**.

> **This figure is optimistically biased.** Minority classes were oversampled with replacement, and TF-IDF was fitted, *before* the train–test split. Copies of the same review can therefore appear in both sets.

## Known limitations

- Data leakage, as described above.
- Negation is handled poorly. For example, «بد نبود خوب بود» (“it wasn’t bad, it was good”) is predicted as 1.
- Only one model is evaluated, and only accuracy is reported.

## Planned improvements

- Split first, then oversample and fit TF-IDF on the training set only.
- Report macro-F1 and per-class metrics.
- Compare against Logistic Regression, with unigrams and bigrams.
- Try a Persian transformer model such as ParsBERT.

## Running the notebook

`NLP_Workshop_Beginner.ipynb` was written for Google Colab.

```bash
pip install numpy pandas matplotlib seaborn scikit-learn hazm
```

Place `dataset_ml_final.csv` (columns `comment` and `Sentiment`) next to the notebook. Outside Colab, skip the Google Drive mount cell. The notebook was run with Python 3.7 and Hazm 0.7.0; newer versions may require changes.

## Author

**Amir Rezaei**
