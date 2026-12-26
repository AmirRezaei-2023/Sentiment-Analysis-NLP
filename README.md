# Sentiment Analysis of Persian Product Reviews (Digikala)

Customer reviews hold a lot of information about how people experience products, but in the form of free, informal text. This project applies Natural Language Processing to real Persian reviews from Digikala, one of Iran's largest e-commerce platforms, to predict a sentiment label from 1 (most negative) to 5 (most positive).

It covers the full path from raw text to a working classifier, with particular attention to the challenges of Persian user-generated content: informal writing, inconsistent characters and spelling, and noisy punctuation.

## Data

9,537 customer reviews, each with a five-level sentiment label. The dataset file (`dataset_ml_final.csv`) is not included in this repository.

## Pipeline

1. **Exploration:** inspecting the distribution of sentiment labels.
2. **Class balancing:** resampling each class to the same size.
3. **Preprocessing:** normalization with [Hazm](https://github.com/roshan-research/hazm), text cleaning and Persian stop-word filtering.
4. **Features:** TF-IDF representation.
5. **Model:** Multinomial Naive Bayes classifier.
6. **Evaluation:** accuracy and confusion matrix, followed by a prediction on a new sentence.

## Tools

Python, pandas, NumPy, scikit-learn, Hazm, Matplotlib, seaborn

## Running the notebook

`NLP_Workshop_Beginner.ipynb` was written for Google Colab.

```bash
pip install numpy pandas matplotlib seaborn scikit-learn hazm
```

Place `dataset_ml_final.csv` (columns `comment` and `Sentiment`) next to the notebook. Outside Colab, skip the Google Drive mount cell. The notebook was run with Python 3.7 and Hazm 0.7.0; newer versions may require changes.

## Author

**Amir Rezaei**
