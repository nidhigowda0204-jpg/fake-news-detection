# Fake News Detection System using Machine Learning & NLP

A machine learning system that classifies news articles as **Real** or **Fake** using TF-IDF features and four classifiers. The best model, Linear SVM, reaches **99% accuracy** on the test set.

## Objective

- Detect whether a news article is Fake or Real
- Help prevent the spread of misinformation
- Provide an automated verification system using Natural Language Processing (NLP)

## Problem Statement

Fake news spreads quickly on social media, manual verification takes time, and people often cannot tell real information from fake. This project classifies news articles automatically using machine learning.

## Dataset

**ISOT Fake News Dataset** (Kaggle)

- `True.csv`: 21,417 real articles from Reuters
- `Fake.csv`: 23,481 fake articles from unreliable sites flagged by PolitiFact
- Columns: `title`, `text`, `subject`, `date`

A `label` column was added (Fake = 0, Real = 1), and title and text were combined into one `content` field. After removing missing values and duplicates, **39,105 articles** remained (21,197 Real, 17,908 Fake).

The dataset is not included in this repository because of its size. Download it from Kaggle and place the files in a `data/` folder.

## Technologies Used

Python, Pandas, NumPy, scikit-learn, NLTK, Matplotlib, Seaborn, joblib, Jupyter Notebook (VS Code).

## Methodology

1. **Data loading:** combine the Real and Fake articles and add labels.
2. **Preprocessing:** remove missing values and duplicates, and merge the title and text.
3. **Text cleaning (NLP):** remove Reuters datelines, URLs, HTML, numbers and punctuation; lowercase the text; remove stopwords; lemmatize the words.
4. **Feature extraction:** TF-IDF with one- and two-word phrases, 50,000 features, fitted on training data only.
5. **Train/test split:** 80% training (31,280 articles), 20% testing (7,820 articles), stratified so both sets keep the same Real/Fake ratio.
6. **Model training:** Naive Bayes, Logistic Regression, Linear SVM and Random Forest.
7. **Evaluation:** accuracy, precision, recall, F1, confusion matrix and ROC curves.
8. **Prediction:** the best model is saved, and a `predict_news()` function classifies new text as REAL or FAKE.

## Project Files

| File | Purpose |
|---|---|
| `fake_news_detection.ipynb` | Main notebook: loads and cleans the data, extracts features, trains and evaluates the models, saves the best model, and includes the prediction function |
| `setup_nltk.py` | Downloads the NLTK word lists used for text cleaning |
| `prepare_data.py` | Combines the Real and Fake files, adds labels, removes missing values and duplicates |
| `preprocess_text.py` | Cleans the article text and saves `data/processed.csv` |
| `models/` | Saved best model (`best_model.joblib`), TF-IDF vectorizer and results table |
| `results/` | Confusion matrix, ROC curves and F1 comparison charts |
| `requirements.txt` | Python libraries used in the project |

## Results

| Model | Accuracy | Precision | Recall | F1 | Training time (s) |
|---|---|---|---|---|---|
| Naive Bayes | 0.9515 | 0.9578 | 0.9526 | 0.9552 | 0.1 |
| Logistic Regression | 0.9838 | 0.9779 | 0.9925 | 0.9851 | 0.3 |
| **Linear SVM (best)** | **0.9914** | **0.9892** | **0.9950** | **0.9921** | 0.4 |
| Random Forest | 0.9836 | 0.9753 | 0.9950 | 0.9851 | 11.3 |

Linear SVM was selected as the best model based on F1 score.

**Confusion matrix (Linear SVM)**

![Confusion Matrix](results/confusion_matrix.png)

**ROC curves**

![ROC Curves](results/roc_curves.png)

**F1 comparison**

![F1 Comparison](results/f1_comparison.png)

## Example Prediction

| Article | Prediction |
|---|---|
| "WASHINGTON (Reuters) - The Senate passed the budget bill on Tuesday..." | REAL |
| "SHOCKING!!! Doctors don't want you to know this one weird trick..." | FAKE |

## How to Run

1. Download `True.csv` and `Fake.csv` from the ISOT dataset on Kaggle and place them in a `data/` folder.
2. Install the libraries: `pip install -r requirements.txt`
3. Open `fake_news_detection.ipynb` and run the cells in order.
4. Use `predict_news("your article text")` in the last cell to classify a new article.

## Limitations

- Results come from a single dataset. The model has not been tested on other news sources, so performance on new sources is unknown.
- The Reuters articles have a consistent writing style, so the model may partly learn the source rather than whether a story is true.
- The model cannot reliably detect satire or new types of fake news.

## Future Work

- Test the model on a second news dataset to check how well it generalizes
- Try deep learning models (LSTM or BERT)
- Build a web app or browser extension for checking articles in real time
- Support multiple languages

## Conclusion

The system uses machine learning and NLP to classify news as Real or Fake, reaching 99% accuracy with Linear SVM on the test data. It shows how automated text classification can support media verification and digital literacy.
![Confusion Matrix](confusion_matrix.png)
![ROC Curves](roc_curves.png)
![F1 Comparison](f1_comparison.png)
