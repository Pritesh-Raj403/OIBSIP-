# Task 4 — Email Spam Detection with Machine Learning

**OIBSIP | Data Science Internship | Pritesh Raj**

## Objective
Build an NLP-based binary classifier that distinguishes spam messages from legitimate (ham) messages.

## Dataset
SMS Spam Collection Dataset — 5,574 labelled SMS messages (ham/spam), the same well-known corpus used in the Kaggle/UCI "SMS Spam Collection Dataset".

## Approach
1. Loaded data, checked class distribution (spam vs ham — dataset is imbalanced, ~13% spam).
2. Text preprocessing pipeline: lowercase conversion, punctuation/digit removal, stopword removal.
3. Feature extraction using TF-IDF Vectorizer (with explanation of what TF-IDF measures).
4. Train/test split (80/20, stratified).
5. Trained 2 classifiers: Multinomial Naive Bayes and Logistic Regression.
6. Evaluated using accuracy, precision, recall, F1-score, and confusion matrix.
7. Discussed why recall is particularly important for spam detection.
8. Bonus: WordCloud visualisations for spam vs ham vocabulary.

## Tech Stack
Python, pandas, scikit-learn (TF-IDF, Naive Bayes, Logistic Regression), NLTK, WordCloud, Jupyter Notebook

## Files
- `sms_spam_collection.txt` — dataset (tab-separated: label, message)
- `Task4_Email_Spam_Detection.ipynb` — full notebook with code, visualisations, and outputs

## How to Run
```bash
pip install pandas scikit-learn matplotlib seaborn nltk wordcloud jupyter
python -c "import nltk; nltk.download('stopwords')"
jupyter notebook Task4_Email_Spam_Detection.ipynb
```

## Result
Both models achieved 95%+ accuracy. Precision/recall for the spam class were evaluated separately (rather than relying on overall accuracy) due to class imbalance. See notebook for exact scores and discussion.
