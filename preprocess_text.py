import re
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_article(text):
    text = str(text)
    # Remove Reuters datelines such as "WASHINGTON (Reuters) -"
    text = re.sub(r'^[^.]{0,80}?\(reuters\)\s*[-–—]?\s*', '', text, flags=re.IGNORECASE)
    text = text.lower()
    text = re.sub(r'http\S+|www\.\S+', ' ', text)   # remove URLs
    text = re.sub(r'<.*?>', ' ', text)               # remove HTML tags
    text = re.sub(r'[^a-z\s]', ' ', text)            # keep letters only
    tokens = word_tokenize(text)
    tokens = [lemmatizer.lemmatize(t) for t in tokens
              if t not in stop_words and len(t) > 2]
    return ' '.join(tokens)

df = pd.read_csv('data/combined_clean.csv')
df['clean_text'] = df['content'].apply(clean_article)

# Drop any articles that became empty after cleaning
df = df[df['clean_text'].str.len() > 0].reset_index(drop=True)

df.to_csv('data/processed.csv', index=False)

print("Rows:", len(df))
print("Example (first 300 characters):")
print(df['clean_text'].iloc[0][:300])
print("Saved to data/processed.csv")