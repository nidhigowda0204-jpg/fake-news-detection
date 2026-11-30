import pandas as pd

# Load both files and add labels (Fake = 0, Real = 1, as in the synopsis)
real = pd.read_csv('data/True.csv')
real['label'] = 1

fake = pd.read_csv('data/Fake.csv')
fake['label'] = 0

# Combine into one table
df = pd.concat([real, fake], ignore_index=True)
print("Before cleaning:", df.shape)

# Remove missing and duplicate rows
df = df.dropna(subset=['title', 'text'])
df = df.drop_duplicates(subset=['title', 'text'])

# Combine headline and body into one column
df['content'] = df['title'] + ' ' + df['text']

# Shuffle so Real and Fake are mixed
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# Save the cleaned table
df.to_csv('data/combined_clean.csv', index=False)

print("After cleaning:", df.shape)
print(df['label'].value_counts())
print("Saved to data/combined_clean.csv")