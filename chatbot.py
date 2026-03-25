import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load dataset
df = pd.read_csv(
    r"E:\fsd-ai\projects\Ai chatbot\dialogs.txt",
    sep="\t",
    header=None,
    names=["question", "answer"]
)

# Vectorize questions
vectorizer = TfidfVectorizer()
X_vec = vectorizer.fit_transform(df['question'])

print("\nChatbot Ready! Type 'exit' to stop.")

while True:
    user_input = input("You: ").lower()
    if user_input == "exit":
        print("Bot: Goodbye!")
        break

    # Transform user input
    user_vec = vectorizer.transform([user_input])

    # Compute similarity with all questions
    similarities = cosine_similarity(user_vec, X_vec)

    # Find best match
    best_match_idx = similarities.argmax()
    response = df.iloc[best_match_idx]['answer']

    print("Bot:", response)
