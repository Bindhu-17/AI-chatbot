from flask import Flask, render_template, request, jsonify
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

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

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/get_response", methods=["POST"])
def chatbot():
    user_message = request.json["message"].lower()

    # Transform user input
    user_vec = vectorizer.transform([user_message])

    # Compute similarity with all questions
    similarities = cosine_similarity(user_vec, X_vec)

    # Find best match
    best_match_idx = similarities.argmax()
    response = df.iloc[best_match_idx]['answer']

    return jsonify({"response": response})

if __name__ == "__main__":
    app.run(debug=True)
