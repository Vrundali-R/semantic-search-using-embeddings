from langchain_huggingface import HuggingFaceEmbeddings
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

print("Semantic Search Using Hugging Face Embeddings")
print("-" * 50)

embeddings_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-mpnet-base-v2"
)

documents = [
    "Virat Kohli is one of the most successful batsmen in modern cricket and has scored more than 80 international centuries across formats.",

    "MS Dhoni is known for his calm captaincy, exceptional finishing skills, and leading India to victories in the 2007 T20 World Cup and 2011 ODI World Cup.",

    "Sachin Tendulkar, often called the 'God of Cricket,' became the first player to score 100 international centuries.",

    "Rohit Sharma holds the record for the highest individual score in ODI cricket with 264 runs in a single innings.",

    "Jasprit Bumrah is widely recognized for his unique bowling action and deadly yorkers in death overs."
]

# User input
query = input("Enter your query: ")

# Generate embeddings
document_embeddings = embeddings_model.embed_documents(documents)
query_embedding = embeddings_model.embed_query(query)

# Cosine similarity
similarities = cosine_similarity(
    [query_embedding],
    document_embeddings
)[0]

# Most similar document
index, score = max(
    enumerate(similarities),
    key=lambda x: x[1]
)

print("\nMost similar document:\n")
print(documents[index])

print(f"\nSimilarity score: {score}")