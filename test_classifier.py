import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# Expanded sample document text data and corresponding categories
# (Add many more examples for each category in a real application)
expanded_documents = [
    "The company announced a significant increase in quarterly revenue and profit margins.",
    "Stock market indices hit record highs today amid strong tech earnings.",
    "Economists predict a recession if inflation continues to rise rapidly.",
    "The new product launch generated immense buzz and pre-orders.",
    "The CEO resigned after a scandal involving financial mismanagement.",

    "The supreme court passed a landmark ruling regarding data privacy laws.",
    "The prime minister scheduled an emergency press conference regarding the new bill.",
    "A bipartisan bill was introduced to address climate change.",
    "Voter turnout reached historic levels in the recent election.",
    "The UN Security Council convened to discuss the ongoing conflict.",

    "The local soccer team advanced to the finals after a thrilling penalty shootout.",
    "The championship game was postponed due to heavy rainfall and thunderstorms.",
    "The athlete won a gold medal at the tournament.",
    "Basketball playoffs are heating up with several close games.",
    "The marathon runner broke a new personal record.",

    "A major data breach leaked thousands of user passwords on the web.",
    "New software patch updates resolve critical security flaws in the operating system.",
    "Artificial intelligence is transforming various industries.",
    "Hackers exploited a system vulnerability to steal database records.",
    "The latest smartphone features an improved camera and battery life."
]

expanded_labels = [
    "Business", "Business", "Business", "Business", "Business",
    "Politics", "Politics", "Politics", "Politics", "Politics",
    "Sports", "Sports", "Sports", "Sports", "Sports",
    "Technology", "Technology", "Technology", "Technology", "Technology"
]

# 2. Split the expanded dataset into training and testing sets
# With a larger dataset, the split will be more representative
X_train_expanded, X_test_expanded, y_train_expanded, y_test_expanded = train_test_split(
    expanded_documents, expanded_labels, test_size=0.25, random_state=42, stratify=expanded_labels
)

# 3. Build a pipeline (same as before)
model_pipeline_expanded = Pipeline([
    ('vectorizer', TfidfVectorizer(stop_words='english')),
    ('classifier', MultinomialNB())
])

# 4. Train the document classifier model with the expanded data
print("Training the document classifier with expanded data...")
model_pipeline_expanded.fit(X_train_expanded, y_train_expanded)
print("Training complete!\n")

# 5. Evaluate the model performance on test documents from the expanded set
predictions_expanded = model_pipeline_expanded.predict(X_test_expanded)
print("--- Evaluation Report (Expanded Data) ---")
print(classification_report(y_test_expanded, predictions_expanded, zero_division=0))

# 6. Test the model with new, unseen text documents (can be same as before or new ones)
new_docs_for_expanded_model = [
    "The athlete won a gold medal at the tournament.",
    "Hackers exploited a system vulnerability to steal database records.",
    "The economy shows signs of recovery."
]

print("--- Making New Predictions (Expanded Data) ---")
predicted_labels_expanded = model_pipeline_expanded.predict(new_docs_for_expanded_model)
for doc, category in zip(new_docs_for_expanded_model, predicted_labels_expanded):
    print(f"Document: '{doc}' -> Predicted Category: [{category}]")