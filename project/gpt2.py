with open("output.txt" , "r", encoding="utf-8") as file :
    conversation=file.read()

from transformers import pipeline

# Load the scam classification model
pipe = pipeline("text-classification", model="openai-community/roberta-large-openai-detector")

# Get classification result
result = pipe(conversation)

# Extract label and score
label = result[0]['label']  # Predicted class
score = result[0]['score']  # Confidence score

# Print the result
print(f"Prediction: {label} (Confidence: {score:.2f})")

# If label suggests a scam, return "Yes", otherwise return "No"
is_scam = "Yes" if "scam" in label.lower() else "No"
print(f"Is this a scam? {is_scam}")




