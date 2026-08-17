# Misaligned conversation text
with open("output.txt", "r", encoding="utf-8") as file:
    misaligned_text = file.read()
import re
from transformers import pipeline
model="google/t5-large-lm-adapt"
# Load the T5 model
pipe = pipeline("text2text-generation", model="openai-community/gpt2")


# Step 1: Remove corrupted characters
clean_text = misaligned_text

# Step 2: Create an optimized prompt
prompt = f"Rearrange this conversation with proper speaker assignments and grammar:\n\n{clean_text} and give in json format"

# Step 3: Generate corrected output using T5
corrected_text = pipe(prompt, max_new_tokens=300, do_sample=True, temperature=0.7, repetition_penalty=1.1)

print(corrected_text)

# Print the result
print("Corrected Conversation:\n", corrected_text[0]["generated_text"])
