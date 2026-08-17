from transformers import BartForConditionalGeneration, BartTokenizer

# Load the pre-trained BART model and tokenizer
model_name = "facebook/bart-large-cnn"  # Model for summarization
tokenizer = BartTokenizer.from_pretrained(model_name)
model = BartForConditionalGeneration.from_pretrained(model_name)

with open("output.txt", "r", encoding="utf-8") as file:
    text=file.read()

text+= "\n\n Re arrange the conversation"

# Tokenize and generate summary
inputs = tokenizer(text, return_tensors="pt", max_length=1024, truncation=True)
summary_ids = model.generate(inputs["input_ids"], max_length=500, min_length=10, length_penalty=2.0, num_beams=4)


summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)

print("Summary:", summary)
