from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

# Model details
model_name = "KingNish/Qwen2.5-0.5b-Test-ft"

# Load model and tokenizer
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype="auto",
    device_map="auto"
)
tokenizer = AutoTokenizer.from_pretrained(model_name)

# Read input from output.txt
with open("output.txt", "r", encoding="utf-8") as file:
    text = file.read()

# Append the instruction
prompt = text + "\nPlease re-arrange the conversation."

# Format input for the model
messages = [
    {"role": "system", "content": "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."},
    {"role": "user", "content": prompt}
]
formatted_text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
)
model_inputs = tokenizer([formatted_text], return_tensors="pt").to(model.device)

# Generate output
generated_ids = model.generate(
    **model_inputs,
    max_new_tokens=512
)

# Extract only the new generated text
generated_ids = [
    output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
]
response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]

# Save response to finalout.txt
with open("finalout.txt", "w", encoding="utf-8") as file:
    file.write(response)

print("Processed text saved to finalout.txt")
