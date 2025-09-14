from unsloth import FastLanguageModel
from transformers import AutoTokenizer

# Load fine-tuned adapter
model, _ = FastLanguageModel.from_pretrained("results/adapter", load_in_4bit=True)
tokenizer = AutoTokenizer.from_pretrained("results/adapter")

# Test
query = "What are the symptoms of asthma?"
inputs = tokenizer(query, return_tensors="pt")
outputs = model.generate(**inputs, max_new_tokens=100)

print(tokenizer.decode(outputs[0], skip_special_tokens=True))
