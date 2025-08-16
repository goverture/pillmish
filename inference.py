
import argparse
from transformers import AutoTokenizer, AutoModelForCausalLM

# Set up argument parser
parser = argparse.ArgumentParser(description="Generate text from a prompt.")
parser.add_argument("--prompt", type=str, default="Tom and the Cat. Once upon a time", help="The input text to generate from.")
args = parser.parse_args()

# Load the tokenizer and model from the directory
tokenizer = AutoTokenizer.from_pretrained("./tinyllm-trained")
model = AutoModelForCausalLM.from_pretrained("./tinyllm-trained")

# Use the prompt from the command line
text = args.prompt

# Tokenize the input text
inputs = tokenizer(text, return_tensors="pt")

# Generate text
# The model is untrained, so the output will be random.
# We set a seed for reproducibility.
import torch
# torch.manual_seed(42)
output = model.generate(**inputs, max_new_tokens=100, do_sample=True, temperature=0.8)

# Decode and print the generated text
decoded_text = tokenizer.decode(output[0], skip_special_tokens=True)

print("Input text:", text)
print("Generated text:", decoded_text)
