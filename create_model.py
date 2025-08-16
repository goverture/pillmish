
import json
from transformers import PreTrainedTokenizerFast, GPT2Config, GPT2LMHeadModel
import os

# Define the output directory
output_dir = "./tinyllm"
os.makedirs(output_dir, exist_ok=True)

# 1. Load the tokenizer
tokenizer = PreTrainedTokenizerFast.from_pretrained("./wordlevel-tokenizer")

# 2. Get the vocabulary size from the tokenizer
vocab_size = tokenizer.vocab_size

# 3. Create a model configuration
# Scaled up to ~5.9M parameters
config = GPT2Config(
    vocab_size=vocab_size,
    n_positions=256,
    n_embd=128,
    n_layer=6,
    n_head=4,
    bos_token_id=tokenizer.cls_token_id,
    eos_token_id=tokenizer.sep_token_id,
)

# 4. Instantiate the model from the configuration
model = GPT2LMHeadModel(config)

# Calculate and print the number of parameters
num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Number of parameters: {num_params:,}")

# 5. Save the model and tokenizer to the output directory
model.save_pretrained(output_dir)
tokenizer.save_pretrained(output_dir)

print(f"Model and tokenizer saved to {output_dir}")
