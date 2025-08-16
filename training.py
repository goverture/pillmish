
import os
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
    TrainerCallback,
)

# Define model and data paths
MODEL_DIR = "./tinyllm"
OUTPUT_DIR = "./tinyllm-trained"

# 1. Load the tokenizer and model
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForCausalLM.from_pretrained(MODEL_DIR)

# Add a padding token if it doesn't exist
if tokenizer.pad_token is None:
    tokenizer.add_special_tokens({'pad_token': '[PAD]'})
    model.resize_token_embeddings(len(tokenizer))


# 2. Prepare the dataset
dataset = load_dataset("roneneldan/TinyStories", split="train").select(range(10000))

def tokenize_function(examples):
    return tokenizer(examples["text"], truncation=True, max_length=128, padding="max_length")

tokenized_dataset = dataset.map(tokenize_function, batched=True, num_proc=4, remove_columns=["text"])


data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False,  # We are doing causal language modeling, not masked language modeling
)

# 3. Define the training arguments
# These are just example arguments. You will likely want to tune these.
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    overwrite_output_dir=True,
    max_steps=157000,  # Limit training to 200 steps
    per_device_train_batch_size=8, # Increased batch size
    save_steps=10000,
    save_total_limit=2,
    prediction_loss_only=True,
    logging_steps=20,
)

# 4. Create the Trainer

# Custom callback to print loss
class PrintLossCallback(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is not None and 'loss' in logs:
            print(f"Step {state.global_step}: loss = {logs['loss']}")

trainer = Trainer(
    model=model,
    args=training_args,
    data_collator=data_collator,
    train_dataset=tokenized_dataset,
    callbacks=[PrintLossCallback()],
)

# 5. Start training
print("Starting training...")
trainer.train(resume_from_checkpoint=True)
print("Training finished.")

# 6. Save the fine-tuned model
trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print(f"Fine-tuned model saved to {OUTPUT_DIR}")
