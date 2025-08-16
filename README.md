# TinyLLM

Training a small LLM from scratch on the TinyStories dataset.

## Step 1: Create a model and tokenizer

This script creates a small GPT-2 like model and a tokenizer based on the "gpt2" tokenizer.

`uv run python create_model.py`

This will create a directory `./tinyllm` with the model and tokenizer files.

## Step 2: Train the model

This script trains the model on the `roneneldan/TinyStories` dataset from Hugging Face.

`uv run python training.py`

This will download the dataset and train the model. The trained model will be saved in `./tinyllm-trained`. The script will resume from the latest checkpoint if one is found.

## Step 3: Generate text

This script uses the trained model to generate text.

`uv run python inference.py`

This will load the model from `./tinyllm-trained` and generate a short story.