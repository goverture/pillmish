import os
from datasets import load_dataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.normalizers import NFD, Lowercase, StripAccents, Sequence
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.trainers import WordLevelTrainer
from transformers import PreTrainedTokenizerFast

def create_word_level_tokenizer():
    """
    This function creates a word-level tokenizer from the TinyStories dataset.
    """
    # Load the TinyStories dataset
    dataset = load_dataset("roneneldan/TinyStories", split="train")

    # Instantiate a new tokenizer
    tokenizer = Tokenizer(WordLevel(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.normalizer = Sequence([NFD(), Lowercase(), StripAccents()])

    # Customize training
    trainer = WordLevelTrainer(special_tokens=["[UNK]", "[CLS]", "[SEP]", "[PAD]", "[MASK]"])

    # Train the tokenizer
    def batch_iterator(batch_size=1000):
        for i in range(0, len(dataset), batch_size):
            yield dataset[i : i + batch_size]["text"]

    tokenizer.train_from_iterator(batch_iterator(), trainer=trainer)

    # Save the tokenizer
    if not os.path.exists("wordlevel-tokenizer"):
        os.makedirs("wordlevel-tokenizer")
    tokenizer.save("wordlevel-tokenizer/tokenizer.json")

    # Create a PreTrainedTokenizerFast from the trained tokenizer
    fast_tokenizer = PreTrainedTokenizerFast(tokenizer_file="wordlevel-tokenizer/tokenizer.json")
    fast_tokenizer.add_special_tokens({'pad_token': '[PAD]'})

    # Save the fast tokenizer
    fast_tokenizer.save_pretrained("wordlevel-tokenizer")

if __name__ == "__main__":
    create_word_level_tokenizer()
