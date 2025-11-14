from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders, processors

def train_tokenizer(corpus_file, tokenizer_file="rtl_tokenizer.json"):
    # Initialize a tokenizer with BPE model
    tokenizer = Tokenizer(models.BPE())

    # Setup pre-tokenizer to split on whitespace and punctuation
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()

    # Setup trainer - vocabulary size can be adjusted (e.g., 30k tokens)
    trainer = trainers.BpeTrainer(vocab_size=30000, min_frequency=2, special_tokens=[
        "<pad>", "<s>", "</s>", "<unk>", "<mask>"
    ])

    # Train tokenizer on corpus file
    tokenizer.train([corpus_file], trainer=trainer)

    # Setup decoder and post-processor for proper decoding
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.post_processor = processors.ByteLevel(trim_offsets=True)

    # Save tokenizer model to file
    tokenizer.save(tokenizer_file)
    print(f"Tokenizer saved to {tokenizer_file}")

if __name__ == "__main__":
    train_tokenizer("corpus.txt")
