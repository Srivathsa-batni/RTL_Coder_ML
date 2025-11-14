import torch
from torch.utils.data import Dataset
from tokenizers import Tokenizer

class RTLDataset(Dataset):
    def __init__(self, data_pairs, tokenizer_path, max_length=512):
        self.data = data_pairs
        self.tokenizer = Tokenizer.from_file(tokenizer_path)
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        prompt, code = self.data[idx]

        # Encode prompt and code with special tokens to separate them
        input_text = f"<s> {prompt} </s> {code} </s>"
        encoding = self.tokenizer.encode(input_text)

        # Trim or pad the token ids to max_length
        ids = encoding.ids[:self.max_length]
        if len(ids) < self.max_length:
            ids += [self.tokenizer.token_to_id("<pad>")] * (self.max_length - len(ids))

        input_ids = torch.tensor(ids, dtype=torch.long)

        # For training, model predicts next token, so targets shifted by one
        target_ids = input_ids.clone()

        return input_ids, target_ids

if __name__ == "__main__":
    from load_dataset import load_dataset

    pairs = load_dataset('dataset/Resyn27k.json')
    dataset = RTLDataset(pairs, 'rtl_tokenizer.json')

    # Test first item
    input_ids, target_ids = dataset[0]
    print(f"Input IDs length: {len(input_ids)}")
    print(f"Sample input IDs: {input_ids[:20]}")
