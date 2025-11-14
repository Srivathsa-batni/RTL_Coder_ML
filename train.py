import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from dataset import RTLDataset
from model import TransformerDecoder
from load_dataset import load_dataset
from tokenizers import Tokenizer
import os

def collate_fn(batch):
    # batch: list of tuples (input_ids, target_ids)
    input_ids = torch.stack([item[0] for item in batch])
    target_ids = torch.stack([item[1] for item in batch])
    return input_ids, target_ids

def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load dataset and tokenizer
    pairs = load_dataset('dataset/Resyn27k.json')
    tokenizer = Tokenizer.from_file('rtl_tokenizer.json')
    dataset = RTLDataset(pairs, 'rtl_tokenizer.json', max_length=512)
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True, collate_fn=collate_fn)
    
    # Instantiate model
    model = TransformerDecoder(vocab_size=tokenizer.get_vocab_size(), d_model=512, num_layers=6, num_heads=8, d_ff=2048, max_seq_len=512)
    model.to(device)
    
    # Loss & optimizer
    criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.token_to_id("<pad>"))
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)
    
    model.train()
    epochs = 3
    for epoch in range(epochs):
        print(f"Epoch {epoch + 1}/{epochs}")
        total_loss = 0
        
        for i, (input_ids, target_ids) in enumerate(dataloader):
            input_ids = input_ids.to(device)
            target_ids = target_ids.to(device)
            
            optimizer.zero_grad()
            outputs = model(input_ids)  # (batch, seq_len, vocab_size)
            
            # Shift outputs and targets for autoregressive loss
            outputs = outputs[:, :-1, :].contiguous().view(-1, outputs.size(-1))
            target_ids = target_ids[:, 1:].contiguous().view(-1)
            
            loss = criterion(outputs, target_ids)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            if (i + 1) % 100 == 0:
                print(f" Step {i+1}, Loss: {total_loss / (i+1):.4f}")
        
        avg_loss = total_loss / len(dataloader)
        print(f"Epoch {epoch + 1} finished. Avg loss: {avg_loss:.4f}")
        
        # Save checkpoint
        os.makedirs('checkpoints', exist_ok=True)
        torch.save(model.state_dict(), f'checkpoints/model_epoch{epoch+1}.pt')
        print(f"Model checkpoint saved for epoch {epoch+1}")

if __name__ == "__main__":
    train()
