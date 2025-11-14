import torch
from model import TransformerDecoder
from tokenizers import Tokenizer
import math
import re

class RTLGenerator:
    def __init__(self, model_path, tokenizer_path, device='cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.tokenizer = Tokenizer.from_file(tokenizer_path)
        
        vocab_size = self.tokenizer.get_vocab_size()
        self.model = TransformerDecoder(vocab_size)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.to(self.device)
        self.model.eval()

        self.max_len = 512
        self.sos_id = self.tokenizer.token_to_id("<s>")
        self.eos_id = self.tokenizer.token_to_id("</s>")
        self.pad_id = self.tokenizer.token_to_id("<pad>")

    def format_verilog(self, code):
        # Each main Verilog statement starts on a new line
        keywords = r'(module|input|output|reg|wire|assign|always|begin|end|endmodule)'
        code = re.sub(keywords, r'\n\1 ', code)
        # Line break after semicolons except when already followed by newline
        code = re.sub(r';(?![\n])', ';\n', code)
        # Remove extra whitespace at start of lines
        code = re.sub(r'\n\s+', '\n', code)
        # Remove multiple blank lines
        code = re.sub(r'\n+', '\n', code)
        # Trim leading/trailing whitespace
        code = code.strip()
        return code

    def generate(self, prompt, max_generate_len=200):
        # Encode prompt
        encoded = self.tokenizer.encode("<s> " + prompt + " </s>")
        input_ids = encoded.ids
        input_ids = torch.tensor(input_ids, dtype=torch.long, device=self.device).unsqueeze(0)  # batch_size=1
        
        generated = input_ids
        
        for _ in range(max_generate_len):
            outputs = self.model(generated)
            logits = outputs[:, -1, :]  # (batch=1, vocab_size)
            
            # Greedy decode
            next_token_id = torch.argmax(logits, dim=-1).unsqueeze(0)  # (1,1)
            generated = torch.cat((generated, next_token_id), dim=1)
            
            if next_token_id.item() == self.eos_id:
                break
        
        # Decode generated tokens, excluding prompt tokens
        decoded_ids = generated[0].tolist()
        prompt_len = len(input_ids[0])
        generated_code_ids = decoded_ids[prompt_len:]
        code = self.tokenizer.decode(generated_code_ids)
        
        return self.format_verilog(code)

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 3:
        print("Usage: python inference.py <model_checkpoint> <tokenizer.json>")
        sys.exit(1)

    model_path = sys.argv[1]
    tokenizer_path = sys.argv[2]

    generator = RTLGenerator(model_path, tokenizer_path)

    print("Enter natural language prompt (type 'exit' to quit):")
    while True:
        prompt = input("> ")
        if prompt.lower() in ['exit', 'quit']:
            break
        output_code = generator.generate(prompt)
        print("Generated RTL code:\n", output_code)
        print("-" * 80)
