import json

def load_dataset(filepath):
    prompt_code_pairs = []
    with open(filepath, 'r') as f:
        for line in f:
            item = json.loads(line)
            prompt = item['Instruction'].strip()
            code = "\n".join(item['Response']).strip()
            prompt_code_pairs.append((prompt, code))
    return prompt_code_pairs

if __name__ == "__main__":
    pairs = load_dataset('dataset/Resyn27k.json')
    print(f"Loaded {len(pairs)} prompt-code pairs\n")
    print("Sample prompt:\n", pairs[0][0], "\n")
    print("Sample code:\n", pairs[0][1])
