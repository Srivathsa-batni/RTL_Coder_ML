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

def create_corpus(pairs, output_path='corpus.txt'):
    with open(output_path, 'w', encoding='utf-8') as f:
        for prompt, code in pairs:
            f.write(prompt.replace('\n', ' ') + '\n')
            f.write(code + '\n')

if __name__ == "__main__":
    pairs = load_dataset('dataset/Resyn27k.json')
    create_corpus(pairs)
    print("Corpus created successfully.")
