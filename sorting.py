from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
import torch
from tqdm.auto import tqdm
from contextlib import contextmanager
import time


@contextmanager
def track_time():
    start = time.time()
    yield
    end = time.time()
    print(f"Time taken: {end - start:.2f} seconds")

print(torch.backends.mps.is_available())
device = "mps" if torch.backends.mps.is_available() else "cpu"

model = AutoModelForCausalLM.from_pretrained("TheFuzzyScientist/diabloGPT_open-instruct",
            dtype=torch.float16).to(device)
tokenizer = AutoTokenizer.from_pretrained("microsoft/DialoGPT-medium", padding_side="left")
tokenizer.pad_token = tokenizer.eos_token

dataset = load_dataset("hakurei/open-instruct-v1", split="train")
dataset = dataset.to_pandas()


prompts = dataset['instruction'].sample(4).tolist()
inputs = tokenizer(prompts, padding=True)['input_ids']
#print('\n\n'.join(tokenizer.batch_decode(inputs)))
#print('\n\n'.join(tokenizer.batch_decode(inputs)).replace(tokenizer.eos_token, '[PAD]'))

def chuncker(seq, size):
    for pos in range(0, len(seq), size):
        yield seq[pos:pos + size]
    
MAX_CONTEXT = model.config.max_position_embeddings  
MAX_NEW_TOKENS = 32
MAX_INPUT_TOKENS = 512

def batch_generate_tokens(prompts):
    inputs = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=MAX_INPUT_TOKENS
    )
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    outputs = model.generate(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        max_new_tokens=MAX_NEW_TOKENS,
        pad_token_id=tokenizer.eos_token_id,
        use_cache=False
    )
    #print(tokenizer.batch_decode(outputs, skip_special_tokens=True))
    return tokenizer.batch_decode(outputs, skip_special_tokens=True)


def predict_batch(prompts, batch_size):
    inputs = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=512
    )
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    for batch in chuncker(prompts, batch_size):
        yield batch_generate_tokens(batch)

prompts = dataset['instruction'].sample(3000).tolist()
with track_time():
    for batch_prediction in tqdm(predict_batch(prompts, 32)):
        print(len(batch_prediction))


def predict_sorted_batches(prompts, batch_size):
    inputs = tokenizer(
        prompts,
        return_tensors="pt",
        padding=False,
        truncation=True,
        max_length=512
    )
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    sorted_tokens = sorted(inputs, key=len)
    sorted_batches = {}
    for sorted_input in sorted_tokens:
        if not len(sorted_input):
            continue

        length = len(sorted_input)
        if length not in sorted_batches:
            sorted_batches[length] = []

        sorted_batches[length].append(sorted_input)
    
    for length, sorted_batch in sorted_batches.items():
        for batch in chuncker(sorted_batch, batch_size):
            tensor_batch = torch.tensor(batch).to(model.device)
            yield batch_generate_tokens(tensor_batch)


prompts = dataset['instruction'].sample(3000).tolist()
with track_time():
    for batch_prediction in tqdm(predict_sorted_batches(prompts, 32)):
        print(len(batch_prediction))