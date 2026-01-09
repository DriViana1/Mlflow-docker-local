from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
import torch

print(torch.backends.mps.is_available())
device = "mps" if torch.backends.mps.is_available() else "cpu"

model = AutoModelForCausalLM.from_pretrained("TheFuzzyScientist/diabloGPT_open-instruct").to(device)
tokenizer = AutoTokenizer.from_pretrained("microsoft/DialoGPT-medium", padding_side="left")
tokenizer.pad_token = tokenizer.eos_token

dataset = load_dataset("hakurei/open-instruct-v1", split="train")
dataset = dataset.to_pandas()

def generate_text(prompt):
    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    )
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    outputs = model.generate(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        max_new_tokens=64,
        pad_token_id=tokenizer.eos_token_id
    )

    generated = tokenizer.decode(outputs[0], skip_special_tokens=True)

    print(tokenizer.decode(outputs[0], skip_special_tokens=True))

    return generated[: generated.find(".") + 1]

generate_text("What's the best way to cook chicken breast")


def batch_generate_texts(prompts):
    inputs = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True
    )
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    outputs = model.generate(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        max_new_tokens=64,
        pad_token_id=tokenizer.eos_token_id
    )
    print(tokenizer.batch_decode(outputs, skip_special_tokens=True))
    return tokenizer.batch_decode(outputs, skip_special_tokens=True)


batch_generate_texts(dataset['instruction'][:1].tolist())
batch_generate_texts(dataset['instruction'][:20].tolist())

def batch_generate_tokens(prompts):
    inputs = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True
    )
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    outputs = model.generate(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        max_new_tokens=64,
        pad_token_id=tokenizer.eos_token_id
    )
    print(tokenizer.batch_decode(outputs, skip_special_tokens=True))
    return tokenizer.batch_decode(outputs, skip_special_tokens=True)


def dynamic_batching(prompts, max_tokens):
    current_batch = []
    current_batch_size = 0

    for prompt in prompts:
        prompt_len = len(tokenizer(prompt)["input_ids"])

        if current_batch_size + prompt_len > max_tokens and current_batch:
            yield batch_generate_tokens(current_batch)
            current_batch = []
            current_batch_size = 0

        current_batch.append(prompt)
        current_batch_size += prompt_len

    if current_batch:
        yield batch_generate_tokens(current_batch)

generator = dynamic_batching(dataset['instruction'][:2000].tolist(), max_tokens=6400)

next(generator)