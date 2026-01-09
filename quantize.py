from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
import torch
from tqdm.auto import tqdm
from contextlib import contextmanager
import time
from ctranslate2.converters import TransformersConverter
from ctranslate2 import Generator
#reduce the size of model, accelarate execution time and efficiency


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

model.save_pretrained("models/gpt-instruct")
tokenizer.save_pretrained("models/gpt-instruct")
converter = TransformersConverter("models/gpt-instruct")
out_path = converter.convert(
    output_dir="models/gpt-instruct-quant2", quantization="float16"
)

generator = Generator(out_path, device="cpu")


dataset = load_dataset("hakurei/open-instruct-v1", split="train")
dataset = dataset.to_pandas()

prompts = dataset['instruction'].sample(4).tolist()
inputs = tokenizer(prompts, padding=True)['input_ids']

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
        max_length=256,
        pad_token_id=tokenizer.eos_token_id,
        num_beams=2,
        repetition_penalty=1.5,
        use_cache=False
    )
    #print(tokenizer.batch_decode(outputs, skip_special_tokens=True))
    return tokenizer.batch_decode(outputs, skip_special_tokens=True)


#def predict_batch(prompts, batch_size):
#    inputs = tokenizer(
#        prompts,
#        return_tensors="pt",
#        padding=True,
#        truncation=True,
#        max_length=128
#    )
#    inputs = {k: v.to(model.device) for k, v in inputs.items()}

#    for batch in chuncker(prompts, batch_size):
#        yield batch_generate_tokens(batch)


#with track_time():
#    for batch_prediction in tqdm(predict_batch(prompts, 32)):
#        print(len(batch_prediction))

#Time taken: 56.52 seconds


def batch_generate_ctrans(prompts, batch_size):
    inputs = [tokenizer.tokenize(prompt, truncation=True, max_length=128) for prompt in prompts]

    results = generator.generate_batch(
        inputs,
        max_length=256,
        max_batch_size=batch_size,
        beam_size=2,
        repetition_penalty=1.5
    )

    result_ids = [res.sequences_ids[0] for res in results]

    return tokenizer.batch_decode(result_ids, skip_special_tokens=True)

with track_time():
    batch_generate_ctrans(prompts, 32)

#Time taken: 16.79 seconds