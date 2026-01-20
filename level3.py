from transformers import AutoTokenizer
from contextlib import contextmanager
import time
from ctranslate2 import Generator

@contextmanager
def track_time(inputs=None):
    start = time.time()
    yield
    duration = time.time() - start #calculate duration

    if inputs is None:
        print(f"Executation time: {duration:.2f} seconds.")
    else:
        print(f"Took {duration} for {len(inputs)} inputs -> {len(inputs)/duration:.2f} inputs/s")


model = Generator("models/TinyLlama-1.1B-Chat-v1.0-ctrans", device="cpu")
#Generator precisa que o modelo esteja na pasta models/

tokenizer =  AutoTokenizer.from_pretrained("TinyLlama/TinyLlama-1.1B-Chat-v1.0-ctrans")

messages = [{
    "role": "system",
    "content": "You are a friendly chatbot who is always helpful.",
    },
    {"role": "user",
    "content": "How can I get rid og a llama on my lawn?"},
]

prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
input_tokens = [tokenizer.tokenize(prompt)]* 128 

with track_time(input_tokens['input_ids']):
    outputs = model.generate_batch(input_tokens)


result_ids = [res.sequences_ids[0] for res in outputs]
results = tokenizer.batch_decode(result_ids, skip_special_tokens=True)
print(results[0])
