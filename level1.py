from transformers import pipeline
from contextlib import contextmanager
import time

@contextmanager
def track_time(inputs=None):
    start = time.time()
    yield
    duration = time.time() - start #calculate duration

    if inputs is None:
        print(f"Executation time: {duration:.2f} seconds.")
    else:
        print(f"Took {duration} for {len(inputs)} inputs -> {len(inputs)/duration:.2f} inputs/s")


pipe = pipeline("text-generation", model="TinyLlama/TinyLlama-1.1B-Chat-v1.0", device_map="mps")

messages = [{
    "role": "system",
    "content": "You are a friendly chatbot who is always helpful.",
    },
    {"role": "user",
    "content": "How can I get rid og a llama on my lawn?"},
]

prompt = pipe.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
prompts = [prompt] * 1

with track_time(prompts):
    outputs = pipe(prompts, max_new_tokens=256, do_sample=True, temperature=0.1, top_k=50, top_p=0.95)

#mps = Executation time: 9.27 seconds.
#cpu=Executation time: 6.93 seconds.
print(outputs[0][0]['generated_text'])