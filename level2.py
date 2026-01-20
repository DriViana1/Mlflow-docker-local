from transformers import AutoTokenizer, AutoModelForCausalLM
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


tokenizer = AutoTokenizer.from_pretrained("TinyLlama/TinyLlama-1.1B-Chat-v1.0")
model = AutoModelForCausalLM.from_pretrained("TinyLlama/TinyLlama-1.1B-Chat-v1.0", device_map="mps")

messages = [{
    "role": "system",
    "content": "You are a friendly chatbot who is always helpful.",
    },
    {"role": "user",
    "content": "How can I get rid og a llama on my lawn?"},
]

prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
input_ids = tokenizer([prompt]*32, return_tensors="pt").to("mps")

with track_time(input_ids['input_ids']):
    outputs = model.generate(**input_ids, max_new_tokens=256, do_sample=True, temperature=0.1, top_k=50, top_p=0.95)

#mps = Executation time: 8.52 seconds.

print(tokenizer.decode(outputs[0], skip_special_tokens=True))
#Took 8.192380905151367 for 1 inputs -> 0.12 inputs/s
#latency = 8.192380905151367
#throughput = 0.12 inputs/s

# Took 17.940189838409424 for 10 inputs -> 0.56 inputs/s
#Took 60.63085579872131 for 32 inputs -> 0.53 inputs/s