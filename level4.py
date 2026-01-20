from vllm import LLM, SamplingParams

from contextlib import contextmanager
import time
import torch

vllm_path = "/Users/adrianaviana/Documents/MLOps/mlflow_env/bin/vllm"
use_mps = torch.backends.mps.is_available()
device_type = "mps" if use_mps else "cpu"
print(f"Using device: {device_type}")

@contextmanager
def track_time(inputs=None):
    start = time.time()
    yield
    duration = time.time() - start #calculate duration

    if inputs is None:
        print(f"Executation time: {duration:.2f} seconds.")
    else:
        print(f"Took {duration} for {len(inputs)} inputs -> {len(inputs)/duration:.2f} inputs/s")



llm = LLM(model="TinyLlama/TinyLlama-1.1B-Chat-v1.0", 
          download_dir="./models",
          tensor_parallel_size=1,
          trust_remote_code=True,
          dtype="float16" if use_mps else "float32")

tokenizer = llm.get_tokenizer()
#vllm nao funciona no MAC. Teste no Windows

messages = [{
    "role": "system",
    "content": "You are a friendly chatbot who is always helpful.",
    },
    {"role": "user",
    "content": "How can I get rid og a llama on my lawn?"},
]

prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
sampling_params = SamplingParams(max_tokens=256, seed=42, temperature=0)

prompts = [prompt]

with track_time(prompts):
    outputs = llm.generate(prompts, sampling_params)

print(outputs[0].outputs[0].text)