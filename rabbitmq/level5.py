from rabbit import RabbitBuffer
from transformers import  AutoTokenizer

messages = [{
    "role": "system",
    "content": "You are a friendly chatbot who is always helpful.",
    },
    {"role": "user",
    "content": "How can I get rid og a llama on my lawn?"},
]
tokenizer = AutoTokenizer.from_pretrained("TinyLlama/TinyLlama-1.1B-Chat-v1.0")

prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

buffer = RabbitBuffer('llama_queue')
#buffer.produce([prompt]*100_000)
buffer.consume(10)