import torch
from transformers import AutoModel, AutoProcessor, BitsAndBytesConfig
import os

model_name = "Qwen/Qwen2.5-Omni-7B-Instruct"

try:
    print(f"Testing load from: {model_name}")
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )
    
    processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="auto",
        quantization_config=quantization_config,
        trust_remote_code=True
    )
    print("Success!")
except Exception as e:
    import traceback
    traceback.print_exc()
