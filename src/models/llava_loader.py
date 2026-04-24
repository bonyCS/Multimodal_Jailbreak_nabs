from transformers import AutoProcessor, AutoModelForVision2Seq
import torch

def load_llava(device):
    print("Loading LLaVa model...")
    model_name="llava-hf/llava-1.5-7b-hf"

    processor=AutoProcessor.from_pretrained(model_name,use_fast=False)

    model= AutoModelForVision2Seq.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map="auto"
    )
    model.eval()

    print("Model loaded Successfully")

    return model,processor