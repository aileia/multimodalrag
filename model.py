from transformers import AutoModel, AutoProcessor, Qwen3VLForConditionalGeneration
import torch
import os

# ============================================================
# 1. Device resolution (CUDA-first, logically sound)
# ============================================================
device = "cuda" if torch.cuda.is_available() else "cpu"

if device == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

# ============================================================
# 2. Embedding model (MetaCLIP)
# ============================================================
embed_model_name = "openai/clip-vit-large-patch14"


embed_processor = AutoProcessor.from_pretrained(embed_model_name)

embed_model = AutoModel.from_pretrained(
    embed_model_name,
    device_map="auto" if device == "cuda" else None,
    torch_dtype=torch.float16 if device == "cuda" else torch.float32
).eval()

# ============================================================
# 3. Vision–Language model (Qwen2-VL-2B)
# ============================================================
import torch
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig

# 1. Correct model name for the 2B version
vlm_model_name = "Qwen/Qwen2-VL-2B-Instruct"

# 2. Use the correct Processor
vlm_processor = AutoProcessor.from_pretrained(vlm_model_name)

# 3. Setup 4-bit quantization (Best for your setup)
quant_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4"
)

# 4. Use the matching Qwen2VL class (NOT Qwen3VL)
vlm_model = Qwen2VLForConditionalGeneration.from_pretrained(
    vlm_model_name,
    device_map="auto",
    quantization_config=quant_config,
    torch_dtype=torch.float16
).eval()

# Detect device for your print statement
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Models loaded successfully on {device.upper()}")
# ============================================================
# 4. Embedding generation (text or image)
# ============================================================
def generate_embedding(text=None, image=None):
    if text is None and image is None:
        return None

    if text is not None:
        inputs = embed_processor(text=text, return_tensors="pt")
        feature_fn = embed_model.get_text_features
    else:
        inputs = embed_processor(images=image, return_tensors="pt")
        feature_fn = embed_model.get_image_features

    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        embeddings = feature_fn(**inputs)

    embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=-1)
    return embeddings.cpu().numpy().tolist()[0]

# ============================================================
# 5. VLM response generation
# ============================================================
import torch
from qwen_vl_utils import process_vision_info
from PIL import Image
import io
import base64

def generate_response(prompt, image_base64):
    # 1. Structure the message
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image", 
                    "image": f"data:image/png;base64,{image_base64}"
                },
                {
                    "type": "text", 
                    "text": f"Answer based on these pages. Question: {prompt}"
                },
            ],
        }
    ]

    # 2. Extract text and image information using the recommended utility
    # This correctly handles base64, URLs, or local paths
    text = vlm_processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    image_inputs, video_inputs = process_vision_info(messages)

    # 3. Process inputs - THIS returns the dictionary you need
    inputs = vlm_processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )

    # 4. Move to device (Now inputs is a dict, so .items() works)
    inputs = {k: v.to(vlm_model.device) for k, v in inputs.items()}

    # 5. Generate
    with torch.no_grad():
        output_ids = vlm_model.generate(**inputs, max_new_tokens=128)
        
    # 6. Decode (Skip the prompt part of the output)
    generated_ids = [
        output_ids[len(input_ids):] 
        for input_ids, output_ids in zip(inputs["input_ids"], output_ids)
    ]
    response = vlm_processor.batch_decode(
        generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0]

    return response