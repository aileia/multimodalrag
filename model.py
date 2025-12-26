
from transformers import AutoModel, AutoProcessor,Qwen3VLForConditionalGeneration
import torch

embed_model_name = "facebook/metaclip-2-worldwide-giant"
embed_processor = AutoProcessor.from_pretrained(embed_model_name)
embed_model = AutoModel.from_pretrained(embed_model_name,device_map="mps")   

vlm_model_name= "Qwen/Qwen3-VL-8B-Instruct"
vlm_processor = AutoProcessor.from_pretrained(vlm_model_name)
vlm_model = Qwen3VLForConditionalGeneration.from_pretrained(vlm_model_name, device_map="mps")
print("Models loaded successfully") 

def generate_embedding(text=None, image=None):
    if text:
        inputs = embed_processor(text=text, return_tensors="pt").to("mps")
        with torch.no_grad():
            embeddings = embed_model.get_text_features(**inputs)
    elif image:
        inputs = embed_processor(images=image, return_tensors="pt").to("mps")
        with torch.no_grad():
            embeddings = embed_model.get_image_features(**inputs)
    else:
        return None
    embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=-1)
    return embeddings.cpu().numpy().tolist()[0]

def generate_response(prompt, images):
    messages = [
        {"role": "user", 
         "content": [
             {
               "type": "image_url",
               "image_url": {"url": f"data:image/png;base64,{images}"},
            },
            {"type": "text", "text": f"""Here are some relevant pages from a document. 
                        Please answer the following question based on these pages. 
                        Question: {prompt}"""},
        ], 
         }                
    ]
                

    inputs = vlm_processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt"
    )
    inputs = inputs.to(vlm_model.device)
    
    with torch.no_grad():
        outputs = vlm_model.generate(**inputs, max_new_tokens=200)
    
    response = vlm_processor.decode(outputs[0], skip_special_tokens=True)
    return response

