"""Build multimodal messages and encode document images as base64."""

import io, base64
from PIL import Image

def build_image_messages(prompt, images_path, system_prompt=None):
    user_content = [{"type": "text", "text": prompt}]
    for img in images_path:
        if not img or str(img).strip() == "":
            continue
        user_content.append({
            "type":"text",
            "text":f"\n\n --- Source du document : {img.split('/')[-1]} --- \n\n"
        })
        user_content.append({
            "type": "image_url", 
            "image_url": {"url": f"data:image/png;base64,{image_path_to_base64(img)}"}
        })
    
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_content})
    
    return messages

def image_path_to_base64(image_path):
    """Convertit une image PIL en URL base64."""
    buffered = io.BytesIO()
    image = Image.open(image_path).convert("RGB")
    image.save(buffered, format="PNG")
    img_str = base64.b64encode(buffered.getvalue()).decode()
    return img_str