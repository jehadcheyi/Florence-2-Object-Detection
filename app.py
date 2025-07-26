import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForCausalLM
import gradio as gr

device = "cuda" if torch.cuda.is_available() else "cpu"

# Load Florence-2-large
model_id = "microsoft/Florence-2-large"

model = AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=True).to(device).eval()
processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)

def describe_image(image):
    if image is None:
        return "Please upload an image."
    
    inputs = processor(text="<MORE_DETAILED_CAPTION>", images=image, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model.generate(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            max_new_tokens=512,
            num_beams=3
        )
    decoded = processor.batch_decode(outputs, skip_special_tokens=False)[0]
    result = processor.post_process_generation(decoded, task="<MORE_DETAILED_CAPTION>", image_size=(image.width, image.height))
    return result["<MORE_DETAILED_CAPTION>"]

gr.Interface(
    fn=describe_image,
    inputs=gr.Image(type="pil", label="Upload an Image"),
    outputs="text",
    title="Florence-2 Image Captioning",
    description="Generate a detailed image caption using Florence-2-large"
).launch(share=True)
