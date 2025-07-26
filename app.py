import gradio as gr
import torch
from PIL import Image, ImageDraw, ImageFont
import requests
from transformers import AutoProcessor, AutoModelForCausalLM
import io
import numpy as np
import warnings

# Suppress warnings
warnings.filterwarnings("ignore")

# Global variables for model
model = None
processor = None
device = None

def load_model():
    """Load Florence-2 model and processor"""
    global model, processor, device
    
    try:
        model_name = "microsoft/Florence-2-base"
        
        print("Loading processor...")
        processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
        
        print("Loading model...")
        # Load model with CPU fallback and without flash attention if not available
        model = AutoModelForCausalLM.from_pretrained(
            model_name, 
            trust_remote_code=True,
            torch_dtype=torch.float32,  # Use float32 for better compatibility
            device_map=None,  # Let's handle device mapping manually
            attn_implementation="eager"  # Use eager attention instead of flash attention
        )
        
        # Determine device
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = model.to(device)
        
        print(f"Model loaded successfully on {device}!")
        return f"✅ Model loaded successfully on {device}!"
        
    except Exception as e:
        # Try loading with minimal configuration
        try:
            print("Trying fallback loading...")
            model = AutoModelForCausalLM.from_pretrained(
                model_name, 
                trust_remote_code=True,
                torch_dtype=torch.float32,
                low_cpu_mem_usage=True
            )
            device = "cpu"
            model = model.to(device)
            print(f"Model loaded successfully on {device} (fallback mode)!")
            return f"✅ Model loaded successfully on {device} (fallback mode)!"
        except Exception as e2:
            error_msg = f"Error loading model: {str(e2)}"
            print(error_msg)
            return f"❌ {error_msg}"

def run_florence_inference(image, task_prompt):
    """Run inference with Florence-2 model"""
    global model, processor, device
    
    if model is None or processor is None:
        return None, "Model not loaded. Please check the startup logs."
    
    try:
        # Prepare inputs
        inputs = processor(text=task_prompt, images=image, return_tensors="pt")
        
        # Move inputs to device
        if device == "cuda":
            inputs = {k: v.to(device) if torch.is_tensor(v) else v for k, v in inputs.items()}
        
        # Generate with more conservative settings
        with torch.no_grad():
            generated_ids = model.generate(
                input_ids=inputs["input_ids"],
                pixel_values=inputs["pixel_values"],
                max_new_tokens=1024,
                num_beams=3,
                do_sample=False,
                early_stopping=True
            )
        
        # Decode the generated text
        generated_text = processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
        parsed_answer = processor.post_process_generation(
            generated_text, 
            task=task_prompt, 
            image_size=(image.width, image.height)
        )
        
        return parsed_answer, "Success"
    except Exception as e:
        error_msg = f"Error during inference: {str(e)}"
        print(error_msg)
        return None, error_msg

def draw_bounding_boxes(image, detections, task_type):
    """Draw bounding boxes on image"""
    if detections is None:
        return image
    
    draw_image = image.copy()
    draw = ImageDraw.Draw(draw_image)
    
    # Use default font
    try:
        font = ImageFont.load_default()
    except:
        font = None
    
    if task_type in ["object_detection", "region_proposal"]:
        if 'bboxes' in detections and 'labels' in detections:
            bboxes = detections['bboxes']
            labels = detections['labels']
            
            colors = ['red', 'blue', 'green', 'yellow', 'purple', 'orange', 'pink', 'brown']
            
            for i, (bbox, label) in enumerate(zip(bboxes, labels)):
                color = colors[i % len(colors)]
                
                # Ensure bbox coordinates are valid
                bbox = [max(0, int(coord)) for coord in bbox]
                
                # Draw bounding box
                draw.rectangle(bbox, outline=color, width=3)
                
                # Draw label
                label_text = str(label)
                text_width = len(label_text) * 8
                text_height = 20
                
                # Background for text
                draw.rectangle(
                    [bbox[0], bbox[1] - text_height - 4, bbox[0] + text_width + 4, bbox[1]], 
                    fill=color
                )
                draw.text((bbox[0] + 2, bbox[1] - text_height - 2), label_text, fill="white", font=font)
    
    elif task_type == "dense_region_caption":
        if 'bboxes' in detections and 'labels' in detections:
            bboxes = detections['bboxes']
            labels = detections['labels']
            
            for i, (bbox, label) in enumerate(zip(bboxes, labels)):
                color = 'red'
                
                # Ensure bbox coordinates are valid
                bbox = [max(0, int(coord)) for coord in bbox]
                
                # Draw bounding box
                draw.rectangle(bbox, outline=color, width=2)
                
                # Truncate long labels
                display_label = str(label)[:50] + "..." if len(str(label)) > 50 else str(label)
                
                # Draw text background and text
                text_width = len(display_label) * 6
                text_height = 20
                
                draw.rectangle(
                    [bbox[0], bbox[1] - text_height - 4, bbox[0] + text_width + 4, bbox[1]], 
                    fill='black'
                )
                draw.text((bbox[0] + 2, bbox[1] - text_height - 2), display_label, fill="white", font=font)
    
    return draw_image

def detect_objects(image, task_type):
    """Main detection function"""
    if image is None:
        return None, "Please upload an image first."
    
    if model is None:
        return None, "❌ Model not loaded. Please check the startup logs for errors."
    
    # Convert to PIL if needed
    if not isinstance(image, Image.Image):
        image = Image.fromarray(image).convert('RGB')
    else:
        image = image.convert('RGB')
    
    # Resize image if too large to avoid memory issues
    max_size = 1024
    if max(image.size) > max_size:
        ratio = max_size / max(image.size)
        new_size = tuple(int(dim * ratio) for dim in image.size)
        image = image.resize(new_size, Image.Resampling.LANCZOS)
    
    # Task mapping
    task_prompts = {
        "Object Detection": "<OD>",
        "Dense Region Caption": "<DENSE_REGION_CAPTION>",
        "Region Proposal": "<REGION_PROPOSAL>"
    }
    
    task_prompt = task_prompts[task_type]
    
    # Run inference
    results, status = run_florence_inference(image, task_prompt)
    
    if results is None:
        return image, f"❌ Detection failed: {status}"
    
    # Draw results
    task_map = {
        "Object Detection": "object_detection",
        "Dense Region Caption": "dense_region_caption", 
        "Region Proposal": "region_proposal"
    }
    
    result_image = draw_bounding_boxes(image, results, task_map[task_type])
    
    # Format output text
    output_text = format_results(results, task_type)
    
    return result_image, output_text

def format_results(results, task_type):
    """Format detection results for display"""
    if not results:
        return "No results found."
    
    output = []
    
    if task_type == "Object Detection":
        if 'bboxes' in results and 'labels' in results:
            output.append(f"🎯 Detected {len(results['labels'])} objects:\n\n")
            for i, label in enumerate(results['labels']):
                bbox = results['bboxes'][i]
                output.append(f"• {label}")
                output.append(f"  📍 Location: ({bbox[0]:.0f}, {bbox[1]:.0f}, {bbox[2]:.0f}, {bbox[3]:.0f})\n")
    
    elif task_type == "Dense Region Caption":
        if 'bboxes' in results and 'labels' in results:
            output.append(f"📝 Generated {len(results['labels'])} region captions:\n\n")
            for i, label in enumerate(results['labels']):
                output.append(f"Region {i+1}: {label}\n\n")
    
    elif task_type == "Region Proposal":
        if 'bboxes' in results:
            output.append(f"📋 Proposed {len(results['bboxes'])} regions of interest:\n\n")
            for i, bbox in enumerate(results['bboxes']):
                output.append(f"Region {i+1}: ({bbox[0]:.0f}, {bbox[1]:.0f}, {bbox[2]:.0f}, {bbox[3]:.0f})\n")
    
    return "".join(output) if output else "No detections found."

# Load model on startup
print("Loading Florence-2 model...")
load_status = load_model()
print(load_status)

# Create Gradio interface
def create_interface():
    with gr.Blocks(
        title="Florence-2 Object Detection",
        theme=gr.themes.Soft()
    ) as demo:
        
        gr.HTML(f"""
        <div style="text-align: center; margin-bottom: 2rem;">
            <h1>🔍 Florence-2 Object Detection</h1>
            <p>Upload an image and detect objects using Microsoft's Florence-2 model</p>
            <p><strong>Status:</strong> {load_status}</p>
        </div>
        """)
        
        with gr.Row():
            with gr.Column(scale=1):
                # Input components
                input_image = gr.Image(
                    label="Upload Image",
                    type="pil",
                    height=400
                )
                
                task_dropdown = gr.Dropdown(
                    choices=["Object Detection", "Dense Region Caption", "Region Proposal"],
                    value="Object Detection",
                    label="Detection Task",
                    info="Choose the type of detection to perform"
                )
                
                detect_btn = gr.Button(
                    "🔍 Run Detection", 
                    variant="primary",
                    size="lg"
                )
            
            with gr.Column(scale=1):
                # Output components
                output_image = gr.Image(
                    label="Detection Results",
                    height=400
                )
                
                output_text = gr.Textbox(
                    label="Detection Details",
                    lines=10,
                    max_lines=15
                )
        
        # Event handlers
        detect_btn.click(
            fn=detect_objects,
            inputs=[input_image, task_dropdown],
            outputs=[output_image, output_text]
        )
        
        # Only show examples if model loaded successfully
        if "✅" in load_status:
            gr.Examples(
                examples=[
                    ["https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/transformers/tasks/car.jpg", "Object Detection"],
                ],
                inputs=[input_image, task_dropdown],
                outputs=[output_image, output_text],
                fn=detect_objects,
                cache_examples=False
            )
        
        gr.HTML("""
        <div style="margin-top: 2rem; padding: 1rem; background-color: #f0f0f0; border-radius: 8px;">
            <h3>ℹ️ How to use:</h3>
            <ul>
                <li><strong>Object Detection:</strong> Detect and label objects with bounding boxes</li>
                <li><strong>Dense Region Caption:</strong> Generate detailed captions for image regions</li>
                <li><strong>Region Proposal:</strong> Propose regions of interest in the image</li>
            </ul>
            <p><strong>About:</strong> Florence-2 is Microsoft's vision foundation model for various computer vision tasks.</p>
        </div>
        """)
    
    return demo

# Launch the app
if __name__ == "__main__":
    demo = create_interface()
    demo.launch()
