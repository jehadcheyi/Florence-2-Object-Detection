import gradio as gr
import torch
from PIL import Image, ImageDraw, ImageFont
import requests
from transformers import AutoProcessor, AutoModelForCausalLM
import io
import numpy as np
import warnings
import os

# Suppress warnings
warnings.filterwarnings("ignore")

# Global variables for model
model = None
processor = None
device = None

def load_model():
    """Load Florence-2 model and processor with proper error handling"""
    global model, processor, device
    
    try:
        model_name = "microsoft/Florence-2-base"
        
        print("Loading processor...")
        # Load processor with trust_remote_code=True
        processor = AutoProcessor.from_pretrained(
            model_name, 
            trust_remote_code=True
        )
        
        print("Loading model...")
        
        # Determine device first
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {device}")
        
        # Load model with proper configuration to avoid flash_attn dependency
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            trust_remote_code=True,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
            device_map="auto" if device == "cuda" else None,
            # Explicitly avoid flash attention
            attn_implementation="eager",
            # Additional parameters to avoid flash_attn
            use_flash_attention_2=False,
            low_cpu_mem_usage=True
        )
        
        # Move to device if not using device_map
        if device == "cpu":
            model = model.to(device)
        
        print(f"✅ Model loaded successfully on {device}!")
        return f"✅ Model loaded successfully on {device}!"
        
    except Exception as e:
        print(f"Primary loading failed: {str(e)}")
        
        # Fallback loading method
        try:
            print("Trying fallback loading method...")
            
            # Set environment variable to avoid flash attention
            os.environ["DISABLE_FLASH_ATTENTION"] = "1"
            
            # Load with minimal configuration
            processor = AutoProcessor.from_pretrained(
                model_name, 
                trust_remote_code=True
            )
            
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                trust_remote_code=True,
                torch_dtype=torch.float32,
                low_cpu_mem_usage=True,
                device_map=None,
                # Force eager attention
                _attn_implementation="eager"
            )
            
            device = "cpu"
            model = model.to(device)
            model.eval()  # Set to evaluation mode
            
            print(f"✅ Model loaded successfully on {device} (fallback mode)!")
            return f"✅ Model loaded successfully on {device} (fallback mode)!"
            
        except Exception as e2:
            print(f"Fallback loading failed: {str(e2)}")
            
            # Final attempt with even more basic configuration
            try:
                print("Trying minimal configuration...")
                
                # Load without any special configurations
                processor = AutoProcessor.from_pretrained(
                    model_name, 
                    trust_remote_code=True,
                    use_fast=False
                )
                
                # Load model with absolute minimal config
                model = AutoModelForCausalLM.from_pretrained(
                    model_name,
                    trust_remote_code=True,
                    torch_dtype=torch.float32,
                    device_map=None,
                    low_cpu_mem_usage=True
                )
                
                device = "cpu"
                model = model.to(device)
                model.eval()
                
                print(f"✅ Model loaded successfully on {device} (minimal config)!")
                return f"✅ Model loaded successfully on {device} (minimal config)!"
                
            except Exception as e3:
                error_msg = f"❌ All loading attempts failed. Final error: {str(e3)}"
                print(error_msg)
                return error_msg

def run_florence_inference(image, task_prompt):
    """Run inference with Florence-2 model"""
    global model, processor, device
    
    if model is None or processor is None:
        return None, "❌ Model not loaded. Please check the startup logs."
    
    try:
        # Ensure image is in RGB format
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Prepare inputs
        inputs = processor(
            text=task_prompt, 
            images=image, 
            return_tensors="pt"
        )
        
        # Move inputs to device
        inputs = {k: v.to(device) if torch.is_tensor(v) else v for k, v in inputs.items()}
        
        # Generate with conservative settings
        with torch.no_grad():
            generated_ids = model.generate(
                input_ids=inputs["input_ids"],
                pixel_values=inputs["pixel_values"],
                max_new_tokens=1024,
                num_beams=3,
                do_sample=False,
                early_stopping=True,
                pad_token_id=processor.tokenizer.pad_token_id,
                eos_token_id=processor.tokenizer.eos_token_id
            )
        
        # Decode the generated text
        generated_text = processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
        
        # Post-process the results
        parsed_answer = processor.post_process_generation(
            generated_text, 
            task=task_prompt, 
            image_size=(image.width, image.height)
        )
        
        return parsed_answer, "✅ Success"
        
    except Exception as e:
        error_msg = f"❌ Error during inference: {str(e)}"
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
    
    colors = ['red', 'blue', 'green', 'yellow', 'purple', 'orange', 'pink', 'brown', 'cyan', 'magenta']
    
    if task_type in ["object_detection", "region_proposal"]:
        if 'bboxes' in detections and 'labels' in detections:
            bboxes = detections['bboxes']
            labels = detections['labels']
            
            for i, (bbox, label) in enumerate(zip(bboxes, labels)):
                color = colors[i % len(colors)]
                
                # Ensure bbox coordinates are valid
                x1, y1, x2, y2 = [max(0, int(coord)) for coord in bbox]
                
                # Ensure coordinates are in correct order
                x1, x2 = min(x1, x2), max(x1, x2)
                y1, y2 = min(y1, y2), max(y1, y2)
                
                # Draw bounding box
                draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
                
                # Draw label with background
                label_text = str(label)
                
                # Get text size (approximate)
                text_width = len(label_text) * 8
                text_height = 15
                
                # Draw text background
                draw.rectangle(
                    [x1, y1 - text_height - 4, x1 + text_width + 8, y1], 
                    fill=color
                )
                
                # Draw text
                draw.text((x1 + 4, y1 - text_height - 2), label_text, fill="white", font=font)
    
    elif task_type == "dense_region_caption":
        if 'bboxes' in detections and 'labels' in detections:
            bboxes = detections['bboxes']
            labels = detections['labels']
            
            for i, (bbox, label) in enumerate(zip(bboxes, labels)):
                color = colors[i % len(colors)]
                
                # Ensure bbox coordinates are valid
                x1, y1, x2, y2 = [max(0, int(coord)) for coord in bbox]
                x1, x2 = min(x1, x2), max(x1, x2)
                y1, y2 = min(y1, y2), max(y1, y2)
                
                # Draw bounding box
                draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
                
                # Truncate long labels
                display_label = str(label)[:40] + "..." if len(str(label)) > 40 else str(label)
                
                # Draw text with background
                text_width = len(display_label) * 6
                text_height = 15
                
                draw.rectangle(
                    [x1, y1 - text_height - 4, x1 + text_width + 8, y1], 
                    fill='black'
                )
                draw.text((x1 + 4, y1 - text_height - 2), display_label, fill="white", font=font)
    
    return draw_image

def detect_objects(image, task_type):
    """Main detection function"""
    if image is None:
        return None, "❌ Please upload an image first."
    
    if model is None or processor is None:
        return None, "❌ Model not loaded. Please check the startup logs for errors."
    
    try:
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
            print(f"Resized image to {new_size}")
        
        # Task mapping
        task_prompts = {
            "Object Detection": "<OD>",
            "Dense Region Caption": "<DENSE_REGION_CAPTION>",
            "Region Proposal": "<REGION_PROPOSAL>"
        }
        
        task_prompt = task_prompts[task_type]
        print(f"Running {task_type} with prompt: {task_prompt}")
        
        # Run inference
        results, status = run_florence_inference(image, task_prompt)
        
        if results is None:
            return image, f"❌ Detection failed: {status}"
        
        print(f"Results: {results}")
        
        # Draw results
        task_map = {
            "Object Detection": "object_detection",
            "Dense Region Caption": "dense_region_caption", 
            "Region Proposal": "region_proposal"
        }
        
        result_image = draw_bounding_boxes(image, results, task_map[task_type])
        
        # Format output text
        output_text = format_results(results, task_type)
        
        return result_image, f"✅ {status}\n\n{output_text}"
        
    except Exception as e:
        error_msg = f"❌ Error in detection: {str(e)}"
        print(error_msg)
        return image, error_msg

def format_results(results, task_type):
    """Format detection results for display"""
    if not results:
        return "No results found."
    
    output = []
    
    if task_type == "Object Detection":
        if 'bboxes' in results and 'labels' in results:
            output.append(f"🎯 Detected {len(results['labels'])} objects:\n")
            for i, label in enumerate(results['labels']):
                bbox = results['bboxes'][i]
                output.append(f"  • {label}")
                output.append(f"    📍 Box: ({bbox[0]:.0f}, {bbox[1]:.0f}, {bbox[2]:.0f}, {bbox[3]:.0f})\n")
    
    elif task_type == "Dense Region Caption":
        if 'bboxes' in results and 'labels' in results:
            output.append(f"📝 Generated {len(results['labels'])} region captions:\n")
            for i, label in enumerate(results['labels']):
                output.append(f"  Region {i+1}: {label}\n")
    
    elif task_type == "Region Proposal":
        if 'bboxes' in results:
            output.append(f"📋 Proposed {len(results['bboxes'])} regions:\n")
            for i, bbox in enumerate(results['bboxes']):
                output.append(f"  Region {i+1}: ({bbox[0]:.0f}, {bbox[1]:.0f}, {bbox[2]:.0f}, {bbox[3]:.0f})\n")
    
    return "".join(output) if output else "No detections found."

# Load model on startup
print("=" * 50)
print("Application Startup at", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
print("=" * 50)
print("\nLoading Florence-2 model...")
load_status = load_model()
print(f"\nFinal Status: {load_status}")
print("=" * 50)

# Create Gradio interface
def create_interface():
    with gr.Blocks(
        title="Florence-2 Object Detection",
        theme=gr.themes.Soft(),
        css="""
        .gradio-container {
            max-width: 1200px !important;
        }
        """
    ) as demo:
        
        gr.HTML(f"""
        <div style="text-align: center; margin-bottom: 2rem; padding: 1rem; background: linear-gradient(90deg, #667eea 0%, #764ba2 100%); color: white; border-radius: 10px;">
            <h1>🔍 Florence-2 Object Detection</h1>
            <p>Advanced computer vision with Microsoft's Florence-2 foundation model</p>
            <p><strong>Model Status:</strong> {load_status}</p>
        </div>
        """)
        
        with gr.Row():
            with gr.Column(scale=1):
                input_image = gr.Image(
                    label="📤 Upload Image",
                    type="pil",
                    height=400
                )
                
                task_dropdown = gr.Dropdown(
                    choices=["Object Detection", "Dense Region Caption", "Region Proposal"],
                    value="Object Detection",
                    label="🎯 Detection Task",
                    info="Choose the type of analysis to perform"
                )
                
                detect_btn = gr.Button(
                    "🚀 Run Detection", 
                    variant="primary",
                    size="lg"
                )
                
                # Model info
                gr.HTML(f"""
                <div style="margin-top: 1rem; padding: 0.5rem; background-color: #f8f9fa; border-radius: 5px; font-size: 0.9em;">
                    <strong>Device:</strong> {device if device else 'Not loaded'}<br>
                    <strong>Model:</strong> microsoft/Florence-2-base
                </div>
                """)
            
            with gr.Column(scale=1):
                output_image = gr.Image(
                    label="🎯 Detection Results",
                    height=400
                )
                
                output_text = gr.Textbox(
                    label="📋 Detection Details",
                    lines=12,
                    max_lines=20,
                    show_copy_button=True
                )
        
        # Event handlers
        detect_btn.click(
            fn=detect_objects,
            inputs=[input_image, task_dropdown],
            outputs=[output_image, output_text],
            show_progress=True
        )
        
        # Auto-run on image upload
        input_image.change(
            fn=detect_objects,
            inputs=[input_image, task_dropdown],
            outputs=[output_image, output_text],
            show_progress=True
        )
        
        # Examples section (only if model loaded successfully)
        if "✅" in load_status:
            gr.Examples(
                examples=[
                    ["https://images.unsplash.com/photo-1544947950-fa07a98d237f?w=800", "Object Detection"],
                    ["https://images.unsplash.com/photo-1517849845537-4d257902454a?w=800", "Dense Region Caption"],
                ],
                inputs=[input_image, task_dropdown],
                outputs=[output_image, output_text],
                fn=detect_objects,
                cache_examples=False,
                label="📸 Try these examples"
            )
        
        gr.HTML("""
        <div style="margin-top: 2rem; padding: 1.5rem; background-color: #f8f9fa; border-radius: 10px; border-left: 4px solid #007bff;">
            <h3>ℹ️ How to Use:</h3>
            <ul style="margin: 1rem 0;">
                <li><strong>Object Detection:</strong> Identifies and locates objects with bounding boxes and labels</li>
                <li><strong>Dense Region Caption:</strong> Generates detailed descriptions for different regions of the image</li>
                <li><strong>Region Proposal:</strong> Suggests areas of interest that might contain objects</li>
            </ul>
            <p><strong>About Florence-2:</strong> A unified vision-language foundation model that can handle multiple computer vision tasks with state-of-the-art performance.</p>
        </div>
        """)
    
    return demo

# Launch the app
if __name__ == "__main__":
    demo = create_interface()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True,
        quiet=False
    )
