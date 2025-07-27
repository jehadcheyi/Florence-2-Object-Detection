import gradio as gr
import torch
from PIL import Image, ImageDraw, ImageFont
import requests
from transformers import AutoProcessor, AutoModelForCausalLM
import io
import numpy as np
import warnings
import os
import sys
import re
import json

# Suppress warnings
warnings.filterwarnings("ignore")

# Global variables for model
model = None
processor = None
device = None

def check_flash_attn():
    """Check if flash_attn is available"""
    try:
        import flash_attn
        print(f"✅ flash_attn available: {flash_attn.__version__}")
        return True
    except ImportError:
        print("⚠️ flash_attn not available, will use eager attention")
        return False

def load_model():
    """Load Florence-2 model and processor with comprehensive error handling"""
    global model, processor, device
    
    model_name = "microsoft/Florence-2-base"
    flash_attn_available = check_flash_attn()
    
    # Set environment variables to control attention implementation
    os.environ["DISABLE_FLASH_ATTENTION"] = "1"
    
    try:
        print("🔄 Loading processor...")
        processor = AutoProcessor.from_pretrained(
            model_name, 
            trust_remote_code=True
        )
        print("✅ Processor loaded successfully!")
        
        print("🔄 Loading model...")
        
        # Determine device
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"🎯 Target device: {device}")
        
        # Model loading configuration
        model_kwargs = {
            "trust_remote_code": True,
            "low_cpu_mem_usage": True,
            "torch_dtype": torch.float16 if device == "cuda" else torch.float32,
        }
        
        # Try different attention implementations
        attention_configs = [
            {"attn_implementation": "eager"},
            {"attn_implementation": "sdpa"},
            {},  # Default
        ]
        
        model_loaded = False
        
        for i, attn_config in enumerate(attention_configs):
            try:
                print(f"🔄 Attempt {i+1}: Loading with config {attn_config}")
                
                current_kwargs = {**model_kwargs, **attn_config}
                
                model = AutoModelForCausalLM.from_pretrained(
                    model_name,
                    **current_kwargs
                )
                
                # Move to device
                model = model.to(device)
                model.eval()
                
                print(f"✅ Model loaded successfully on {device} with {attn_config}!")
                model_loaded = True
                break
                
            except Exception as e:
                print(f"❌ Attempt {i+1} failed: {str(e)}")
                continue
        
        if not model_loaded:
            raise Exception("All loading attempts failed")
            
        return f"✅ Model loaded successfully on {device}!"
        
    except Exception as e:
        print(f"❌ Primary loading failed: {str(e)}")
        
        # Ultimate fallback - try loading with absolute minimal config
        try:
            print("🔄 Trying ultimate fallback...")
            
            # Force CPU and minimal config
            device = "cpu"
            
            processor = AutoProcessor.from_pretrained(
                model_name, 
                trust_remote_code=True,
                use_fast=False
            )
            
            # Load with most basic configuration
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                trust_remote_code=True,
                torch_dtype=torch.float32,
                device_map=None,
                low_cpu_mem_usage=True,
                use_safetensors=False,  # Fallback to pickle
            )
            
            model = model.to(device)
            model.eval()
            
            print(f"✅ Model loaded with ultimate fallback on {device}!")
            return f"✅ Model loaded with fallback config on {device}!"
            
        except Exception as e2:
            error_msg = f"❌ All loading attempts failed. Final error: {str(e2)}"
            print(error_msg)
            print("\n🔧 Troubleshooting suggestions:")
            print("1. Try: pip install flash-attn==2.5.8")
            print("2. Or remove flash-attn requirement entirely")
            print("3. Check CUDA compatibility if using GPU")
            return error_msg

def parse_florence_response(generated_text, task_prompt, image_size):
    """Manual parsing of Florence-2 response when post_process_generation fails"""
    try:
        print(f"🔍 Parsing generated text: {generated_text}")
        
        # Clean the generated text
        # Remove the input prompt and special tokens
        clean_text = generated_text.replace(task_prompt, "").strip()
        
        # Remove common special tokens
        special_tokens = ["<s>", "</s>", "<pad>", "<unk>", "<|endoftext|>"]
        for token in special_tokens:
            clean_text = clean_text.replace(token, "")
        
        print(f"🧹 Cleaned text: {clean_text}")
        
        results = {}
        
        if task_prompt == "<OD>":  # Object Detection
            # Look for patterns like: object_name<loc_x1><loc_y1><loc_x2><loc_y2>
            # or JSON-like structures
            
            # Try to find location tokens
            loc_pattern = r'<loc_(\d+)>'
            locations = re.findall(loc_pattern, clean_text)
            
            if locations:
                print(f"🎯 Found location tokens: {locations}")
                
                # Convert location tokens to coordinates
                # Florence-2 uses normalized coordinates (0-1000)
                coords = [int(loc) for loc in locations]
                
                if len(coords) >= 4 and len(coords) % 4 == 0:
                    # Group coordinates into bounding boxes
                    bboxes = []
                    for i in range(0, len(coords), 4):
                        x1, y1, x2, y2 = coords[i:i+4]
                        # Convert from normalized (0-1000) to pixel coordinates
                        x1 = (x1 / 1000.0) * image_size[0]
                        y1 = (y1 / 1000.0) * image_size[1]
                        x2 = (x2 / 1000.0) * image_size[0]
                        y2 = (y2 / 1000.0) * image_size[1]
                        bboxes.append([x1, y1, x2, y2])
                    
                    # Extract labels (text between location tokens)
                    text_parts = re.split(r'<loc_\d+>', clean_text)
                    labels = [part.strip() for part in text_parts if part.strip()]
                    
                    # If we have fewer labels than boxes, create generic labels
                    while len(labels) < len(bboxes):
                        labels.append(f"object_{len(labels)+1}")
                    
                    results = {
                        'bboxes': bboxes[:len(labels)],
                        'labels': labels[:len(bboxes)]
                    }
                    
                    print(f"✅ Parsed {len(bboxes)} detections")
            
            else:
                # Try alternative parsing methods
                print("🔄 Trying alternative parsing...")
                
                # Look for any numbers that could be coordinates
                numbers = re.findall(r'\b\d+\b', clean_text)
                if len(numbers) >= 4:
                    coords = [int(n) for n in numbers]
                    if len(coords) >= 4:
                        # Assume first 4 numbers are a bounding box
                        x1, y1, x2, y2 = coords[:4]
                        # Convert if they seem to be normalized
                        if all(c <= 1000 for c in [x1, y1, x2, y2]):
                            x1 = (x1 / 1000.0) * image_size[0]
                            y1 = (y1 / 1000.0) * image_size[1]
                            x2 = (x2 / 1000.0) * image_size[0]
                            y2 = (y2 / 1000.0) * image_size[1]
                        
                        results = {
                            'bboxes': [[x1, y1, x2, y2]],
                            'labels': ['detected_object']
                        }
        
        elif task_prompt == "<DENSE_REGION_CAPTION>":
            # Similar parsing for dense captions
            loc_pattern = r'<loc_(\d+)>'
            locations = re.findall(loc_pattern, clean_text)
            
            if locations:
                coords = [int(loc) for loc in locations]
                if len(coords) >= 4:
                    bboxes = []
                    for i in range(0, len(coords), 4):
                        if i + 3 < len(coords):
                            x1, y1, x2, y2 = coords[i:i+4]
                            x1 = (x1 / 1000.0) * image_size[0]
                            y1 = (y1 / 1000.0) * image_size[1]
                            x2 = (x2 / 1000.0) * image_size[0]
                            y2 = (y2 / 1000.0) * image_size[1]
                            bboxes.append([x1, y1, x2, y2])
                    
                    # Extract captions
                    text_parts = re.split(r'<loc_\d+>', clean_text)
                    captions = [part.strip() for part in text_parts if part.strip()]
                    
                    results = {
                        'bboxes': bboxes,
                        'labels': captions[:len(bboxes)]
                    }
        
        elif task_prompt == "<REGION_PROPOSAL>":
            # Parse region proposals
            loc_pattern = r'<loc_(\d+)>'
            locations = re.findall(loc_pattern, clean_text)
            
            if locations:
                coords = [int(loc) for loc in locations]
                bboxes = []
                for i in range(0, len(coords), 4):
                    if i + 3 < len(coords):
                        x1, y1, x2, y2 = coords[i:i+4]
                        x1 = (x1 / 1000.0) * image_size[0]
                        y1 = (y1 / 1000.0) * image_size[1]
                        x2 = (x2 / 1000.0) * image_size[0]
                        y2 = (y2 / 1000.0) * image_size[1]
                        bboxes.append([x1, y1, x2, y2])
                
                results = {'bboxes': bboxes}
        
        print(f"📊 Final parsed results: {results}")
        return results
        
    except Exception as e:
        print(f"❌ Error in manual parsing: {e}")
        return {}

def run_florence_inference(image, task_prompt):
    """Run inference with Florence-2 model - Fixed for cache issues"""
    global model, processor, device
    
    if model is None or processor is None:
        return None, "❌ Model not loaded. Please check the startup logs."
    
    try:
        # Ensure image is in RGB format
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        print(f"🔄 Running inference with task: {task_prompt}")
        print(f"📐 Image size: {image.size}")
        
        # Prepare inputs
        inputs = processor(
            text=task_prompt, 
            images=image, 
            return_tensors="pt"
        )
        
        # Move inputs to device
        inputs = {k: v.to(device) if torch.is_tensor(v) else v for k, v in inputs.items()}
        
        print("🔄 Generating predictions...")
        
        # Clear any existing cache
        if hasattr(model, 'clear_cache'):
            model.clear_cache()
        
        generated_text = None
        
        # Try primary generation
        try:
            with torch.no_grad():
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                
                generated_ids = model.generate(
                    input_ids=inputs["input_ids"],
                    pixel_values=inputs["pixel_values"],
                    max_new_tokens=1024,
                    num_beams=3,
                    do_sample=False,
                    early_stopping=True,
                    use_cache=True,
                    pad_token_id=processor.tokenizer.pad_token_id if hasattr(processor.tokenizer, 'pad_token_id') else 0,
                    eos_token_id=processor.tokenizer.eos_token_id if hasattr(processor.tokenizer, 'eos_token_id') else 2,
                    output_attentions=False,
                    output_hidden_states=False,
                    return_dict_in_generate=False
                )
            
            generated_text = processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
            generation_mode = "primary"
            
        except Exception as e:
            print(f"⚠️ Primary generation failed: {e}")
            
            # Fallback generation
            try:
                with torch.no_grad():
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    
                    generated_ids = model.generate(
                        input_ids=inputs["input_ids"],
                        pixel_values=inputs["pixel_values"],
                        max_new_tokens=512,
                        num_beams=1,
                        do_sample=False,
                        use_cache=False,
                        pad_token_id=processor.tokenizer.pad_token_id if hasattr(processor.tokenizer, 'pad_token_id') else 0,
                        eos_token_id=processor.tokenizer.eos_token_id if hasattr(processor.tokenizer, 'eos_token_id') else 2
                    )
                
                generated_text = processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
                generation_mode = "fallback"
                
            except Exception as e2:
                return None, f"❌ Both generation methods failed: {str(e2)}"
        
        print(f"🔄 Generated text ({generation_mode}): {generated_text}")
        
        # Try official post-processing first
        try:
            parsed_answer = processor.post_process_generation(
                generated_text, 
                task=task_prompt, 
                image_size=(image.width, image.height)
            )
            
            if parsed_answer and (
                ('bboxes' in parsed_answer and len(parsed_answer['bboxes']) > 0) or
                ('labels' in parsed_answer and len(parsed_answer['labels']) > 0)
            ):
                print("✅ Official post-processing successful!")
                print(f"📊 Results: {parsed_answer}")
                return parsed_answer, f"✅ Success ({generation_mode} mode)"
            else:
                print("⚠️ Official post-processing returned empty results, trying manual parsing...")
                
        except Exception as e:
            print(f"⚠️ Official post-processing failed: {e}")
            print("🔄 Trying manual parsing...")
        
        # Manual parsing as fallback
        parsed_answer = parse_florence_response(generated_text, task_prompt, (image.width, image.height))
        
        if parsed_answer and (
            ('bboxes' in parsed_answer and len(parsed_answer['bboxes']) > 0) or
            ('labels' in parsed_answer and len(parsed_answer['labels']) > 0)
        ):
            print("✅ Manual parsing successful!")
            return parsed_answer, f"✅ Success ({generation_mode} mode - manual parsing)"
        else:
            # Return the raw text for debugging
            return {
                'raw_text': generated_text,
                'bboxes': [],
                'labels': []
            }, f"⚠️ No detections found ({generation_mode} mode). Raw output available for debugging."
        
    except Exception as e:
        error_msg = f"❌ Error during inference: {str(e)}"
        print(error_msg)
        import traceback
        traceback.print_exc()
        return None, error_msg

def draw_bounding_boxes(image, detections, task_type):
    """Draw bounding boxes on image with improved error handling"""
    if detections is None or not detections:
        return image
    
    try:
        draw_image = image.copy()
        draw = ImageDraw.Draw(draw_image)
        
        # Use default font
        try:
            font = ImageFont.load_default()
        except:
            font = None
        
        colors = ['red', 'blue', 'green', 'yellow', 'purple', 'orange', 'pink', 'brown', 'cyan', 'magenta']
        
        # Check if we have valid detections
        if 'bboxes' not in detections or not detections['bboxes']:
            print("⚠️ No bounding boxes found in detections")
            return image
        
        bboxes = detections['bboxes']
        labels = detections.get('labels', [])
        
        print(f"🎨 Drawing {len(bboxes)} bounding boxes")
        
        for i, bbox in enumerate(bboxes):
            try:
                color = colors[i % len(colors)]
                
                # Ensure bbox coordinates are valid
                if len(bbox) != 4:
                    print(f"⚠️ Invalid bbox format: {bbox}")
                    continue
                
                x1, y1, x2, y2 = bbox
                
                # Convert to integers and ensure they're within image bounds
                x1 = max(0, min(int(x1), image.width))
                y1 = max(0, min(int(y1), image.height))
                x2 = max(0, min(int(x2), image.width))
                y2 = max(0, min(int(y2), image.height))
                
                # Ensure coordinates are in correct order
                if x1 > x2:
                    x1, x2 = x2, x1
                if y1 > y2:
                    y1, y2 = y2, y1
                
                # Skip invalid boxes
                if x2 - x1 < 2 or y2 - y1 < 2:
                    print(f"⚠️ Skipping too small bbox: {bbox}")
                    continue
                
                print(f"🎨 Drawing box {i}: ({x1}, {y1}, {x2}, {y2})")
                
                # Draw bounding box
                draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
                
                # Draw label
                if i < len(labels):
                    label_text = str(labels[i])[:30]
                else:
                    label_text = f"detection_{i+1}"
                
                # Calculate text size
                if font:
                    bbox_text = draw.textbbox((0, 0), label_text, font=font)
                    text_width = bbox_text[2] - bbox_text[0]
                    text_height = bbox_text[3] - bbox_text[1]
                else:
                    text_width = len(label_text) * 8
                    text_height = 15
                
                # Position text
                text_x = min(x1, image.width - text_width - 8)
                text_y = max(text_height + 4, y1)
                
                # Draw text background
                draw.rectangle(
                    [text_x, text_y - text_height - 4, text_x + text_width + 8, text_y], 
                    fill=color
                )
                
                # Draw text
                draw.text((text_x + 4, text_y - text_height - 2), label_text, fill="white", font=font)
                
            except Exception as e:
                print(f"⚠️ Error drawing box {i}: {e}")
                continue
        
        return draw_image
        
    except Exception as e:
        print(f"❌ Error in draw_bounding_boxes: {e}")
        return image

def detect_objects(image, task_type):
    """Main detection function with comprehensive error handling"""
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
        
        print(f"📸 Processing image: {image.size}")
        
        # Resize image if too large to avoid memory issues
        max_size = 1024
        original_size = image.size
        if max(image.size) > max_size:
            ratio = max_size / max(image.size)
            new_size = tuple(int(dim * ratio) for dim in image.size)
            image = image.resize(new_size, Image.Resampling.LANCZOS)
            print(f"📐 Resized image from {original_size} to {new_size}")
        
        # Task mapping
        task_prompts = {
            "Object Detection": "<OD>",
            "Dense Region Caption": "<DENSE_REGION_CAPTION>",
            "Region Proposal": "<REGION_PROPOSAL>"
        }
        
        task_prompt = task_prompts[task_type]
        print(f"🎯 Running {task_type} with prompt: {task_prompt}")
        
        # Run inference
        results, status = run_florence_inference(image, task_prompt)
        
        if results is None:
            return image, f"❌ Detection failed: {status}"
        
        # Draw results
        result_image = draw_bounding_boxes(image, results, task_type.lower().replace(" ", "_"))
        
        # Format output text
        output_text = format_results(results, task_type)
        
        return result_image, f"{status}\n\n{output_text}"
        
    except Exception as e:
        error_msg = f"❌ Error in detection: {str(e)}"
        print(error_msg)
        import traceback
        traceback.print_exc()
        return image if 'image' in locals() else None, error_msg

def format_results(results, task_type):
    """Format detection results for display"""
    if not results:
        return "No results found."
    
    output = []
    
    try:
        # Show raw text if available for debugging
        if 'raw_text' in results:
            output.append(f"🔍 Raw Model Output:\n{results['raw_text']}\n\n")
        
        if task_type == "Object Detection":
            if 'bboxes' in results and results['bboxes']:
                labels = results.get('labels', [])
                output.append(f"🎯 Detected {len(results['bboxes'])} objects:\n\n")
                for i, bbox in enumerate(results['bboxes']):
                    label = labels[i] if i < len(labels) else f"object_{i+1}"
                    output.append(f"  • {label}\n")
                    output.append(f"    📍 Box: ({bbox[0]:.0f}, {bbox[1]:.0f}, {bbox[2]:.0f}, {bbox[3]:.0f})\n\n")
            else:
                output.append("No objects detected.\n")
        
        elif task_type == "Dense Region Caption":
            if 'bboxes' in results and results['bboxes']:
                labels = results.get('labels', [])
                output.append(f"📝 Generated {len(results['bboxes'])} region captions:\n\n")
                for i, bbox in enumerate(results['bboxes']):
                    caption = labels[i] if i < len(labels) else f"region_{i+1}"
                    output.append(f"  Region {i+1}: {caption}\n")
                    output.append(f"    📍 Box: ({bbox[0]:.0f}, {bbox[1]:.0f}, {bbox[2]:.0f}, {bbox[3]:.0f})\n\n")
            else:
                output.append("No regions captioned.\n")
        
        elif task_type == "Region Proposal":
            if 'bboxes' in results and results['bboxes']:
                output.append(f"📋 Proposed {len(results['bboxes'])} regions:\n\n")
                for i, bbox in enumerate(results['bboxes']):
                    output.append(f"  Region {i+1}: ({bbox[0]:.0f}, {bbox[1]:.0f}, {bbox[2]:.0f}, {bbox[3]:.0f})\n")
            else:
                output.append("No regions proposed.\n")
        
        return "".join(output) if output else "No detections found."
        
    except Exception as e:
        return f"Error formatting results: {str(e)}"

# Load model on startup
print("=" * 60)
print("🚀 Florence-2 Object Detection Application")
print("=" * 60)

if torch.cuda.is_available():
    print(f"🎮 CUDA Device: {torch.cuda.get_device_name(0)}")
    print(f"💾 CUDA Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
else:
    print("💻 Using CPU")

print(f"🐍 Python: {sys.version}")
print(f"🔥 PyTorch: {torch.__version__}")

print("\n🔄 Loading Florence-2 model...")
load_status = load_model()
print(f"\n📊 Final Status: {load_status}")
print("=" * 60)

# Create Gradio interface
def create_interface():
    with gr.Blocks(
        title="Florence-2 Object Detection",
        theme=gr.themes.Soft(),
        css="""
        .gradio-container {
            max-width: 1400px !important;
        }
        .status-box {
            padding: 1rem;
            border-radius: 8px;
            margin: 1rem 0;
        }
        """
    ) as demo:
        
        status_color = "#28a745" if "✅" in load_status else "#dc3545"
        
        gr.HTML(f"""
        <div style="text-align: center; margin-bottom: 2rem; padding: 2rem; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; border-radius: 15px; box-shadow: 0 4px 15px rgba(0,0,0,0.2);">
            <h1 style="margin: 0; font-size: 2.5em;">🔍 Florence-2 Object Detection</h1>
            <p style="margin: 0.5rem 0; font-size: 1.2em;">Advanced Computer Vision with Microsoft's Foundation Model</p>
            <div style="background: rgba(255,255,255,0.1); padding: 1rem; border-radius: 10px; margin-top: 1rem;">
                <strong>Model Status:</strong> <span style="color: {status_color};">{load_status}</span>
            </div>
        </div>
        """)
        
        with gr.Row():
            with gr.Column(scale=1):
                input_image = gr.Image(
                    label="📤 Upload Image",
                    type="pil",
                    height=450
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
                
                # System info
                gr.HTML(f"""
                <div class="status-box" style="background-color: #f8f9fa; border-left: 4px solid #007bff;">
                    <h4>🖥️ System Info</h4>
                    <strong>Device:</strong> {device if device else 'Not loaded'}<br>
                    <strong>Model:</strong> microsoft/Florence-2-base<br>
                    <strong>PyTorch:</strong> {torch.__version__}
                </div>
                """)
            
            with gr.Column(scale=1):
                output_image = gr.Image(
                    label="🎯 Detection Results",
                    height=450
                )
                
                output_text = gr.Textbox(
                    label="📋 Detection Details",
                    lines=15,
                    max_lines=25,
                    show_copy_button=True
                )
        
        # Event handlers
        detect_btn.click(
            fn=detect_objects,
            inputs=[input_image, task_dropdown],
            outputs=[output_image, output_text],
            show_progress=True
        )
        
        # Auto-run on image upload (optional)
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
                    ["https://images.unsplash.com/photo-1506905925346-21bda4d32df4?w=800", "Region Proposal"],
                ],
                inputs=[input_image, task_dropdown],
                outputs=[output_image, output_text],
                fn=detect_objects,
                cache_examples=False,
                label="📸 Try these examples"
            )
        
        gr.HTML("""
        <div style="margin-top: 2rem; padding: 2rem; background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%); border-radius: 15px;">
            <h3>ℹ️ How to Use:</h3>
            <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 1rem; margin: 1rem 0;">
                <div style="background: white; padding: 1rem; border
                                <div style="background: white; padding: 1rem; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1);">
                    <h4>🎯 Object Detection</h4>
                    <p>Identifies and locates objects with bounding boxes and labels</p>
                </div>
                <div style="background: white; padding: 1rem; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1);">
                    <h4>📝 Dense Region Caption</h4>
                    <p>Generates detailed descriptions for different regions of the image</p>
                </div>
                <div style="background: white; padding: 1rem; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1);">
                    <h4>📋 Region Proposal</h4>
                    <p>Suggests areas of interest that might contain objects</p>
                </div>
            </div>
            <p style="text-align: center; margin-top: 1rem;"><strong>About Florence-2:</strong> A unified vision-language foundation model capable of handling multiple computer vision and vision-language tasks with state-of-the-art performance.</p>
        </div>
        """)
    
    return demo

# Launch the app
if __name__ == "__main__":
    demo = create_interface()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=True,
        show_error=True,
        quiet=False
    )

