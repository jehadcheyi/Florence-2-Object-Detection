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

# Suppress warnings
warnings.filterwarnings("ignore")

# Global variables for model
model = None
processor = None
device = None

def check_dependencies():
    """Check and report dependency versions"""
    print("🔍 Checking dependencies...")
    print(f"🐍 Python: {sys.version}")
    print(f"🔥 PyTorch: {torch.__version__}")
    
    try:
        import torchvision
        print(f"👁️ Torchvision: {torchvision.__version__}")
    except ImportError:
        print("❌ Torchvision not found")
    
    try:
        import transformers
        print(f"🤗 Transformers: {transformers.__version__}")
    except ImportError:
        print("❌ Transformers not found")
    
    try:
        import flash_attn
        print(f"⚡ Flash Attention: {flash_attn.__version__}")
        return True
    except ImportError:
        print("⚠️ Flash Attention not available (will use fallback)")
        return False

def load_model():
    """Load Florence-2 model and processor with maximum compatibility"""
    global model, processor, device
    
    model_name = "microsoft/Florence-2-base"
    flash_attn_available = check_dependencies()
    
    # Set environment variables for compatibility
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["DISABLE_FLASH_ATTENTION"] = "1"
    
    try:
        print("\n🔄 Step 1: Loading processor...")
        processor = AutoProcessor.from_pretrained(
            model_name, 
            trust_remote_code=True,
            use_fast=False  # Use slow tokenizer for better compatibility
        )
        print("✅ Processor loaded successfully!")
        
        print("🔄 Step 2: Determining device...")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"🎯 Using device: {device}")
        
        if device == "cuda":
            print(f"🎮 GPU: {torch.cuda.get_device_name(0)}")
            print(f"💾 GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        
        print("🔄 Step 3: Loading model...")
        
        # Try multiple loading strategies
        loading_strategies = [
            {
                "name": "Optimized GPU/CPU",
                "config": {
                    "trust_remote_code": True,
                    "torch_dtype": torch.float16 if device == "cuda" else torch.float32,
                    "device_map": "auto" if device == "cuda" else None,
                    "low_cpu_mem_usage": True,
                    "attn_implementation": "eager"
                }
            },
            {
                "name": "SDPA Attention",
                "config": {
                    "trust_remote_code": True,
                    "torch_dtype": torch.float32,
                    "low_cpu_mem_usage": True,
                    "attn_implementation": "sdpa"
                }
            },
            {
                "name": "Basic Configuration",
                "config": {
                    "trust_remote_code": True,
                    "torch_dtype": torch.float32,
                    "low_cpu_mem_usage": True,
                    "device_map": None
                }
            },
            {
                "name": "Minimal Configuration",
                "config": {
                    "trust_remote_code": True,
                    "torch_dtype": torch.float32
                }
            }
        ]
        
        model_loaded = False
        
        for i, strategy in enumerate(loading_strategies):
            try:
                print(f"🔄 Attempt {i+1}: {strategy['name']}")
                
                model = AutoModelForCausalLM.from_pretrained(
                    model_name,
                    **strategy['config']
                )
                
                # Move to device if needed
                if strategy['config'].get('device_map') is None:
                    model = model.to(device)
                
                model.eval()
                
                print(f"✅ Model loaded successfully with {strategy['name']}!")
                model_loaded = True
                break
                
            except Exception as e:
                print(f"❌ {strategy['name']} failed: {str(e)[:100]}...")
                if model is not None:
                    del model
                    model = None
                torch.cuda.empty_cache() if torch.cuda.is_available() else None
                continue
        
        if not model_loaded:
            raise Exception("All loading strategies failed")
        
        # Test the model with a simple forward pass
        print("🔄 Step 4: Testing model...")
        test_successful = test_model()
        
        if test_successful:
            return f"✅ Model loaded and tested successfully on {device}!"
        else:
            return f"⚠️ Model loaded on {device} but test failed - may have issues"
            
    except Exception as e:
        error_msg = f"❌ Model loading failed: {str(e)}"
        print(error_msg)
        print("\n🔧 Troubleshooting suggestions:")
        print("1. Check if you have enough memory (RAM/VRAM)")
        print("2. Try restarting the application")
        print("3. Check internet connection for model download")
        return error_msg

def test_model():
    """Test the model with a simple inference"""
    global model, processor, device
    
    try:
        # Create a small test image
        test_image = Image.new('RGB', (224, 224), color='red')
        
        # Simple test inference
        inputs = processor(text="<OD>", images=test_image, return_tensors="pt")
        inputs = {k: v.to(device) if torch.is_tensor(v) else v for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = model.generate(
                input_ids=inputs["input_ids"],
                pixel_values=inputs["pixel_values"],
                max_new_tokens=10,
                do_sample=False
            )
        
        print("✅ Model test passed!")
        return True
        
    except Exception as e:
        print(f"❌ Model test failed: {str(e)}")
        return False

def run_florence_inference(image, task_prompt):
    """Run inference with Florence-2 model"""
    global model, processor, device
    
    if model is None or processor is None:
        return None, "❌ Model not loaded. Please restart the application."
    
    try:
        # Ensure image is in RGB format
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        print(f"🔄 Running inference: {task_prompt}")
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
        
        print(f"✅ Inference completed!")
        return parsed_answer, "✅ Success"
        
    except Exception as e:
        error_msg = f"❌ Inference error: {str(e)}"
        print(error_msg)
        return None, error_msg

def draw_bounding_boxes(image, detections, task_type):
    """Draw bounding boxes on image"""
    if detections is None or not detections:
        return image
    
    try:
        draw_image = image.copy()
        draw = ImageDraw.Draw(draw_image)
        
        # Try to load a font
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 12)
        except:
            try:
                font = ImageFont.load_default()
            except:
                font = None
        
        colors = ['#FF0000', '#00FF00', '#0000FF', '#FFFF00', '#FF00FF', '#00FFFF', 
                 '#FFA500', '#800080', '#FFC0CB', '#A52A2A']
        
        if task_type in ["object_detection", "region_proposal"]:
            if 'bboxes' in detections and 'labels' in detections:
                bboxes = detections['bboxes']
                labels = detections['labels']
                
                print(f"🎨 Drawing {len(bboxes)} bounding boxes")
                
                for i, (bbox, label) in enumerate(zip(bboxes, labels)):
                    try:
                        color = colors[i % len(colors)]
                        
                        # Ensure bbox coordinates are valid
                        x1, y1, x2, y2 = bbox
                        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                        
                        # Clamp coordinates to image bounds
                        x1 = max(0, min(x1, image.width))
                        y1 = max(0, min(y1, image.height))
                        x2 = max(0, min(x2, image.width))
                        y2 = max(0, min(y2, image.height))
                        
                        # Ensure proper ordering
                        if x1 > x2: x1, x2 = x2, x1
                        if y1 > y2: y1, y2 = y2, y1
                        
                        # Skip invalid boxes
                        if x2 - x1 < 2 or y2 - y1 < 2:
                            continue
                        
                        # Draw bounding box
                        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
                        
                        # Draw label
                        label_text = str(label)[:25]  # Truncate long labels
                        
                        # Calculate text size
                        if font:
                            bbox_text = draw.textbbox((0, 0), label_text, font=font)
                            text_width = bbox_text[2] - bbox_text[0]
                            text_height = bbox_text[3] - bbox_text[1]
                        else:
                            text_width = len(label_text) * 6
                            text_height = 12
                        
                        # Position text
                        text_x = x1
                        text_y = max(0, y1 - text_height - 2)
                        
                        # Draw text background
                        draw.rectangle(
                            [text_x, text_y, text_x + text_width + 4, text_y + text_height + 2], 
                            fill=color
                        )
                        
                        # Draw text
                        draw.text((text_x + 2, text_y + 1), label_text, fill="white", font=font)
                        
                    except Exception as e:
                        print(f"⚠️ Error drawing box {i}: {e}")
                        continue
        
        elif task_type == "dense_region_caption":
            if 'bboxes' in detections and 'labels' in detections:
                bboxes = detections['bboxes']
                labels = detections['labels']
                
                for i, (bbox, label) in enumerate(zip(bboxes, labels)):
                    try:
                        color = colors[i % len(colors)]
                        
                        x1, y1, x2, y2 = [int(coord) for coord in bbox]
                        x1 = max(0, min(x1, image.width))
                        y1 = max(0, min(y1, image.height))
                        x2 = max(0, min(x2, image.width))
                        y2 = max(0, min(y2, image.height))
                        
                        if x1 > x2: x1, x2 = x2, x1
                        if y1 > y2: y1, y2 = y2, y1
                        
                        if x2 - x1 < 2 or y2 - y1 < 2:
                            continue
                        
                        # Draw bounding box
                        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
                        
                        # Draw caption (truncated)
                        caption = str(label)[:40] + "..." if len(str(label)) > 40 else str(label)
                        
                        # Simple text positioning
                        text_y = max(0, y1 - 15)
                        draw.rectangle([x1, text_y, x1 + len(caption) * 6 + 4, text_y + 14], fill='black')
                        draw.text((x1 + 2, text_y + 1), caption, fill="white", font=font)
                        
                    except Exception as e:
                        print(f"⚠️ Error drawing caption {i}: {e}")
                        continue
        
        return draw_image
        
    except Exception as e:
        print(f"❌ Error in draw_bounding_boxes: {e}")
        return image

def detect_objects(image, task_type):
    """Main detection function"""
    if image is None:
        return None, "❌ Please upload an image first."
    
    if model is None or processor is None:
        return None, "❌ Model not loaded. Please check the startup logs."
    
    try:
        # Convert to PIL if needed
        if not isinstance(image, Image.Image):
            image = Image.fromarray(image).convert('RGB')
        else:
            image = image.convert('RGB')
        
        # Resize if too large
        max_size = 1024
        if max(image.size) > max_size:
            ratio = max_size / max(image.size)
            new_size = tuple(int(dim * ratio) for dim in image.size)
            image = image.resize(new_size, Image.Resampling.LANCZOS)
            print(f"📐 Resized to {new_size}")
        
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
        output_text = format_results(results, task_type)
        
        return result_image, f"✅ {status}\n\n{output_text}"
        
    except Exception as e:
        error_msg = f"❌ Detection error: {str(e)}"
        print(error_msg)
        return image, error_msg

def format_results(results, task_type):
    """Format detection results for display"""
    if not results:
        return "No results found."
    
    output = []
    
    try:
        if task_type == "Object Detection":
            if 'bboxes' in results and 'labels' in results:
                output.append(f"🎯 Detected {len(results['labels'])} objects:\n\n")
                for i, label in enumerate(results['labels']):
                    bbox = results['bboxes'][i]
                    output.append(f"  • {label}\n")
                    output.append(f"    📍 Location: ({bbox[0]:.0f}, {bbox[1]:.0f}, {bbox[2]:.0f}, {bbox[3]:.0f})\n\n")
        
        elif task_type == "Dense Region Caption":
            if 'bboxes' in results and 'labels' in results:
                output.append(f"📝 Generated {len(results['labels'])} region captions:\n\n")
                for i, label in enumerate(results['labels']):
                    output.append(f"  Region {i+1}: {label}\n\n")
        
        elif task_type == "Region Proposal":
            if 'bboxes' in results:
                output.append(f"📋 Found {len(results['bboxes'])} regions of interest:\n\n")
                for i, bbox in enumerate(results['bboxes']):
                    output.append(f"  Region {i+1}: ({bbox[0]:.0f}, {bbox[1]:.0f}, {bbox[2]:.0f}, {bbox[3]:.0f})\n")
        
        return "".join(output) if output else "No detections found."
        
    except Exception as e:
        return f"Error formatting results: {str(e)}"

# Initialize application
print("=" * 70)
print("🚀 Florence-2 Object Detection Application Starting...")
print("=" * 70)

print("\n🔄 Loading Florence-2 model...")
load_status = load_model()
print(f"\n📊 Final Status: {load_status}")
print("=" * 70)

# Create Gradio interface
def create_interface():
    with gr.Blocks(
        title="Florence-2 Object Detection",
        theme=gr.themes.Soft()
    ) as demo:
        
        status_color = "#28a745" if "✅" in load_status else "#dc3545"
        
        gr.HTML(f"""
        <div style="text-align: center; margin-bottom: 2rem; padding: 2rem; 
                    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                    color: white; border-radius: 15px; box-shadow: 0 4px 15px rgba(0,0,0,0.2);">
            <h1 style="margin: 0; font-size: 2.5em;">🔍 Florence-2 Object Detection</h1>
            <p style="margin: 0.5rem 0; font-size: 1.2em;">Microsoft's Advanced Vision Foundation Model</p>
            <div style="background: rgba(255,255,255,0.1); padding: 1rem; border-radius: 10px; margin-top: 1rem;">
                <strong>Status:</strong> <span style="color: {status_color};">{load_status}</span>
            </div>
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
                    label="🎯 Analysis Type"
                )
                
                detect_btn = gr.Button(
                    "🚀 Analyze Image", 
                    variant="primary",
                    size="lg"
                )
            
            with gr.Column(scale=1):
                output_image = gr.Image(
                    label="🎯 Results",
                    height=400
                )
                
                output_text = gr.Textbox(
                    label="📋 Details",
                    lines=12,
                    show_copy_button=True
                )
        
        # Event handlers
        detect_btn.click(
            fn=detect_objects,
            inputs=[input_image, task_dropdown],
            outputs=[output_image, output_text]
        )
        
        input_image.change(
            fn=detect_objects,
            inputs=[input_image, task_dropdown],
            outputs=[output_image, output_text]
        )
        
        # Examples
        if "✅" in load_status:
            gr.Examples(
                examples=[
                    ["https://images.unsplash.com/photo-1544947950-fa07a98d237f?w=600", "Object Detection"],
                    ["https://images.unsplash.com/photo-1517849845537-4d257902454a?w=600", "Dense Region Caption"],
                ],
                inputs=[input_image, task_dropdown],
                fn=detect_objects,
                outputs=[output_image, output_text],
                cache_examples=False
            )
    
    return demo

# Launch
if __name__ == "__main__":
    demo = create_interface()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        show_error=True
    )
