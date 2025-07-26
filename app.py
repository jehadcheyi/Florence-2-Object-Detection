import streamlit as st
import torch
from PIL import Image, ImageDraw, ImageFont
import requests
from transformers import AutoProcessor, AutoModelForCausalLM
import io
import numpy as np

# Set page config
st.set_page_config(
    page_title="Florence-2 Object Detection",
    page_icon="🔍",
    layout="wide"
)

@st.cache_resource
def load_model():
    """Load Florence-2 model and processor"""
    try:
        model_name = "microsoft/Florence-2-base"
        
        # Load model and processor
        model = AutoModelForCausalLM.from_pretrained(
            model_name, 
            trust_remote_code=True,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
        )
        processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
        
        # Move model to GPU if available
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = model.to(device)
        
        return model, processor, device
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None, None, None

def run_florence_inference(model, processor, device, image, task_prompt):
    """Run inference with Florence-2 model"""
    try:
        # Prepare inputs
        inputs = processor(text=task_prompt, images=image, return_tensors="pt").to(device)
        
        # Generate
        with torch.no_grad():
            generated_ids = model.generate(
                input_ids=inputs["input_ids"],
                pixel_values=inputs["pixel_values"],
                max_new_tokens=1024,
                num_beams=3,
                do_sample=False
            )
        
        # Decode the generated text
        generated_text = processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
        parsed_answer = processor.post_process_generation(generated_text, task=task_prompt, image_size=(image.width, image.height))
        
        return parsed_answer
    except Exception as e:
        st.error(f"Error during inference: {str(e)}")
        return None

def draw_bounding_boxes(image, detections, task_type):
    """Draw bounding boxes on image"""
    draw_image = image.copy()
    draw = ImageDraw.Draw(draw_image)
    
    # Try to load a font, fallback to default if not available
    try:
        font = ImageFont.truetype("arial.ttf", 20)
    except:
        font = ImageFont.load_default()
    
    if task_type == "object_detection":
        if 'bboxes' in detections and 'labels' in detections:
            bboxes = detections['bboxes']
            labels = detections['labels']
            
            colors = ['red', 'blue', 'green', 'yellow', 'purple', 'orange', 'pink', 'brown']
            
            for i, (bbox, label) in enumerate(zip(bboxes, labels)):
                color = colors[i % len(colors)]
                
                # Draw bounding box
                draw.rectangle(bbox, outline=color, width=3)
                
                # Draw label
                text_bbox = draw.textbbox((0, 0), label, font=font)
                text_width = text_bbox[2] - text_bbox[0]
                text_height = text_bbox[3] - text_bbox[1]
                
                # Background for text
                draw.rectangle(
                    [bbox[0], bbox[1] - text_height - 4, bbox[0] + text_width + 4, bbox[1]], 
                    fill=color
                )
                draw.text((bbox[0] + 2, bbox[1] - text_height - 2), label, fill="white", font=font)
    
    elif task_type == "dense_region_caption":
        if 'bboxes' in detections and 'labels' in detections:
            bboxes = detections['bboxes']
            labels = detections['labels']
            
            for i, (bbox, label) in enumerate(zip(bboxes, labels)):
                color = 'red'
                
                # Draw bounding box
                draw.rectangle(bbox, outline=color, width=2)
                
                # Draw caption
                words = label.split()
                lines = []
                current_line = []
                
                for word in words:
                    current_line.append(word)
                    if len(' '.join(current_line)) > 30:  # Wrap text
                        lines.append(' '.join(current_line[:-1]))
                        current_line = [word]
                
                if current_line:
                    lines.append(' '.join(current_line))
                
                # Draw text background and text
                y_offset = bbox[1] - len(lines) * 25 - 5
                for j, line in enumerate(lines):
                    text_bbox = draw.textbbox((0, 0), line, font=font)
                    text_width = text_bbox[2] - text_bbox[0]
                    text_height = text_bbox[3] - text_bbox[1]
                    
                    draw.rectangle(
                        [bbox[0], y_offset + j * 25, bbox[0] + text_width + 4, y_offset + j * 25 + text_height + 4], 
                        fill='black'
                    )
                    draw.text((bbox[0] + 2, y_offset + j * 25 + 2), line, fill="white", font=font)
    
    return draw_image

def main():
    st.title("🔍 Florence-2 Object Detection App")
    st.markdown("Upload an image and detect objects using Microsoft's Florence-2 model")
    
    # Load model
    with st.spinner("Loading Florence-2 model..."):
        model, processor, device = load_model()
    
    if model is None:
        st.error("Failed to load model. Please check your internet connection and try again.")
        return
    
    st.success(f"Model loaded successfully! Running on: {device}")
    
    # Sidebar for task selection
    st.sidebar.title("Detection Settings")
    
    task_options = {
        "Object Detection": "<OD>",
        "Dense Region Caption": "<DENSE_REGION_CAPTION>",
        "Region Proposal": "<REGION_PROPOSAL>"
    }
    
    selected_task = st.sidebar.selectbox("Select Detection Task:", list(task_options.keys()))
    task_prompt = task_options[selected_task]
    
    # File upload
    uploaded_file = st.file_uploader(
        "Choose an image...", 
        type=['png', 'jpg', 'jpeg'],
        help="Upload an image file (PNG, JPG, JPEG)"
    )
    
    # URL input as alternative
    st.markdown("**Or enter image URL:**")
    image_url = st.text_input("Image URL (optional)")
    
    # Process image
    image = None
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert('RGB')
    elif image_url:
        try:
            response = requests.get(image_url)
            image = Image.open(io.BytesIO(response.content)).convert('RGB')
        except Exception as e:
            st.error(f"Error loading image from URL: {str(e)}")
    
    if image is not None:
        # Display original image
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Original Image")
            st.image(image, use_column_width=True)
            st.write(f"Image size: {image.size}")
        
        # Run detection
        if st.button("🔍 Run Detection", type="primary"):
            with st.spinner(f"Running {selected_task.lower()}..."):
                results = run_florence_inference(model, processor, device, image, task_prompt)
            
            if results:
                with col2:
                    st.subheader("Detection Results")
                    
                    # Draw results on image
                    if selected_task == "Object Detection":
                        result_image = draw_bounding_boxes(image, results, "object_detection")
                        st.image(result_image, use_column_width=True)
                        
                        # Display detection details
                        if 'bboxes' in results and 'labels' in results:
                            st.write(f"**Detected {len(results['labels'])} objects:**")
                            for i, label in enumerate(results['labels']):
                                bbox = results['bboxes'][i]
                                st.write(f"• {label} - Box: ({bbox[0]:.0f}, {bbox[1]:.0f}, {bbox[2]:.0f}, {bbox[3]:.0f})")
                    
                    elif selected_task == "Dense Region Caption":
                        result_image = draw_bounding_boxes(image, results, "dense_region_caption")
                        st.image(result_image, use_column_width=True)
                        
                        # Display caption details
                        if 'bboxes' in results and 'labels' in results:
                            st.write(f"**Found {len(results['labels'])} regions:**")
                            for i, label in enumerate(results['labels']):
                                st.write(f"**Region {i+1}:** {label}")
                    
                    elif selected_task == "Region Proposal":
                        result_image = draw_bounding_boxes(image, results, "object_detection")
                        st.image(result_image, use_column_width=True)
                        
                        if 'bboxes' in results:
                            st.write(f"**Proposed {len(results['bboxes'])} regions**")
                
                # Show raw results
                with st.expander("Raw Results"):
                    st.json(results)
    
    # Instructions
    st.markdown("---")
    st.markdown("""
    ### How to use:
    1. **Upload an image** or **enter an image URL**
    2. **Select a detection task** from the sidebar:
       - **Object Detection**: Detect and label objects with bounding boxes
       - **Dense Region Caption**: Generate detailed captions for image regions
       - **Region Proposal**: Propose regions of interest
    3. **Click "Run Detection"** to process the image
    
    ### About Florence-2:
    Florence-2 is Microsoft's vision foundation model that can handle various computer vision tasks including object detection, captioning, and visual question answering.
    """)

if __name__ == "__main__":
    main()
