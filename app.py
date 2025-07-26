import gradio as gr
import requests
from PIL import Image
import io
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import json

# Constants
API_URL = "https://api-inference.huggingface.co/models/microsoft/Florence-2-base"
HEADERS = {"Authorization": "Bearer hf_api_key"}  # Replace with your Hugging Face API key in production

def query_florence2(image_bytes):
    """
    Query the Florence 2 model via Hugging Face Inference API.
    
    Args:
        image_bytes: Image bytes to send to the API
        
    Returns:
        API response
    """
    response = requests.post(
        API_URL,
        headers=HEADERS,
        data=image_bytes,
        params={"task": "<OD>"}  # Object detection task
    )
    return response.json()

def filter_car_detections(detections, confidence_threshold=0.5):
    """
    Filter detection results to only include cars with confidence above threshold.
    
    Args:
        detections: The detection results from the API
        confidence_threshold: Threshold for confidence scores
            
    Returns:
        Filtered detection results with only cars
    """
    if not detections or '<OD>' not in detections:
        return {'<OD>': {'bboxes': [], 'labels': [], 'scores': []}}
    
    bboxes = detections['<OD>']['bboxes']
    labels = detections['<OD>']['labels']
    scores = detections['<OD>']['scores'] if 'scores' in detections['<OD>'] else [1.0] * len(labels)
    
    # Filter for car-related labels
    car_keywords = ['car', 'truck', 'bus', 'vehicle', 'van', 'suv', 'automobile']
    
    filtered_bboxes = []
    filtered_labels = []
    filtered_scores = []
    
    for bbox, label, score in zip(bboxes, labels, scores):
        if any(keyword in label.lower() for keyword in car_keywords) and score >= confidence_threshold:
            filtered_bboxes.append(bbox)
            filtered_labels.append(label)
            filtered_scores.append(score)
    
    return {
        '<OD>': {
            'bboxes': filtered_bboxes,
            'labels': filtered_labels,
            'scores': filtered_scores
        }
    }

def detect_cars(image, confidence_threshold=0.5):
    """
    Detect cars in the input image using Florence 2 API.
    
    Args:
        image: Input image (numpy array from Gradio)
        confidence_threshold: Confidence threshold for detections
        
    Returns:
        Image with detection visualizations and detection text
    """
    if image is None:
        return None, "No image provided."
    
    # Convert numpy array to PIL Image
    if isinstance(image, np.ndarray):
        pil_image = Image.fromarray(image)
    else:
        pil_image = image
    
    # Convert image to bytes
    img_byte_arr = io.BytesIO()
    pil_image.save(img_byte_arr, format='JPEG')
    img_bytes = img_byte_arr.getvalue()
    
    try:
        # Query the API
        api_response = query_florence2(img_bytes)
        
        # Filter for car detections
        car_detections = filter_car_detections(api_response, confidence_threshold)
        
        # Visualize detections
        fig, ax = plt.subplots(1, figsize=(12, 9))
        ax.imshow(np.array(pil_image))
        
        # Get detection results
        if '<OD>' in car_detections:
            bboxes = car_detections['<OD>']['bboxes']
            labels = car_detections['<OD>']['labels']
            scores = car_detections['<OD>']['scores']
            
            # Draw bounding boxes
            for bbox, label, score in zip(bboxes, labels, scores):
                x1, y1, x2, y2 = bbox
                width = x2 - x1
                height = y2 - y1
                
                # Create rectangle patch
                rect = patches.Rectangle(
                    (x1, y1), width, height, 
                    linewidth=2, edgecolor='r', facecolor='none'
                )
                ax.add_patch(rect)
                
                # Add label with score
                ax.text(
                    x1, y1 - 10, 
                    f"{label}: {score:.2f}", 
                    color='red', 
                    fontsize=12, 
                    bbox=dict(facecolor='white', alpha=0.7)
                )
        
        # Remove axis ticks
        ax.set_xticks([])
        ax.set_yticks([])
        
        # Set title
        ax.set_title(f"Car Detection with Florence 2 - Found {len(car_detections['<OD>']['bboxes'])} vehicles")
        
        # Convert matplotlib figure to image
        fig.canvas.draw()
        img = Image.frombytes(
            'RGB', 
            fig.canvas.get_width_height(), 
            fig.canvas.tostring_rgb()
        )
        plt.close()
        
        # Format detection results as text
        if '<OD>' in car_detections:
            bboxes = car_detections['<OD>']['bboxes']
            labels = car_detections['<OD>']['labels']
            scores = car_detections['<OD>']['scores']
            
            detection_text = f"Found {len(bboxes)} vehicles:\n\n"
            for i, (label, score) in enumerate(zip(labels, scores)):
                detection_text += f"{i+1}. {label} (confidence: {score:.2f})\n"
        else:
            detection_text = "No vehicles detected."
        
        return img, detection_text
    
    except Exception as e:
        return None, f"Error processing image: {str(e)}"

def load_example_image(example_index):
    """Load an example image based on index."""
    example_images = [
        "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/transformers/tasks/car.jpg",
        "https://images.unsplash.com/photo-1533473359331-0135ef1b58bf?q=80&w=1000",
        "https://images.unsplash.com/photo-1605559424843-9e4c228bf1c2?q=80&w=1000"
    ]
    
    if 0 <= example_index < len(example_images):
        try:
            response = requests.get(example_images[example_index])
            return Image.open(io.BytesIO(response.content))
        except:
            return None
    else:
        return None

# Create the Gradio interface
with gr.Blocks(title="Car Detection with Florence 2") as demo:
    gr.Markdown("# 🚗 Car Detection with Florence 2")
    gr.Markdown("""
    This demo uses Microsoft's Florence 2 model to detect cars and other vehicles in images.
    
    Upload an image or use one of the examples below to see the model in action.
    """)
    
    with gr.Row():
        with gr.Column():
            input_image = gr.Image(label="Input Image", type="pil")
            confidence = gr.Slider(
                minimum=0.1, 
                maximum=1.0, 
                value=0.5, 
                step=0.05, 
                label="Confidence Threshold"
            )
            detect_button = gr.Button("Detect Cars", variant="primary")
            
            with gr.Row():
                example_btn1 = gr.Button("Example 1")
                example_btn2 = gr.Button("Example 2")
                example_btn3 = gr.Button("Example 3")
        
        with gr.Column():
            output_image = gr.Image(label="Detection Results")
            output_text = gr.Textbox(label="Detection Details", lines=10)
    
    # Set up event handlers
    detect_button.click(
        fn=detect_cars, 
        inputs=[input_image, confidence], 
        outputs=[output_image, output_text]
    )
    
    # Example button handlers
    example_btn1.click(
        fn=lambda: load_example_image(0), 
        outputs=input_image
    )
    example_btn2.click(
        fn=lambda: load_example_image(1), 
        outputs=input_image
    )
    example_btn3.click(
        fn=lambda: load_example_image(2), 
        outputs=input_image
    )

# Launch the app
if __name__ == "__main__":
    demo.launch()