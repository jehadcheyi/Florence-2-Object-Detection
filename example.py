import requests
from PIL import Image
import io
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import os

# Constants
API_URL = "https://api-inference.huggingface.co/models/microsoft/Florence-2-base"
HEADERS = {"Authorization": "Bearer hf_api_key"}  # Replace with your Hugging Face API key in production

def detect_cars_in_image(image_path, confidence_threshold=0.5):
    """
    Detect cars in an image using Florence 2 API.
    
    Args:
        image_path: Path to the image file
        confidence_threshold: Confidence threshold for detections
        
    Returns:
        Detection results and visualization
    """
    # Load the image
    if not os.path.exists(image_path):
        print(f"Error: Image file not found at {image_path}")
        return None, None
    
    image = Image.open(image_path)
    
    # Convert image to bytes
    img_byte_arr = io.BytesIO()
    image.save(img_byte_arr, format='JPEG')
    img_bytes = img_byte_arr.getvalue()
    
    # Query the API
    try:
        response = requests.post(
            API_URL,
            headers=HEADERS,
            data=img_bytes,
            params={"task": "<OD>"}  # Object detection task
        )
        detections = response.json()
    except Exception as e:
        print(f"Error querying API: {str(e)}")
        return None, None
    
    # Filter for car-related detections
    car_detections = filter_car_detections(detections, confidence_threshold)
    
    # Visualize detections
    visualization = visualize_detections(image, car_detections)
    
    return car_detections, visualization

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

def visualize_detections(image, detections):
    """
    Visualize car detections on the image.
    
    Args:
        image: PIL Image object
        detections: Detection results
        
    Returns:
        Matplotlib figure with visualizations
    """
    # Create figure and axis
    fig, ax = plt.subplots(1, figsize=(12, 9))
    ax.imshow(np.array(image))
    
    # Get detection results
    if '<OD>' in detections:
        bboxes = detections['<OD>']['bboxes']
        labels = detections['<OD>']['labels']
        scores = detections['<OD>']['scores'] if 'scores' in detections['<OD>'] else [1.0] * len(labels)
        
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
    ax.set_title(f"Car Detection with Florence 2 - Found {len(detections['<OD>']['bboxes'])} vehicles")
    
    return fig

def main():
    """Example usage of the car detection system."""
    # Example image URL - download a sample image
    image_url = "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/transformers/tasks/car.jpg"
    
    # Download the image
    try:
        response = requests.get(image_url)
        
        # Save the image locally
        with open("sample_car.jpg", "wb") as f:
            f.write(response.content)
        
        print(f"Downloaded sample image to sample_car.jpg")
    except Exception as e:
        print(f"Error downloading image: {str(e)}")
        return
    
    # Detect cars in the image
    print("Detecting cars in the image...")
    detections, visualization = detect_cars_in_image("sample_car.jpg")
    
    # Print detection results
    if detections and '<OD>' in detections:
        bboxes = detections['<OD>']['bboxes']
        labels = detections['<OD>']['labels']
        scores = detections['<OD>']['scores']
        
        print(f"Found {len(bboxes)} vehicles:")
        for i, (bbox, label, score) in enumerate(zip(bboxes, labels, scores)):
            print(f"  {i+1}. {label} (confidence: {score:.2f}) at {bbox}")
    else:
        print("No vehicles detected.")
    
    # Save the visualization
    if visualization:
        visualization.savefig("detection_result.jpg", bbox_inches='tight')
        print("Saved detection visualization to detection_result.jpg")
    
    print("Example completed successfully!")

if __name__ == "__main__":
    main()