import requests
from PIL import Image
import io
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

# Constants
API_URL = "https://api-inference.huggingface.co/models/microsoft/Florence-2-base"
HEADERS = {"Authorization": "Bearer hf_api_key"}  # Replace with your Hugging Face API key in production

def query_florence2(image_url):
    """
    Query the Florence 2 model via Hugging Face Inference API.
    
    Args:
        image_url: URL of the image to analyze
        
    Returns:
        API response
    """
    # Download the image
    image_response = requests.get(image_url)
    image_bytes = image_response.content
    
    # Query the API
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

def main():
    # Test image URL
    image_url = "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/transformers/tasks/car.jpg"
    
    print(f"Testing Florence 2 API with image: {image_url}")
    
    try:
        # Query the API
        api_response = query_florence2(image_url)
        print("API Response:", api_response)
        
        # Filter for car detections
        car_detections = filter_car_detections(api_response, confidence_threshold=0.5)
        
        # Print detection results
        if '<OD>' in car_detections:
            bboxes = car_detections['<OD>']['bboxes']
            labels = car_detections['<OD>']['labels']
            scores = car_detections['<OD>']['scores']
            
            print(f"Found {len(bboxes)} vehicles:")
            for i, (bbox, label, score) in enumerate(zip(bboxes, labels, scores)):
                print(f"  {i+1}. {label} (confidence: {score:.2f}) at {bbox}")
        else:
            print("No vehicles detected.")
        
        print("Test completed successfully!")
        
    except Exception as e:
        print(f"Error during API test: {str(e)}")

if __name__ == "__main__":
    main()