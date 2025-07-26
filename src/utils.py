import requests
from PIL import Image
import io
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

def load_image_from_url(url):
    """
    Load an image from a URL.
    
    Args:
        url (str): URL of the image.
        
    Returns:
        PIL.Image: The loaded image.
    """
    try:
        response = requests.get(url, stream=True)
        response.raise_for_status()
        return Image.open(io.BytesIO(response.content))
    except Exception as e:
        print(f"Error loading image from URL: {e}")
        return None

def load_image_from_path(path):
    """
    Load an image from a local path.
    
    Args:
        path (str): Path to the image.
        
    Returns:
        PIL.Image: The loaded image.
    """
    try:
        if os.path.exists(path):
            return Image.open(path)
        else:
            print(f"Image path does not exist: {path}")
            return None
    except Exception as e:
        print(f"Error loading image from path: {e}")
        return None

def load_image(source):
    """
    Load an image from a URL or local path.
    
    Args:
        source (str): URL or local path of the image.
        
    Returns:
        PIL.Image: The loaded image.
    """
    if source.startswith(('http://', 'https://')):
        return load_image_from_url(source)
    else:
        return load_image_from_path(source)

def resize_image(image, max_size=1024):
    """
    Resize an image while maintaining aspect ratio.
    
    Args:
        image (PIL.Image): The input image.
        max_size (int): Maximum size for the largest dimension.
        
    Returns:
        PIL.Image: The resized image.
    """
    width, height = image.size
    
    # Calculate the new dimensions
    if width > height:
        new_width = max_size
        new_height = int(height * (max_size / width))
    else:
        new_height = max_size
        new_width = int(width * (max_size / height))
    
    return image.resize((new_width, new_height), Image.LANCZOS)

def save_sample_images():
    """
    Download and save sample car images for testing.
    
    Returns:
        list: Paths to the saved sample images.
    """
    # Sample car image URLs
    sample_urls = [
        "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/transformers/tasks/car.jpg",
        "https://images.unsplash.com/photo-1533473359331-0135ef1b58bf?q=80&w=1000",
        "https://images.unsplash.com/photo-1605559424843-9e4c228bf1c2?q=80&w=1000"
    ]
    
    # Create assets directory if it doesn't exist
    os.makedirs("assets", exist_ok=True)
    
    # Download and save images
    saved_paths = []
    for i, url in enumerate(sample_urls):
        try:
            image = load_image_from_url(url)
            if image:
                path = f"assets/sample_car_{i+1}.jpg"
                image.save(path)
                saved_paths.append(path)
                print(f"Saved sample image to {path}")
        except Exception as e:
            print(f"Error saving sample image {i+1}: {e}")
    
    return saved_paths

def plot_detection_results(image, detections, figsize=(12, 9)):
    """
    Plot detection results on an image.
    
    Args:
        image (PIL.Image): The input image.
        detections (dict): Detection results.
        figsize (tuple): Figure size for the plot.
        
    Returns:
        matplotlib.figure.Figure: The figure with plotted detections.
    """
    # Convert PIL image to numpy array
    img_array = np.array(image)
    
    # Create figure and axis
    fig, ax = plt.subplots(1, figsize=figsize)
    ax.imshow(img_array)
    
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