---
title: Florence-2 Models
emoji: 🏃
colorFrom: blue
colorTo: gray
sdk: gradio
pinned: true
license: apache-2.0
short_description: Florence-2-large / Florence-2-base
sdk_version: 5.38.0
---
# Car Detection with Florence 2

This project implements a car detection system using Microsoft's Florence 2 model via the Hugging Face Inference API, deployed as a Hugging Face Space. The system can detect cars and other vehicles in images with high accuracy, leveraging Florence 2's powerful vision capabilities.

## Features

- 🚗 **Vehicle Detection**: Detects cars, trucks, buses, and other vehicles in images
- 📊 **Confidence Scores**: Provides confidence scores for each detection
- 🖼️ **Visualization**: Displays bounding boxes and labels on the input image
- 🔧 **Adjustable Threshold**: Customize the confidence threshold for detections
- 🌐 **Web Interface**: Easy-to-use Gradio interface for interactive usage
- ☁️ **API-Based**: Uses Hugging Face Inference API for Florence 2 model access

## How It Works

This application uses Microsoft's Florence 2, a powerful vision-language model that can perform various tasks including object detection. Instead of running the model locally, we leverage the Hugging Face Inference API to access the model's capabilities.

For car detection:

1. The input image is sent to the Florence 2 model via the Hugging Face Inference API
2. The model identifies objects in the image using the `<OD>` (Object Detection) task
3. The results are filtered to focus on vehicle-related detections
4. Bounding boxes and labels are drawn on the image for visualization

## Usage

### Web Interface

The Gradio interface provides an easy way to interact with the car detection system:

1. Upload an image or use one of the provided examples
2. Adjust the confidence threshold slider if needed (default: 0.5)
3. Click "Detect Cars" to process the image
4. View the results with bounding boxes and detection details

### API Usage

If you want to use the car detector in your own Python code:

```python
import requests
from PIL import Image
import io

# Constants
API_URL = "https://api-inference.huggingface.co/models/microsoft/Florence-2-base"
HEADERS = {"Authorization": "Bearer YOUR_HF_API_KEY"}  # Replace with your Hugging Face API key

# Load an image
image = Image.open("path/to/your/image.jpg")

# Convert image to bytes
img_byte_arr = io.BytesIO()
image.save(img_byte_arr, format='JPEG')
img_bytes = img_byte_arr.getvalue()

# Query the API
response = requests.post(
    API_URL,
    headers=HEADERS,
    data=img_bytes,
    params={"task": "<OD>"}  # Object detection task
)
detections = response.json()

# Filter for car-related detections
# (See the code in app.py for the full implementation)
```

## Model Details

This project uses the Florence 2 model from Microsoft, which has the following characteristics:

- **Architecture**: Transformer-based vision-language model
- **Capabilities**: Object detection, image captioning, visual question answering, and more
- **Performance**: State-of-the-art results on various computer vision benchmarks
- **Access**: Via Hugging Face Inference API

## Requirements

- Python 3.8+
- Gradio 4.0+
- Pillow 9.0+
- Requests 2.28+
- NumPy 1.24+
- Matplotlib 3.7+

## Limitations

- API rate limits may apply depending on your Hugging Face account tier
- The model may occasionally miss vehicles that are partially occluded or at unusual angles
- Performance depends on image quality and lighting conditions
- For production use, you should replace the placeholder API key with your own

## Credits

- [Microsoft Florence 2](https://huggingface.co/microsoft/Florence-2-base) - The vision-language model used for detection
- [Hugging Face](https://huggingface.co/) - For hosting the model and providing the Inference API
- [Gradio](https://gradio.app/) - For the web interface framework

## License

This project is available under the MIT License.