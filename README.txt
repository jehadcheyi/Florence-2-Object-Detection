# Car Detection with Florence 2

This package contains a complete implementation of a car detection system using Microsoft's Florence 2 model.

## Contents

- app.py: Main Gradio application for web interface
- example.py: Example script showing how to use the car detector with a local image
- test_api.py: Script to test the Florence 2 API
- requirements.txt: Python dependencies
- src/car_detector.py: Core implementation of the car detector
- src/utils.py: Utility functions for image processing

## Quick Start

1. Install the requirements:
   ```
   pip install -r requirements.txt
   ```

2. Run the web interface:
   ```
   python app.py
   ```

3. Or try the example script:
   ```
   python example.py
   ```

## Important Note

Before using the code, you need to replace the placeholder API key in the scripts with your own Hugging Face API key. Look for this line in the code:

```python
HEADERS = {"Authorization": "Bearer hf_api_key"}  # Replace with your Hugging Face API key
```

Replace "hf_api_key" with your actual API key from Hugging Face.

## Getting a Hugging Face API Key

1. Create an account on Hugging Face (https://huggingface.co/join)
2. Go to your profile settings and navigate to the "Access Tokens" section
3. Create a new token with "read" access
4. Use this token in the code as described above

## Credits

- Microsoft Florence 2 model: https://huggingface.co/microsoft/Florence-2-base
- Hugging Face for hosting the model and providing the Inference API