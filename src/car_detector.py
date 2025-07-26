import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForCausalLM
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import os

class Florence2CarDetector:
    """
    A class for detecting cars in images using the Florence 2 model.
    """
    
    def __init__(self, model_name="microsoft/Florence-2-large", device=None):
        """
        Initialize the Florence 2 car detector.
        
        Args:
            model_name (str): The name of the Florence 2 model to use.
            device (str, optional): The device to run the model on. If None, will use CUDA if available, else CPU.
        """
        if device is None:
            self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
            
        self.torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        
        print(f"Loading Florence 2 model on {self.device}...")
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, 
            torch_dtype=self.torch_dtype, 
            trust_remote_code=True
        ).to(self.device)
        
        self.processor = AutoProcessor.from_pretrained(
            model_name, 
            trust_remote_code=True
        )
        print("Model loaded successfully!")
        
    def detect_cars(self, image, confidence_threshold=0.5):
        """
        Detect cars in an image using Florence 2.
        
        Args:
            image (PIL.Image or str): The input image or path to the image.
            confidence_threshold (float): Threshold for confidence scores.
            
        Returns:
            dict: A dictionary containing detection results.
        """
        # Handle image input
        if isinstance(image, str):
            if os.path.exists(image):
                image = Image.open(image)
            else:
                raise ValueError(f"Image path does not exist: {image}")
        
        # Prepare prompt for object detection
        prompt = "<OD>"
        
        # Process the image and prompt
        inputs = self.processor(
            text=prompt, 
            images=image, 
            return_tensors="pt"
        ).to(self.device, self.torch_dtype)
        
        # Generate predictions with confidence scores
        generated_ids = self.model.generate(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            max_new_tokens=1024,
            num_beams=3,
            do_sample=False,
            return_dict_in_generate=True,
            output_scores=True,
        )
        
        generated_text = self.processor.batch_decode(
            generated_ids.sequences, 
            skip_special_tokens=False
        )[0]
        
        # Calculate transition scores for confidence
        prediction, scores, beam_indices = (
            generated_ids.sequences, 
            generated_ids.scores, 
            generated_ids.beam_indices
        )
        
        transition_beam_scores = self.model.compute_transition_scores(
            sequences=prediction,
            scores=scores,
            beam_indices=beam_indices,
        )
        
        # Post-process the generated text to get detection results
        parsed_answer = self.processor.post_process_generation(
            sequence=generated_ids.sequences[0],
            transition_beam_score=transition_beam_scores[0],
            task=prompt, 
            image_size=(image.width, image.height)
        )
        
        # Filter results to only include cars
        car_detections = self._filter_car_detections(parsed_answer, confidence_threshold)
        
        return car_detections
    
    def _filter_car_detections(self, parsed_answer, confidence_threshold=0.5):
        """
        Filter detection results to only include cars with confidence above threshold.
        
        Args:
            parsed_answer (dict): The parsed detection results.
            confidence_threshold (float): Threshold for confidence scores.
            
        Returns:
            dict: Filtered detection results with only cars.
        """
        if '<OD>' not in parsed_answer:
            return {'<OD>': {'bboxes': [], 'labels': [], 'scores': []}}
        
        bboxes = parsed_answer['<OD>']['bboxes']
        labels = parsed_answer['<OD>']['labels']
        scores = parsed_answer['<OD>']['scores'] if 'scores' in parsed_answer['<OD>'] else [1.0] * len(labels)
        
        # Filter for car-related labels (car, truck, bus, etc.)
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
    
    def visualize_detections(self, image, detections, output_path=None):
        """
        Visualize car detections on the image.
        
        Args:
            image (PIL.Image): The input image.
            detections (dict): Detection results from detect_cars method.
            output_path (str, optional): Path to save the visualization. If None, will display the image.
            
        Returns:
            PIL.Image: The image with detection boxes.
        """
        # Convert PIL image to numpy array for matplotlib
        img_array = np.array(image)
        
        # Create figure and axis
        fig, ax = plt.subplots(1, figsize=(12, 9))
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
        ax.set_title(f"Car Detection with Florence 2 - Found {len(detections['<OD>']['bboxes'])} cars")
        
        # Save or display the image
        if output_path:
            plt.savefig(output_path, bbox_inches='tight')
            plt.close()
            return Image.open(output_path)
        else:
            # Convert matplotlib figure to PIL Image
            fig.canvas.draw()
            img = Image.frombytes(
                'RGB', 
                fig.canvas.get_width_height(), 
                fig.canvas.tostring_rgb()
            )
            plt.close()
            return img