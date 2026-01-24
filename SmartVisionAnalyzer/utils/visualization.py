import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import streamlit as st

class VisualizationEngine:
    def __init__(self):
        self.colors = [
            '#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7',
            '#DDA0DD', '#98D8C8', '#F7DC6F', '#BB8FCE', '#85C1E9'
        ]
    
    def draw_detections(self, image, detections, show_labels=True, show_confidences=True):
        """Draw bounding boxes and labels on image"""
        # Convert PIL Image to drawable format
        draw_image = image.copy()
        draw = ImageDraw.Draw(draw_image)
        
        # Try to use a font, fallback to default if not available
        try:
            font = ImageFont.truetype("arial.ttf", 20)
        except:
            font = ImageFont.load_default()
        
        for i, detection in enumerate(detections):
            # Get detection info
            label = detection['label']
            confidence = detection['confidence']
            x, y, w, h = detection['bbox']
            
            # Choose color based on object type
            color = self.colors[i % len(self.colors)]
            color_rgb = tuple(int(color.lstrip('#')[j:j+2], 16) for j in (0, 2, 4))
            
            # Draw bounding box
            draw.rectangle([x, y, x + w, y + h], outline=color_rgb, width=3)
            
            # Draw label background
            if show_labels:
                label_text = label
                if show_confidences:
                    label_text += f" {confidence:.1%}"
                
                # Get text size
                bbox = draw.textbbox((0, 0), label_text, font=font)
                text_width = bbox[2] - bbox[0]
                text_height = bbox[3] - bbox[1]
                
                # Draw background rectangle for text
                draw.rectangle([x, y - text_height - 5, x + text_width + 10, y], fill=color_rgb)
                
                # Draw text
                draw.text((x + 5, y - text_height - 2), label_text, fill='white', font=font)
        
        return draw_image

    def create_detection_figure(self, original_image, detected_image, detections):
        """Create a comparison figure with original and detected images"""
        fig = make_subplots(rows=1, cols=2, subplot_titles=['Original Image', 'Detection Results'])
        
        # Convert images to numpy arrays for Plotly
        original_array = np.array(original_image)
        detected_array = np.array(detected_image)
        
        # Add original image
        fig.add_trace(
            go.Image(z=original_array),
            row=1, col=1
        )
        
        # Add detected image
        fig.add_trace(
            go.Image(z=detected_array),
            row=1, col=2
        )
        
        # Update layout
        fig.update_layout(
            height=500,
            showlegend=False,
            margin=dict(l=0, r=0, t=30, b=0)
        )
        
        fig.update_xaxes(showticklabels=False)
        fig.update_yaxes(showticklabels=False)
        
        return fig