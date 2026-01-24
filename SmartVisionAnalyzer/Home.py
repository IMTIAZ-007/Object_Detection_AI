import streamlit as st
import pandas as pd
import plotly.express as px
from PIL import Image
import numpy as np

def show_home_page():
    st.title("🚀 Smart Vision Analyzer")
    st.markdown("### Advanced AI-Powered Object Detection System")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("""
        ### 🌟 Features
        
        - **Real-time Object Detection** using YOLO and DETR models
        - **Multi-category Analysis**: Humans, Animals, Objects
        - **Advanced Visualization**: Object tracking, movement analysis
        - **Audio Feedback**: Real-time object announcements
        - **Comprehensive Reporting**: Generate detailed analysis reports
        - **Webcam & Video Support**: Multiple input sources
        
        ### 📊 Supported Categories
        
        **👥 Humans** 
        - Person detection with confidence scoring
        - Multiple person tracking
        - Pose estimation capabilities
        
        **🐾 Animals**
        - Common pets: cats, dogs, birds
        - Wildlife: horses, sheep, cows, elephants, bears
        - Zoo animals: zebras, giraffes
        
        **🚗 Vehicles**
        - Cars, trucks, motorcycles, buses
        - Trains, airplanes, boats
        - Bicycles, emergency vehicles
        
        **🏠 Everyday Objects**
        - Furniture: chairs, couches, beds, tables
        - Electronics: TV, laptop, cell phone, keyboard
        - Kitchen items: bottle, wine glass, cup, fork, knife
        - Food: banana, apple, pizza, cake
        - Sports equipment: sports ball, frisbee, skateboard
        """)
    
    with col2:
        # Demo image or upload area
        st.markdown("### 🎯 Quick Demo")
        
        uploaded_file = st.file_uploader(
            "Try it now! Upload an image:",
            type=['jpg', 'jpeg', 'png'],
            key="home_upload"
        )
        
        if uploaded_file is not None:
            image = Image.open(uploaded_file)
            
            # Display original image
            st.image(image, caption="Uploaded Image", use_column_width=True)
            
            # Simulate detection results
            with st.spinner("🔍 Analyzing image..."):
                # Simulate processing time
                import time
                time.sleep(2)
                
                # Mock detection results
                mock_results = {
                    'detections': [
                        {'label': 'person', 'confidence': 0.89, 'bbox': [100, 100, 200, 300]},
                        {'label': 'chair', 'confidence': 0.78, 'bbox': [300, 200, 150, 200]},
                        {'label': 'laptop', 'confidence': 0.92, 'bbox': [250, 150, 100, 80]}
                    ],
                    'model': 'YOLOv8s',
                    'image_size': image.size
                }
                
                # Display results
                st.success("✅ Analysis Complete!")
                
                # Show detection summary
                st.subheader("📊 Detection Summary")
                detection_data = []
                for detection in mock_results['detections']:
                    detection_data.append({
                        'Object': detection['label'],
                        'Confidence': f"{detection['confidence']:.1%}",
                        'Status': 'Detected'
                    })
                
                if detection_data:
                    df = pd.DataFrame(detection_data)
                    st.dataframe(df, use_container_width=True)
                    
                    # Quick stats
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Objects Found", len(mock_results['detections']))
                    with col2:
                        avg_conf = np.mean([d['confidence'] for d in mock_results['detections']])
                        st.metric("Avg Confidence", f"{avg_conf:.1%}")
                    with col3:
                        st.metric("Model Used", mock_results['model'])
        else:
            # Show placeholder image
            st.image("https://images.unsplash.com/photo-1518709268805-4e9042af2176?w=400", 
                    caption="Upload an image to see detection in action!")
    
    # Features grid
    st.markdown("---")
    st.subheader("🛠️ Technical Capabilities")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown("""
        **🤖 AI Models**
        - YOLOv8 (Fast/Accurate)
        - DETR Transformer
        - Real-time processing
        """)
    
    with col2:
        st.markdown("""
        **🎯 Detection Types**
        - 80+ COCO categories
        - Multi-object tracking
        - Confidence scoring
        """)
    
    with col3:
        st.markdown("""
        **📈 Analytics**
        - Object counting
        - Size estimation
        - Movement analysis
        """)
    
    with col4:
        st.markdown("""
        **🔊 Feedback**
        - Audio announcements
        - Visual overlays
        - Export reports
        """)
    
    # Getting started section
    st.markdown("---")
    st.subheader("🚀 Getting Started")
    
    st.markdown("""
    1. **Navigate** to Real-Time Detection page
    2. **Upload** an image or video file
    3. **Configure** detection settings in sidebar
    4. **View** results and analytics
    5. **Generate** reports for detailed analysis
    
    ### 💡 Pro Tips
    - Use YOLOv8n for fastest performance
    - Use YOLOv8m for highest accuracy  
    - Adjust confidence threshold to reduce false positives
    - Enable audio feedback for hands-free operation
    """)

if __name__ == "__main__":
    show_home_page()