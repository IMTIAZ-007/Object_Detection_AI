import streamlit as st
import os
os.environ["YOLO_DISABLE_HUB"] = "1"
import pandas as pd
import plotly.express as px
from PIL import Image
import numpy as np
import tempfile
import time
import cv2
import sys

# Set page config
st.set_page_config(
    page_title="Smart Vision Analyzer - REAL AI",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Try to import YOLO
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError as e:
    st.error(f"❌ YOLO not available: {e}")
    YOLO_AVAILABLE = False

class RealAIDetector:
    def __init__(self):
        self.model = None
        self.loaded = False
        
    def load_model(self, model_name='yolov8n.pt'):
        try:
            st.info(f"🔄 Loading {model_name}...")
            # This will auto-download the model
            self.model = YOLO(model_name)
            
            # Test the model with a small image
            test_image = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
            _ = self.model(test_image, verbose=False)
            
            self.loaded = True
            st.success(f"✅ {model_name} loaded successfully!")
            return True
        except Exception as e:
            st.error(f"❌ Failed to load model: {e}")
            return False
    
    def detect_objects(self, image, confidence=0.25):
        if not self.loaded:
            return {"success": False, "error": "Model not loaded"}
            
        try:
            # Convert PIL to numpy
            image_np = np.array(image)
            
            # Run YOLO detection
            results = self.model(image_np, conf=confidence, verbose=False)
            
            detections = []
            for result in results:
                if result.boxes is not None:
                    for box in result.boxes:
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        conf = box.conf[0].cpu().numpy()
                        class_id = int(box.cls[0].cpu().numpy())
                        class_name = result.names[class_id]
                        
                        detections.append({
                            'label': class_name,
                            'confidence': float(conf),
                            'bbox': [float(x1), float(y1), float(x2-x1), float(y2-y1)],
                            'class_id': class_id
                        })
            
            return {
                'success': True,
                'detections': detections,
                'model': 'YOLOv8',
                'count': len(detections),
                'image_size': image.size
            }
            
        except Exception as e:
            return {"success": False, "error": str(e)}

def draw_bounding_boxes(image, detections):
    """Draw bounding boxes on image"""
    from PIL import ImageDraw
    
    draw = ImageDraw.Draw(image)
    
    colors = ['red', 'blue', 'green', 'yellow', 'purple', 'orange', 'cyan', 'magenta']
    
    for i, detection in enumerate(detections):
        x, y, w, h = detection['bbox']
        label = detection['label']
        confidence = detection['confidence']
        
        # Choose color
        color = colors[i % len(colors)]
        
        # Draw rectangle
        draw.rectangle([x, y, x+w, y+h], outline=color, width=3)
        
        # Draw label background
        text = f"{label} {confidence:.1%}"
        text_width = len(text) * 10
        text_height = 20
        
        draw.rectangle([x, y-text_height-5, x+text_width, y], fill=color)
        
        # Draw text
        draw.text((x+5, y-text_height-2), text, fill='white')
    
    return image

def show_welcome_page(detector, confidence):
    """Welcome page that replaces the home page"""
    st.title("🚀 Smart Vision Analyzer - REAL AI Detection")
    st.markdown("### **Professional Object Detection with YOLOv8**")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("""
        ### 🌟 **Get Started Immediately:**
        
        1. **Load AI Model** from the sidebar (👉)
        2. **Navigate** to Real-Time Detection page
        3. **Upload** images or videos for analysis
        4. **View** real AI detection results
        
        ### 🎯 **Features Available:**
        - 🖼️ **Image Detection**: Upload images for instant AI analysis
        - 🎬 **Video Processing**: Real-time video analysis with bounding boxes
        - 📡 **Webcam Stream**: Live webcam detection (requires camera access)
        - 📊 **Analytics Dashboard**: Track your detection history
        - ⚙️ **Settings**: Configure AI models and detection parameters
        """)
        
        # Quick start button
        if st.button("🚀 Go to Real-Time Detection", type="primary", use_container_width=True):
            st.session_state.page = "📷 Real-Time Detection"
            st.rerun()
    
    with col2:
        st.markdown("### 📋 Quick Status")
        
        # AI Model Status
        if detector.loaded:
            st.success("✅ **AI Model**: Loaded")
        else:
            st.warning("🔄 **AI Model**: Not Loaded")
            st.info("Click 'Load AI Model' in sidebar")
        
        st.markdown("""
        ### 📊 Supported Categories
        
        **80+ Object Types:**
        - 👥 People, faces, pedestrians
        - 🚗 Vehicles, cars, trucks, buses
        - 🐾 Animals, pets, wildlife
        - 🏠 Furniture, household items
        - 📱 Electronics, devices
        - 🍔 Food items, drinks
        - 🎮 Sports equipment
        """)

def show_real_time_detection(detector, confidence):
    st.title("📷 Real-Time Detection")
    
    tab1, tab2, tab3 = st.tabs(["🖼️ Image Detection", "📹 Video Analysis", "🎥 Webcam"])
    
    with tab1:
        st.subheader("Real AI Image Detection")
        
        if not detector.loaded:
            st.error("❌ **Please load AI model from sidebar first!**")
            st.info("Click 'Load AI Model' in the sidebar to enable real detection")
            return
        
        uploaded_image = st.file_uploader(
            "Upload an image for REAL AI analysis:",
            type=['jpg', 'jpeg', 'png'],
            key="realtime_image"
        )
        
        if uploaded_image is not None:
            image = Image.open(uploaded_image)
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.image(image, caption="Original Image", use_column_width=True)
            
            with col2:
                if st.button("🎯 Detect Objects", type="primary", key="realtime_detect"):
                    perform_real_detection(image, detector, confidence, "Real-time Detection")
                else:
                    st.image(image, caption="Click to run AI detection", use_column_width=True)
    
    with tab2:
        st.subheader("Video Analysis")
        
        if not detector.loaded:
            st.error("❌ **Please load AI model from sidebar first!**")
            return
        
        uploaded_video = st.file_uploader(
            "Upload a video for analysis:",
            type=['mp4', 'avi', 'mov'],
            key="video_upload"
        )
        
        if uploaded_video is not None:
            st.info("📹 Video analysis feature - Processing first frame for demo")
            st.video(uploaded_video)
            
            if st.button("🎯 Analyze Video Frame", type="primary"):
                # For demo, process the video and show first frame analysis
                with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp_file:
                    tmp_file.write(uploaded_video.read())
                    video_path = tmp_file.name
                
                # Extract first frame
                cap = cv2.VideoCapture(video_path)
                ret, frame = cap.read()
                if ret:
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    image = Image.fromarray(frame_rgb)
                    perform_real_detection(image, detector, confidence, "Video Frame Analysis")
                
                cap.release()
                os.unlink(video_path)
    
    with tab3:
        st.subheader("Webcam Detection")
        
        if not detector.loaded:
            st.error("❌ **Please load AI model from sidebar first!**")
            return
        
        st.info("""
        **Webcam Access Instructions:**
        - Click 'Start Webcam' below
        - Allow camera permissions in your browser
        - Works best in Chrome/Firefox
        - For full webcam streaming, additional setup is required
        """)
        
        if st.button("📷 Start Webcam Demo", type="primary"):
            st.warning("🔄 Webcam feature requires additional streaming setup.")
            st.info("For now, please use image upload for real AI detection.")
            
            # Show what webcam would detect
            col1, col2 = st.columns(2)
            with col1:
                st.image("https://images.unsplash.com/photo-1518837695005-2083093ee35b?w=400", 
                        caption="Webcam Feed (Simulated)")
            with col2:
                st.image("https://images.unsplash.com/photo-1518837695005-2083093ee35b?w=400",
                        caption="AI Detection Would Show Here")

def show_analysis_dashboard(detector):
    st.title("📊 Analysis Dashboard")
    
    if not detector.loaded:
        st.error("❌ **Please load AI model from sidebar first!**")
        st.info("Load AI model and perform some detections to see analytics")
        return
    
    # Check if we have detection history
    if 'detection_history' not in st.session_state or not st.session_state.detection_history:
        st.warning("📊 **No detection data yet!**")
        st.info("""
        **To see analytics:**
        1. Go to **Real-Time Detection** page
        2. Load AI model and analyze some images/videos
        3. Come back here to see your actual detection statistics
        """)
        return
    
    # Show real analytics if we have data
    st.success(f"✅ Analyzing {len(st.session_state.detection_history)} detection sessions!")
    
    # Process real detection data
    all_detections = []
    for session in st.session_state.detection_history:
        all_detections.extend(session.get('detections', []))
    
    if not all_detections:
        st.warning("No objects detected in your sessions")
        return
    
    # Object statistics
    object_counts = {}
    for detection in all_detections:
        label = detection.get('label', 'unknown')
        object_counts[label] = object_counts.get(label, 0) + 1
    
    # Create results table
    results_data = []
    for label, count in object_counts.items():
        # Calculate average confidence for this object
        confidences = [d.get('confidence', 0) for d in all_detections if d.get('label') == label]
        avg_confidence = np.mean(confidences) if confidences else 0
        
        results_data.append({
            'Object': label,
            'Total Detections': count,
            'Average Confidence': f"{avg_confidence:.1%}"
        })
    
    results_df = pd.DataFrame(results_data).sort_values('Total Detections', ascending=False)
    
    # Display real analytics
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📊 REAL Object Distribution")
        if not results_df.empty:
            fig_pie = px.pie(results_df, values='Total Detections', names='Object',
                           title="Your Actual Detection Results")
            st.plotly_chart(fig_pie, use_container_width=True)
    
    with col2:
        st.subheader("📈 REAL Detection Performance")
        if not results_df.empty:
            fig_bar = px.bar(results_df.head(10), x='Object', y='Total Detections',
                           title="Top 10 Detected Objects")
            st.plotly_chart(fig_bar, use_container_width=True)
    
    # Detailed results
    st.subheader("📋 REAL Detection Summary")
    st.dataframe(results_df, use_container_width=True)
    
    # Export options
    st.subheader("💾 Export Your Data")
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("📥 Download CSV Report"):
            csv = results_df.to_csv(index=False)
            st.download_button(
                label="📊 Download CSV",
                data=csv,
                file_name="your_detection_analytics.csv",
                mime="text/csv"
            )
    
    with col2:
        if st.button("📄 Generate Full Report"):
            st.success("Report generation feature coming soon!")

def show_settings_page(detector):
    st.title("⚙️ Settings & Configuration")
    
    st.subheader("AI Model Settings")
    
    col1, col2 = st.columns(2)
    
    with col1:
        model_option = st.selectbox(
            "Select YOLO Model",
            ["YOLOv8n (Fastest)", "YOLOv8s (Balanced)", "YOLOv8m (Accurate)"],
            index=1
        )
        
        if st.button("🔄 Load Selected Model"):
            model_map = {
                "YOLOv8n (Fastest)": "yolov8n.pt",
                "YOLOv8s (Balanced)": "yolov8s.pt",
                "YOLOv8m (Accurate)": "yolov8m.pt"
            }
            detector.load_model(model_map[model_option])
            st.rerun()
    
    with col2:
        st.metric("AI Status", "✅ Loaded" if detector.loaded else "❌ Not Loaded")
        if detector.loaded:
            st.metric("Current Model", "YOLOv8")
    
    st.subheader("Detection Settings")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.checkbox("Show bounding boxes", True, key="show_boxes")
        st.checkbox("Show confidence scores", True, key="show_conf")
        st.checkbox("Show object labels", True, key="show_labels")
    
    with col2:
        st.checkbox("Auto-save results", False, key="auto_save")
        st.checkbox("Show processing time", True, key="show_time")
        st.checkbox("Dark mode", False, key="dark_mode")
    
    st.subheader("Application Info")
    st.write(f"YOLO Available: {'✅ Yes' if YOLO_AVAILABLE else '❌ No'}")
    st.write(f"AI Model Loaded: {'✅ Yes' if detector.loaded else '❌ No'}")
    
    # Initialize detection history if not exists
    if 'detection_history' not in st.session_state:
        st.session_state.detection_history = []
    
    st.write(f"Detection Sessions: {len(st.session_state.detection_history)}")
    
    if st.button("Clear Cache & Reset", type="secondary"):
        st.session_state.clear()
        st.success("Cache cleared! Reloading...")
        time.sleep(2)
        st.rerun()

def perform_real_detection(image, detector, confidence, context="Detection"):
    """Perform REAL AI detection and display results"""
    with st.spinner("🤖 AI is analyzing your image..."):
        start_time = time.time()
        
        # Perform REAL AI detection
        results = detector.detect_objects(image, confidence)
        detection_time = time.time() - start_time
        
        # Save to detection history
        if 'detection_history' not in st.session_state:
            st.session_state.detection_history = []
        
        from datetime import datetime
        st.session_state.detection_history.append({
            'timestamp': datetime.now(),
            'detections': results.get('detections', []),
            'model': 'YOLOv8',
            'processing_time': detection_time,
            'success': results.get('success', False)
        })
        
        if results['success']:
            if results['detections']:
                st.success(f"✅ **{context} Complete!** Found {len(results['detections'])} objects in {detection_time:.2f}s")
                
                # Draw REAL bounding boxes
                detected_image = draw_bounding_boxes(image.copy(), results['detections'])
                
                # Show comparison
                col1, col2 = st.columns(2)
                with col1:
                    st.image(image, caption="📸 Original Image", use_column_width=True)
                with col2:
                    st.image(detected_image, caption="🤖 AI Detection Results", use_column_width=True)
                
                # Show detailed analysis
                show_detailed_analysis(results, detection_time)
            else:
                st.warning("🤔 No objects detected. Try lowering the confidence threshold.")
                st.image(image, caption="No objects detected", use_column_width=True)
        else:
            st.error(f"❌ Detection failed: {results.get('error', 'Unknown error')}")

def show_detailed_analysis(results, detection_time):
    """Show detailed analysis of detection results"""
    st.subheader("📊 Detailed Analysis")
    
    # Create results table
    detection_data = []
    for i, detection in enumerate(results['detections']):
        detection_data.append({
            'ID': i + 1,
            'Object': detection['label'],
            'Confidence': f"{detection['confidence']:.1%}",
            'Position': f"({int(detection['bbox'][0])}, {int(detection['bbox'][1])})",
            'Width': f"{int(detection['bbox'][2])}px",
            'Height': f"{int(detection['bbox'][3])}px"
        })
    
    df = pd.DataFrame(detection_data)
    st.dataframe(df, use_container_width=True)
    
    # Statistics
    st.subheader("📈 Detection Statistics")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Objects Found", len(results['detections']))
    with col2:
        avg_confidence = np.mean([d['confidence'] for d in results['detections']])
        st.metric("Average Confidence", f"{avg_confidence:.1%}")
    with col3:
        unique_objects = len(set([d['label'] for d in results['detections']]))
        st.metric("Unique Objects", unique_objects)
    with col4:
        st.metric("Processing Time", f"{detection_time:.2f}s")
    
    # Object distribution
    object_counts = {}
    for detection in results['detections']:
        label = detection['label']
        object_counts[label] = object_counts.get(label, 0) + 1
    
    if object_counts:
        count_df = pd.DataFrame({
            'Object': list(object_counts.keys()),
            'Count': list(object_counts.values())
        })
        
        col1, col2 = st.columns(2)
        
        with col1:
            fig_bar = px.bar(count_df, x='Object', y='Count', 
                           title="Objects Detected", color='Count')
            st.plotly_chart(fig_bar, use_container_width=True)
        
        with col2:
            fig_pie = px.pie(count_df, values='Count', names='Object',
                           title="Object Distribution")
            st.plotly_chart(fig_pie, use_container_width=True)

def main():
    # Initialize detector in session state
    if 'detector' not in st.session_state:
        st.session_state.detector = RealAIDetector()
    
    # Initialize page in session state if not exists
    if 'page' not in st.session_state:
        st.session_state.page = "🚀 Welcome"
    
    # Sidebar navigation
    st.sidebar.title("🔍 Smart Vision Analyzer")
    st.sidebar.markdown("---")
    
    # Model loading section
    st.sidebar.subheader("🤖 AI Model")
    
    if not st.session_state.detector.loaded:
        if st.sidebar.button("🎯 Load AI Model", type="primary", use_container_width=True):
            if st.session_state.detector.load_model():
                st.rerun()
    else:
        st.sidebar.success("✅ AI Model Loaded!")
    
    # Confidence threshold
    st.sidebar.markdown("---")
    st.sidebar.subheader("⚙️ Settings")
    confidence = st.sidebar.slider(
        "Confidence Threshold",
        min_value=0.1, max_value=1.0, value=0.25,
        help="Lower = more detections, Higher = more accurate"
    )
    
    # Navigation
    st.sidebar.markdown("---")
    st.sidebar.subheader("📱 Navigation")
    
    # Navigation options
    nav_options = ["🚀 Welcome", "📷 Real-Time Detection", "📊 Analytics", "⚙️ Settings"]
    selected_page = st.sidebar.radio(
        "Go to:",
        nav_options,
        index=nav_options.index(st.session_state.page) if st.session_state.page in nav_options else 0,
        label_visibility="collapsed"
    )
    
    # Update page state
    st.session_state.page = selected_page
    
    # Page routing
    if st.session_state.page == "🚀 Welcome":
        show_welcome_page(st.session_state.detector, confidence)
    elif st.session_state.page == "📷 Real-Time Detection":
        show_real_time_detection(st.session_state.detector, confidence)
    elif st.session_state.page == "📊 Analytics":
        show_analysis_dashboard(st.session_state.detector)
    elif st.session_state.page == "⚙️ Settings":
        show_settings_page(st.session_state.detector)

if __name__ == "__main__":
    main()