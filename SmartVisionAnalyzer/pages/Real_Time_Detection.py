import streamlit as st
import cv2
import numpy as np
from PIL import Image
import tempfile
import os
import pandas as pd
import plotly.express as px
import time
from ultralytics import YOLO
import threading

class RealTimeDetector:
    def __init__(self):
        self.model = None
        self.loaded = False
        
    def load_model(self, model_name='yolov8n.pt'):
        try:
            st.info(f"🔄 Loading {model_name} for real-time detection...")
            self.model = YOLO(model_name)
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

class VideoProcessor:
    def __init__(self, confidence=0.25):
        self.confidence = confidence
        self.detector = None
        self.frame_count = 0
        self.fps = 0
        self.start_time = time.time()
        self.object_tracker = {}
        self.speed_estimates = {}
        self.stop_processing = False
        
    def set_detector(self, detector):
        self.detector = detector
        
    def stop(self):
        """Stop the video processing"""
        self.stop_processing = True
        
    def reset(self):
        """Reset the processor state"""
        self.stop_processing = False
        self.frame_count = 0
        self.start_time = time.time()
        self.object_tracker = {}
        self.speed_estimates = {}
        
    def calculate_speed(self, current_bbox, prev_bbox, time_delta, frame_width):
        """Estimate speed based on pixel movement between frames"""
        if prev_bbox is None or time_delta == 0:
            return 0
            
        # Calculate center points
        curr_center_x = current_bbox[0] + current_bbox[2] / 2
        prev_center_x = prev_bbox[0] + prev_bbox[2] / 2
        
        # Calculate pixel movement
        pixel_movement = abs(curr_center_x - prev_center_x)
        
        # Convert to real-world speed (approximate)
        movement_meters = pixel_movement / 100.0
        speed_mps = movement_meters / time_delta
        speed_kmh = speed_mps * 3.6
        
        return speed_kmh
    
    def draw_detections(self, frame, detections, show_speed=True):
        """Draw bounding boxes, labels, and speed information on frame"""
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(frame_rgb)
        draw_image = image.copy()
        
        from PIL import ImageDraw
        draw = ImageDraw.Draw(draw_image)
        
        colors = ['red', 'blue', 'green', 'yellow', 'purple', 'orange', 'cyan', 'magenta']
        
        current_time = time.time()
        object_counts = {}
        
        for i, detection in enumerate(detections):
            x, y, w, h = detection['bbox']
            label = detection['label']
            confidence = detection['confidence']
            
            # Count objects
            object_counts[label] = object_counts.get(label, 0) + 1
            
            # Choose color
            color = colors[i % len(colors)]
            
            # Draw bounding box
            draw.rectangle([x, y, x+w, y+h], outline=color, width=3)
            
            # Prepare label text
            label_text = f"{label} {confidence:.1%}"
            
            # Add speed estimation for moving objects
            if show_speed and label in ['car', 'truck', 'bus', 'motorcycle', 'person']:
                obj_id = f"{label}_{i}"
                current_bbox = detection['bbox']
                
                if obj_id in self.object_tracker:
                    prev_bbox, prev_time = self.object_tracker[obj_id]
                    time_delta = current_time - prev_time
                    
                    if time_delta > 0:
                        speed = self.calculate_speed(current_bbox, prev_bbox, time_delta, frame.shape[1])
                        self.speed_estimates[obj_id] = speed
                        label_text += f" {speed:.1f}km/h"
                
                self.object_tracker[obj_id] = (current_bbox, current_time)
            
            # Draw label background
            text_width = len(label_text) * 8
            text_height = 20
            
            draw.rectangle([x, y-text_height-5, x+text_width, y], fill=color)
            
            # Draw text
            draw.text((x+5, y-text_height-2), label_text, fill='white')
        
        # Calculate FPS
        self.frame_count += 1
        elapsed_time = current_time - self.start_time
        if elapsed_time > 0:
            self.fps = self.frame_count / elapsed_time
        
        # Convert back to OpenCV format
        result_frame = cv2.cvtColor(np.array(draw_image), cv2.COLOR_RGB2BGR)
        
        # Add FPS and object count overlay
        cv2.putText(result_frame, f"FPS: {self.fps:.1f}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(result_frame, f"Objects: {len(detections)}", (10, 70), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # Add object counts per type
        y_offset = 110
        for obj_type, count in object_counts.items():
            cv2.putText(result_frame, f"{obj_type}: {count}", (10, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            y_offset += 30
        
        return result_frame, object_counts

def update_detection_history(detection_results, processing_time=0, model_used="YOLOv8"):
    """Update the detection history with new results"""
    if 'detection_history' not in st.session_state:
        st.session_state.detection_history = []
    
    if 'performance_metrics' not in st.session_state:
        st.session_state.performance_metrics = {
            'total_detections': 0,
            'unique_objects': set(),
            'confidence_history': [],
            'processing_times': [],
            'model_usage': {}
        }
    
    # Add new detection session
    from datetime import datetime
    new_session = {
        'timestamp': datetime.now(),
        'detections': detection_results.get('detections', []),
        'model': model_used,
        'processing_time': processing_time,
        'success': detection_results.get('success', False)
    }
    
    st.session_state.detection_history.append(new_session)
    
    # Update performance metrics
    if detection_results.get('success', False) and detection_results.get('detections'):
        detections = detection_results['detections']
        st.session_state.performance_metrics['total_detections'] += len(detections)
        
        # Update unique objects
        for detection in detections:
            label = detection.get('label')
            confidence = detection.get('confidence', 0)
            
            if label:
                st.session_state.performance_metrics['unique_objects'].add(label)
                st.session_state.performance_metrics['confidence_history'].append(confidence)
        
        # Update processing times
        if processing_time > 0:
            st.session_state.performance_metrics['processing_times'].append(processing_time)
        
        # Update model usage
        st.session_state.performance_metrics['model_usage'][model_used] = \
            st.session_state.performance_metrics['model_usage'].get(model_used, 0) + 1

def show_real_time_detection():
    st.title("🎯 LIVE REAL-TIME DETECTION")
    st.markdown("### **Live Video Processing with Bounding Boxes, Object Counting & Speed Estimation**")
    
    # Initialize detector
    if 'realtime_detector' not in st.session_state:
        st.session_state.realtime_detector = RealTimeDetector()
    
    # Initialize video processor
    if 'video_processor' not in st.session_state:
        st.session_state.video_processor = VideoProcessor()
    
    # Initialize stop flags
    if 'stop_video_processing' not in st.session_state:
        st.session_state.stop_video_processing = False
    if 'stop_webcam' not in st.session_state:
        st.session_state.stop_webcam = False
    
    # Sidebar controls
    st.sidebar.markdown("---")
    st.sidebar.subheader("🎯 Real-Time AI Settings")
    
    # Model loading
    if not st.session_state.realtime_detector.loaded:
        if st.sidebar.button("🚀 Load AI Model", type="primary", use_container_width=True):
            with st.spinner("Downloading and loading YOLOv8 model..."):
                if st.session_state.realtime_detector.load_model():
                    st.session_state.video_processor.set_detector(st.session_state.realtime_detector)
                    st.rerun()
    else:
        st.sidebar.success("🤖 AI Model Ready!")
        st.session_state.video_processor.set_detector(st.session_state.realtime_detector)
    
    # Confidence threshold
    confidence = st.sidebar.slider(
        "Confidence Threshold",
        min_value=0.1, max_value=1.0, value=0.25,
        help="Lower = more detections, Higher = more accurate"
    )
    
    st.session_state.video_processor.confidence = confidence
    
    # Detection features
    st.sidebar.markdown("---")
    st.sidebar.subheader("🔧 Detection Features")
    
    show_speed = st.sidebar.checkbox("Show Speed Estimation", True)
    show_fps = st.sidebar.checkbox("Show FPS Counter", True)
    show_object_count = st.sidebar.checkbox("Show Object Counts", True)
    
    # Main tabs
    tab1, tab2, tab3 = st.tabs(["🖼️ LIVE Image Detection", "🎬 LIVE Video Processing", "📡 LIVE Webcam Stream"])
    
    with tab1:
        show_live_image_detection(confidence, show_speed)
    
    with tab2:
        show_live_video_processing(confidence, show_speed, show_fps, show_object_count)
    
    with tab3:
        show_live_webcam_stream(confidence, show_speed, show_fps, show_object_count)

def show_live_image_detection(confidence, show_speed):
    st.subheader("🖼️ LIVE IMAGE DETECTION")
    
    if not st.session_state.realtime_detector.loaded:
        st.error("❌ **Please load AI model from sidebar first!**")
        st.info("Click 'Load AI Model' in the sidebar to enable real detection")
        return
    
    uploaded_image = st.file_uploader(
        "📸 Upload an image for LIVE AI analysis:",
        type=['jpg', 'jpeg', 'png'],
        key="live_image_upload"
    )
    
    if uploaded_image is not None:
        image = Image.open(uploaded_image)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.image(image, caption="📸 Original Image", use_container_width=True)
        
        with col2:
            if st.button("🎯 DETECT OBJECTS", type="primary", key="live_detect"):
                perform_live_image_detection(image, confidence, show_speed)
            else:
                st.image(image, caption="Click button for LIVE AI detection", use_container_width=True)

def perform_live_image_detection(image, confidence, show_speed):
    """Perform LIVE AI detection with enhanced visualization"""
    if not st.session_state.realtime_detector.loaded:
        st.error("❌ AI model not loaded!")
        return
    
    with st.spinner("🤖 **LIVE AI is analyzing your image...**"):
        start_time = time.time()
        
        # Perform LIVE detection
        results = st.session_state.realtime_detector.detect_objects(image, confidence)
        detection_time = time.time() - start_time
        
        # Update detection history for analytics
        update_detection_history(results, detection_time, "YOLOv8")
        
        if results['success']:
            if results['detections']:
                st.success(f"✅ **LIVE DETECTION COMPLETE!** Found {len(results['detections'])} objects in {detection_time:.2f}s")
                
                # Convert PIL to OpenCV for enhanced drawing
                image_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
                
                # Draw enhanced detections
                detected_frame, object_counts = st.session_state.video_processor.draw_detections(
                    image_cv, results['detections'], show_speed=show_speed
                )
                
                # Convert back to PIL for display
                detected_image = Image.fromarray(cv2.cvtColor(detected_frame, cv2.COLOR_BGR2RGB))
                
                # Show comparison
                col1, col2 = st.columns(2)
                with col1:
                    st.image(image, caption="📸 Original Image", use_container_width=True)
                with col2:
                    st.image(detected_image, caption="🤖 LIVE AI Detection Results", use_container_width=True)
                
                # Show LIVE analysis
                show_live_detection_analysis(results, detection_time, object_counts)
            else:
                st.warning("🤔 No objects detected. Try lowering the confidence threshold.")
                st.image(image, caption="No objects detected - Try lower confidence", use_container_width=True)
        else:
            st.error(f"❌ Detection failed: {results.get('error', 'Unknown error')}")

def show_live_detection_analysis(results, detection_time, object_counts):
    """Show LIVE detection analysis with enhanced metrics"""
    st.subheader("📊 LIVE ANALYSIS DASHBOARD")
    
    # Create enhanced results table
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
    st.dataframe(df, width='stretch')
    
    # LIVE Statistics with enhanced metrics
    st.subheader("📈 LIVE PERFORMANCE METRICS")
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
        st.metric("Processing Speed", f"{detection_time:.2f}s")
    
    # Enhanced object distribution with speed estimates
    if object_counts:
        count_df = pd.DataFrame({
            'Object': list(object_counts.keys()),
            'Count': list(object_counts.values())
        })
        
        col1, col2 = st.columns(2)
        
        with col1:
            fig_bar = px.bar(count_df, x='Object', y='Count', 
                           title="LIVE Objects Detected", color='Count')
            st.plotly_chart(fig_bar, use_container_width=True)
        
        with col2:
            fig_pie = px.pie(count_df, values='Count', names='Object',
                           title="LIVE Object Distribution")
            st.plotly_chart(fig_pie, use_container_width=True)

def show_live_video_processing(confidence, show_speed, show_fps, show_object_count):
    st.subheader("🎬 LIVE VIDEO PROCESSING")
    
    if not st.session_state.realtime_detector.loaded:
        st.error("❌ **Please load AI model from sidebar first!**")
        return
    
    uploaded_video = st.file_uploader(
        "🎬 Upload a video for LIVE AI processing:",
        type=['mp4', 'avi', 'mov'],
        key="live_video_upload"
    )
    
    if uploaded_video is not None:
        # Show video info
        st.info("📹 Video uploaded - Ready for LIVE AI processing!")
        
        # Display original video
        st.subheader("🎬 Original Video")
        st.video(uploaded_video)
        
        col1, col2 = st.columns(2)
        with col1:
            if st.button("🎯 START LIVE PROCESSING", type="primary"):
                # Reset stop flag
                st.session_state.stop_video_processing = False
                st.session_state.video_processor.reset()
                process_live_video(uploaded_video, confidence, show_speed, show_fps, show_object_count)
        
        with col2:
            if st.button("⏹️ STOP PROCESSING", type="secondary"):
                st.session_state.stop_video_processing = True
                st.warning("🛑 Stopping video processing...")

def process_live_video(uploaded_video, confidence, show_speed, show_fps, show_object_count):
    """Process video with LIVE AI detection and display real-time results"""
    try:
        # Save uploaded video
        with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp_file:
            tmp_file.write(uploaded_video.read())
            video_path = tmp_file.name
        
        # Open video
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        st.info(f"🎬 Video Info: {total_frames} frames, {fps:.1f} FPS, {width}x{height}")
        
        # Create placeholders for live display
        st.subheader("🎬 LIVE PROCESSED VIDEO")
        video_placeholder = st.empty()
        stats_placeholder = st.empty()
        control_placeholder = st.empty()
        
        # Add stop button
        with control_placeholder.container():
            stop_col1, stop_col2 = st.columns(2)
            with stop_col1:
                if st.button("⏹️ STOP PROCESSING", key="stop_video_btn"):
                    st.session_state.stop_video_processing = True
        
        # Process video frames
        frame_count = 0
        all_detections = []
        processing_times = []
        
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        # Process all frames
        while cap.isOpened() and not st.session_state.stop_video_processing:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Convert BGR to RGB for processing
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(frame_rgb)
            
            # Perform LIVE AI detection
            start_time = time.time()
            results = st.session_state.realtime_detector.detect_objects(image, confidence)
            processing_time = time.time() - start_time
            processing_times.append(processing_time)
            
            if results['success'] and results['detections']:
                all_detections.extend(results['detections'])
                
                # Draw enhanced detections with bounding boxes, counts, and speed
                processed_frame, object_counts = st.session_state.video_processor.draw_detections(
                    frame, results['detections'], show_speed=show_speed
                )
                
                # Convert to RGB for Streamlit display
                display_frame = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
                
                # Display processed frame
                video_placeholder.image(display_frame, channels="RGB", 
                                      caption=f"🎬 LIVE Processing - Frame {frame_count + 1}/{total_frames}")
                
                # Update real-time statistics
                with stats_placeholder.container():
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.metric("Current Frame", frame_count + 1)
                    with col2:
                        st.metric("Objects Detected", len(results['detections']))
                    with col3:
                        avg_processing = np.mean(processing_times[-10:]) if processing_times else 0
                        st.metric("Avg Process Time", f"{avg_processing:.3f}s")
                    with col4:
                        current_fps = 1.0 / processing_time if processing_time > 0 else 0
                        st.metric("Current FPS", f"{current_fps:.1f}")
                    
                    # Show current frame object counts
                    if object_counts:
                        st.write("**Current Frame Objects:**")
                        for obj, count in object_counts.items():
                            st.write(f"- {obj}: {count}")
            
            frame_count += 1
            progress = int((frame_count / total_frames) * 100)
            progress_bar.progress(progress)
            status_text.text(f"🔄 Processing frame {frame_count}/{total_frames}")
            
            # Check if stop was requested
            if st.session_state.stop_video_processing:
                st.info("🛑 Processing stopped by user")
                break
        
        cap.release()
        
        # Show final results
        progress_bar.empty()
        status_text.text("✅ Video processing complete!" if not st.session_state.stop_video_processing else "🛑 Processing stopped")
        control_placeholder.empty()  # Remove stop button
        
        if all_detections:
            show_live_video_results(all_detections, frame_count, processing_times)
        else:
            st.warning("🤔 No objects detected in the video.")
        
        # Cleanup
        if os.path.exists(video_path):
            os.unlink(video_path)
            
    except Exception as e:
        st.error(f"❌ Video processing error: {e}")

def show_live_video_results(all_detections, total_frames, processing_times):
    """Show enhanced video processing results"""
    st.success(f"✅ **LIVE PROCESSING COMPLETE!** Processed {total_frames} frames, found {len(all_detections)} detections!")
    
    # Enhanced object statistics
    object_counts = {}
    confidence_sum = {}
    
    for detection in all_detections:
        label = detection['label']
        object_counts[label] = object_counts.get(label, 0) + 1
        confidence_sum[label] = confidence_sum.get(label, 0) + detection['confidence']
    
    # Calculate average confidence
    avg_confidence = {}
    for label in object_counts:
        avg_confidence[label] = confidence_sum[label] / object_counts[label]
    
    # Create enhanced results table
    results_data = []
    for label in object_counts:
        results_data.append({
            'Object': label,
            'Total Detections': object_counts[label],
            'Average Confidence': f"{avg_confidence[label]:.1%}",
            'Detection Frequency': f"{(object_counts[label] / len(all_detections)):.1%}"
        })
    
    results_df = pd.DataFrame(results_data)
    
    st.subheader("📊 LIVE VIDEO ANALYSIS RESULTS")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Object distribution
        fig_pie = px.pie(results_df, values='Total Detections', names='Object',
                        title="LIVE Object Distribution")
        st.plotly_chart(fig_pie, use_container_width=True)
    
    with col2:
        # Performance metrics
        if processing_times:
            time_df = pd.DataFrame({'Processing Time (s)': processing_times})
            fig_hist = px.histogram(time_df, x='Processing Time (s)', 
                                  title="LIVE Processing Time Distribution")
            st.plotly_chart(fig_hist, use_container_width=True)
    
    # Detailed results
    st.subheader("📋 LIVE DETECTION SUMMARY")
    st.dataframe(results_df, width='stretch')
    
    # Performance summary
    st.subheader("⚡ PERFORMANCE SUMMARY")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        avg_time = np.mean(processing_times) if processing_times else 0
        st.metric("Average Processing Time", f"{avg_time:.3f}s")
    with col2:
        max_time = np.max(processing_times) if processing_times else 0
        st.metric("Max Processing Time", f"{max_time:.3f}s")
    with col3:
        avg_fps = 1.0 / avg_time if avg_time > 0 else 0
        st.metric("Average FPS", f"{avg_fps:.1f}")

def show_live_webcam_stream(confidence, show_speed, show_fps, show_object_count):
    st.subheader("📡 LIVE WEBCAM STREAM")
    
    if not st.session_state.realtime_detector.loaded:
        st.error("❌ **Please load AI model from sidebar first!**")
        return
    
    st.info("""
    **LIVE WEBCAM FEATURES:**
    - Real-time AI object detection
    - Live bounding boxes with tracking
    - Object counting and classification
    - Speed estimation for moving objects
    - Real-time FPS and performance metrics
    """)
    
    # Control buttons
    col1, col2 = st.columns(2)
    with col1:
        if st.button("📡 START LIVE WEBCAM", type="primary"):
            st.session_state.stop_webcam = False
            st.session_state.video_processor.reset()
            start_webcam_stream(confidence, show_speed, show_fps, show_object_count)
    
    with col2:
        if st.button("⏹️ STOP WEBCAM", type="secondary"):
            st.session_state.stop_webcam = True
            st.warning("🛑 Stopping webcam...")

def start_webcam_stream(confidence, show_speed, show_fps, show_object_count):
    """Start the webcam stream with AI processing"""
    # Initialize webcam
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        st.error("❌ Could not access webcam. Please check permissions.")
        return
    
    st.success("✅ Webcam accessed successfully!")
    
    # Create placeholders for live display
    webcam_placeholder = st.empty()
    stats_placeholder = st.empty()
    control_placeholder = st.empty()
    analysis_placeholder = st.empty()
    
    # Add stop button
    with control_placeholder.container():
        stop_col1, stop_col2 = st.columns(2)
        with stop_col1:
            if st.button("⏹️ STOP WEBCAM", key="stop_webcam_btn"):
                st.session_state.stop_webcam = True
    
    # Process webcam frames
    frame_count = 0
    detection_history = []
    processing_times = []
    
    while cap.isOpened() and not st.session_state.stop_webcam:
        ret, frame = cap.read()
        if not ret:
            st.error("❌ Failed to capture frame")
            break
        
        # Perform LIVE AI detection
        start_time = time.time()
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(frame_rgb)
        
        results = st.session_state.realtime_detector.detect_objects(image, confidence)
        processing_time = time.time() - start_time
        processing_times.append(processing_time)
        
        if results['success'] and results['detections']:
            # Draw enhanced detections
            processed_frame, object_counts = st.session_state.video_processor.draw_detections(
                frame, results['detections'], show_speed=show_speed
            )
            
            display_frame = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
            detection_history.extend(results['detections'])
            
            # Update real-time statistics
            with stats_placeholder.container():
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Frame", frame_count + 1)
                with col2:
                    st.metric("Objects", len(results['detections']))
                with col3:
                    current_fps = 1.0 / processing_time if processing_time > 0 else 0
                    st.metric("FPS", f"{current_fps:.1f}")
                with col4:
                    st.metric("Processing", f"{processing_time:.3f}s")
            
            # Update object analysis
            with analysis_placeholder.container():
                if object_counts:
                    st.write("**Live Object Counts:**")
                    count_df = pd.DataFrame({
                        'Object': list(object_counts.keys()),
                        'Count': list(object_counts.values())
                    })
                    st.dataframe(count_df, width='stretch')
        else:
            display_frame = frame_rgb
        
        # Display frame
        webcam_placeholder.image(display_frame, channels="RGB", 
                               caption="📡 LIVE WEBCAM - AI Detection Active")
        
        frame_count += 1
        
        # Small delay to control frame rate
        time.sleep(0.01)
    
    # Release webcam
    cap.release()
    control_placeholder.empty()  # Remove stop button
    
    # Update detection history with webcam session
    if detection_history:
        webcam_results = {
            'success': True,
            'detections': detection_history,
            'model': 'YOLOv8 Webcam'
        }
        update_detection_history(webcam_results, 0, "YOLOv8 Webcam")
        
        # Show final statistics
        if st.session_state.stop_webcam:
            st.info("🛑 Webcam stopped by user")
        else:
            st.success(f"🎯 Webcam session complete! Processed {frame_count} frames.")
        
        # Show session summary
        object_counts = {}
        for detection in detection_history:
            label = detection['label']
            object_counts[label] = object_counts.get(label, 0) + 1
        
        if object_counts:
            summary_df = pd.DataFrame({
                'Object': list(object_counts.keys()),
                'Total Detections': list(object_counts.values())
            })
            
            st.subheader("📊 WEBCAM SESSION SUMMARY")
            st.dataframe(summary_df, width='stretch')

if __name__ == "__main__":
    show_real_time_detection()