import streamlit as st
import json
import tempfile
import os

def show_settings_page():
    st.title("⚙️ Settings & Configuration")
    
    # Initialize default settings
    if 'app_settings' not in st.session_state:
        st.session_state.app_settings = {
            'model': {
                'default_model': 'YOLOv8s',
                'confidence_threshold': 0.5,
                'iou_threshold': 0.45,
                'frame_processing_rate': 10
            },
            'audio': {
                'enabled': False,
                'voice_speed': 'normal',
                'language': 'English',
                'announcement_frequency': 'major_objects'
            },
            'visualization': {
                'style': 'modern',
                'show_labels': True,
                'show_confidences': True,
                'bbox_thickness': 2,
                'color_scheme': 'default'
            },
            'export': {
                'include_confidence': True,
                'include_bbox_coordinates': True,
                'generate_timeline': False,
                'include_tracking_data': True,
                'default_format': 'PDF'
            },
            'performance': {
                'gpu_acceleration': False,
                'max_cache_size': '1GB',
                'auto_cleanup': True,
                'log_level': 'INFO'
            }
        }
    
    # Settings tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🤖 Model", "🔊 Audio", "🎨 Visualization", "💾 Export", "🚀 Performance"
    ])
    
    with tab1:
        st.subheader("Model Configuration")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.session_state.app_settings['model']['default_model'] = st.selectbox(
                "Default Model",
                ["YOLOv8n (Fastest)", "YOLOv8s (Balanced)", "YOLOv8m (Accurate)", "DETR (Transformer)"],
                index=1
            )
            
            st.session_state.app_settings['model']['confidence_threshold'] = st.slider(
                "Confidence Threshold",
                min_value=0.1, max_value=1.0, 
                value=st.session_state.app_settings['model']['confidence_threshold'],
                help="Minimum confidence score for object detection"
            )
        
        with col2:
            st.session_state.app_settings['model']['iou_threshold'] = st.slider(
                "IOU Threshold (Non-Max Suppression)",
                min_value=0.1, max_value=1.0, 
                value=st.session_state.app_settings['model']['iou_threshold'],
                help="Intersection over Union threshold for overlapping boxes"
            )
            
            st.session_state.app_settings['model']['frame_processing_rate'] = st.selectbox(
                "Frame Processing Rate",
                [1, 5, 10, 15, 30],
                index=2,
                help="Frames per second to process in video mode"
            )
        
        # Advanced model settings
        with st.expander("🔧 Advanced Model Settings"):
            adv_col1, adv_col2 = st.columns(2)
            
            with adv_col1:
                st.checkbox("Enable TensorRT Optimization", False)
                st.checkbox("Use Half Precision (FP16)", True)
                st.checkbox("Enable Dynamic Batching", False)
            
            with adv_col2:
                st.number_input("Max Detection Size", min_value=100, max_value=1000, value=640)
                st.number_input("Batch Size", min_value=1, max_value=32, value=8)
                st.selectbox("Precision Mode", ["Mixed", "Full"])
    
    with tab2:
        st.subheader("Audio Feedback Settings")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.session_state.app_settings['audio']['enabled'] = st.checkbox(
                "Enable Audio Feedback",
                value=st.session_state.app_settings['audio']['enabled']
            )
            
            st.session_state.app_settings['audio']['voice_speed'] = st.selectbox(
                "Voice Speed",
                ["Slow", "Normal", "Fast"],
                index=1
            )
            
            st.session_state.app_settings['audio']['language'] = st.selectbox(
                "Audio Language",
                ["English", "Spanish", "French", "German", "Chinese", "Japanese"],
                index=0
            )
        
        with col2:
            st.session_state.app_settings['audio']['announcement_frequency'] = st.selectbox(
                "Announcement Frequency",
                ["Major Objects Only", "All Objects", "Periodic Summary", "On Demand Only"],
                index=0
            )
            
            # Voice preview
            st.markdown("### 🎵 Voice Preview")
            preview_text = st.text_input("Preview Text", "Object detection completed successfully")
            
            if st.button("🔊 Play Preview"):
                st.success("Audio preview: 'Object detection completed successfully'")
        
        # Audio advanced settings
        if st.session_state.app_settings['audio']['enabled']:
            with st.expander("🔧 Advanced Audio Settings"):
                audio_adv_col1, audio_adv_col2 = st.columns(2)
                
                with audio_adv_col1:
                    st.slider("Volume Level", 0.0, 1.0, 0.8)
                    st.checkbox("Play Startup Sound", True)
                    st.checkbox("Enable Sound Effects", True)
                
                with audio_adv_col2:
                    st.selectbox("Audio Output Device", ["Default", "Headphones", "Speakers"])
                    st.number_input("Audio Cache Size (MB)", min_value=10, max_value=500, value=100)
    
    with tab3:
        st.subheader("Visualization Settings")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.session_state.app_settings['visualization']['style'] = st.selectbox(
                "Visualization Style",
                ["Modern", "Classic", "Minimal", "Dark", "Scientific"],
                index=0
            )
            
            st.session_state.app_settings['visualization']['color_scheme'] = st.selectbox(
                "Color Scheme",
                ["Default", "High Contrast", "Pastel", "Vibrant", "Accessible"],
                index=0
            )
            
            st.session_state.app_settings['visualization']['bbox_thickness'] = st.slider(
                "Bounding Box Thickness",
                min_value=1, max_value=5, 
                value=st.session_state.app_settings['visualization']['bbox_thickness']
            )
        
        with col2:
            st.session_state.app_settings['visualization']['show_labels'] = st.checkbox(
                "Show Object Labels",
                value=st.session_state.app_settings['visualization']['show_labels']
            )
            
            st.session_state.app_settings['visualization']['show_confidences'] = st.checkbox(
                "Show Confidence Scores",
                value=st.session_state.app_settings['visualization']['show_confidences']
            )
            
            # Color customization
            st.markdown("### 🎨 Custom Colors")
            if st.button("Configure Object Colors"):
                st.info("Object color configuration dialog would open here")
        
        # Visualization preview
        st.markdown("### 👀 Style Preview")
        preview_col1, preview_col2, preview_col3 = st.columns(3)
        
        with preview_col1:
            st.color_picker("Primary Color", "#FF4B4B")
        with preview_col2:
            st.color_picker("Secondary Color", "#00D4AA")
        with preview_col3:
            st.color_picker("Background Color", "#0E1117")
    
    with tab4:
        st.subheader("Export Settings")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.session_state.app_settings['export']['include_confidence'] = st.checkbox(
                "Include Confidence Scores",
                value=st.session_state.app_settings['export']['include_confidence']
            )
            
            st.session_state.app_settings['export']['include_bbox_coordinates'] = st.checkbox(
                "Include Bounding Box Coordinates",
                value=st.session_state.app_settings['export']['include_bbox_coordinates']
            )
            
            st.session_state.app_settings['export']['include_tracking_data'] = st.checkbox(
                "Include Object Tracking Data",
                value=st.session_state.app_settings['export']['include_tracking_data']
            )
        
        with col2:
            st.session_state.app_settings['export']['generate_timeline'] = st.checkbox(
                "Generate Timeline Analysis",
                value=st.session_state.app_settings['export']['generate_timeline']
            )
            
            st.session_state.app_settings['export']['default_format'] = st.selectbox(
                "Default Export Format",
                ["PDF", "CSV", "JSON", "Excel", "HTML"],
                index=0
            )
            
            st.number_input("Image Quality (JPEG)", min_value=1, max_value=100, value=90)
        
        # Export locations
        with st.expander("📁 Export Locations"):
            loc_col1, loc_col2 = st.columns(2)
            
            with loc_col1:
                st.text_input("Default Save Location", value="./exports/")
                st.text_input("Backup Location", value="./backups/")
            
            with loc_col2:
                st.checkbox("Auto-create Timestamped Folders", True)
                st.checkbox("Overwrite Existing Files", False)
                st.checkbox("Compress Large Exports", True)
    
    with tab5:
        st.subheader("Performance Settings")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.session_state.app_settings['performance']['gpu_acceleration'] = st.checkbox(
                "Enable GPU Acceleration",
                value=st.session_state.app_settings['performance']['gpu_acceleration'],
                help="Requires CUDA-compatible GPU"
            )
            
            st.session_state.app_settings['performance']['max_cache_size'] = st.selectbox(
                "Maximum Cache Size",
                ["512MB", "1GB", "2GB", "5GB", "10GB"],
                index=1
            )
            
            st.session_state.app_settings['performance']['auto_cleanup'] = st.checkbox(
                "Auto Cleanup Temporary Files",
                value=st.session_state.app_settings['performance']['auto_cleanup']
            )
        
        with col2:
            st.session_state.app_settings['performance']['log_level'] = st.selectbox(
                "Logging Level",
                ["DEBUG", "INFO", "WARNING", "ERROR"],
                index=1
            )
            
            # System monitoring
            st.markdown("### 📊 System Monitor")
            st.progress(65, text="CPU Usage: 65%")
            st.progress(45, text="Memory Usage: 45%")
            st.progress(80, text="GPU Usage: 80%")
        
        # Performance optimization
        with st.expander("⚡ Performance Optimization"):
            perf_col1, perf_col2 = st.columns(2)
            
            with perf_col1:
                st.checkbox("Enable Model Caching", True)
                st.checkbox("Use Memory Mapping", False)
                st.checkbox("Optimize for Batch Processing", True)
            
            with perf_col2:
                st.number_input("Thread Count", min_value=1, max_value=16, value=4)
                st.selectbox("Processing Priority", ["Normal", "High", "Background"])
    
    # Settings management
    st.markdown("---")
    st.subheader("💾 Settings Management")
    
    manage_col1, manage_col2, manage_col3 = st.columns(3)
    
    with manage_col1:
        if st.button("💾 Save Settings", type="primary"):
            # Save settings to session state and potentially to file
            st.success("✅ Settings saved successfully!")
            
            # Show current settings
            with st.expander("Current Settings JSON"):
                st.json(st.session_state.app_settings)
    
    with manage_col2:
        if st.button("🔄 Reset to Defaults"):
            # Reset to default settings
            st.session_state.app_settings = {
                'model': {'default_model': 'YOLOv8s', 'confidence_threshold': 0.5},
                'audio': {'enabled': False, 'voice_speed': 'normal'},
                'visualization': {'style': 'modern', 'show_labels': True},
                'export': {'include_confidence': True, 'default_format': 'PDF'},
                'performance': {'gpu_acceleration': False, 'auto_cleanup': True}
            }
            st.success("✅ Settings reset to defaults!")
            st.rerun()
    
    with manage_col3:
        # Import/Export settings
        st.download_button(
            label="📤 Export Settings",
            data=json.dumps(st.session_state.app_settings, indent=2),
            file_name="vision_analyzer_settings.json",
            mime="application/json"
        )
        
        uploaded_settings = st.file_uploader("Import Settings", type=['json'])
        if uploaded_settings is not None:
            try:
                imported_settings = json.load(uploaded_settings)
                st.session_state.app_settings = imported_settings
                st.success("✅ Settings imported successfully!")
                st.rerun()
            except Exception as e:
                st.error(f"Error importing settings: {e}")
    
    # System information
    st.markdown("---")
    st.subheader("🖥️ System Information")
    
    info_col1, info_col2, info_col3 = st.columns(3)
    
    with info_col1:
        st.markdown("**Version Information**")
        st.write(f"App Version: 1.0.0")
        st.write(f"Streamlit: 1.28.0")
        st.write(f"Python: 3.9.0")
    
    with info_col2:
        st.markdown("**Hardware Information**")
        st.write("CPU: 8 Cores")
        st.write("RAM: 16 GB")
        st.write("GPU: NVIDIA RTX 3060")
    
    with info_col3:
        st.markdown("**Model Information**")
        st.write("YOLOv8: Available")
        st.write("DETR: Available")
        st.write("Cache: 1.2 GB")

if __name__ == "__main__":
    show_settings_page()