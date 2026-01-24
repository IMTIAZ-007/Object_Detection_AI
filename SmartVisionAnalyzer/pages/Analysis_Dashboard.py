import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
from datetime import datetime, timedelta
import time
import json

def show_analysis_dashboard():
    st.title("📊 REAL DATA Analysis Dashboard")
    st.markdown("### **Live Analytics from Actual AI Detections**")
    
    # Initialize detection history if not exists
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
    
    # Check if we have real data
    has_real_data = len(st.session_state.detection_history) > 0
    
    if not has_real_data:
        st.warning("📊 **No real detection data yet!**")
        st.info("""
        **To see real analytics:**
        1. Go to **Real-Time Detection** page
        2. Load AI model and analyze some images
        3. Come back here to see your actual detection statistics
        """)
        
        # Show sample structure but clearly mark it as placeholder
        st.markdown("---")
        st.subheader("📈 Sample Analytics Structure")
        st.info("This is how your real data will appear after performing detections")
        show_sample_analytics_structure()
        return
    
    # REAL DATA ANALYSIS
    st.success(f"✅ Analyzing {len(st.session_state.detection_history)} real detections!")
    
    # Process real detection data
    real_df = process_real_detection_data()
    
    # Dashboard overview with REAL metrics
    st.subheader("📈 Real Performance Overview")
    
    # Calculate REAL metrics from actual data
    total_detections = st.session_state.performance_metrics['total_detections']
    unique_objects = len(st.session_state.performance_metrics['unique_objects'])
    avg_confidence = np.mean(st.session_state.performance_metrics['confidence_history']) if st.session_state.performance_metrics['confidence_history'] else 0
    avg_processing_time = np.mean(st.session_state.performance_metrics['processing_times']) if st.session_state.performance_metrics['processing_times'] else 0
    
    # Key metrics with REAL data
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total REAL Detections", f"{total_detections:,}")
    with col2:
        st.metric("Unique Objects Found", unique_objects)
    with col3:
        st.metric("Average Confidence", f"{avg_confidence:.1%}" if avg_confidence > 0 else "N/A")
    with col4:
        st.metric("Avg Processing Time", f"{avg_processing_time:.2f}s" if avg_processing_time > 0 else "N/A")
    
    # Main analysis charts with REAL data
    if not real_df.empty:
        show_real_analytics_charts(real_df)
    else:
        st.info("📊 Perform more detections to see detailed analytics charts")
    
    # REAL Performance Metrics
    st.markdown("---")
    st.subheader("🤖 REAL AI Performance")
    show_real_performance_metrics()
    
    # Export REAL data
    st.markdown("---")
    st.subheader("💾 Export REAL Data")
    show_real_data_export(real_df)

def process_real_detection_data():
    """Process real detection history into analytics DataFrame"""
    if not st.session_state.detection_history:
        return pd.DataFrame()
    
    data = []
    for detection_session in st.session_state.detection_history:
        timestamp = detection_session.get('timestamp', datetime.now())
        detections = detection_session.get('detections', [])
        model_used = detection_session.get('model', 'Unknown')
        processing_time = detection_session.get('processing_time', 0)
        
        # Count objects in this session
        object_counts = {}
        confidences = []
        
        for detection in detections:
            label = detection.get('label', 'unknown')
            confidence = detection.get('confidence', 0)
            
            object_counts[label] = object_counts.get(label, 0) + 1
            confidences.append(confidence)
        
        # Add row for each object type detected
        for obj, count in object_counts.items():
            data.append({
                'timestamp': timestamp,
                'date': timestamp.date() if isinstance(timestamp, datetime) else datetime.now().date(),
                'object': obj,
                'count': count,
                'confidence': np.mean([d.get('confidence', 0) for d in detections if d.get('label') == obj]) if any(d.get('label') == obj for d in detections) else 0,
                'model': model_used,
                'processing_time': processing_time,
                'total_objects': len(detections)
            })
    
    return pd.DataFrame(data) if data else pd.DataFrame()

def show_real_analytics_charts(real_df):
    """Display charts using REAL detection data"""
    
    col1, col2 = st.columns(2)
    
    with col1:
        # REAL Object distribution over time
        st.subheader("📊 REAL Detection Trends")
        
        if len(real_df) > 1:
            time_series_data = real_df.groupby(['date', 'object'])['count'].sum().reset_index()
            fig_trend = px.line(time_series_data, x='date', y='count', color='object',
                               title="REAL Object Detection Trends")
            st.plotly_chart(fig_trend, use_container_width=True)
        else:
            st.info("📈 Perform more detections over time to see trends")
    
    with col2:
        # REAL Current object distribution
        st.subheader("🎯 REAL Object Distribution")
        
        current_objects = real_df.groupby('object')['count'].sum().reset_index()
        
        if not current_objects.empty:
            fig_pie = px.pie(current_objects, values='count', names='object',
                            title="REAL Objects Detected")
            st.plotly_chart(fig_pie, use_container_width=True)
        else:
            st.info("📊 No object distribution data yet")
    
    # REAL Confidence analysis
    if 'confidence' in real_df.columns and not real_df['confidence'].isna().all():
        st.markdown("---")
        st.subheader("🎚️ REAL Confidence Analysis")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # REAL Confidence distribution by object
            fig_conf = px.box(real_df, x='object', y='confidence', 
                             title="REAL Confidence by Object Type")
            st.plotly_chart(fig_conf, use_container_width=True)
        
        with col2:
            # REAL Confidence over time
            daily_conf = real_df.groupby('date')['confidence'].mean().reset_index()
            fig_daily_conf = px.line(daily_conf, x='date', y='confidence',
                                    title="REAL Daily Average Confidence")
            st.plotly_chart(fig_daily_conf, use_container_width=True)

def show_real_performance_metrics():
    """Show REAL performance metrics from actual usage"""
    
    tab1, tab2, tab3 = st.tabs(["📈 Detection Patterns", "⚡ Performance", "🔍 Object Insights"])
    
    with tab1:
        st.subheader("REAL Detection Patterns")
        
        if st.session_state.detection_history:
            # Temporal analysis of real data
            detection_dates = [d.get('timestamp', datetime.now()) for d in st.session_state.detection_history]
            detection_counts = [len(d.get('detections', [])) for d in st.session_state.detection_history]
            
            if detection_dates:
                date_df = pd.DataFrame({
                    'date': [d.date() if isinstance(d, datetime) else datetime.now().date() for d in detection_dates],
                    'detections': detection_counts
                })
                
                daily_pattern = date_df.groupby('date')['detections'].sum().reset_index()
                
                fig_daily = px.bar(daily_pattern, x='date', y='detections',
                                  title="REAL Daily Detection Activity")
                st.plotly_chart(fig_daily, use_container_width=True)
        
        else:
            st.info("📅 Perform detections to see temporal patterns")
    
    with tab2:
        st.subheader("REAL AI Performance")
        
        if st.session_state.performance_metrics['processing_times']:
            col1, col2 = st.columns(2)
            
            with col1:
                # Processing time distribution
                times = st.session_state.performance_metrics['processing_times']
                fig_time = px.histogram(x=times, nbins=10,
                                      title="REAL Processing Time Distribution",
                                      labels={'x': 'Processing Time (seconds)'})
                st.plotly_chart(fig_time, use_container_width=True)
            
            with col2:
                # Model usage
                if st.session_state.performance_metrics['model_usage']:
                    model_data = []
                    for model, count in st.session_state.performance_metrics['model_usage'].items():
                        model_data.append({'Model': model, 'Usage Count': count})
                    
                    model_df = pd.DataFrame(model_data)
                    fig_model = px.pie(model_df, values='Usage Count', names='Model',
                                     title="REAL Model Usage")
                    st.plotly_chart(fig_model, use_container_width=True)
        else:
            st.info("⚡ Performance metrics will appear after more detections")
    
    with tab3:
        st.subheader("REAL Object Insights")
        
        if st.session_state.detection_history:
            # Object frequency analysis
            all_objects = []
            for session in st.session_state.detection_history:
                for detection in session.get('detections', []):
                    all_objects.append(detection.get('label', 'unknown'))
            
            if all_objects:
                from collections import Counter
                object_freq = Counter(all_objects)
                
                freq_df = pd.DataFrame({
                    'Object': list(object_freq.keys()),
                    'Frequency': list(object_freq.values())
                }).sort_values('Frequency', ascending=False)
                
                fig_freq = px.bar(freq_df.head(10), x='Object', y='Frequency',
                                 title="REAL Most Frequent Objects")
                st.plotly_chart(fig_freq, use_container_width=True)
                
                # Object relationships (co-occurrence)
                st.markdown("#### 🔗 Object Co-occurrence")
                st.info("Object relationship analysis will appear as you detect multiple objects together")
        else:
            st.info("🔍 Object insights will appear after detections")

def show_real_data_export(real_df):
    """Export REAL detection data"""
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("### 📊 Export REAL Reports")
        
        if st.button("📄 Generate Real Report", type="primary"):
            if not real_df.empty:
                report_data = generate_real_report(real_df)
                st.success("✅ Real report generated!")
                
                # Show report summary
                with st.expander("📋 View Report Summary"):
                    st.json(report_data, expanded=False)
            else:
                st.warning("No real data to report yet")
    
    with col2:
        st.markdown("### 💾 Export Data")
        
        if not real_df.empty:
            # CSV Export
            csv_data = real_df.to_csv(index=False)
            st.download_button(
                label="📥 Download CSV",
                data=csv_data,
                file_name=f"real_detection_data_{datetime.now().strftime('%Y%m%d')}.csv",
                mime="text/csv"
            )
            
            # JSON Export
            json_data = real_df.to_json(orient='records', indent=2)
            st.download_button(
                label="📥 Download JSON",
                data=json_data,
                file_name=f"real_detection_data_{datetime.now().strftime('%Y%m%d')}.json",
                mime="application/json"
            )
        else:
            st.info("Perform detections to export data")
    
    with col3:
        st.markdown("### 🔔 Real-time Monitoring")
        
        # Real monitoring based on actual performance
        current_avg_confidence = np.mean(st.session_state.performance_metrics['confidence_history']) if st.session_state.performance_metrics['confidence_history'] else 0
        
        confidence_threshold = st.slider("Confidence Alert", 0.1, 1.0, 0.7)
        
        if current_avg_confidence > 0 and current_avg_confidence < confidence_threshold:
            st.error(f"⚠️ Low confidence alert: {current_avg_confidence:.1%}")
        else:
            st.success(f"✅ Confidence: {current_avg_confidence:.1%}" if current_avg_confidence > 0 else "✅ System Ready")
        
        # System status based on real usage
        st.markdown("#### 🖥️ Real System Status")
        status_col1, status_col2 = st.columns(2)
        
        with status_col1:
            st.metric("Sessions", len(st.session_state.detection_history))
            st.metric("Active Model", "YOLOv8" if st.session_state.detection_history else "None")
        
        with status_col2:
            success_rate = calculate_success_rate()
            st.metric("Success Rate", f"{success_rate:.1%}")
            st.metric("Data Points", st.session_state.performance_metrics['total_detections'])

def generate_real_report(real_df):
    """Generate a report from REAL data"""
    report = {
        'report_generated': datetime.now().isoformat(),
        'analysis_period': {
            'start_date': real_df['date'].min().isoformat() if not real_df.empty else 'N/A',
            'end_date': real_df['date'].max().isoformat() if not real_df.empty else 'N/A'
        },
        'summary_statistics': {
            'total_detection_sessions': len(st.session_state.detection_history),
            'total_objects_detected': st.session_state.performance_metrics['total_detections'],
            'unique_objects_found': len(st.session_state.performance_metrics['unique_objects']),
            'average_confidence': np.mean(st.session_state.performance_metrics['confidence_history']) if st.session_state.performance_metrics['confidence_history'] else 0,
            'average_processing_time': np.mean(st.session_state.performance_metrics['processing_times']) if st.session_state.performance_metrics['processing_times'] else 0
        },
        'top_objects': real_df.groupby('object')['count'].sum().nlargest(5).to_dict() if not real_df.empty else {},
        'model_usage': st.session_state.performance_metrics['model_usage']
    }
    return report

def calculate_success_rate():
    """Calculate success rate based on detection history"""
    if not st.session_state.detection_history:
        return 0.0
    
    successful_sessions = 0
    for session in st.session_state.detection_history:
        if session.get('detections') and len(session['detections']) > 0:
            successful_sessions += 1
    
    return successful_sessions / len(st.session_state.detection_history)

def show_sample_analytics_structure():
    """Show sample structure without mock data - just educational"""
    st.info("""
    **Once you perform real detections, you'll see:**
    
    - **Real object counts** from your actual images
    - **Actual confidence scores** from YOLO AI
    - **Real processing times** from your hardware
    - **Genuine detection patterns** from your usage
    - **True performance metrics** from your AI model
    """)
    
    # Educational example without fake data
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### 📈 Example: Object Distribution")
        st.image("https://via.placeholder.com/400x200/4CAF50/FFFFFF?text=Your+Real+Objects+Will+Appear+Here", 
                caption="Your actual detected objects will be shown here")
    
    with col2:
        st.markdown("#### ⚡ Example: Performance Metrics")
        st.image("https://via.placeholder.com/400x200/2196F3/FFFFFF?text=Your+Real+Performance+Data", 
                caption="Your actual processing times and confidence scores")

# Function to update detection history (call this from your detection pages)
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

if __name__ == "__main__":
    show_analysis_dashboard()