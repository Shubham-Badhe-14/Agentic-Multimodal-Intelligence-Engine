
import streamlit as st
import sys
import os
import json
from PIL import Image
import cv2
import numpy as np

# Add parent dir to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from pipeline.orchestrator import Orchestrator

st.set_page_config(
    page_title="Agentic Multimodal Intelligence",
    page_icon="🚁",
    layout="wide"
)

# Custom CSS for polished look
st.markdown("""
<style>
    .reportview-container {
        background: #0e1117;
    }
    .main .block-container {
        padding-top: 2rem;
    }
    h1 {
        color: #00e5ff !important;
    }
    h2 {
        color: #b388ff !important;
    }
    .stAlert {
        background-color: #1e1e1e;
        border: 1px solid #333;
    }
    .metric-card {
        background-color: #262730;
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)

def main():
    st.title("🚁 Agentic Multimodal Intelligence Engine")
    st.markdown("### Zero-Cost Local-First Aerial/Outdoor Intelligence")

    # Sidebar
    st.sidebar.header("System Status")
    st.sidebar.success("Agents Loaded")
    
    debug_mode = st.sidebar.checkbox("Show Debug Logs", value=False)
    
    # Initialize Orchestrator
    if 'orchestrator' not in st.session_state:
        try:
            st.session_state.orchestrator = Orchestrator()
            st.sidebar.info("Orchestrator Initialized")
        except Exception as e:
            st.error(f"Failed to initialize system: {e}")
            return

    # Image Upload
    uploaded_file = st.file_uploader("Upload Aerial/Outdoor Image", type=['jpg', 'jpeg', 'png'])
    
    # Sample Selector
    # st.sidebar.subheader("Or Use Sample")
    # sample_selected = st.sidebar.selectbox("Samples", ["None", "construction.jpg", "rooftop.jpg"])
    
    image_path = None
    
    if uploaded_file is not None:
        # Save temp image
        os.makedirs("temp", exist_ok=True)
        image_path = os.path.join("temp", uploaded_file.name)
        with open(image_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        
        st.image(image_path, caption="Input Image", use_column_width=True)
        
        if st.button("Analyze Scene", type="primary"):
            run_analysis(image_path, debug_mode)

def run_analysis(image_path, debug_mode):
    # Containers for progressive updates
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    # Tabs for organized output
    tab_vision, tab_scene, tab_rag, tab_risk, tab_decision = st.tabs([
        "👁 Vision", "🧾 Scene", "📚 Knowledge", "⚠️ Risk", "📋 Decision"
    ])
    
    orchestrator = st.session_state.orchestrator
    
    # Stream generator
    pipeline = orchestrator.run_pipeline(image_path)
    
    for update in pipeline:
        if "error" in update:
            st.error(update["error"])
            break
            
        step = update.get("step")
        if "status" in update:
            status_text.text(update["status"])
        
        # --- VISION UPDATE ---
        if step == "vision_complete":
            progress_bar.progress(20)
            data = update["data"]
            with tab_vision:
                st.subheader("Object Detections")
                col1, col2 = st.columns(2)
                with col1:
                    st.image(data["annotated_path"], caption="YOLOv8 Detections")
                with col2:
                    st.metric("Object Count", data["detection_count"])
                    st.dataframe([
                        {"Label": d['label'], "Conf": d['confidence']} 
                        for d in data['detections']
                    ])
                    # Show crops if useful, maybe in expander
                    with st.expander("View Crops"):
                        cols = st.columns(4)
                        for idx, det in enumerate(data['detections']):
                            cols[idx % 4].image(det['crop_path'])

        # --- SCENE UPDATE ---
        if step == "scene_complete":
            progress_bar.progress(40)
            data = update["data"]
            with tab_scene:
                st.subheader("Gemini Vision Analysis")
                st.info(f"**Type**: {data.get('scene_type')}")
                st.markdown(f"**Context**: {data.get('environment_context')}")
                st.markdown(f"**Observations**: {data.get('key_observations')}")

        # --- RETRIEVAL UPDATE ---
        if step == "retrieval_complete":
            progress_bar.progress(60)
            data = update["data"]
            with tab_rag:
                st.subheader("Retrieved Domain Rules")
                if not data:
                    st.warning("No specific rules retrieved.")
                for item in data:
                    with st.container():
                        st.markdown(f"**[{item['category']}]** (Risk: {item['risk_level']})")
                        st.code(item['rule'])

        # --- RISK UPDATE ---
        if step == "risk_complete":
            progress_bar.progress(80)
            data = update["data"]
            with tab_risk:
                st.subheader("Risk & Anomaly Assessment")
                st.metric("Safety Score", f"{data.get('safety_score', 0)}/100")
                st.write(f"**Level:** {data.get('safety_level', 'Evaluating...')}")
                
                col_r, col_a = st.columns(2)
                with col_r:
                    st.markdown("#### Hazards")
                    for risk in data.get("risks", []):
                        st.error(f"**{risk['hazard']}** ({risk['severity']})\n\n{risk['description']}")
                
                with col_a:
                    st.markdown("#### Anomalies")
                    for anomaly in data.get("anomalies", []):
                        st.warning(anomaly)

        # --- DECISION UPDATE ---
        if step == "complete":
            progress_bar.progress(100)
            status_text.text("Analysis Complete.")
            data = update["data"]
            with tab_decision:
                st.subheader("Final Decision Report")
                
                # Big Action Badge
                action = data['decision']
                color = "green" if action == "PROCEED" else "orange" if action == "CAUTION" else "red"
                st.markdown(f"<h1 style='text-align: center; color: {color};'>{action}</h1>", unsafe_allow_html=True)
                
                st.markdown("### Recommendation")
                st.success(data['recommendation'])
                
                with st.expander("Full Decision Report Log"):
                    st.text(data['human_readable_report'])
                
                st.download_button(
                    "Download JSON Report",
                    data=json.dumps(data, indent=2),
                    file_name="decision_report.json",
                    mime="application/json"
                )
            
            if debug_mode and "log" in update:
                st.sidebar.json(update["log"])

if __name__ == "__main__":
    main()
