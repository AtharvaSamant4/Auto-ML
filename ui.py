import streamlit as st
import time
import requests
import pandas as pd
import json

BASE_URL = "http://localhost:8000/api"

st.set_page_config(page_title="AutoML Studio", page_icon="⚙️", layout="wide")
st.title("⚙️ AutoML Studio")
st.markdown("Easily upload data, train powerful Parallel ML Pipelines, and predict with top-performing models perfectly abstracted away.")

tab1, tab2, tab3 = st.tabs(["🚀 Train Model", "📊 Job Status & Leaderboard", "🔮 Predict"])

# --- TAB 1: UPLOAD AND TRAIN ---
with tab1:
    st.header("1. Upload Dataset")
    uploaded_file = st.file_uploader("Upload CSV Dataset", type="csv")
    
    if uploaded_file is not None:
        if st.button("Upload to Server"):
            with st.spinner("Uploading..."):
                files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "text/csv")}
                resp = requests.post(f"{BASE_URL}/upload", files=files)
                if resp.status_code == 200:
                    st.session_state.dataset_id = resp.json()["dataset_id"]
                    st.success(f"Uploaded securely: {st.session_state.dataset_id}")
                else:
                    st.error(f"Error: {resp.text}")
                    
        if "dataset_id" in st.session_state:
            st.divider()
            st.header("2. Train Automation")
            try:
                # Read columns quickly for user
                df = pd.read_csv(uploaded_file)
                columns = df.columns.tolist()
                
                target_col = st.selectbox("Select Target Predictor Column", columns)
                n_trials = st.slider("Optimization Trials", 5, 100, 20)
                
                if st.button("Start AutoML Pipeline"):
                    payload = {
                        "dataset_id": st.session_state.dataset_id,
                        "target_column": target_col,
                        "n_trials": n_trials
                    }
                    resp = requests.post(f"{BASE_URL}/train", json=payload)
                    if resp.status_code == 200:
                        job_id = resp.json()["job_id"]
                        st.session_state.job_id = job_id
                        st.success(f"Job Initialized Async! ID: {job_id}")
                        st.info("Check the 'Job Status' tab for completion.")
                    else:
                        st.error(f"Validation Error: {resp.text}")
            except Exception as e:
                st.error("Invalid CSV dataset formatting detected.")

# --- TAB 2: JOB STATUS ---
with tab2:
    st.header("Job Control Center")
    manual_job_id = st.text_input("Look up existing Job ID", value=st.session_state.get("job_id", ""))
    
    if manual_job_id:
        if st.button("Refresh Status"):
            st.session_state.job_id = manual_job_id
            
        resp = requests.get(f"{BASE_URL}/job/{manual_job_id}")
        if resp.status_code == 200:
            job_data = resp.json()
            status = job_data.get("status")
            
            st.write(f"**Status:** `{status.upper()}`")
            
            if status == "running":
                st.warning("Training is currently processing on the backend...")
                with st.spinner("Polling..."):
                    time.sleep(2)
                    st.rerun()
            elif status == "failed":
                st.error(f"Job Failed! Error: {job_data.get('error')}")
            elif status == "completed":
                st.success(f"Optimization Finished! Best Pipeline Metric: {job_data.get('best_score'):.4f}")
                st.write(f"**Primary Model ID Generated:** `{job_data.get('model_id')}`")
                
                # Render leaderboard
                leaderboard = job_data.get("leaderboard", [])
                if leaderboard:
                    st.subheader("Leaderboard 🏆")
                    ldf = pd.DataFrame(leaderboard).sort_values("score", ascending=False)
                    st.dataframe(ldf, use_container_width=True)
                    
        else:
            st.error("Job Not Found. Check your ID.")

# --- TAB 3: PREDICTIONS ---
with tab3:
    st.header("Make Predictions")
    st.info("Uses your deployed Pipeline (which handles missing data and encodings completely autonomously).")
    
    pred_model_id = st.text_input("Enter Model ID")
    pred_method = st.radio("Prediction Input Type", ["JSON Payload", "CSV Upload"])
    
    if pred_method == "JSON Payload":
        sample_json = '[{"Feature1": 2.5, "Feature2": "A"}]'
        json_input = st.text_area("Input JSON List of Maps", value=sample_json)
        
        if st.button("Predict via JSON"):
            try:
                data = json.loads(json_input)
                payload = {"model_id": pred_model_id, "data": data}
                resp = requests.post(f"{BASE_URL}/predict", json=payload)
                if resp.status_code == 200:
                    st.success("Predictions Generated:")
                    st.json(resp.json())
                else:
                    st.error(resp.text)
            except json.JSONDecodeError:
                st.error("Invalid JSON formatted text.")
                
    elif pred_method == "CSV Upload":
        infer_file = st.file_uploader("Upload Inference Dataset (CSV layout matching Train Data)", type="csv", key="infer_file")
        if st.button("Predict via CSV") and infer_file is not None:
            files = {"file": (infer_file.name, infer_file.getvalue(), "text/csv")}
            data = {"model_id": pred_model_id}
            
            resp = requests.post(f"{BASE_URL}/predict", files=files, data=data)
            if resp.status_code == 200:
                st.success("Batch Inference Success:")
                st.json(resp.json())
            else:
                st.error(resp.text)
