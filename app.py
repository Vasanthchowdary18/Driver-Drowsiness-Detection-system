import streamlit as st
import cv2
import numpy as np
import time
import os
import pygame
import pandas as pd
import random
from datetime import datetime
import matplotlib.pyplot as plt

# Local Imports
from drowsiness_detection import calculate_ear, calculate_mar, get_head_pose
import mediapipe as mp
from hardware_interface import HardwareInterface
from firebase_manager import FirebaseManager
from edge_detection import SmartCityEdgeSystem

# App Config
st.set_page_config(page_title="Driver Dashboard 2026", layout="wide", initial_sidebar_state="expanded")

# Load Custom CSS
def load_css(file_name):
    with open(file_name) as f:
        st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)

if os.path.exists('assets/style.css'):
    load_css('assets/style.css')
else:
    st.warning("Custom CSS not found. Using default styles.")

# Initialize Session States
if 'alarm_sound' not in st.session_state:
    try:
        pygame.mixer.init()
        st.session_state.alarm_sound = pygame.mixer.Sound('alarm.wav')
    except:
        st.session_state.alarm_sound = None

if 'firebase' not in st.session_state:
    st.session_state.firebase = FirebaseManager()

if 'score' not in st.session_state:
    st.session_state.score = 0
if 'yawn_count' not in st.session_state:
    st.session_state.yawn_count = 0

# Header Section
st.markdown("<h1>🚗 Driver Intelligence Dashboard <span style='font-size: 0.5em; color: gray;'>v2026.1</span></h1>", unsafe_allow_html=True)

# Sidebar
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/2555/2555013.png", width=100)
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Live Monitor", "Analytics", "Smart City Sim", "Settings"])

st.sidebar.divider()
st.sidebar.subheader("Sensitivity Settings")
yawn_thr = st.sidebar.slider("Yawning Sensitivity (MAR)", 0.3, 0.8, 0.5)
ear_thr = st.sidebar.slider("Eye Sensitivity (EAR)", 0.1, 0.3, 0.18)
pitch_thr = st.sidebar.slider("Head Pose Sensitivity (Pitch)", 10, 40, 25, help="Degrees of head tilt before triggering")

st.sidebar.divider()
st.sidebar.subheader("Audio Controls")
mute_alarm = st.sidebar.toggle("🔇 Mute AI Alarm", False)

st.sidebar.divider()
st.sidebar.subheader("Demo Scenarios")
demo_mode = st.sidebar.toggle("🚀 Enable AI Simulation", False)
if demo_mode:
    scenario = st.sidebar.selectbox("Select Scenario", ["Active Driver", "Drowsy Driver", "Yawning Driver"])
else:
    scenario = "Live"

st.sidebar.divider()
st.sidebar.subheader("Quick Actions")
if st.sidebar.button("⚙️ Reset Session"):
    st.session_state.score = 0
    st.session_state.yawn_count = 0
    st.rerun()

# Logic for dynamic port and hardware
port = st.sidebar.text_input("Hardware Port", "COM3")
use_hw = st.sidebar.toggle("Enable Car Interface", False)
if 'hardware' in st.session_state and st.session_state.hardware.port != (port if use_hw else None):
    st.session_state.hardware.close()
    del st.session_state.hardware
if 'hardware' not in st.session_state:
    st.session_state.hardware = HardwareInterface(port if use_hw else None)

if page == "Live Monitor":
    col_main, col_stats = st.columns([3, 1])

    with col_main:
        st.subheader("Neural Vision Feed")
        stream_placeholder = st.empty()
        status_placeholder = st.empty()

    with col_stats:
        st.write("### Telemetry")
        m_score = st.empty()
        m_ear = st.empty()
        m_mar = st.empty()
        m_pitch = st.empty()
        st.divider()
        if st.session_state.firebase.db:
            st.success("☁️ Firebase: Connected")
        else:
            st.info("☁️ Firebase: Local Mode")

    if not demo_mode and not st.toggle('Start local camera'):
        status_placeholder.info('Start the camera to begin monitoring.')
    elif not demo_mode:
        # Real-time processing
        cap = cv2.VideoCapture(0)
        face_mesh = mp.solutions.face_mesh.FaceMesh(refine_landmarks=True)

        previous_frame = None
        last_sync = 0
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    status_placeholder.warning("Camera unavailable. Check camera access or enable simulation.")
                    break

                frame = cv2.flip(frame, 1)
                h_img, w_img = frame.shape[:2]
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = face_mesh.process(rgb_frame)

                alert_level = "NORMAL"
                avg_ear, mar, pitch = 0.3, 0.1, 0.0
                triggered = False

                if not results.multi_face_landmarks:
                    previous_frame = None
                    status_placeholder.warning("Face unavailable. Monitoring paused.")
                    stream_placeholder.image(frame, channels="BGR")
                    for metric in (m_ear, m_mar, m_pitch):
                        metric.empty()
                    continue
                landmarks = results.multi_face_landmarks[0].landmark
                avg_ear = (calculate_ear([33, 160, 158, 133, 153, 144], landmarks, w_img, h_img) +
                           calculate_ear([362, 385, 387, 263, 373, 380], landmarks, w_img, h_img)) / 2.0
                mar = calculate_mar([61, 13, 291, 14], landmarks, w_img, h_img)
                pitch, yaw = get_head_pose(landmarks, w_img, h_img)

                if not np.isfinite([avg_ear, mar, pitch]).all():
                    previous_frame = None
                    status_placeholder.warning("Landmarks unavailable. Monitoring paused.")
                    continue
                now = time.monotonic()
                elapsed = 0 if previous_frame is None else min(now - previous_frame, 0.25)
                previous_frame = now
                # Score changes per second of observed tracking.
                trigger_text = ""
                if avg_ear < ear_thr:
                    st.session_state.score += 18 * elapsed
                    trigger_text = "EYES CLOSED"
                    triggered = True
                if pitch > pitch_thr:
                    st.session_state.score += 18 * elapsed
                    trigger_text = "HEAD DOWN"
                    triggered = True
                if mar > yawn_thr:
                    st.session_state.score += 6 * elapsed
                    trigger_text = "YAWNING"
                    triggered = True

                # Visual Feedback on Frame
                if trigger_text:
                    cv2.putText(frame, f"TRIGGER: {trigger_text}", (30, 50), cv2.FONT_HERSHEY_DUPLEX, 1, (0, 0, 255), 2)

                if mar > yawn_thr:
                    cv2.putText(frame, "!!! YAWNING !!!", (30, 100), cv2.FONT_HERSHEY_DUPLEX, 1.2, (0, 255, 255), 3)

                # Global Score Recovery (if no triggers active)
                if not triggered:
                    st.session_state.score -= 12 * elapsed

                # Safety Caps
                if st.session_state.score < 0: st.session_state.score = 0
                if st.session_state.score > 100: st.session_state.score = 100

                # Alert Levels (Tuned for 2026 Stability)
                if st.session_state.score > 40: alert_level = "CRITICAL"
                elif st.session_state.score > 25: alert_level = "MODERATE"
                elif st.session_state.score > 10: alert_level = "MILD"

                status_placeholder.write(f"Alert level: {alert_level}")
                # Hardware & Sound Trigger
                if alert_level in ["MODERATE", "CRITICAL"]:
                    st.session_state.hardware.trigger_alarm(True)
                    if not mute_alarm and st.session_state.alarm_sound and not pygame.mixer.get_busy():
                        st.session_state.alarm_sound.play()

                    # Throttled Firebase Sync (Every 10 seconds)
                    if time.time() - last_sync > 10:
                        st.session_state.firebase.log_event(avg_ear, mar, st.session_state.score, alert_level)
                        last_sync = time.time()
                else:
                    st.session_state.hardware.trigger_alarm(False)

                # Update Feed (Stability Wrap)
                try:
                    stream_placeholder.image(frame, channels="BGR", width="stretch")
                except Exception as e:
                    # Silently catch MediaFileStorageError to prevent dashboard crash
                    pass

                # Update Metric Placeholders
                m_score.metric("Fatigue Score", round(st.session_state.score), delta="Increasing" if st.session_state.score > 10 else "Stable")
                m_ear.metric("Eyes (EAR)", f"{avg_ear:.2f}")
                m_mar.metric("Mouth (MAR)", f"{mar:.2f}")
                m_pitch.metric("Head Pitch", f"{pitch:.1f}°")

                time.sleep(0.01)

        finally:
            face_mesh.close()
            cap.release()
            st.session_state.hardware.trigger_alarm(False)
    else:
        # Simulation Logic
        st.info(f"System Running in Simulation Mode: {scenario}")
        if scenario == "Drowsy Driver":
            img_path = "assets/demo/drowsy.png"
            avg_ear, mar, pitch, demo_score = 0.12, 0.2, 18.5, 45
            alert_level = "CRITICAL"
        elif scenario == "Yawning Driver":
            img_path = "assets/demo/yawning.png"
            avg_ear, mar, pitch, demo_score = 0.28, 0.72, 2.0, 12
            alert_level = "MILD"
        else: # Active
            img_path = "https://images.unsplash.com/photo-1449965408869-eaa3f722e40d?q=80&w=1000&auto=format&fit=crop"
            avg_ear, mar, pitch, demo_score = 0.32, 0.15, -2.5, 0
            alert_level = "NORMAL"

        try:
            stream_placeholder.image(img_path, width="stretch")
        except Exception:
            pass

        # Update Metric Placeholders in Simulation
        m_score.metric("Fatigue Score", demo_score)
        m_ear.metric("Eyes (EAR)", f"{avg_ear:.2f}")
        m_mar.metric("Mouth (MAR)", f"{mar:.2f}")
        m_pitch.metric("Head Pitch", f"{pitch:.1f}°")

        if alert_level == "CRITICAL":
            status_placeholder.error("Critical drowsiness alert (simulation)")
            if not mute_alarm and st.session_state.alarm_sound and not pygame.mixer.get_busy():
                st.session_state.alarm_sound.play()
        elif alert_level == "MILD":
            st.warning("⚠️ MILD DROWSINESS (YAWN)")

elif page == "Analytics":
    st.subheader("Simulated Fatigue Trends")
    # Simulation of historical data
    data = {
        'Time': pd.date_range(start='1/1/2026', periods=20, freq='h'),
        'Score': [random.randint(0, 30) for _ in range(20)]
    }
    df = pd.DataFrame(data)
    st.line_chart(df.set_index('Time'))

    col1, col2 = st.columns(2)
    with col1:
        st.write("### Alert Distribution")
        labels = ['Normal', 'Mild', 'Moderate', 'Critical']
        sizes = [70, 15, 10, 5]
        fig, ax = plt.subplots()
        ax.pie(sizes, labels=labels, autopct='%1.1f%%', colors=['#00ff87', '#00d2ff', '#ffb900', '#ff4b2b'])
        ax.set_facecolor('none')
        st.pyplot(fig)

elif page == "Smart City Sim":
    st.subheader("🏙️ Smart City V2I Edge Network")
    st.caption("Simulated Local Edge Nodes (LEN/CCTV) and a Major Edge Node (MEN) relay drowsiness alerts to a central Police Office, mirroring how a real fleet/V2I deployment would escalate an in-vehicle alert to city infrastructure.")

    if 'edge_system' not in st.session_state:
        st.session_state.edge_system = SmartCityEdgeSystem()
    if 'edge_vehicles' not in st.session_state:
        st.session_state.edge_vehicles = [
            {"id": "Car_1", "x": random.randint(5, 95), "y": random.randint(5, 95), "fatigue": 0.2}
            for _ in range(5)
        ]

    col_ctrl, col_view = st.columns([1, 3])

    with col_ctrl:
        st.write("#### Controls")
        if st.button("🔄 Step Simulation"):
            for v in st.session_state.edge_vehicles:
                prev = np.array([v["x"], v["y"]])
                v["x"] = min(max(v["x"] + random.randint(-8, 8), 0), 100)
                v["y"] = min(max(v["y"] + random.randint(-8, 8), 0), 100)
                # Fatigue drifts, occasionally spikes to trigger an alert
                v["fatigue"] = min(max(v["fatigue"] + random.uniform(-0.1, 0.25), 0.0), 1.0)
                v["trajectory"] = [prev, np.array([v["x"], v["y"]])]
        if st.button("➕ Add Vehicle"):
            st.session_state.edge_vehicles.append(
                {"id": f"Car_{len(st.session_state.edge_vehicles)+1}",
                 "x": random.randint(5, 95), "y": random.randint(5, 95), "fatigue": 0.2}
            )
        if st.button("🧹 Reset Fleet"):
            st.session_state.edge_vehicles = [
                {"id": "Car_1", "x": random.randint(5, 95), "y": random.randint(5, 95), "fatigue": 0.2}
                for _ in range(5)
            ]

    result = st.session_state.edge_system.update_simulation(st.session_state.edge_vehicles)

    with col_view:
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.set_facecolor('none')
        fig.patch.set_alpha(0.0)

        for node in result["lens"]:
            marker = '^' if node["id"].startswith("MEN") else 's'
            color = '#00d2ff' if node["status"] == "IDLE" else '#ffb900'
            ax.scatter(node["x"], node["y"], marker=marker, s=180, c=color, edgecolors='white', zorder=3)
            ax.annotate(node["id"], (node["x"], node["y"]), textcoords="offset points", xytext=(0, 10), fontsize=8, color='white')

        police = st.session_state.edge_system.police_office
        ax.scatter(police[0], police[1], marker='*', s=300, c='#ff4b2b', edgecolors='white', zorder=3)
        ax.annotate("POLICE", (police[0], police[1]), textcoords="offset points", xytext=(0, 10), fontsize=8, color='white')

        for v in result["vehicles"]:
            color = '#ff4b2b' if v["status"] == "DROWSY" else '#00ff87'
            ax.scatter(v["x"], v["y"], marker='o', s=120, c=color, edgecolors='white', zorder=4)
            ax.annotate(v["id"], (v["x"], v["y"]), textcoords="offset points", xytext=(0, -12), fontsize=8, color='white')

        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color('#444')
        st.pyplot(fig)

    st.write("#### Alerts Escalated to Police Office")
    if result["alerts"]:
        st.dataframe(pd.DataFrame(result["alerts"]), width="stretch")
    else:
        st.success("No drowsy vehicles detected this step. Fleet nominal.")

elif page == "Settings":
    st.subheader("System Configuration")
    st.write(f"Eye threshold: {ear_thr:.2f} | Mouth threshold: {yawn_thr:.2f} | Pitch threshold: {pitch_thr} degrees")
    st.caption("Adjust these values in the sidebar.")
    st.write("Cloud logging connected" if st.session_state.firebase.db else "Local logging mode")

st.markdown("---")
st.markdown("<center><small>Powered by Antigravity Driver Intelligence Engine © 2026</small></center>", unsafe_allow_html=True)
