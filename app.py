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
import generate_sound

# Local Imports
from drowsiness_detection import calculate_ear, calculate_mar, mp_face_mesh, get_head_pose
from model import create_hybrid_model
from hardware_interface import HardwareInterface
from firebase_manager import FirebaseManager

# Alert threshold constants
SCORE_CRITICAL = 40
SCORE_MODERATE = 25
SCORE_MILD = 10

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
        if not os.path.exists('alarm.wav'):
            generate_sound.generate_alarm()
        pygame.mixer.init()
        st.session_state.alarm_sound = pygame.mixer.Sound('alarm.wav')
    except Exception:
        st.session_state.alarm_sound = None

if 'firebase' not in st.session_state:
    st.session_state.firebase = FirebaseManager()

if 'score' not in st.session_state:
    st.session_state.score = 0
if 'yawn_count' not in st.session_state:
    st.session_state.yawn_count = 0
if 'running' not in st.session_state:
    st.session_state.running = False
if 'cap' not in st.session_state:
    st.session_state.cap = None
if 'face_mesh' not in st.session_state:
    st.session_state.face_mesh = None
if 'last_sync' not in st.session_state:
    st.session_state.last_sync = 0

# Header Section
st.markdown("<h1>🚗 Driver Intelligence Dashboard <span style='font-size: 0.5em; color: gray;'>v2026.1</span></h1>", unsafe_allow_html=True)

# Sidebar
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/2555/2555013.png", width=100)
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Live Monitor", "Analytics", "Settings"])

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

    if not demo_mode:
        # Start / Stop controls
        col_start, col_stop = st.columns(2)
        with col_start:
            if st.button("▶️ Start System", key="start", disabled=st.session_state.running):
                cap = cv2.VideoCapture(0)
                if not cap.isOpened():
                    st.error("Camera not found. Please check your camera connection.")
                    st.stop()
                st.session_state.cap = cap
                st.session_state.face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True)
                st.session_state.running = True
                st.rerun()

        with col_stop:
            if st.button("🛑 Terminate System", key="stop", disabled=not st.session_state.running):
                if st.session_state.cap:
                    st.session_state.cap.release()
                    st.session_state.cap = None
                if st.session_state.face_mesh:
                    st.session_state.face_mesh.close()
                    st.session_state.face_mesh = None
                st.session_state.running = False
                st.rerun()

        # Single-frame processing — reruns itself while running
        if st.session_state.running and st.session_state.cap:
            ret, frame = st.session_state.cap.read()
            if not ret:
                st.session_state.cap.release()
                st.session_state.cap = None
                st.session_state.running = False
                st.rerun()

            frame = cv2.flip(frame, 1)
            h_img, w_img = frame.shape[:2]
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = st.session_state.face_mesh.process(rgb_frame)

            alert_level = "NORMAL"
            avg_ear, mar, pitch = 0.3, 0.1, 0.0
            triggered = False

            if results.multi_face_landmarks:
                for face_landmarks in results.multi_face_landmarks:
                    landmarks = face_landmarks.landmark
                    avg_ear = (calculate_ear([33, 160, 158, 133, 153, 144], landmarks) +
                               calculate_ear([362, 385, 387, 263, 373, 380], landmarks)) / 2.0
                    mar = calculate_mar([61, 13, 291, 14], landmarks)
                    pitch, yaw = get_head_pose(landmarks, w_img, h_img)

                    # Score Logic
                    trigger_text = ""
                    if avg_ear < ear_thr:
                        st.session_state.score += 3
                        trigger_text = "EYES CLOSED"
                        triggered = True
                    if pitch > pitch_thr:
                        st.session_state.score += 3
                        trigger_text = "HEAD DOWN"
                        triggered = True
                    if mar > yawn_thr:
                        st.session_state.score += 1
                        trigger_text = "YAWNING"
                        triggered = True

                    # Visual Feedback on Frame
                    if trigger_text:
                        cv2.putText(frame, f"TRIGGER: {trigger_text}", (30, 50), cv2.FONT_HERSHEY_DUPLEX, 1, (0, 0, 255), 2)

                    if mar > yawn_thr:
                        cv2.putText(frame, "!!! YAWNING !!!", (30, 100), cv2.FONT_HERSHEY_DUPLEX, 1.2, (0, 255, 255), 3)

            # Global Score Recovery (if no triggers active)
            if not triggered:
                st.session_state.score -= 2

            # Safety Caps
            if st.session_state.score < 0: st.session_state.score = 0
            if st.session_state.score > 100: st.session_state.score = 100

            # Alert Levels
            if st.session_state.score > SCORE_CRITICAL: alert_level = "CRITICAL"
            elif st.session_state.score > SCORE_MODERATE: alert_level = "MODERATE"
            elif st.session_state.score > SCORE_MILD: alert_level = "MILD"

            # Hardware & Sound Trigger
            if alert_level in ["MODERATE", "CRITICAL"]:
                st.session_state.hardware.trigger_alarm(True)
                if not mute_alarm and st.session_state.alarm_sound and not pygame.mixer.get_busy():
                    st.session_state.alarm_sound.play()

                # Throttled Firebase Sync (Every 10 seconds)
                if time.time() - st.session_state.last_sync > 10:
                    st.session_state.firebase.log_event(avg_ear, mar, st.session_state.score, alert_level)
                    st.session_state.last_sync = time.time()
            else:
                st.session_state.hardware.trigger_alarm(False)

            # Update Feed
            try:
                stream_placeholder.image(frame, channels="BGR", use_container_width=True)
            except Exception as e:
                print(f"[stream] {e}")

            # Update Metric Placeholders
            m_score.metric("Fatigue Score", st.session_state.score, delta="Increasing" if st.session_state.score > 10 else "Stable")
            m_ear.metric("Eyes (EAR)", f"{avg_ear:.2f}")
            m_mar.metric("Mouth (MAR)", f"{mar:.2f}")
            m_pitch.metric("Head Pitch", f"{pitch:.1f}°")

            time.sleep(0.01)
            st.rerun()

    else:
        # Simulation Logic
        st.info(f"System Running in Simulation Mode: {scenario}")
        if scenario == "Drowsy Driver":
            img_path = "assets/demo/drowsy.png"
            avg_ear, mar, pitch, st.session_state.score = 0.12, 0.2, 18.5, 32
            alert_level = "CRITICAL"
        elif scenario == "Yawning Driver":
            img_path = "assets/demo/yawning.png"
            avg_ear, mar, pitch, st.session_state.score = 0.28, 0.72, 2.0, 12
            alert_level = "MILD"
        else: # Active
            img_path = "https://images.unsplash.com/photo-1449965408869-eaa3f722e40d?q=80&w=1000&auto=format&fit=crop"
            avg_ear, mar, pitch, st.session_state.score = 0.32, 0.15, -2.5, 0
            alert_level = "NORMAL"

        try:
            stream_placeholder.image(img_path, use_container_width=True)
        except Exception:
            pass

        # Update Metric Placeholders in Simulation
        m_score.metric("Fatigue Score", st.session_state.score)
        m_ear.metric("Eyes (EAR)", f"{avg_ear:.2f}")
        m_mar.metric("Mouth (MAR)", f"{mar:.2f}")
        m_pitch.metric("Head Pitch", f"{pitch:.1f}°")

        if alert_level == "CRITICAL":
            if st.session_state.alarm_sound and not pygame.mixer.get_busy():
                st.session_state.alarm_sound.play()
        elif alert_level == "MILD":
            st.warning("⚠️ MILD DROWSINESS (YAWN)")

elif page == "Analytics":
    st.subheader("Historical Fatigue Trends")
    # Simulation of historical data
    data = {
        'Time': pd.date_range(start='1/1/2026', periods=20, freq='H'),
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

elif page == "Settings":
    st.subheader("System Configuration")
    st.slider("EAR Threshold", 0.1, 0.3, 0.18)
    st.slider("Pitch Threshold (Nodding)", 10.0, 30.0, 15.0)
    st.divider()
    st.write("### Cloud Sync")
    st.text_input("Firebase Project ID", "driver-drowsiness-2026")
    st.button("Save Configuration")

st.markdown("---")
st.markdown("<center><small>Powered by Antigravity Driver Intelligence Engine © 2026</small></center>", unsafe_allow_html=True)
