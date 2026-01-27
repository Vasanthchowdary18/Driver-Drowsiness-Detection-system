import cv2
import os
import tensorflow as tf
from model import create_cnn_model, create_hybrid_model
import numpy as np
from tensorflow.keras.optimizers import RMSprop, Adam

# Training Parameters from Research Spec
LEARNING_RATE = 0.0005
BATCH_SIZE = 64
EPOCHS = 10
VALIDATION_SPLIT = 0.20
FC_NEURONS = 256

def train_model(scenario='raw'):
    """
    Trains the drowsiness detection model based on the scenario.
    
    Scenarios:
    - 'raw': Raw face frames (Uses RMSprop)
    - 'preprocessed': Pre-processed face frames (Uses Adam)
    """
    print(f"--- Training Strategy: {scenario.capitalize()} Face Frames ---")
    
    # 1. Initialize Model with 256 neurons in FC layer
    model = create_cnn_model(fc_neurons=FC_NEURONS)
    
    # 2. Select Optimizer based on scenario
    if scenario == 'raw':
        optimizer = RMSprop(learning_rate=LEARNING_RATE)
        print("Using RMSprop optimizer for raw face frames.")
    else:
        optimizer = Adam(learning_rate=LEARNING_RATE)
        print("Using Adam optimizer for pre-processed face frames.")
    
    model.compile(optimizer=optimizer, loss='binary_crossentropy', metrics=['accuracy'])
    
    print(f"Parameters: LR={LEARNING_RATE}, Batch={BATCH_SIZE}, Epochs={EPOCHS}, Val Split={VALIDATION_SPLIT}")
    
    # Placeholder for training data loading logic
    # X_train, y_train = load_data(scenario)
    
    # model.fit(
    #     X_train, y_train, 
    #     epochs=EPOCHS, 
    #     batch_size=BATCH_SIZE, 
    #     validation_split=VALIDATION_SPLIT
    # )
    
    # model.save(f'models/drowsiness_model_{scenario}.h5')
    print(f"Model for {scenario} initialized and configured.")
    return model

def train_roi_model(roi_type='eye'):
    """
    Trains the Eye or Mouth ROI-based detection model.
    - 'eye': Eye ROI (Uses Adam, 30 epochs, 16 batch)
    - 'mouth': Mouth ROI (Uses RMSprop, 30 epochs, 16 batch)
    """
    print(f"--- Training ROI Strategy: {roi_type.capitalize()} ---")
    
    ROI_BATCH_SIZE = 16
    ROI_EPOCHS = 30
    
    # 1. Initialize Model
    # ROIs might have different input shapes, e.g., (24, 24, 1) or (32, 32, 1)
    input_shape = (24, 24, 1) # Defaulting to 24x24 for now
    model = create_cnn_model(input_shape=input_shape, fc_neurons=FC_NEURONS)
    
    # 2. Select Optimizer based on ROI type
    if roi_type == 'eye':
        optimizer = Adam(learning_rate=LEARNING_RATE)
        print("Using Adam optimizer for Eye ROI training.")
    else:
        optimizer = RMSprop(learning_rate=LEARNING_RATE)
        print("Using RMSprop optimizer for Mouth ROI training.")
        
    model.compile(optimizer=optimizer, loss='binary_crossentropy', metrics=['accuracy'])
    
    print(f"Parameters: LR={LEARNING_RATE}, Batch={ROI_BATCH_SIZE}, Epochs={ROI_EPOCHS}, Val Split={VALIDATION_SPLIT}")
    
    # Placeholder for ROI data loading logic
    # model.fit(...)
    
    print(f"ROI Model for {roi_type} initialized and configured.")
    return model

def train_behavior_model():
    """
    Trains the Driving Behavior Classification model for drowsiness confirmation.
    Uses LSTM with a sequence length of 16.
    """
    print("--- Training Driving Behavior Strategy: LSTM ---")
    
    SEQUENCE_LENGTH = 16
    
    # 1. Initialize Hybrid model (CNN-LSTM)
    model = create_hybrid_model(sequence_length=SEQUENCE_LENGTH, fc_neurons=FC_NEURONS)
    
    # Selection of Adam or RMSprop can be configured (Adam is common for LSTM)
    optimizer = Adam(learning_rate=LEARNING_RATE)
    
    model.compile(optimizer=optimizer, loss='binary_crossentropy', metrics=['accuracy'])
    
    print(f"Parameters: Sequence Length={SEQUENCE_LENGTH}, Optimizer=Adam, LR={LEARNING_RATE}")
    
    # Placeholder for temporal data loading logic
    # Shape of X should be (samples, 16, 24, 24, 1)
    
    print("Driving Behavior model (LSTM) initialized and configured.")
    return model

if __name__ == "__main__":
    # 1. Face-Based Scenarios (NTHU specs)
    print("=== Face-Based Model Initialization ===")
    train_model(scenario='raw')
    train_model(scenario='preprocessed')
    
    # 2. ROI-Based Scenarios (Kaggle specs)
    print("\n=== ROI-Based Model Initialization ===")
    train_roi_model(roi_type='eye')
    train_roi_model(roi_type='mouth')
    
    # 3. Driving Behavior Scenario (Drowsiness Confirmation)
    print("\n=== Driving Behavior Model Initialization ===")
    train_behavior_model()
    
    print("\nAll training initializations complete.")
