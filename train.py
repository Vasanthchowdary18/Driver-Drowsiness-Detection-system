import cv2
import os
import tensorflow as tf
from model import create_cnn_model, create_svm_model, save_svm, create_hybrid_model
import numpy as np
from tensorflow.keras.models import Model

# Hybrid Training Strategy:
# 1. Train CNN on raw eye images (open/closed labels).
# 2. Use the trained CNN's 'feature_layer' to extract feature vectors (128-dim).
# 3. Train SVM on these feature vectors for an additional layer of robust classification.
# 4. Integrate LSTM with processed sequences for temporal analysis.

def train_hybrid_system():
    # --- 1. CNN Training ---
    cnn_model = create_cnn_model()
    print("CNN Training initialized. Feed MRL Eye Dataset images here.")
    # cnn_model.fit(X_train, y_train, ...)
    # cnn_model.save('models/cnn_model.h5')
    
    # --- 2. Feature Extraction ---
    feature_extractor = Model(inputs=cnn_model.input, outputs=cnn_model.get_layer('feature_layer').output)
    
    # --- 3. SVM Training ---
    svm_clf = create_svm_model()
    print("SVM Training initialized. Training on features extracted from CNN.")
    # svm_clf.fit(features, y_train)
    # save_svm(svm_clf)

    # --- 4. Hybrid CNN-LSTM Training ---
    print("\nStarting Hybrid CNN-LSTM training...")
    hybrid_model = create_hybrid_model(sequence_length=10)
    print("Hybrid model successfully initialized.")
    # X_seq should be (samples, 10, 24, 24, 1)
    # hybrid_model.fit(X_seq, y_seq, epochs=10, batch_size=32)
    # hybrid_model.save_weights('models/hybrid_model.h5')
    
    print("\nArchitecture check complete. Training requires labeled data. No weights saved.")

if __name__ == "__main__":
    train_hybrid_system()
