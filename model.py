from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, Input, LSTM, TimeDistributed
from tensorflow.keras.models import Model, Sequential
from sklearn import svm
import joblib

def create_cnn_model():
    """CNN for feature extraction and classification."""
    inputs = Input(shape=(24, 24, 1))
    x = Conv2D(32, (3, 3), activation='relu')(inputs)
    x = MaxPooling2D(pool_size=(2, 2))(x)
    
    x = Conv2D(32, (3, 3), activation='relu')(x)
    x = MaxPooling2D(pool_size=(2, 2))(x)
    
    x = Conv2D(64, (3, 3), activation='relu')(x)
    x = MaxPooling2D(pool_size=(2, 2))(x)
    
    x = Flatten()(x)
    # This dense layer will serve as the feature vector for SVM or LSTM
    feature_layer = Dense(128, activation='relu', name='feature_layer')(x)
    dropout = Dropout(0.5)(feature_layer)
    outputs = Dense(1, activation='sigmoid')(dropout)
    
    model = Model(inputs=inputs, outputs=outputs)
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

def create_hybrid_model(sequence_length=10):
    """CNN + LSTM hybrid model for temporal drowsiness behavior."""
    # Define CNN feature extractor
    cnn = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=(24, 24, 1)),
        MaxPooling2D(pool_size=(2, 2)),
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D(pool_size=(2, 2)),
        Flatten(),
        Dense(64, activation='relu')
    ])

    # Wrap CNN in TimeDistributed to process sequences
    model = Sequential([
        TimeDistributed(cnn, input_shape=(sequence_length, 24, 24, 1)),
        LSTM(64, return_sequences=False),
        Dropout(0.5),
        Dense(32, activation='relu'),
        Dense(1, activation='sigmoid')
    ])

    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

def create_svm_model():
    """Support Vector Machine for secondary classification."""
    # Using RBF kernel for non-linear boundaries
    clf = svm.SVC(kernel='rbf', probability=True)
    return clf

def save_svm(model, filename='models/svm_model.pkl'):
    import os
    if not os.path.exists('models'): os.makedirs('models')
    joblib.dump(model, filename)

def load_svm(filename='models/svm_model.pkl'):
    return joblib.load(filename)

if __name__ == "__main__":
    cnn = create_cnn_model()
    cnn.summary()
    
    hybrid = create_hybrid_model()
    hybrid.summary()
    print("\nHybrid CNN-LSTM and SVM model structures initialized.")
