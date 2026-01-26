import firebase_admin
from firebase_admin import credentials, firestore
import datetime
import os

class FirebaseManager:
    def __init__(self, key_path='serviceAccountKey.json'):
        self.db = None
        if os.path.exists(key_path):
            try:
                if not firebase_admin._apps:
                    cred = credentials.Certificate(key_path)
                    firebase_admin.initialize_app(cred)
                self.db = firestore.client()
                print("Firebase initialized successfully.")
            except Exception as e:
                print(f"Error initializing Firebase: {e}")
        else:
            print(f"Firebase key not found at {key_path}. Cloud sync disabled.")

    def log_event(self, ear, mar, score, status):
        """Logs a fatigue event to Firestore."""
        if self.db:
            try:
                data = {
                    'timestamp': datetime.datetime.now(),
                    'ear': float(ear),
                    'mar': float(mar),
                    'score': int(score),
                    'status': status
                }
                self.db.collection('drowsiness_logs').add(data)
                return True
            except Exception as e:
                print(f"Error logging to Firebase: {e}")
        return False

if __name__ == "__main__":
    # Test (will fail if no key)
    fm = FirebaseManager()
    fm.log_event(0.15, 0.7, 25, "DROWSY")
