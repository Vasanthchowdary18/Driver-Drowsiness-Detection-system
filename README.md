# Driver drowsiness monitor

The [browser monitor](https://driver-drowsiness-detection-system-azure.vercel.app) runs MediaPipe Face Mesh on the visitor's device. Start the camera and grant permission. A visual alert appears when the average eye aspect ratio stays below 0.18 for 1.5 seconds. Face loss and gaps over one second reset the timer. Stop releases the camera. The model assets load from jsDelivr.

## Local dashboard

Use Python 3.12. On Windows run these commands from the repository root.

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python generate_sound.py
.\.venv\Scripts\python -m streamlit run app.py
~~~

Choose **Start local camera** in Live Monitor to start or stop capture. The local monitor uses the host webcam for eye, mouth and head-pose thresholds. The sidebar controls sensitivity, sound, demo scenarios and the serial alarm port. A microcontroller can receive ALARM_ON and ALARM_OFF over USB. Firestore event logging requires a local serviceAccountKey.json. Keep that file private. Analytics and the smart-city network use simulated data.

## Validation

~~~powershell
node --test tests/signal.test.cjs
.\.venv\Scripts\python -m unittest discover -s tests
~~~

The tests cover monitor timing, tracking loss, landmark geometry, edge simulation and dashboard navigation. The repository has demo images and no labeled driver evaluation set. Accuracy, missed-event rate and false alerts per hour remain unmeasured. Evaluate on labeled recordings from drivers excluded from threshold tuning before making performance claims.

The optional model.py and train.py scripts define experimental CNN, SVM and LSTM architectures and require TensorFlow, scikit-learn and joblib. The training scaffold initializes architectures. Neither monitor consumes those weights.

## Demo image check

With the deployed browser model, the bundled drowsy image produced a mean eye aspect ratio of 0.389 (above the 0.18 closure threshold). The yawning image produced no face landmarks. Demo dashboard readings are scripted.
