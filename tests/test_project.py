import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import MagicMock, patch
import numpy as np
import cv2
from evaluate_eyes import evaluate
from generate_sound import generate_alarm
from firebase_manager import FirebaseManager
from hardware_interface import HardwareInterface
from types import SimpleNamespace
from drowsiness_detection import calculate_mar
from edge_detection import SmartCityEdgeSystem
from streamlit.testing.v1 import AppTest


class ProjectTests(unittest.TestCase):
    def test_mouth_ratio(self):
        points = [SimpleNamespace(x=x, y=y) for x, y in
                  [(0, .5), (.5, .3), (1, .5), (.5, .7)]]
        self.assertAlmostEqual(calculate_mar(range(4), points, 200, 100), .2)

    def test_edge_reports_reset(self):
        system = SmartCityEdgeSystem()
        result = system.update_simulation([dict(id="a", x=20, y=80, fatigue=.9),
                                           dict(id="b", x=20, y=80, fatigue=.1)])
        self.assertEqual(len(result["alerts"]), 1)
        self.assertEqual(result["lens"][0]["status"], "REPORTING")
        self.assertFalse(system.update_simulation([])["alerts"])
        self.assertFalse(system.men.reports)

    def test_dashboard_pages(self):
        app = AppTest.from_file("app.py", default_timeout=90).run()
        self.assertFalse(app.exception)
        app.sidebar.toggle[1].set_value(True).run()
        for scenario in ["Drowsy Driver", "Yawning Driver", "Active Driver"]:
            app.sidebar.selectbox[0].set_value(scenario).run()
            self.assertFalse(app.exception, scenario)
        for page in ["Analytics", "Smart City Sim", "Settings"]:
            app.sidebar.radio[0].set_value(page).run()
            self.assertFalse(app.exception, page)

    def test_missing_camera_face_and_release(self):
        app = AppTest.from_file("app.py", default_timeout=90).run()
        capture = MagicMock()
        frame = np.zeros((160, 240, 3), dtype=np.uint8)
        capture.read.side_effect = [(True, frame), (False, None)]
        with patch("cv2.VideoCapture", return_value=capture):
            camera = next(item for item in app.toggle if item.label == "Start local camera")
            camera.set_value(True).run()
        self.assertFalse(app.exception)
        capture.release.assert_called_once()
        self.assertEqual(app.session_state.score, 0)
        self.assertTrue(any("Camera unavailable" in msg.value for msg in app.warning))

    def test_serial_protocol(self):
        with patch("serial.Serial") as serial_port:
            hardware = HardwareInterface("TEST")
            hardware.trigger_alarm(True)
            hardware.trigger_alarm(False)
            hardware.close()
            port = serial_port.return_value
            self.assertEqual([c.args[0] for c in port.write.call_args_list],
                             [b"ALARM_ON\n", b"ALARM_OFF\n"])
            port.close.assert_called_once()

    def test_alarm_file_and_offline_logging(self):
        with tempfile.TemporaryDirectory() as directory:
            filename = str(Path(directory) / "alarm.wav")
            generate_alarm(filename, duration=.1, sample_rate=8000)
            with wave.open(filename, "rb") as alarm:
                self.assertEqual(alarm.getnframes(), 800)
            manager = FirebaseManager(str(Path(directory) / "absent.json"))
            self.assertFalse(manager.log_event(.1, .3, 50, "CRITICAL"))

    def test_evaluation_counts_tracking_failures(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ["one.png", "two.png"]:
                cv2.imwrite(str(root / name), np.zeros((80, 120, 3), dtype=np.uint8))
            manifest = root / "labels.csv"
            manifest.write_text("driver,image,label\nd1,one.png,open\nd2,two.png,closed\n")
            report = evaluate(manifest, .18)
            self.assertEqual(report["drivers"], 2)
            self.assertEqual(report["tracking_coverage"], 0)
            self.assertEqual(report["accuracy_including_untracked_as_errors"], 0)
            self.assertEqual(report["confusion_by_label"]["closed"]["untracked"], 1)
