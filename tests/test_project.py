import unittest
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
        for page in ["Analytics", "Smart City Sim", "Settings"]:
            app.sidebar.radio[0].set_value(page).run()
            self.assertFalse(app.exception, page)
