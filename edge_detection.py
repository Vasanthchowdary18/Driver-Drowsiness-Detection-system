import numpy as np
import random
import time

class EdgeNode:
    def __init__(self, id, x, y, type="LEN-CCTV"):
        self.id = id
        self.coords = np.array([x, y])
        self.type = type
        self.status = "IDLE"
        self.reports = [] # Buffer for reports received from drivers or other nodes

class Vehicle:
    def __init__(self, id, x, y):
        self.id = id
        self.coords = np.array([x, y])
        self.trajectory = [np.array([x, y])] # History for sway detection
        self.fatigue_level = 0.0 # 0.0 to 1.0
        self.sway_magnitude = 0.0
        self.status = "ACTIVE"

class SmartCityEdgeSystem:
    def __init__(self):
        self.lens = [] # Local Edge Nodes (CCTVs)
        self.men = None # Major Edge Node
        self.police_office = np.array([50, 95]) # Fixed Location
        self.vehicles = []
        self.alerts = [] # Final alerts sent to Police
        self.initialization()

    def initialization(self):
        """Initialize CCTVs (LENs) as seen in the diagram"""
        # Distribute LENs across the 'city'
        self.lens = [
            EdgeNode("LEN_NORTH", 20, 80),
            EdgeNode("LEN_SOUTH", 80, 20),
            EdgeNode("LEN_WEST", 10, 30),
            EdgeNode("LEN_EAST", 70, 70),
            EdgeNode("MEN_CENTRAL", 50, 50, type="MEN-COORD")
        ]
        self.men = self.lens[4] # Fixed central coordinator as MEN

    def update_simulation(self, vehicle_data):
        """
        Process the simulation step:
        1. Drivers move & report to nearest LEN
        2. LEN checks for 'Sway' and 'Fatigue'
        3. LEN reports to MEN
        4. MEN sends Alert to Police
        """
        self.vehicles = []
        self.alerts = []
        
        for node in self.lens:
            node.status = 'IDLE'
            node.reports.clear()

        for data in vehicle_data:
            v = Vehicle(data['id'], data['x'], data['y'])
            v.fatigue_level = data.get('fatigue', 0.1)
            # Simulate trajectory for sway detection (history)
            v.trajectory = data.get('trajectory', [np.array([data['x'], data['y']])])
            self.vehicles.append(v)

        for v in self.vehicles:
            # 1. Selection: Find nearest LEN
            distances = [np.linalg.norm(v.coords - node.coords) for node in self.lens if node.type == "LEN-CCTV"]
            nearest_idx = np.argmin(distances)
            target_len = self.lens[nearest_idx]
            
            # 2. LEN Detection Logic
            # Sway Detection (Lateral variation in trajectory)
            if len(v.trajectory) > 2:
                # Calculate lateral variance (simplified)
                lateral_shifts = [np.linalg.norm(v.trajectory[i] - v.trajectory[i-1]) for i in range(1, len(v.trajectory))]
                v.sway_magnitude = np.mean(lateral_shifts)
            
            is_swaying = v.sway_magnitude > 5.0
            is_fatigued = v.fatigue_level > 0.7
            
            if is_swaying or is_fatigued:
                v.status = "DROWSY"
                # LEN creates a report
                report = {
                    "vehicle": v.id,
                    "location": v.coords.tolist(),
                    "sway": is_swaying,
                    "fatigue": is_fatigued,
                    "timestamp": time.time()
                }
                target_len.status = "REPORTING"
                target_len.reports.append(report)
                
                # 3. LEN -> MEN Reporting
                self.men.reports.append({
                    "from": target_len.id,
                    "payload": report
                })
                
                # 4. MEN -> Police Alert
                self.alerts.append({
                    "type": "DROWSINESS_ALERT",
                    "men": self.men.id,
                    "target": "POLICE_OFFICE",
                    "vehicle": v.id,
                    "severity": "HIGH" if (is_swaying and is_fatigued) else "MEDIUM"
                })


        return {
            "vehicles": [{"id": v.id, "x": v.coords[0], "y": v.coords[1], "status": v.status} for v in self.vehicles],
            "lens": [{"id": node.id, "x": node.coords[0], "y": node.coords[1], "status": node.status} for node in self.lens],
            "men": {"id": self.men.id, "x": self.men.coords[0], "y": self.men.coords[1]},
            "alerts": self.alerts
        }

if __name__ == "__main__":
    system = SmartCityEdgeSystem()
    # Mock some movement
    mock_vehicles = [
        {"id": "Car_1", "x": 15, "y": 75, "fatigue": 0.8, "trajectory": [np.array([10,70]), np.array([15,75])]},
        {"id": "Car_2", "x": 50, "y": 10, "fatigue": 0.2, "trajectory": [np.array([50,5]), np.array([50,10])]}
    ]
    res = system.update_simulation(mock_vehicles)
    print(f"Simulation done. Alerts sent: {len(res['alerts'])}")
    for a in res['alerts']:
        print(f" -> {a['type']} for {a['vehicle']} via {a['men']}")
