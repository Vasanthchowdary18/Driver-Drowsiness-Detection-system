import serial
import time

class HardwareInterface:
    def __init__(self, port=None, baudrate=9600):
        self.port = port
        self.baudrate = baudrate
        self.ser = None
        
        if self.port:
            try:
                self.ser = serial.Serial(self.port, self.baudrate, timeout=1)
                print(f"Connected to car sensor on {self.port}")
            except Exception as e:
                print(f"Could not connect to serial port {self.port}: {e}")

    def trigger_alarm(self, status):
        """
        Send a signal to the hardware.
        status: True for Alarm ON, False for Alarm OFF
        """
        if self.ser and self.ser.is_open:
            command = "ALARM_ON\n" if status else "ALARM_OFF\n"
            try:
                self.ser.write(command.encode())
            except Exception as e:
                print(f"Error writing to serial: {e}")
        else:
            # Simulation mode
            if status:
                # print("[HARDWARE SIMULATION] ALARM TRIGGERED!")
                pass
            else:
                pass

    def close(self):
        if self.ser and self.ser.is_open:
            self.ser.close()

if __name__ == "__main__":
    # Test simulation
    hi = HardwareInterface()
    hi.trigger_alarm(True)
    time.sleep(1)
    hi.trigger_alarm(False)
