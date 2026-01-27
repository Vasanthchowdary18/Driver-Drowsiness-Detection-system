import wave
import struct
import math

def generate_alarm(filename="alarm.wav", duration=1.0, frequency=440.0, sample_rate=44100.0):
    """Generates a simple beep sound file."""
    n_samples = int(duration * sample_rate)
    with wave.open(filename, 'w') as wav_file:
        wav_file.setparams((1, 2, int(sample_rate), n_samples, 'NONE', 'not compressed'))
        for i in range(n_samples):
            value = int(32767.0 * math.sin(2.0 * math.pi * frequency * i / sample_rate))
            data = struct.pack('<h', value)
            wav_file.writeframesraw(data)
    print(f"Generated original beep alarm: {filename}")

if __name__ == "__main__":
    generate_alarm()
