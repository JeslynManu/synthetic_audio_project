# esp32_led_control.py

ESP32_CONNECTED = False   # 🔴 CHANGE TO True WHEN YOU GET ESP32

if ESP32_CONNECTED:
    import serial
    import time

    ser = serial.Serial("COM3", 115200, timeout=1)
    time.sleep(2)

    def led_in_tune():
        ser.write(b'G')

    def led_slightly_off():
        ser.write(b'Y')

    def led_off():
        ser.write(b'R')

else:
    # ---- MOCK FUNCTIONS (NO ESP32 REQUIRED) ----
    def led_in_tune():
        print("🟢 LED: IN TUNE (simulated)")

    def led_slightly_off():
        print("🟡 LED: SLIGHTLY OFF (simulated)")

    def led_off():
        print("🔴 LED: OFF (simulated)")
