import time
import os
import requests

import board
import busio
import adafruit_dht
import adafruit_ssd1306

from PIL import Image, ImageDraw, ImageFont
from picamera2 import Picamera2

# ============================================================
# CONFIGURATION
# ============================================================

FASTAPI_URL = "http://192.168.1.100:8000/api/package"

# GPIO pins
IR_PIN = 17
HX711_DT = 5
HX711_SCK = 6

# DHT11
DHT_PIN = board.D4

# OLED
OLED_WIDTH = 128
OLED_HEIGHT = 64

# Image directory
IMAGE_DIR = "/home/pi/Krishinetra/images"

os.makedirs(IMAGE_DIR, exist_ok=True)


# ============================================================
# GPIO
# ============================================================

import RPi.GPIO as GPIO

GPIO.setmode(GPIO.BCM)

GPIO.setup(IR_PIN, GPIO.IN)


# ============================================================
# DHT11
# ============================================================

dht = adafruit_dht.DHT11(DHT_PIN)


# ============================================================
# OLED SETUP
# ============================================================

i2c = busio.I2C(board.SCL, board.SDA)

oled = adafruit_ssd1306.SSD1306_I2C(
    OLED_WIDTH,
    OLED_HEIGHT,
    i2c
)

oled.fill(0)
oled.show()


# ============================================================
# OLED FUNCTION
# ============================================================

def show_oled(line1="", line2="", line3="", line4=""):

    oled.fill(0)

    image = Image.new("1", (OLED_WIDTH, OLED_HEIGHT))

    draw = ImageDraw.Draw(image)

    font = ImageFont.load_default()

    draw.text((0, 0), line1, font=font, fill=255)
    draw.text((0, 15), line2, font=font, fill=255)
    draw.text((0, 30), line3, font=font, fill=255)
    draw.text((0, 45), line4, font=font, fill=255)

    oled.image(image)

    oled.show()


# ============================================================
# HX711
# ============================================================

class HX711:

    def __init__(self, dt, sck):

        self.dt = dt
        self.sck = sck

        GPIO.setup(self.dt, GPIO.IN)
        GPIO.setup(self.sck, GPIO.OUT)

        GPIO.output(self.sck, False)

    def is_ready(self):

        return GPIO.input(self.dt) == 0

    def read(self):

        while not self.is_ready():

            time.sleep(0.001)

        data = 0

        for _ in range(24):

            GPIO.output(self.sck, True)

            data = (data << 1) | GPIO.input(self.dt)

            GPIO.output(self.sck, False)

        # Gain 128
        GPIO.output(self.sck, True)
        GPIO.output(self.sck, False)

        # Convert signed 24-bit value
        if data & 0x800000:

            data -= 0x1000000

        return data


# Create HX711
hx711 = HX711(HX711_DT, HX711_SCK)


# ============================================================
# WEIGHT READING
# ============================================================

# IMPORTANT:
# This value must be calibrated for your load cell.

CALIBRATION_FACTOR = 1000.0


def get_weight():

    readings = []

    for _ in range(5):

        try:

            value = hx711.read()

            readings.append(value)

        except Exception as e:

            print("HX711 error:", e)

        time.sleep(0.1)

    if len(readings) == 0:

        return 0

    average = sum(readings) / len(readings)

    weight = average / CALIBRATION_FACTOR

    return round(weight, 2)


# ============================================================
# CAMERA
# ============================================================

camera = Picamera2()

camera_config = camera.create_still_configuration()

camera.configure(camera_config)

camera.start()

time.sleep(2)


def capture_image():

    timestamp = int(time.time())

    filename = f"packet_{timestamp}.jpg"

    filepath = os.path.join(
        IMAGE_DIR,
        filename
    )

    camera.capture_file(filepath)

    print("Image captured:", filepath)

    return filepath


# ============================================================
# DHT11 READING
# ============================================================

def get_environment():

    try:

        temperature = dht.temperature

        humidity = dht.humidity

        return temperature, humidity

    except Exception as e:

        print("DHT11 error:", e)

        return None, None


# ============================================================
# SEND DATA TO FASTAPI
# ============================================================

def send_data(
        object_detected,
        weight,
        temperature,
        humidity,
        image_path
):

    try:

        data = {

            "object_detected": object_detected,

            "weight": weight,

            "temperature": temperature,

            "humidity": humidity,

            "image_name": os.path.basename(image_path)

        }

        print("\nSending data:")

        print(data)

        response = requests.post(

            FASTAPI_URL,

            data=data,

            timeout=10

        )

        print(
            "API response:",
            response.status_code
        )

        print(
            response.text
        )

    except Exception as e:

        print(
            "API error:",
            e
        )


# ============================================================
# MAIN PROGRAM
# ============================================================

show_oled(
    "KRISHINETRA",
    "System Starting...",
    "",
    ""
)

time.sleep(2)


last_state = GPIO.input(IR_PIN)


try:

    while True:

        current_state = GPIO.input(IR_PIN)

        # ----------------------------------------------------
        # OBJECT DETECTED
        # ----------------------------------------------------

        if current_state == GPIO.LOW and last_state == GPIO.HIGH:

            print("\n============================")
            print("OBJECT DETECTED")
            print("============================")

            show_oled(
                "Object Detected",
                "Capturing...",
                "",
                ""
            )

            # Capture image
            image_path = capture_image()

            # Read weight
            weight = get_weight()

            # Read environment
            temperature, humidity = get_environment()

            print(
                "Weight:",
                weight
            )

            print(
                "Temperature:",
                temperature
            )

            print(
                "Humidity:",
                humidity
            )

            # OLED result
            show_oled(

                "Object: YES",

                f"Weight:{weight}",

                f"Temp:{temperature}",

                f"Hum:{humidity}"

            )

            # Send to FastAPI
            send_data(

                True,

                weight,

                temperature,

                humidity,

                image_path

            )

            time.sleep(2)

        last_state = current_state

        time.sleep(0.1)


except KeyboardInterrupt:

    print("\nStopping Krishinetra...")

finally:

    camera.stop()

    dht.exit()

    GPIO.cleanup()

    oled.fill(0)

    oled.show()

    print("System stopped.")