import cv2
import time
import threading
import queue
import pyttsx3
from ultralytics import YOLO

# ==================================================
# CONFIGURATION
# ==================================================

MODEL_PATH = "yolo26n.pt"
CAMERA_INDEX = 0

CONFIDENCE_THRESHOLD = 0.50
IMAGE_SIZE = 256

SPEECH_RATE = 175
OBJECT_COOLDOWN = 4.0
GLOBAL_SPEECH_COOLDOWN = 1.0

IMPORTANT_OBJECTS = {
    "person",
    "cell phone",
    "chair",
    "car",
    "bus",
    "truck",
    "bicycle",
    "motorcycle",
    "dog",
    "cat",
    "backpack",
    "handbag",
    "suitcase",
    "bottle",
    "traffic light",
    "stop sign",
    "bench",
    "laptop",
    "book",
    "cup",
    "keyboard",
    "mouse",
    "tv",
    "remote",
    "bowl",
    "dining table"
}

# ==================================================
# LOAD YOLO MODEL
# ==================================================

print("Loading YOLO model...")

model = YOLO(MODEL_PATH)

print("YOLO model loaded successfully.")

# ==================================================
# TEXT-TO-SPEECH SYSTEM
# ==================================================

speech_queue = queue.Queue()
stop_event = threading.Event()


def speech_worker():
    engine = None

    try:
        engine = pyttsx3.init()
        engine.setProperty("rate", SPEECH_RATE)
        engine.setProperty("volume", 1.0)

        print("Voice system ready.")

        while True:

            message = speech_queue.get()

            try:

                if message is None:
                    break

                print("Speaking:", message)

                engine.say(message)
                engine.runAndWait()

            except Exception as error:
                print("Speech playback error:", error)

            finally:
                speech_queue.task_done()

    except Exception as error:
        print("Voice system error:", error)

    finally:
        if engine is not None:
            try:
                engine.stop()
            except Exception:
                pass


speech_thread = threading.Thread(
    target=speech_worker,
    daemon=True
)

speech_thread.start()


def speak(message):
    """Queue a message for the speech worker."""

    if not stop_event.is_set():
        speech_queue.put(message)


# ==================================================
# HELPER FUNCTIONS
# ==================================================

def get_position(center_x, frame_width):

    if center_x < frame_width / 3:
        return "left"

    elif center_x > 2 * frame_width / 3:
        return "right"

    return "ahead"


def make_message(name, position):

    if position == "ahead":
        return f"{name} ahead"

    return f"{name} on your {position}"


# ==================================================
# OPEN WEBCAM
# ==================================================

camera = cv2.VideoCapture(
    CAMERA_INDEX,
    cv2.CAP_DSHOW
)

if not camera.isOpened():
    camera = cv2.VideoCapture(CAMERA_INDEX)

if not camera.isOpened():
    stop_event.set()

    raise RuntimeError(
        "Cannot open webcam. Check camera permissions."
    )

camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

print()
print("======================================")
print(" SCENE COMPANION - LAPTOP WEBCAM")
print("======================================")
print("Object detection started.")
print("Voice announcements enabled.")
print("Press Q in the webcam window to exit.")
print()

# ==================================================
# INITIALIZE VARIABLES
# ==================================================

last_announced = {}
last_speech_time = 0.0

frame_number = 0
last_result = None

fps = 0.0
previous_time = time.time()

# ==================================================
# MAIN DETECTION LOOP
# ==================================================

try:

    while True:

        success, frame = camera.read()

        if not success:
            print("Cannot read webcam frame.")
            break

        frame_number += 1
        now = time.time()

        # ------------------------------------------
        # OBJECT DETECTION
        # ------------------------------------------

        # Process every second frame to reduce CPU use.
        if frame_number % 2 == 0:

            try:

                result = model.predict(
                    source=frame,
                    conf=CONFIDENCE_THRESHOLD,
                    imgsz=IMAGE_SIZE,
                    device="cpu",
                    verbose=False,
                    max_det=10
                )[0]

                last_result = result

            except Exception as error:

                print("Detection error:", error)
                result = None

            detections = {}

            if result is not None and result.boxes is not None:

                height, width = frame.shape[:2]

                for box in result.boxes:

                    class_id = int(box.cls[0].item())
                    confidence = float(box.conf[0].item())
                    name = model.names[class_id]

                    if name not in IMPORTANT_OBJECTS:
                        continue

                    if confidence < CONFIDENCE_THRESHOLD:
                        continue

                    x1, y1, x2, y2 = box.xyxy[0].tolist()

                    center_x = (x1 + x2) / 2

                    position = get_position(
                        center_x,
                        width
                    )

                    key = (name, position)

                    if (
                        key not in detections
                        or confidence > detections[key]["confidence"]
                    ):

                        detections[key] = {
                            "name": name,
                            "position": position,
                            "confidence": confidence
                        }

            # ------------------------------------------
            # VOICE ANNOUNCEMENTS
            # ------------------------------------------

            if (
                detections
                and speech_queue.empty()
                and now - last_speech_time
                >= GLOBAL_SPEECH_COOLDOWN
            ):

                candidates = sorted(
                    detections.items(),
                    key=lambda item: item[1]["confidence"],
                    reverse=True
                )

                for key, detection in candidates:

                    previous_announcement = (
                        last_announced.get(key, 0.0)
                    )

                    if (
                        now - previous_announcement
                        >= OBJECT_COOLDOWN
                    ):

                        message = make_message(
                            detection["name"],
                            detection["position"]
                        )

                        speak(message)

                        last_announced[key] = now
                        last_speech_time = now

                        break

        # ------------------------------------------
        # DRAW VIDEO FRAME
        # ------------------------------------------

        annotated = frame.copy()

        height, width = annotated.shape[:2]

        # Divide the view into three zones.

        cv2.line(
            annotated,
            (width // 3, 0),
            (width // 3, height),
            (255, 255, 0),
            1
        )

        cv2.line(
            annotated,
            (2 * width // 3, 0),
            (2 * width // 3, height),
            (255, 255, 0),
            1
        )

        # Draw selected detection boxes manually.

        if last_result is not None and last_result.boxes is not None:

            for box in last_result.boxes:

                class_id = int(box.cls[0].item())
                confidence = float(box.conf[0].item())
                name = model.names[class_id]

                if name not in IMPORTANT_OBJECTS:
                    continue

                if confidence < CONFIDENCE_THRESHOLD:
                    continue

                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0].tolist()
                )

                cv2.rectangle(
                    annotated,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                label = f"{name} {confidence:.2f}"

                cv2.putText(
                    annotated,
                    label,
                    (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    2
                )

        # ------------------------------------------
        # DISPLAY FPS
        # ------------------------------------------

        current_time = time.time()
        elapsed = current_time - previous_time

        if elapsed > 0:
            fps = 1.0 / elapsed

        previous_time = current_time

        cv2.putText(
            annotated,
            f"Display FPS: {fps:.1f}",
            (10, height - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

        cv2.imshow(
            "Scene Companion - Laptop Webcam",
            annotated
        )

        # Press Q to exit.

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

# ==================================================
# CLEANUP
# ==================================================

except KeyboardInterrupt:

    print("\nProgram interrupted.")

finally:

    stop_event.set()

    camera.release()
    cv2.destroyAllWindows()

    # Allow the speech worker to finish queued messages.

    speech_queue.put(None)

    if speech_thread.is_alive():
        speech_thread.join(timeout=5)

    print("Scene Companion stopped.")