import cv2
import time
import pyautogui
import mediapipe as mp

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
mp_drawing = mp.solutions.drawing_utils

# Configurations
SCROLL_SPEED = 300      # Scroll amount
SCROLL_DELAY = 1        # Delay between scroll actions in seconds
CAM_WIDTH, CAM_HEIGHT = 640, 480


def detect_gesture(landmarks, handedness):
    fingers = []

    # Finger tip IDs (Index → Pinky)
    tips = [
        mp_hands.HandLandmark.INDEX_FINGER_TIP,
        mp_hands.HandLandmark.MIDDLE_FINGER_TIP,
        mp_hands.HandLandmark.RING_FINGER_TIP,
        mp_hands.HandLandmark.PINKY_TIP
    ]

    # Count extended fingers (excluding thumb)
    for tip in tips:
        if landmarks[tip].y < landmarks[tip - 2].y:
            fingers.append(1)

    # Thumb check
    thumb_tip = landmarks[mp_hands.HandLandmark.THUMB_TIP]
    thumb_ip  = landmarks[mp_hands.HandLandmark.THUMB_IP]

    if (handedness == "Right" and thumb_tip.x > thumb_ip.x) or \
       (handedness == "Left"  and thumb_tip.x < thumb_ip.x):
        fingers.append(1)

    # Gesture Classification
    if sum(fingers) == 5:
        return "scroll_up"
    elif len(fingers) == 0:
        return "scroll_down"
    else:
        return "none"


# Camera Setup
cap = cv2.VideoCapture(0)
cap.set(3, CAM_WIDTH)
cap.set(4, CAM_HEIGHT)

print("\nGesture Scroll Control Active!")
print("Open palm → Scroll Up")
print("Closed fist → Scroll Down")
print("Press 'q' to exit\n")

last_scroll = 0
prev_time = 0

# Main Loop
while cap.isOpened():
    success, img = cap.read()
    if not success:
        break

    img_rgb = cv2.cvtColor(cv2.flip(img, 1), cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)
    gesture, handedness = "none", "Unknown"

    if results.multi_hand_landmarks:
        for hand, handedness_info in zip(results.multi_hand_landmarks,
                                         results.multi_handedness):

            handedness = handedness_info.classification[0].label
            gesture = detect_gesture(hand.landmark, handedness)

            mp_drawing.draw_landmarks(img, hand, mp_hands.HAND_CONNECTIONS)

            # Scroll action with delay
            if (time.time() - last_scroll) > SCROLL_DELAY:
                if gesture == "scroll_up":
                    pyautogui.scroll(SCROLL_SPEED)
                elif gesture == "scroll_down":
                    pyautogui.scroll(-SCROLL_SPEED)

                last_scroll = time.time()

    # FPS Calculation
    fps = 1 / (time.time() - prev_time) if prev_time != 0 else 0
    prev_time = time.time()

    cv2.putText(img, f"FPS: {int(fps)} | Hand: {handedness} | Gesture: {gesture}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)

    cv2.imshow("Gesture Control", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
