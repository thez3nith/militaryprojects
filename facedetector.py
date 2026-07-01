import cv2
import time
from datetime import datetime

# -----------------------------
# Camera
# -----------------------------
cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

# -----------------------------
# Face / Eye Detection
# -----------------------------
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

eye_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_eye.xml"
)

# -----------------------------
# Window
# -----------------------------
WINDOW = "OpenCV Face Detector"

cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)

fullscreen = False
low_light = True

prev = time.time()
fps = 0

# -----------------------------
# Low Light Enhancement
# -----------------------------
def enhance(frame):
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)

    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=3.0,
        tileGridSize=(8,8)
    )

    l = clahe.apply(l)

    lab = cv2.merge((l,a,b))

    frame = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    frame = cv2.convertScaleAbs(
        frame,
        alpha=1.25,
        beta=20
    )

    return frame

# -----------------------------
# Draw nice corners
# -----------------------------
def draw_corners(img,x,y,w,h,color=(0,255,0),L=20,T=2):

    # TL
    cv2.line(img,(x,y),(x+L,y),color,T)
    cv2.line(img,(x,y),(x,y+L),color,T)

    # TR
    cv2.line(img,(x+w,y),(x+w-L,y),color,T)
    cv2.line(img,(x+w,y),(x+w,y+L),color,T)

    # BL
    cv2.line(img,(x,y+h),(x+L,y+h),color,T)
    cv2.line(img,(x,y+h),(x,y+h-L),color,T)

    # BR
    cv2.line(img,(x+w,y+h),(x+w-L,y+h),color,T)
    cv2.line(img,(x+w,y+h),(x+w,y+h-L),color,T)

# -----------------------------
# Main Loop
# -----------------------------
while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame = cv2.flip(frame,1)

    if low_light:
        frame = enhance(frame)

    gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(60,60)
    )

    current = time.time()

    fps = fps*0.9 + (1/(current-prev))*0.1 if fps else 1/(current-prev)

    prev = current

    h,w = frame.shape[:2]

    # -----------------------------
    # Center guide
    # -----------------------------
    cx = w//2
    cy = h//2

    cv2.line(frame,(cx-15,cy),(cx+15,cy),(0,255,0),2)
    cv2.line(frame,(cx,cy-15),(cx,cy+15),(0,255,0),2)

    # -----------------------------
    # HUD
    # -----------------------------
    cv2.rectangle(frame,(10,10),(350,130),(0,255,0),2)

    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (20,35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0,255,0),
        2
    )

    cv2.putText(
        frame,
        f"Faces: {len(faces)}",
        (20,65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0,255,0),
        2
    )

    cv2.putText(
        frame,
        f"Low Light: {'ON' if low_light else 'OFF'}",
        (20,95),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0,255,0),
        2
    )

    # -----------------------------
    # Timestamp
    # -----------------------------
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    cv2.putText(
        frame,
        now,
        (20,h-20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0,255,0),
        2
    )

    # -----------------------------
    # Controls
    # -----------------------------
    cv2.putText(
        frame,
        "[F] Fullscreen  [N] Night  [ESC] Exit",
        (w-420,h-20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0,255,0),
        2
    )

    # -----------------------------
    # Faces
    # -----------------------------
    for (x,y,fw,fh) in faces:

        draw_corners(frame,x,y,fw,fh)

        cv2.putText(
            frame,
            "FACE",
            (x,y-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0,255,0),
            2
        )

        center=(x+fw//2,y+fh//2)

        cv2.drawMarker(
            frame,
            center,
            (0,255,0),
            cv2.MARKER_CROSS,
            18,
            2
        )

        roi_gray=gray[y:y+fh,x:x+fw]
        roi_color=frame[y:y+fh,x:x+fw]

        eyes=eye_cascade.detectMultiScale(roi_gray)

        for(ex,ey,ew,eh) in eyes:

            cv2.rectangle(
                roi_color,
                (ex,ey),
                (ex+ew,ey+eh),
                (255,0,0),
                2
            )

    cv2.imshow(WINDOW,frame)

    key=cv2.waitKey(1)&0xFF

    if key==27:
        break

    elif key==ord('n'):
        low_light=not low_light

    elif key==ord('f'):

        fullscreen=not fullscreen

        cv2.setWindowProperty(
            WINDOW,
            cv2.WND_PROP_FULLSCREEN,
            cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL
        )

cap.release()
cv2.destroyAllWindows()