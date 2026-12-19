from pathlib import Path
import urllib.request
import cv2 as cv

# Ladda ner YuNet-modellen om den inte redan finns bredvid skriptet
MODEL_PATH = Path(__file__).with_name("face_detection_yunet_2026may.onnx")
MODEL_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2026may.onnx"
)

if not MODEL_PATH.exists():
    print("Laddar ner YuNet-modellen...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

# Skapa ansiktsdetektorn (320x320 är bara en startstorlek tills första bilden lästs in)
detector = cv.FaceDetectorYN.create(
    model=str(MODEL_PATH),
    config="",
    input_size=(320, 320),
    score_threshold=0.8,
    nms_threshold=0.3,
    top_k=5000,
)

# Open the camera (DirectShow undviker MSMF-problem på Windows)
# cap = cv.VideoCapture(0)
cap = cv.VideoCapture(0, cv.CAP_DSHOW)
if not cap.isOpened():
    print("Cannot open camera")
    exit()

target_w = 640
last_size = None

while True:
    # Capture frame-by-frame
    ret, frame = cap.read()

    # if frame is read correctly ret is True
    if not ret:
        print("Can't receive frame (stream end?). Exiting ...")
        break

    # Resize the frame
    h, w = frame.shape[:2]
    target_h = int(h * target_w / w)
    small = cv.resize(frame, (target_w, target_h), interpolation=cv.INTER_AREA)

    # Uppdatera detektorns indatastorlek så den matchar den nedskalade bilden
    if last_size != (target_w, target_h):
        detector.setInputSize((target_w, target_h))
        last_size = (target_w, target_h)

    # Our operations on the frame come here: detect faces and eyes
    _, faces = detector.detect(small)
    if faces is not None:
        for face in faces:
            x, y, bw, bh = face[0:4].astype(int)
            right_eye = tuple(face[4:6].astype(int))
            left_eye = tuple(face[6:8].astype(int))
            score = face[14]

            # Rita ansiktsram och säkerhetspoäng
            cv.rectangle(small, (x, y), (x + bw, y + bh), (0, 255, 0), 2)
            cv.putText(
                small,
                f"{score:.2f}",
                (x, max(y - 8, 12)),
                cv.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                1,
            )

            # Rita markeringar för höger och vänster öga
            cv.circle(small, right_eye, 5, (255, 255, 0), 2)
            cv.circle(small, left_eye, 5, (255, 255, 0), 2)

    # Display the resulting frame
    cv.imshow(f"frame (q to quit) - OpenCV {cv.__version__}", small)
    if cv.waitKey(1) == ord("q"):
        break

# When everything done, release the capture
cap.release()
cv.destroyAllWindows()