from pathlib import Path
import urllib.request
import cv2 as cv

# =============================================================================
# 1. MODELLINSTÄLLNING (YuNet för ansikte + ögon)
# =============================================================================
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


# =============================================================================
# 2. DYNAMISK SKALNING (håller ansiktet i YuNets optimala pixelspann)
# =============================================================================
class DynamicScaler:
    """
    Räknar ut vilken bredd detekteringsbilden ska skalas till för varje frame,
    så att det största ansiktet i bilden håller sig nära `ideal_face_px`.

    Bakgrund:
    - YuNet är tränad för ansikten mellan ~10x10 och ~300x300 pixlar.
    - Det optimala spannet för stabil ansikts- och ögondetektering är ~80-250 px.
    - Om ansiktet blir för stort (> 300 px) skalar vi NER bilden mer.
    - Om ansiktet blir för litet (< 80 px) skalar vi UPP bilden mot kameraupplösningen.
    """

    def __init__(
        self,
        start_w: int = 640,
        ideal_face_px: int = 160,
        min_w: int = 240,
        max_w: int = 1280,
        smoothing: float = 0.25,
        reset_after_misses: int = 15,
    ):
        self.start_w = float(start_w)
        self.ideal_face_px = float(ideal_face_px)
        self.min_w = min_w
        self.max_w = max_w
        self.smoothing = smoothing              # 0.1 = trög/mjuk, 1.0 = hoppar direkt
        self.reset_after_misses = reset_after_misses

        self.current_w = float(start_w)
        self.missed_frames = 0

    def get_detection_size(self, frame_w: int, frame_h: int) -> tuple[int, int]:
        """Returnerar (det_w, det_h) avrundat till multipel av 16 px."""
        upper = min(self.max_w, frame_w)
        clamped = max(self.min_w, min(upper, self.current_w))
        # Avrundning till närmaste 16 px hindrar att detektorn omallokerar vid 1 px skakning
        det_w = max(16, int(round(clamped / 16) * 16))
        det_h = max(16, int(frame_h * det_w / frame_w))
        return det_w, det_h

    def update(self, det_w: int, faces) -> float | None:
        """
        Uppdaterar målbredden inför nästa frame utifrån största hittade ansiktet.
        Returnerar ansiktets storlek i pixlar (eller None om inget ansikte hittades).
        """
        if faces is not None and len(faces) > 0:
            self.missed_frames = 0

            # Välj det största ansiktet som referens för skalningen
            main_face = max(faces, key=lambda f: f[2] * f[3])
            face_px = max(float(main_face[2]), float(main_face[3]))

            if face_px > 0:
                # Om ansiktet är dubbelt så stort som idealet vill vi halvera det_w (och tvärtom)
                desired_w = det_w * (self.ideal_face_px / face_px)
                # Mjuk övergång varje frame (exponentiellt glidande medelvärde)
                self.current_w = (
                    self.current_w * (1.0 - self.smoothing)
                    + desired_w * self.smoothing
                )
            return face_px

        # Inget ansikte hittades: glid sakta tillbaka mot startbredden efter en stund
        self.missed_frames += 1
        if self.missed_frames > self.reset_after_misses:
            self.current_w = self.current_w * 0.9 + self.start_w * 0.1
        return None


# =============================================================================
# 3. KAMERA OCH HUVUDLOOP
# =============================================================================
# Open the camera (DirectShow undviker MSMF-problem på Windows)
# cap = cv.VideoCapture(0)
cap = cv.VideoCapture(0, cv.CAP_DSHOW)
if not cap.isOpened():
    print("Cannot open camera")
    exit()

DISPLAY_W = 640  # Fast bredd på visningsfönstret så fönstret inte hoppar i storlek
scaler = DynamicScaler(start_w=640, ideal_face_px=160, min_w=240, max_w=1280, smoothing=0.25)
last_det_size = None

while True:
    # Capture frame-by-frame
    ret, frame = cap.read()

    # if frame is read correctly ret is True
    if not ret:
        print("Can't receive frame (stream end?). Exiting ...")
        break

    h, w = frame.shape[:2]

    # --- DYNAMISK DEL: räkna ut och skala bilden för detektering ---
    det_w, det_h = scaler.get_detection_size(w, h)
    det_img = cv.resize(frame, (det_w, det_h), interpolation=cv.INTER_AREA)

    # Uppdatera detektorns indatastorlek bara när storleken faktiskt ändrats
    if last_det_size != (det_w, det_h):
        detector.setInputSize((det_w, det_h))
        last_det_size = (det_w, det_h)

    # Our operations on the frame come here: detect faces and eyes
    _, faces = detector.detect(det_img)

    # --- DYNAMISK DEL: justera nästa frames upplösning utifrån ansiktsstorleken ---
    face_px = scaler.update(det_w, faces)

    # Förbered visningsbild i fast bredd och räkna ut skalfaktor från det_img -> display
    disp_h = int(h * DISPLAY_W / w)
    display = det_img.copy() if det_w == DISPLAY_W else cv.resize(
        frame, (DISPLAY_W, disp_h), interpolation=cv.INTER_AREA
    )
    scale = DISPLAY_W / det_w

    # Rita ut hittade ansikten och ögon på visningsbilden
    if faces is not None:
        for face in faces:
            x, y, bw, bh = (face[0:4] * scale).astype(int)
            right_eye = tuple((face[4:6] * scale).astype(int))
            left_eye = tuple((face[6:8] * scale).astype(int))
            score = face[14]

            # Rita ansiktsram och säkerhetspoäng
            cv.rectangle(display, (x, y), (x + bw, y + bh), (0, 255, 0), 2)
            cv.putText(
                display,
                f"{score:.2f}",
                (x, max(y - 8, 12)),
                cv.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                1,
            )

            # Rita markeringar för höger och vänster öga
            cv.circle(display, right_eye, 5, (255, 255, 0), 2)
            cv.circle(display, left_eye, 5, (255, 255, 0), 2)

    # Visa live-status för den dynamiska skalningen uppe till vänster
    face_text = f"{int(face_px)} px" if face_px is not None else "-"
    cv.putText(
        display,
        f"ScanRes: {det_w}x{det_h} | face: {face_text}",
        (10, 24),
        cv.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 255),
        2,
    )

    # Display the resulting frame
    cv.imshow(f"frame (q to quit) - OpenCV {cv.__version__}", display)
    if cv.waitKey(1) == ord("q"):
        break

# When everything done, release the capture
cap.release()
cv.destroyAllWindows()