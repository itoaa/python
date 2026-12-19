from pathlib import Path
import urllib.request
import cv2 as cv
import numpy as np
import onnxruntime as ort

# Modellfiler: YuNet hittar ansiktet (samma som i camera.py),
# MobileGaze ResNet-34 (L2CS-Net i ONNX, ~81,6 MB) ger högst precision i serien (~11,3 deg MAE).
FACE_MODEL = Path("face_detection_yunet_2026may.onnx")
FACE_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2026may.onnx"
)
GAZE_MODEL = Path("resnet34_gaze.onnx")
GAZE_URL = (
    "https://github.com/yakhyo/gaze-estimation/releases/download/"
    "weights/resnet34_gaze.onnx"
)


def ensure_model(path: Path, url: str) -> str:
    """Laddar ner en ONNX-modell om den inte redan finns lokalt."""
    if not path.exists():
        print(f"Laddar ner {path.name}...")
        urllib.request.urlretrieve(url, path)
    return str(path)


class GazeEstimator:
    """
    Kapslar in L2CS-Net (MobileGaze ONNX) för 3D-blickriktning från en ansiktsbild.
    - Indata: RGB-bild skalad till 448x448 och ImageNet-normaliserad (modellens krav).
    - Utdata: (yaw, pitch) i radianer, avkodat från 90 vinkelklasser (4 grader/klass, -180..+180).
    """

    def __init__(self, model_path: str) -> None:
        self.session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]
        self.idx_tensor = np.arange(90, dtype=np.float32)
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def estimate(self, face_bgr: np.ndarray) -> tuple[float, float]:
        # Förbehandling enligt L2CS-Net: BGR -> RGB, 448x448, normalisering, NCHW.
        img = cv.cvtColor(face_bgr, cv.COLOR_BGR2RGB)
        img = cv.resize(img, (448, 448), interpolation=cv.INTER_AREA)
        img = (img.astype(np.float32) / 255.0 - self.mean) / self.std
        tensor = np.expand_dims(np.transpose(img, (2, 0, 1)), axis=0)

        yaw_logits, pitch_logits = self.session.run(self.output_names, {self.input_name: tensor})

        # Softmax + väntevärde över 90 klasser ger jämn vinkel i grader -> radianer.
        yaw_probs = self._softmax(yaw_logits)
        pitch_probs = self._softmax(pitch_logits)
        yaw_deg = float(np.sum(yaw_probs * self.idx_tensor) * 4.0 - 180.0)
        pitch_deg = float(np.sum(pitch_probs * self.idx_tensor) * 4.0 - 180.0)
        return np.radians(yaw_deg), np.radians(pitch_deg)

    @staticmethod
    def _softmax(x: np.ndarray) -> np.ndarray:
        e = np.exp(x - np.max(x, axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)


# --- EXPONENTIELLT GLIDANDE MEDELVÄRDESFILTER (EMA) ---
class GazeSmoother:
    """
    Dämpar bildrute-till-bildrute-brus i blickriktningen med ett EMA-filter.
    - alpha nära 0 (t.ex. 0.15): mycket mjuk pil men tydligare fördröjning vid snabba blickskiften.
    - alpha nära 1 (t.ex. 0.50): snabb respons men mer darr i pilen.
    - 0.25 är en bra startpunkt vid normal webbkamera-FPS.
    """

    def __init__(self, alpha: float = 0.20) -> None:
        self.alpha = alpha
        self._yaw: float | None = None
        self._pitch: float | None = None

    def update(self, yaw: float, pitch: float) -> tuple[float, float]:
        if self._yaw is None or self._pitch is None:
            # Första träffen initierar filtret direkt så pilen inte startar från noll.
            self._yaw, self._pitch = yaw, pitch
        else:
            a = self.alpha
            self._yaw = a * yaw + (1.0 - a) * self._yaw
            self._pitch = a * pitch + (1.0 - a) * self._pitch
        return self._yaw, self._pitch

    def reset(self) -> None:
        # Nollställ när inget ansikte syns så att gammal blick inte "hänger kvar" när du kommer tillbaka.
        self._yaw = None
        self._pitch = None
# --- SLUT EMA-FILTER ---


def draw_gaze_arrow(
    frame: np.ndarray,
    box: tuple[int, int, int, int],
    yaw: float,
    pitch: float,
    alpha: float,
) -> None:
    """Ritar ansiktsram, blickpil och läsbara vinklar i grader ovanpå visningsbilden."""
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    length = max(60, x2 - x1)

    dx = int(-length * np.sin(yaw) * np.cos(pitch))
    dy = int(-length * np.sin(pitch))

    cv.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv.circle(frame, (cx, cy), 4, (0, 0, 255), -1)
    cv.arrowedLine(frame, (cx, cy), (cx + dx, cy + dy), (0, 0, 255), 3, cv.LINE_AA, tipLength=0.25)

    label = f"Yaw: {np.degrees(yaw):+5.1f} deg | Pitch: {np.degrees(pitch):+5.1f} deg | EMA: {alpha:.2f}"
    cv.putText(frame, label, (x1, max(24, y1 - 10)), cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)


def main() -> None:
    face_detector = cv.FaceDetectorYN.create(ensure_model(FACE_MODEL, FACE_URL), "", (320, 320))
    gaze_estimator = GazeEstimator(ensure_model(GAZE_MODEL, GAZE_URL))
    gaze_smoother = GazeSmoother(alpha=0.25)

    # CAP_DSHOW undviker Windows MSMF-felet (-2147024809) på din dator.
    cap = cv.VideoCapture(0, cv.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError("Kunde inte öppna webbkameran.")

    window_title = f"Gaze Demo - L2CS-Net ResNet34 (OpenCV {cv.__version__})"

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            # Spegelvänd bilden så att det känns naturligt när du tittar åt höger/vänster.
            frame = cv.flip(frame, 1)

            # Fast visningsbredd 640 px med INTER_AREA för bra bildkvalitet vid nedskalning.
            h, w = frame.shape[:2]
            display_w = 640
            display_h = int(h * display_w / w)
            view = cv.resize(frame, (display_w, display_h), interpolation=cv.INTER_AREA)

            face_detector.setInputSize((display_w, display_h))
            _, faces = face_detector.detect(view)

            if faces is not None and len(faces) > 0:
                # Använd det största/närmaste ansiktet så att EMA-filtret följer en stabil person.
                main_face = max(faces, key=lambda f: f[2] * f[3])
                x, y, bw, bh = map(int, main_face[:4])
                x1, y1 = max(0, x), max(0, y)
                x2, y2 = min(display_w, x + bw), min(display_h, y + bh)
                crop = view[y1:y2, x1:x2]

                if crop.size > 0:
                    raw_yaw, raw_pitch = gaze_estimator.estimate(crop)
                    smooth_yaw, smooth_pitch = gaze_smoother.update(raw_yaw, raw_pitch)
                    draw_gaze_arrow(view, (x1, y1, x2, y2), smooth_yaw, smooth_pitch, gaze_smoother.alpha)
            else:
                gaze_smoother.reset()

            cv.imshow(window_title, view)
            if cv.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv.destroyAllWindows()


if __name__ == "__main__":
    main()