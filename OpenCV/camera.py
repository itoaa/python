import numpy as np
import cv2 as cv
 
# cap = cv.VideoCapture(0)
cap = cv.VideoCapture(0, cv.CAP_DSHOW)
if not cap.isOpened():
    print("Cannot open camera")
    exit()
while True:
    # Capture frame-by-frame
    ret, frame = cap.read()
 
    # if frame is read correctly ret is True
    if not ret:
        print("Can't receive frame (stream end?). Exiting ...")
        break

    # Our operations on the frame come here
#    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    color = cv.cvtColor(frame, cv.COLOR_BGR2BGRA)

    # Resize the frame
    target_w = 320
    h, w = frame.shape[:2]
    target_h = int(h * target_w / w)
    small = cv.resize(frame, (target_w, target_h), interpolation=cv.INTER_AREA)

    # Display the resulting frame
    cv.imshow('frame (q to quit)', small)
    if cv.waitKey(1) == ord('q'):
        break
 
# When everything done, release the capture
cap.release()
cv.destroyAllWindows()