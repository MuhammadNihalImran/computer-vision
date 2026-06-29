import cv2
import time

cap = cv2.VideoCapture(0)
force = cv2.VideoWriter_fourcc(*'XVID')
out = cv2.VideoWriter('output.avi', force, 20.0, (640, 480))

while True:

    ret, frame = cap.read()
    out.write(frame)
    
    time.sleep(1/20)
    cv2.imshow('Video', frame)
    if cv2.waitKey(1) & 0xFF == ord('x'):
        break

out.release()
cv2.destroyAllWindows()