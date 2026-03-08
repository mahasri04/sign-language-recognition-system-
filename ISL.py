import cv2
import numpy as np
from keras.models import load_model
model = load_model("model.h5")
labels = [
    "A","B","C","D","E","F","G","H","I","J",
    "K","L","M","N","O","P","Q","R","S","T",
    "U","V","W","X","Y","Z"
]
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Webcam not detected")
    exit()
print("✅ Webcam started. Press Q to exit.")
while True:
    ret, frame = cap.read()
    if not ret:
        break
    # Flip for mirror view
    frame = cv2.flip(frame, 1)

    # ROI (Region of Interest)   
    x1, y1, x2, y2 = 100, 100, 350, 350
    roi = frame[y1:y2, x1:x2]

    # Draw ROI box
    cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)

    # PREPROCESSING
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5,5), 2)
    _, thresh = cv2.threshold(blur, 70, 255, cv2.THRESH_BINARY_INV)

    # Resize to 28x28
    img = cv2.resize(thresh, (28, 28))

    # Normalize
    img = img / 255.0

    # Flatten to (1, 784) 
    img = img.reshape(1, 784)

    # PREDICTION

    prediction = model.predict(img, verbose=0)
    class_id = np.argmax(prediction)
    confidence = np.max(prediction)

    if confidence > 0.6:
        text = f"{labels[class_id]} ({confidence*100:.1f}%)"
    else:
        text = "No Sign"

    # -------------------------------
    # DISPLAY
    # -------------------------------
    cv2.putText(frame, text, (100, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 1,
                (0, 0, 255), 2)

    cv2.imshow("Sign Language Detection (Press Q to Exit)", frame)
    cv2.imshow("Threshold", thresh)

    # EXIT

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# CLEANUP

cap.release()
cv2.destroyAllWindows()
