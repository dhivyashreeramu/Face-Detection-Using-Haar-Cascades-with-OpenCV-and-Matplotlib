### EXP-12 -PROJECT: Face Detection with Haar Cascades
### NAME: DHIVYASHREE R
### REGNO:212225040077
## Aim

To write a Python program using OpenCV to perform the following image manipulations:

1. Extract ROI (Region of Interest) from an image.
2. Perform face detection using Haar Cascades in static images.
3. Perform eye detection in images.
4. Perform face detection with labels in real-time video from a webcam.

## Software Required

- Anaconda – Python 3.7 or above
- OpenCV (`opencv-python`)
- NumPy
- Matplotlib
- Jupyter Notebook or any Python IDE (VS Code, PyCharm)

## Installation

Install the required libraries using:

```bash
pip install opencv-python numpy matplotlib
```

## Algorithm

### I) Load and Display Images

1. Import the necessary libraries: `cv2`, `numpy` and `matplotlib.pyplot`.
2. Read the image using `cv2.imread()`.
3. Convert the image from BGR to RGB.
4. Display the image using `plt.imshow()`.

### II) Load Haar Cascade Classifiers

1. Load the face cascade XML file.
2. Load the eye cascade XML file.
3. Use OpenCV's built-in Haar Cascade files.

### III) Extract ROI from an Image

1. Read the input image.
2. Define the ROI coordinates.
3. Extract the required region from the image.
4. Display the extracted ROI using Matplotlib.

### IV) Perform Face Detection in Images

1. Define a function `detect_face()`.
2. Copy the input image.
3. Convert the image into grayscale.
4. Use `face_cascade.detectMultiScale()` to detect faces.
5. Draw white rectangles around detected faces.
6. Return the processed image.

### V) Perform Eye Detection in Images

1. Define a function `detect_eyes()`.
2. Copy the input image.
3. Convert the image into grayscale.
4. Use `eye_cascade.detectMultiScale()` to detect eyes.
5. Draw white rectangles around detected eyes.
6. Return the processed image.

### VI) Perform Face Detection on Real-Time Webcam Video

1. Capture video using `cv2.VideoCapture(0)`.
2. Read video frames continuously.
3. Convert each frame into grayscale.
4. Detect faces using the Haar Cascade classifier.
5. Draw rectangles and labels around detected faces.
6. Display the video using `cv2.imshow()`.
7. Press ESC to exit the video.
8. Release the camera and close all OpenCV windows.

---

## Python Program

### 1. Import Required Libraries

```python
import cv2
import numpy as np
import matplotlib.pyplot as plt
```

### 2. Load Haar Cascade Classifiers

```python
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

eye_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_eye.xml'
)
```

### 3. Read and Display Original Image

```python
img = cv2.imread('me.jpeg')

img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

plt.imshow(img_rgb)
plt.title("Original Image")
plt.axis("on")
plt.show()
```

### 4. Extract ROI from an Image

```python
roi = img[100:420, 200:550]

plt.imshow(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
plt.title("Region of Interest")
plt.axis("on")
plt.show()
```

### 5. Face Detection in Static Images

```python
def detect_face(img):
    result = img.copy()

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray, 1.3, 5
    )

    for (x, y, w, h) in faces:
        cv2.rectangle(
            result,
            (x, y),
            (x+w, y+h),
            (255, 255, 255),
            10
        )

    return result
```

### 6. Display Face Detection Result

```python
face_img = detect_face(img)

face_rgb = cv2.cvtColor(
    face_img, cv2.COLOR_BGR2RGB
)

plt.imshow(face_rgb)
plt.title("Face Detection")
plt.axis("off")
plt.show()
```

### 7. Eye Detection in Images

```python
def detect_eyes(img):
    result = img.copy()

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    eyes = eye_cascade.detectMultiScale(
        gray, 1.3, 5
    )

    for (x, y, w, h) in eyes:
        cv2.rectangle(
            result,
            (x, y),
            (x+w, y+h),
            (255, 255, 255),
            10
        )

    return result
```

### 8. Display Eye Detection Result

```python
eye_img = detect_eyes(img)

eye_rgb = cv2.cvtColor(
    eye_img, cv2.COLOR_BGR2RGB
)

plt.imshow(eye_rgb)
plt.title("Eye Detection")
plt.axis("off")
plt.show()
```

### 9. Real-Time Face Detection Using Webcam

```python
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()

    if not ret:
        break

    gray = cv2.cvtColor(
        frame, cv2.COLOR_BGR2GRAY
    )

    faces = face_cascade.detectMultiScale(
        gray, 1.3, 5
    )

    for (x, y, w, h) in faces:
        cv2.rectangle(
            frame,
            (x, y),
            (x+w, y+h),
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            "Face Detected",
            (x, y-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0),
            2
        )

    cv2.imshow("Face Detection", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
```

---

## Output

# 1.original image
<img width="273" height="434" alt="image" src="https://github.com/user-attachments/assets/65873f06-2fcd-4d02-bea7-efbf99624bac" />
# 2.segmented ROI
<img width="227" height="410" alt="image" src="https://github.com/user-attachments/assets/076836a6-c32a-4e1c-b19c-e99e6da176aa" />
# 3. origimal handwritten 
<img width="457" height="410" alt="image" src="https://github.com/user-attachments/assets/93df587e-f33e-4f4d-bb64-63fd740e5b85" />
# 4.canny edge detection 
<img width="457" height="410" alt="image" src="https://github.com/user-attachments/assets/af19e132-e49b-45c4-a804-a8d309a34f85" />
# 5. handwritting detection 
<img width="457" height="410" alt="image" src="https://github.com/user-attachments/assets/f5a44272-3444-4fcf-885c-369c4712fbf3" />
# 6.object detection with mobilenet SSD
<img width="336" height="410" alt="image" src="https://github.com/user-attachments/assets/008c4035-8ca4-43a1-8dbb-5b387942daba" />

## Result

Thus, the Python program for ROI extraction, face detection using Haar Cascades, eye detection and real-time face detection using a webcam was successfully executed using OpenCV and Matplotlib.
