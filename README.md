### EXP-12 – PROJECT: Face Detection with Haar Cascades

### NAME: DHIVYASHREE R  
### REGNO: 212225040077

## Aim

To write a Python program using OpenCV to perform the following image manipulations:

1. Extract ROI (Region of Interest) from an image using Bitwise AND.
2. Perform handwriting detection in an image.
3. Perform object detection with labels using MobileNet-SSD.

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

### I) ROI Segmentation in an Image using Bitwise AND

1. Import the required libraries.
2. Read the image using `cv2.imread()`.
3. Convert the image from BGR to RGB.
4. Display the original image.
5. Define the ROI coordinates.
6. Create a blank mask using `np.zeros_like()`.
7. Place the ROI on the mask.
8. Perform bitwise AND using `cv2.bitwise_and()`.
9. Display the segmented ROI.

### II) Handwriting Detection in an Image

1. Read the handwriting image.
2. Convert the image from BGR to RGB.
3. Display the original image.
4. Convert the image into grayscale.
5. Apply Gaussian Blur to reduce noise.
6. Apply Canny Edge Detection to identify edges.
7. Find contours in the edged image.
8. Filter contours based on area.
9. Draw bounding boxes around the detected regions.
10. Display the handwriting detection result.

### III) Object Detection with Labels in an Image using MobileNet-SSD

1. Import the required libraries.
2. Set the configuration file and weights file paths.
3. Load the pretrained MobileNet-SSD model using `cv2.dnn.readNetFromCaffe()`.
4. Create class labels for different objects.
5. Read the input image.
6. Convert the image into RGB.
7. Create a blob using `cv2.dnn.blobFromImage()`.
8. Set the model input and perform detection.
9. Check the confidence threshold.
10. Draw rectangles and labels around detected objects.
11. Display the final object detection image.

---

## Python Program

### I) ROI Segmentation in an Image using Bitwise AND

**1. Import Required Libraries**

```python
import cv2
import numpy as np
import matplotlib.pyplot as plt
```

**2. Read the Image and Convert into RGB**

```python
# Step 1: Read the image and convert the image into RGB
image = cv2.imread('me.jpeg')  # Replace with your image path
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
```

**3. Display the Original Image**

```python
# Step 2: Display the original image
plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis('on')
plt.show()
```

**4. Define ROI and Create Mask**

```python
# Step 4: Set the pixels to display the ROI (Region of Interest)
# Define the coordinates for the Region of Interest (ROI)
# (startY:endY, startX:endX)
roi = image[100:420, 200:550]  # ROI coordinates (adjust as needed)

# Create a blank mask of the same size as the original image
mask = np.zeros_like(image)

# Place the ROI on the mask
mask[100:420, 200:550] = roi
```

**5. Perform Bitwise AND Operation**

```python
# Step 5: Perform bitwise conjunction of the two arrays using bitwise_and
segmented_roi = cv2.bitwise_and(image, mask)
```

**6. Display the Segmented ROI**

```python
# Step 6: Display the segmented ROI from the image
segmented_roi_rgb = cv2.cvtColor(segmented_roi, cv2.COLOR_BGR2RGB)
plt.imshow(segmented_roi_rgb)
plt.title("Segmented ROI")
plt.axis('off')
plt.show()
```

---

### II) Handwriting Detection in an Image

**1. Import Required Libraries**

```python
import cv2
import numpy as np
import matplotlib.pyplot as plt
```

**2. Read the Image and Convert into RGB**

```python
# Step 1: Read the image and convert it to RGB for displaying
image = cv2.imread('hand.png')  # Replace with your actual image file path
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # Convert BGR to RGB
```

**3. Display the Original Image**

```python
# Original Image
plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis('off')
```

**4. Convert the Image into Grayscale**

```python
# Step 2: Convert the image to grayscale
gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)  # Convert to grayscale
```

**5. Apply Gaussian Blur**

```python
# Step 3: Apply Gaussian blur to reduce noise
blurred_image = cv2.GaussianBlur(gray_image, (5, 5), 0)  # Apply Gaussian blur (5x5 kernel)
```

**6. Apply Canny Edge Detection**

```python
# Step 5: Use Canny edge detector to find edges
edges = cv2.Canny(blurred_image, 50, 150)  # Detect edges using Canny (thresholds 50 and 150)
```

**7. Display Canny Edge Detection**

```python
# Canny Edge Detection
plt.imshow(edges, cmap='gray')
plt.title("Canny Edge Detection")
plt.axis('off')
```

**8. Find Contours**

```python
# Step 6: Find contours in the edged image
contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
```

**9. Draw Bounding Boxes**

```python
# Step 7: Filter contours based on area and draw bounding boxes
result_image = image.copy()  # Create a copy of the original image to draw bounding boxes
for contour in contours:
    if cv2.contourArea(contour) > 50:  # Filter out small areas
        x, y, w, h = cv2.boundingRect(contour)  # Get the bounding box for the contour
        cv2.rectangle(result_image, (x, y), (x + w, y + h), (0, 255, 0), 2)  # Draw the rectangle
```

**10. Display Handwriting Detection Result**

```python
# Handwriting Detection Result
plt.imshow(cv2.cvtColor(result_image, cv2.COLOR_BGR2RGB))
plt.title("Handwriting Detection")
plt.axis('off')
```

---

### III) Object Detection with Labels in an Image using MobileNet-SSD

**1. Import Required Libraries**

```python
import cv2
import numpy as np
import matplotlib.pyplot as plt
```

**2. Download and Set Model Files**

Download the MobileNet-SSD files from:

https://github.com/chuanqi305/MobileNet-SSD

```python
# Step 1: Set and add the config_file, weights to your folder
# Ensure you have the MobileNet-SSD files downloaded:
# Download: https://github.com/chuanqi305/MobileNet-SSD
```

**3. Set Configuration and Weights File Paths**

```python
config_file = r"C:\Users\Dhivyashree\Downloads\MobileNet-SSD-master\MobileNet-SSD-master\deploy.prototxt"
  # Path to the config file
weights = r"C:\Users\Dhivyashree\Downloads\MobileNet-SSD-master\MobileNet-SSD-master\mobilenet_iter_73000.caffemodel"  # Path to the weights file
```

**4. Load the Pretrained Model**

```python
# Step 2: Use a pretrained DNN model (MobileNet-SSD v3)
net = cv2.dnn.readNetFromCaffe(config_file, weights)
```

**5. Create Class Labels**

```python
# Step 4: Create a class label and print the same
class_labels = {0: 'background', 1: 'aeroplane', 2: 'bicycle', 3: 'bird', 4: 'boat',
                5: 'bottle', 6: 'bus', 7: 'car', 8: 'cat', 9: 'chair', 10: 'cow', 11: 'diningtable',
                12: 'dog', 13: 'horse', 14: 'motorbike', 15: 'person', 16: 'pottedplant', 17: 'sheep',
                18: 'sofa', 19: 'train', 20: 'tvmonitor'}
```

**6. Read the Input Image**

```python
# Step 5: Read the image
image = cv2.imread('me.jpeg')  # Replace with your image path
(h, w) = image.shape[:2]
```

**7. Convert Image into RGB**

```python
# Convert image to RGB for displaying with Matplotlib
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
```

**8. Create a Blob**

```python
# Create a blob for DNN processing
blob = cv2.dnn.blobFromImage(image, 0.007843, (300, 300), 127.5)
```

**9. Perform Object Detection**

```python
# Step 6: Set the model and threshold to 0.5
net.setInput(blob)
detections = net.forward()
```

**10. Draw Rectangles and Labels**

```python
# Step 7: Flatten the index, confidence
for i in range(detections.shape[2]):
    confidence = detections[0, 0, i, 2]

    if confidence > 0.5:  # Confidence threshold
        index = int(detections[0, 0, i, 1])  # Get class index
        label = class_labels[index]  # Get label name
        box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
        (startX, startY, endX, endY) = box.astype("int")
# Step 8: Draw rectangles and labels on the image
        cv2.rectangle(image_rgb, (startX, startY), (endX, endY), (0, 255, 0), 2)
        cv2.putText(image_rgb, label, (startX, startY - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
```

**11. Display Object Detection Result**

```python
# Step 9: Display the image using Matplotlib
plt.imshow(image_rgb)
plt.title("Object Detection with MobileNet-SSD")
plt.axis("off")
plt.show()
```

---

## Output

## Output



<img width="273" height="434" alt="image" src="https://github.com/user-attachments/assets/65873f06-2fcd-4d02-bea7-efbf99624bac" /></b>


<img width="227" height="410" alt="image" src="https://github.com/user-attachments/assets/076836a6-c32a-4e1c-b19c-e99e6da176aa" /></b>


<img width="457" height="410" alt="image" src="https://github.com/user-attachments/assets/93df587e-f33e-4f4d-bb64-63fd740e5b85" /></b>


<img width="457" height="410" alt="image" src="https://github.com/user-attachments/assets/af19e132-e49b-45c4-a804-a8d309a34f85" /></b>


<img width="457" height="410" alt="image" src="https://github.com/user-attachments/assets/f5a44272-3444-4fcf-885c-369c4712fbf3" /></b>


<img width="336" height="410" alt="image" src="https://github.com/user-attachments/assets/008c4035-8ca4-43a1-8dbb-5b387942daba" /></b>

## Result

Thus, the Python programs for ROI segmentation using Bitwise AND, handwriting detection using Canny Edge Detection, and object detection using MobileNet-SSD were executed using OpenCV and Matplotlib.

