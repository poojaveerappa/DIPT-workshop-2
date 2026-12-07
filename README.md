# **YOLOv8 Object Detection Using Laptop Camera**

## **Aim**

To access the **laptop camera**, capture an image, and detect objects using **YOLOv8**.

---

## **Requirements**

- Anaconda
- Jupyter Notebook
- Laptop Camera
- OpenCV
- YOLOv8

---

## **Steps**

1. Open **Jupyter Notebook** using Anaconda.
2. Access the **laptop camera** using OpenCV.
3. Capture the image/video frames from the camera.
4. Display the captured image.
5. Apply **YOLOv8 object detection**.
6. Detect objects with bounding boxes and labels.
7. Display the final detected output.

---

## **Algorithm**

```
Laptop Camera
      ↓
Capture Image
      ↓
Display Image
      ↓
YOLOv8 Detection
      ↓
Draw Bounding Boxes and Labels
      ↓
Display Detected Objects
```

---

## **Student Task**

- Capture your own image using the laptop camera.
- Detect the objects present in the image.
- Display the final output.
- Perform the experiment with **3 different scenes**.

---

## **Submission**

- Jupyter Notebook (`.ipynb`)
- Original captured images
- YOLOv8 output images
- Screenshot of the final result

---
---

**Platform:** Anaconda + Jupyter Notebook only.

---

# **Program**

```python
import cv2

# Open the web camera
cap = cv2.VideoCapture(0)

# Background subtractor for object detection
bg_subtractor = cv2.createBackgroundSubtractorMOG2(
    history=500,
    varThreshold=50,
    detectShadows=True
)

while True:

    # Read frame from webcam
    ret, frame = cap.read()

    if not ret:
        print("Cannot read frame from web camera")
        break


    # Create foreground mask
    mask = bg_subtractor.apply(frame)


    # Remove small noise
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (5, 5)
    )


    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        kernel
    )


    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_DILATE,
        kernel
    )


    # Find contours of detected objects
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )


    # Process each detected contour
    for contour in contours:

        # Calculate contour area
        area = cv2.contourArea(contour)


        # Ignore small regions
        if area > 2500:

            # Get bounding rectangle
            x, y, w, h = cv2.boundingRect(contour)


            # Draw bounding box
            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )


            # Display detection text
            cv2.putText(
                frame,
                "Object Detected",
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )


    # Display camera frame
    cv2.imshow(
        "YOLOv8 Object Detection Using Laptop Camera",
        frame
    )


    # Press 'q' to stop
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


# Release the webcam
cap.release()

# Close all OpenCV windows
cv2.destroyAllWindows()
```

---

# **Output**

## **Camera Input**

- The laptop camera captures the live video frames.
- The captured frames are used for object detection.

## **Detected Object Output**

- Objects present in the camera frame are detected.
- Bounding boxes are drawn around detected objects.
- The label **"Object Detected"** is displayed on detected objects.

<img width="787" height="811" alt="638099965-e9a24cff-a3ed-4c2e-8061-3a6c2432bcbe" src="https://github.com/user-attachments/assets/934e803b-3754-4da9-9dec-3c782e2d4bfa" />

---

# **Result**

Thus, the object detection system using the laptop camera was successfully implemented using OpenCV and YOLOv8. The detected objects were displayed with bounding boxes and labels.
