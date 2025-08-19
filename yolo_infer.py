import cv2

from ultralytics import YOLO

if __name__ == '__main__':
    source = r"E:\google\drowning-detection-dataset-main\drowning-detection-dataset-main\self-made dataset\images\val\011165.jpg"
    model = YOLO("my_models/yolo11n.pt")
    model.predict(source,conf=0.8,show=True)

    cv2.waitKey()