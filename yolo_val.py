from ultralytics import YOLO

if __name__ == '__main__':

    model = YOLO("my_models/yolo11n.pt")
    data='person.yaml'

    train_result = model.train(
        data=data,
        imgsz=640,
        device="cuda",
        batch=10,
        workers=0,
        split="test"
    )

