from ultralytics import YOLO

if __name__ == '__main__':


    model = YOLO("my_models/yolo11n.pt")
    #model = YOLO("yolo11.yaml")

    model.train(
        data="person.yaml",
        epochs=100,
        imgsz=640,
        device="cuda",
        workers=0,
        batch=10,
        optimizer='SGD',
        close_mosaic=10,
        resume=False,
        project='runs/train',
        name='exp',
        single_cls=False,
        cache=False,
    )

