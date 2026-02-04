from ultralytics import YOLO

if __name__ == "__main__":
    # Create a new YOLO model and load
    # model = YOLO("yolo11n.yaml")
    model = YOLO("yolo11n.pt")

    # Train the model 
    model.train(data="config.yaml", epochs=40, batch=4)

    # Evaluate the model's performance on the validation set
    model.val()

