from ultralytics import YOLO

def predict(img):
    model = YOLO(r".\runs\detect\train3\weights\best.pt")

    # Run  inference on an image
    results = model(img,conf=0.05)

    #print(results[0].boxes)

    # results[0].show()
    results[0].save(filename="output.jpg")




