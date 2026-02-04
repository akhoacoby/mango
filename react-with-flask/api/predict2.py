from .model1.image_predict import MangoDetector

def predict2(img):
    model = MangoDetector()
    model(img, save_path="output.jpg", show=False)