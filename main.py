from ultralytics import YOLO
model = YOLO("yolo11n.pt")
results=model("images/image.png")
print(type(results))
print(len(results))