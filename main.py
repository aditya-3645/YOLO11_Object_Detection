from ultralytics import YOLO
model = YOLO("yolo11n.pt")

results=model("images/image.png")

print(type(results))
print(len(results))

result = results[0]

print(result.boxes.cls[0])
print(result.boxes.conf[0])
print(result.boxes.xyxy[0])