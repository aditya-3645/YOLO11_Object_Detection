from ultralytics import YOLO
model = YOLO("yolo11n.pt")

results=model("images/image.png")

print(type(results))
print(len(results))

result = results[0]

print(type(result))
print(result)
print(result.boxes)