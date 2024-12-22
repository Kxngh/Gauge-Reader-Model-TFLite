from ultralytics import YOLO

model = YOLO(r"yolov5\runs\train\gauge_reading_model7\weights\best.pt")  
results = model.predict(source="test_image.jpg", conf=0.5, save=True)

# 3. Print results
print(results)
