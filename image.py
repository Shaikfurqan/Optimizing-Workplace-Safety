import cv2
from ultralytics import YOLO

# Load the trained model
model = YOLO("best.pt")

# Path to your image on desktop
image_path = r"C:\Users\Hp\Downloads\Workspace-Safety-Detection-using-YOLOv8-main\Workspace-Safety-Detection-using-YOLOv8-main\work.jpg"

# Run detection (only for helmets and vests: classes 12 & 16)
results = model(image_path, classes=[12, 16])

# Show the annotated image
annotated_img = results[0].plot()
cv2.imshow("PPE Detection", annotated_img)
cv2.waitKey(0)
cv2.destroyAllWindows()
