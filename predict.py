from ultralytics import YOLO

model = YOLO('/home/vhits/Documents/Merged_Xray_Dataset3/best12.pt')

results = model.predict(
    source='/home/vhits/Documents/Merged_Xray_Dataset3/test/images/image1_1175_png.rf.aad108f3739e48313c773ad1392a8966.jpg',
    conf=0.3,
    save=True
)

for r in results:
    boxes = r.boxes
    print(f"Detections: {len(boxes)}")
    for box in boxes:
        print(f"  Class: {int(box.cls)} | Confidence: {box.conf.item():.3f}")