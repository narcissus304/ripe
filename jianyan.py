from ultralytics import YOLO

# 加载模型
model = YOLO("best.pt")

# 打印模型类别信息（核心验证点）
print("模型包含的类别：", model.names)
print("类别数量：", len(model.names))