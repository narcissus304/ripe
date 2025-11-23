from ultralytics import YOLO

# 模型路径与数据集配置路径
model_path = 'yolov8s.pt'  # 用小模型，速度快
data_path = 'data.yaml'

if __name__ == '__main__':
    # 加载预训练模型
    model = YOLO(model_path)

    # 开始训练
    results = model.train(
        data=data_path,
        epochs=50,  # 先训50轮试试，不用500轮
        batch=4,  # 批次调小，避免电脑卡
        device='cpu',  # 如果有NVIDIA显卡，改成'0'；没有就用cpu
        workers=0,
        project='runs/detect',
        name='exp'
    )