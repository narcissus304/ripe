import sys
import os
import datetime
import csv
import cv2
import numpy as np
from ultralytics import YOLO
from PyQt5.QtCore import Qt, QTimer, QThread, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap, QIcon
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QHBoxLayout, QVBoxLayout,
    QGroupBox, QLabel, QPushButton, QSlider, QComboBox, QTableWidget,
    QTableWidgetItem, QFileDialog, QMessageBox, QHeaderView, QFormLayout,
    QStyledItemDelegate
)


# 表格内容居中代理
class CenteredDelegate(QStyledItemDelegate):
    def initStyleOption(self, option, index):
        super().initStyleOption(option, index)
        option.displayAlignment = Qt.AlignCenter


# 检测线程（避免UI卡顿）
class DetectionThread(QThread):
    result_signal = pyqtSignal(object, np.ndarray)  # 结果、标注图
    error_signal = pyqtSignal(str)

    def __init__(self, model, image, conf_threshold, iou_threshold):
        super().__init__()
        self.model = model
        self.image = image
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold

    def run(self):
        try:
            results = self.model.predict(
                self.image,
                conf=self.conf_threshold,
                iou=self.iou_threshold,
                verbose=False,
                imgsz=640,
                device='cpu'
            )
            result = results[0]
            annotated_img = result.plot(line_width=2, font_size=12)
            self.result_signal.emit(result, annotated_img)
        except Exception as e:
            self.error_signal.emit(str(e))


class MaturityDetectionWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("高精度成熟度检测系统（结果保存至output）")
        self.setGeometry(100, 100, 1500, 900)
        self.setWindowIcon(QIcon.fromTheme("camera"))

        # 初始化核心变量
        self.model = None
        self.model_path = ""
        self.cap = None
        self.timer = QTimer()
        self.timer.setInterval(30)
        self.detection_thread = None

        # 检测参数
        self.conf_threshold = 0.3
        self.iou_threshold = 0.45

        # ========== 适配6类模型：映射英文类别到中文 ==========
        self.maturity_classes = {
            0: "c-半熟",  # c-half-riped
            1: "c-成熟",  # c-riped
            2: "c-未熟",  # c-unriped
            3: "n-半熟",  # n-half-riped
            4: "n-成熟",  # n-riped
            5: "n-未熟"  # n-unriped
        }

        # 新增：初始化保存相关属性，避免"属性不存在"错误
        self.current_result = None       # 标注后的图像
        self.current_image = None        # 原始图像
        self.current_filename = ""       # 原始文件名

        # 确保output目录存在
        self.output_dir = "output"
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)

        self.init_ui()

    def init_ui(self):
        """初始化UI界面"""
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)
        main_layout.setContentsMargins(20, 20, 20, 20)
        main_layout.setSpacing(20)

        # ========== 左侧：图像显示区域 ==========
        left_layout = QVBoxLayout()

        # 原始图像
        self.original_group = QGroupBox("原始图像")
        self.original_label = QLabel()
        self.original_label.setAlignment(Qt.AlignCenter)
        self.original_label.setStyleSheet("background-color: #f8f8f8; border: 1px solid #ddd;")
        self.original_label.setMinimumHeight(400)
        original_layout = QVBoxLayout(self.original_group)
        original_layout.addWidget(self.original_label)
        left_layout.addWidget(self.original_group)

        # 检测结果图像
        self.result_group = QGroupBox("成熟度检测结果（6类别）")
        self.result_label = QLabel()
        self.result_label.setAlignment(Qt.AlignCenter)
        self.result_label.setStyleSheet("background-color: #f8f8f8; border: 1px solid #ddd;")
        self.result_label.setMinimumHeight(400)
        result_layout = QVBoxLayout(self.result_group)
        result_layout.addWidget(self.result_label)
        left_layout.addWidget(self.result_group)

        main_layout.addLayout(left_layout, stretch=3)

        # ========== 右侧：控制区域 ==========
        right_layout = QVBoxLayout()

        # 1. 模型设置
        model_group = QGroupBox("模型配置（6类别）")
        model_layout = QVBoxLayout(model_group)

        self.model_combo = QComboBox()
        pt_files = [f for f in os.listdir() if f.endswith('.pt')]
        if pt_files:
            self.model_combo.addItems(pt_files)
        else:
            self.model_combo.addItem("best.pt")
        self.load_model_btn = QPushButton("加载检测模型")
        self.load_model_btn.setStyleSheet("""
            QPushButton {
                background-color: #2196F3;
                color: white;
                padding: 10px;
                border: none;
                border-radius: 5px;
            }
            QPushButton:hover {
                background-color: #1976D2;
            }
        """)
        self.load_model_btn.clicked.connect(self.load_model)

        model_layout.addWidget(self.model_combo)
        model_layout.addWidget(self.load_model_btn)
        right_layout.addWidget(model_group)

        # 2. 检测参数设置
        param_group = QGroupBox("检测参数（保证准确率）")
        param_layout = QFormLayout(param_group)

        # 置信度阈值滑块
        self.conf_slider = QSlider(Qt.Horizontal)
        self.conf_slider.setRange(10, 90)
        self.conf_slider.setValue(int(self.conf_threshold * 100))
        self.conf_label = QLabel(f"{self.conf_threshold:.2f}")
        self.conf_label.setAlignment(Qt.AlignCenter)
        self.conf_slider.valueChanged.connect(self.update_conf)

        # IoU阈值滑块
        self.iou_slider = QSlider(Qt.Horizontal)
        self.iou_slider.setRange(10, 90)
        self.iou_slider.setValue(int(self.iou_threshold * 100))
        self.iou_label = QLabel(f"{self.iou_threshold:.2f}")
        self.iou_label.setAlignment(Qt.AlignCenter)
        self.iou_slider.valueChanged.connect(self.update_iou)

        param_layout.addRow("置信度阈值（越高越严格）:", self.conf_slider)
        param_layout.addRow("当前值:", self.conf_label)
        param_layout.addRow("IoU阈值（越低去重越强）:", self.iou_slider)
        param_layout.addRow("当前值:", self.iou_label)
        right_layout.addWidget(param_group)

        # 3. 功能按钮
        btn_group = QGroupBox("检测功能")
        btn_layout = QVBoxLayout(btn_group)

        self.img_btn = QPushButton("图片检测")
        self.video_btn = QPushButton("视频检测")
        self.camera_btn = QPushButton("摄像头检测")
        self.stop_btn = QPushButton("停止检测")
        self.save_btn = QPushButton("保存结果（至output）")

        # 按钮样式
        btn_style = """
            QPushButton {
                background-color: #4CAF50;
                color: white;
                padding: 10px;
                border: none;
                border-radius: 5px;
                margin: 5px 0;
            }
            QPushButton:hover {
                background-color: #388E3C;
            }
            QPushButton:disabled {
                background-color: #cccccc;
            }
        """
        for btn in [self.img_btn, self.video_btn, self.camera_btn, self.stop_btn, self.save_btn]:
            btn.setStyleSheet(btn_style)
            btn_layout.addWidget(btn)

        self.stop_btn.setEnabled(False)
        self.save_btn.setEnabled(False)

        # 按钮信号连接
        self.img_btn.clicked.connect(self.detect_image)
        self.video_btn.clicked.connect(self.detect_video)
        self.camera_btn.clicked.connect(self.detect_camera)
        self.stop_btn.clicked.connect(self.stop_detection)
        self.save_btn.clicked.connect(self.save_result_to_output)

        right_layout.addWidget(btn_group)

        # 4. 结果表格（适配6类别）
        self.table_group = QGroupBox("成熟度检测详情（6类别：c/n-未熟/半熟/成熟）")
        table_layout = QVBoxLayout(self.table_group)

        self.result_table = QTableWidget()
        self.result_table.setColumnCount(5)
        self.result_table.setHorizontalHeaderLabels([
            "序号", "成熟度类别", "置信度", "位置坐标", "目标面积"
        ])
        self.result_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.result_table.verticalHeader().setVisible(False)
        self.result_table.setItemDelegate(CenteredDelegate(self.result_table))
        self.result_table.setStyleSheet("""
            QTableWidget {
                border: 1px solid #ddd;
                alternate-background-color: #f5f5f5;
            }
            QHeaderView::section {
                background-color: #2196F3;
                color: white;
                padding: 8px;
            }
        """)

        table_layout.addWidget(self.result_table)
        right_layout.addWidget(self.table_group, stretch=1)

        main_layout.addLayout(right_layout, stretch=1)

        # 状态栏（显示6类别说明）
        self.status_bar = self.statusBar()
        self.status_bar.setStyleSheet("QStatusBar { padding: 5px; }")
        self.status_bar.showMessage(f"结果将自动保存至：{os.path.abspath(self.output_dir)} | 6类别：c/n-未熟/半熟/成熟")

    def load_model(self):
        """加载YOLO模型（适配6类别）"""
        self.model_path = self.model_combo.currentText()
        if not os.path.exists(self.model_path):
            QMessageBox.critical(self, "错误", f"模型文件不存在：{self.model_path}")
            return

        try:
            self.model = YOLO(self.model_path)
            if hasattr(self.model, 'names') and len(self.model.names) > 0:
                # 验证模型类别数量是否匹配6类
                if len(self.model.names) == 6:
                    self.status_bar.showMessage(
                        f"模型加载成功！6类别匹配：{list(self.model.names.values())} | 结果保存至output", 5000)
                else:
                    QMessageBox.warning(self, "警告",
                                        f"模型类别数为{len(self.model.names)}，当前配置为6类别（c/n-未熟/半熟/成熟）")

                self.img_btn.setEnabled(True)
                self.video_btn.setEnabled(True)
                self.camera_btn.setEnabled(True)
            else:
                QMessageBox.warning(self, "警告", "模型类别信息异常，请检查模型文件")
        except Exception as e:
            QMessageBox.critical(self, "错误", f"模型加载失败：{str(e)}")

    def update_conf(self):
        """更新置信度阈值"""
        self.conf_threshold = self.conf_slider.value() / 100
        self.conf_label.setText(f"{self.conf_threshold:.2f}")

    def update_iou(self):
        """更新IoU阈值"""
        self.iou_threshold = self.iou_slider.value() / 100
        self.iou_label.setText(f"{self.iou_threshold:.2f}")

    def display_image(self, img, label):
        """图像显示（修正颜色转换逻辑，确保显示与保存一致）"""
        # YOLO plot返回的是BGR格式，直接转RGB用于Qt显示
        rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_img.shape
        bytes_per_line = ch * w
        qt_img = QImage(rgb_img.data, w, h, bytes_per_line, QImage.Format_RGB888)
        scaled_img = qt_img.scaled(label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        label.setPixmap(QPixmap.fromImage(scaled_img))

    def update_result_table(self, result):
        """更新结果表格（适配6类别）"""
        self.result_table.setRowCount(0)
        if result is None or len(result.boxes) == 0:
            return

        for idx, box in enumerate(result.boxes):
            cls_id = int(box.cls[0])
            # 映射6类英文到中文
            cls_name = self.maturity_classes.get(cls_id, f"类别{cls_id}")
            conf = round(float(box.conf[0]), 3)
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            area = (x2 - x1) * (y2 - y1)

            row = self.result_table.rowCount()
            self.result_table.insertRow(row)
            self.result_table.setItem(row, 0, QTableWidgetItem(str(idx + 1)))
            self.result_table.setItem(row, 1, QTableWidgetItem(cls_name))
            self.result_table.setItem(row, 2, QTableWidgetItem(f"{conf}"))
            self.result_table.setItem(row, 3, QTableWidgetItem(f"({x1},{y1})-({x2},{y2})"))
            self.result_table.setItem(row, 4, QTableWidgetItem(str(area)))

    def detect_image(self):
        """图片检测"""
        if self.model is None:
            QMessageBox.warning(self, "警告", "请先加载检测模型")
            return

        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择图片", "",
            "图片文件 (*.jpg *.jpeg *.png *.bmp *.tiff);;所有文件 (*)"
        )
        if not file_path:
            return

        try:
            img = cv2.imread(file_path)
            if img is None:
                raise Exception("无法读取图片文件")

            self.display_image(img, self.original_label)
            self.current_image = img
            self.current_filename = os.path.basename(file_path).split('.')[0]  # 保存原始文件名
            self.status_bar.showMessage("正在进行高精度成熟度检测（6类别）...结果将保存至output")

            self.detection_thread = DetectionThread(
                self.model, img, self.conf_threshold, self.iou_threshold
            )
            self.detection_thread.result_signal.connect(self.on_detection_finished)
            self.detection_thread.error_signal.connect(self.on_detection_error)
            self.detection_thread.start()

        except Exception as e:
            QMessageBox.critical(self, "错误", f"图片加载失败：{str(e)}")

    def detect_video(self):
        """视频检测"""
        if self.model is None:
            QMessageBox.warning(self, "警告", "请先加载检测模型")
            return

        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择视频", "",
            "视频文件 (*.mp4 *.avi *.mov *.mkv *.flv);;所有文件 (*)"
        )
        if not file_path:
            return

        try:
            self.cap = cv2.VideoCapture(file_path)
            if not self.cap.isOpened():
                raise Exception("无法打开视频文件")

            fps = self.cap.get(cv2.CAP_PROP_FPS)
            self.timer.setInterval(int(1000 / fps))

            # 视频保存准备（保存到output）
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            video_name = f"video_result_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"
            self.video_writer = cv2.VideoWriter(
                os.path.join(self.output_dir, video_name),
                fourcc,
                fps,
                (int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            )

            self.img_btn.setEnabled(False)
            self.video_btn.setEnabled(False)
            self.camera_btn.setEnabled(False)
            self.stop_btn.setEnabled(True)

            self.timer.timeout.connect(self.update_video_frame)
            self.timer.start()
            self.status_bar.showMessage("视频成熟度检测中（6类别）...结果将保存至output")

        except Exception as e:
            QMessageBox.critical(self, "错误", f"视频加载失败：{str(e)}")

    def detect_camera(self):
        """摄像头检测"""
        if self.model is None:
            QMessageBox.warning(self, "警告", "请先加载检测模型")
            return

        try:
            self.cap = cv2.VideoCapture(0)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            self.cap.set(cv2.CAP_PROP_FPS, 30)

            if not self.cap.isOpened():
                raise Exception("无法打开摄像头")

            # 摄像头视频保存准备（保存到output）
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            camera_name = f"camera_result_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"
            self.video_writer = cv2.VideoWriter(
                os.path.join(self.output_dir, camera_name),
                fourcc,
                30,
                (1280, 720)
            )

            self.img_btn.setEnabled(False)
            self.video_btn.setEnabled(False)
            self.camera_btn.setEnabled(False)
            self.stop_btn.setEnabled(True)

            self.timer.timeout.connect(self.update_video_frame)
            self.timer.start()
            self.status_bar.showMessage("摄像头实时成熟度检测中（6类别）...结果将保存至output")

        except Exception as e:
            QMessageBox.critical(self, "错误", f"摄像头启动失败：{str(e)}")

    def update_video_frame(self):
        """更新视频/摄像头帧"""
        ret, frame = self.cap.read()
        if not ret:
            self.stop_detection()
            self.status_bar.showMessage("视频/摄像头流结束，结果已保存至output（6类别）")
            return

        results = self.model.predict(
            frame,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            verbose=False,
            imgsz=640
        )
        result = results[0]
        annotated_frame = result.plot(line_width=1)

        # 保存视频帧到output（直接保存BGR格式，无需转换）
        self.video_writer.write(annotated_frame)

        self.display_image(frame, self.original_label)
        self.display_image(annotated_frame, self.result_label)
        self.update_result_table(result)

        self.current_result = annotated_frame
        self.save_btn.setEnabled(True)

    def on_detection_finished(self, result, annotated_img):
        """检测完成回调"""
        self.display_image(annotated_img, self.result_label)
        self.update_result_table(result)
        self.current_result = annotated_img  # 标注图是BGR格式
        self.save_btn.setEnabled(True)
        self.status_bar.showMessage(f"检测完成！识别到 {len(result.boxes)} 个目标（6类别）| 可保存至output", 3000)

    def on_detection_error(self, error_msg):
        """检测错误回调"""
        QMessageBox.critical(self, "错误", f"检测失败：{error_msg}")
        self.status_bar.showMessage("检测失败（6类别）")

    def save_result_to_output(self):
        """保存结果到output（修正属性名+颜色转换）"""
        try:
            # 修正：使用正确的属性名self.current_result
            if self.current_result is None:
                QMessageBox.warning(self, "提示", "无检测结果可保存！")
                return

            if not os.path.exists(self.output_dir):
                os.makedirs(self.output_dir)

            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            img_path = os.path.join(self.output_dir, f"result_{self.current_filename}_{timestamp}.jpg")

            # 关键：YOLO plot返回的是BGR格式，直接保存无需转换（与显示逻辑匹配）
            if isinstance(self.current_result, np.ndarray) and len(self.current_result.shape) == 3:
                # 确保数据格式正确
                save_img = self.current_result.astype(np.uint8)
                save_img = np.clip(save_img, 0, 255)
                cv2.imwrite(img_path, save_img)  # 直接保存BGR格式，颜色与显示一致
            else:
                raise ValueError("标注图像不是有效的三维数组（非图像格式）")

            # 保存CSV结果
            csv_path = os.path.join(self.output_dir, f"result_data_{self.current_filename}_{timestamp}.csv")
            with open(csv_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(["序号", "成熟度类别", "置信度", "位置坐标", "目标面积"])

                for row in range(self.result_table.rowCount()):
                    row_data = []
                    for col in range(5):
                        item = self.result_table.item(row, col)
                        cell_value = item.text() if (item and item.text()) else ""
                        row_data.append(str(cell_value))
                    writer.writerow(row_data)

            QMessageBox.information(self, "成功", f"结果已保存至：\n{img_path}\n{csv_path}")
        except Exception as e:
            QMessageBox.critical(self, "保存错误", f"{str(e)}")

    def stop_detection(self):
        """停止检测"""
        self.timer.stop()
        if self.cap:
            self.cap.release()
            self.cap = None
        if hasattr(self, 'video_writer'):
            self.video_writer.release()

        self.img_btn.setEnabled(True)
        self.video_btn.setEnabled(True)
        self.camera_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.status_bar.showMessage("检测已停止，视频结果已保存至output（6类别）")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MaturityDetectionWindow()
    window.show()
    sys.exit(app.exec_())