import os
import cv2
import numpy as np
from flask import Flask, render_template, request, redirect, url_for, send_from_directory
from werkzeug.utils import secure_filename
from ultralytics import YOLO
import time
import json

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['RESULT_FOLDER'] = 'results'
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg', 'gif'}

# 确保上传和结果目录存在
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['RESULT_FOLDER'], exist_ok=True)

# 加载训练好的模型
model = YOLO(model=r'E:\deeplearning\drowning_detection\runs\train\exp2\weights\best.pt')

# 行为类别映射
BEHAVIOR_CLASSES = {
    0: "游泳 (Swimming)",
    1: "踩水 (Tread Water)",
    2: "溺水 (Drowning)"
}


def allowed_file(filename):
    return '.' in filename and \
        filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']


def process_image(image_path):
    """处理图像并运行YOLO推理，返回行为统计和结果图像路径"""
    # 读取图像
    img = cv2.imread(image_path)

    # 记录开始时间
    start_time = time.time()

    # 运行YOLO推理
    results = model(img)

    # 计算处理时间
    process_time = time.time() - start_time

    # 初始化行为统计
    behavior_counts = {class_id: 0 for class_id in BEHAVIOR_CLASSES.keys()}

    # 获取检测结果
    boxes = results[0].boxes
    for box in boxes:
        class_id = int(box.cls[0])
        if class_id in behavior_counts:
            behavior_counts[class_id] += 1

    # 渲染结果
    annotated_img = results[0].plot()

    # 保存结果图像
    result_filename = "result_" + os.path.basename(image_path)
    result_path = os.path.join(app.config['RESULT_FOLDER'], result_filename)
    cv2.imwrite(result_path, annotated_img)

    # 将统计结果转换为可读格式
    behavior_stats = []
    for class_id, count in behavior_counts.items():
        if count > 0:
            behavior_stats.append({
                "name": BEHAVIOR_CLASSES[class_id],
                "count": count
            })

    # 如果没有检测到任何行为，添加提示
    if not behavior_stats:
        behavior_stats.append({
            "name": "未检测到游泳行为",
            "count": 0
        })

    return result_filename, behavior_stats, process_time

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return redirect(request.url)

    file = request.files['file']

    if file.filename == '':
        return redirect(request.url)

    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(file_path)

        # 处理图像
        result_filename, behavior_stats, process_time = process_image(file_path)

        behavior_stats_json = json.dumps(behavior_stats)

        return redirect(url_for('show_results',
                                original=filename,
                                result=result_filename,
                                behavior_stats=behavior_stats_json,
                                process_time=f"{process_time:.3f}"))

    return redirect(request.url)

@app.route('/results')
def show_results():
    original = request.args.get('original')
    result = request.args.get('result')
    behavior_stats_json = request.args.get('behavior_stats')
    process_time = request.args.get('process_time')

    if behavior_stats_json:
        behavior_stats = json.loads(behavior_stats_json)
    else:
        behavior_stats = []

    return render_template('results.html',
                           original=original,
                           result=result,
                           behavior_stats=behavior_stats,
                           process_time=process_time)


@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

@app.route('/results/<filename>')
def result_file(filename):
    return send_from_directory(app.config['RESULT_FOLDER'], filename)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)