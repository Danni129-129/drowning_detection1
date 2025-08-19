yolo_train.py为训练集1007，验证集224.对应数据集为dataset  person.yaml

yolo_train7000.py为训练集7000，验证集1400对应数据集为self-made dataset    person7000.yaml

下载来的数据集中val从10955开始（包括10955）没有加入验证集中，用于检测

requirements.txt为相关依赖

uploads存储web网页上传的图片，results存储检测结果。

app.py第20行可修改使用的模型，训练完成后运行app.py即可