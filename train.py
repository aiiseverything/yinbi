"""
YOLOv8n 迁移学习训练脚本
数据集：仿真生成的探地雷达B-scan图像，目标为地下PVC管道
"""

import os
import shutil
import random
from pathlib import Path

# Windows 多进程 DLL 加载修复
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

from ultralytics import YOLO

# ======================== 配置 ========================
ROOT = Path(__file__).resolve().parent
FIGS_DIR = ROOT / "xhm_data_自研" / "PNG"  # 图片文件夹，假设为 PNG 格式
LABELS_DIR = ROOT /"xhm_data_自研" / "Label"  # 标签文件夹，假设与图片同名但扩展名为 .txt
DATASET_DIR = ROOT / "dataset"  # 将在此目录下构建 YOLO 数据集结构

TRAIN_RATIO = 0.8  # 训练集比例，其余为验证集
RANDOM_SEED = 42

# 训练超参数
EPOCHS = 100
BATCH_SIZE = 16
IMG_SIZE = 640  # 0 表示使用原始分辨率，不缩放
DEVICE = "cpu"  # GPU编号，无GPU时改为 "cpu"


# ======================== 1. 构建数据集目录结构 ========================
def build_dataset():
    """将 figs/ 和 labels/ 按比例划分为 train/val，构建 YOLO 标准目录结构"""

    # 收集有对应标签的图片（以图片文件名为准）
    image_files = sorted(FIGS_DIR.glob("*.png"))
    paired = []
    for img_path in image_files:
        label_path = LABELS_DIR / (img_path.stem + ".txt")
        if label_path.exists():
            paired.append((img_path, label_path))

    print(f"共找到 {len(paired)} 对图片-标签")

    # 随机划分
    random.seed(RANDOM_SEED)
    random.shuffle(paired)
    split = int(len(paired) * TRAIN_RATIO)
    train_pairs = paired[:split]
    val_pairs = paired[split:]

    print(f"训练集: {len(train_pairs)}，验证集: {len(val_pairs)}")

    # 创建目录并复制文件
    for split_name, pairs in [("train", train_pairs), ("val", val_pairs)]:
        img_dir = DATASET_DIR / split_name / "images"
        lbl_dir = DATASET_DIR / split_name / "labels"
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        for img_path, lbl_path in pairs:
            shutil.copy2(img_path, img_dir / img_path.name)
            shutil.copy2(lbl_path, lbl_dir / lbl_path.name)

    print("数据集目录构建完成")


# ======================== 2. 生成 data.yaml ========================
def create_data_yaml():
    """生成 YOLO 训练所需的 data.yaml 配置文件"""
    yaml_path = DATASET_DIR / "data.yaml"
    content = (
        f"path: {DATASET_DIR.as_posix()}\n"
        f"train: train/images\n"
        f"val: val/images\n"
        f"\n"
        f"nc: 2\n"  # 改为 2 个类别
        f"names:\n"
        f"  0: steel\n"   # 类别 0: steel（钢材）
        f"  1: pipe\n"  # 类别 1: pipe（管道）
    )
    yaml_path.write_text(content, encoding="utf-8")
    print(f"data.yaml 已生成: {yaml_path}")
    return yaml_path


# ======================== 3. 训练 ========================
def train(data_yaml):
    """加载 YOLOv8n 预训练权重并进行迁移学习"""
    # 加载预训练模型（首次运行会自动下载权重）
    model = YOLO("yolov8n.pt")

    # 开始训练
    model.train(
        data=str(data_yaml),
        epochs=EPOCHS,
        batch=BATCH_SIZE,
        imgsz=IMG_SIZE,
        device=DEVICE,
        project=str(ROOT / "runs"),
        name="yolov8n_pvc",
        pretrained=True,
        optimizer="AdamW",
        lr0=0.0008,
        lrf=0.01,
        warmup_epochs=5,
        augment=True,
        hsv_h=0, # 色调增强概率
        hsv_s=0, # 饱和度增强概率
        hsv_v=0, # 明度增强概率
        flipud=0,  # 上下翻转概率
        fliplr=0.5,  # 左右翻转概率
        mosaic=0.3,  # Mosaic 数据增强概率
        freeze=10,  # 冻结前10层权重，后续可根据训练情况调整
        patience=20,  # 早停：验证集指标连续20轮无提升则停止
    )

    print("训练完成！最佳权重保存在 runs/yolov8n_pvc/weights/best.pt")
    return model


# ======================== 主流程 ========================
if __name__ == "__main__":
    # 如果 dataset 目录已存在则跳过构建
    if not (DATASET_DIR / "train" / "images").exists():
        build_dataset()
    else:
        print("数据集目录已存在，跳过构建")

    data_yaml = create_data_yaml()
    train(data_yaml)
