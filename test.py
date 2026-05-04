"""
YOLOv8n 测试与评估脚本
功能：模型评估（验证集指标）、单张/批量推理、结果可视化
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from ultralytics import YOLO

# 中文字体配置
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ======================== 配置 ========================
ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / "dataset"
DATA_YAML = DATASET_DIR / "data.yaml"
WEIGHTS = ROOT / "runs" / "yolov8n_pvc" / "weights" / "best.pt"

IMG_SIZE = 640  # 0 表示使用原始分辨率，不缩放
DEVICE = 0  # GPU编号，无GPU时改为 "cpu"
CONF_THRESH = 0.25  # 置信度阈值
IOU_THRESH = 0.45   # NMS IoU 阈值

CLASS_NAMES = {0: "PVC_pipe"}


# ======================== 1. 验证集评估 ========================
def evaluate():
    """在验证集上计算 mAP、Precision、Recall 等指标"""
    model = YOLO(str(WEIGHTS))
    metrics = model.val(
        data=str(DATA_YAML),
        imgsz=IMG_SIZE,
        device=DEVICE,
        conf=CONF_THRESH,
        iou=IOU_THRESH,
        project=str(ROOT / "runs"),
        name="yolov8n_pvc_eval",
    )

    print("=" * 50)
    print("验证集评估结果")
    print("=" * 50)
    print(f"  mAP@0.5      : {metrics.box.map50:.4f}")
    print(f"  mAP@0.5:0.95 : {metrics.box.map:.4f}")
    print(f"  Precision     : {metrics.box.mp:.4f}")
    print(f"  Recall        : {metrics.box.mr:.4f}")
    print("=" * 50)
    return metrics


# ======================== 2. 单张图片推理 ========================
def predict_single(image_path: str, save_dir: str = None):
    """对单张图片进行推理并可视化"""
    model = YOLO(str(WEIGHTS))
    results = model.predict(
        source=image_path,
        imgsz=IMG_SIZE,
        device=DEVICE,
        conf=CONF_THRESH,
        iou=IOU_THRESH,
    )

    result = results[0]
    img = cv2.cvtColor(result.orig_img, cv2.COLOR_BGR2RGB)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 左图：原图
    axes[0].imshow(img)
    axes[0].set_title("原图")
    axes[0].axis("off")

    # 右图：检测结果
    axes[1].imshow(img)
    boxes = result.boxes
    for i in range(len(boxes)):
        x1, y1, x2, y2 = boxes.xyxy[i].cpu().numpy()
        conf = boxes.conf[i].cpu().item()
        cls_id = int(boxes.cls[i].cpu().item())
        label = f"{CLASS_NAMES.get(cls_id, cls_id)} {conf:.2f}"

        rect = plt.Rectangle(
            (x1, y1), x2 - x1, y2 - y1,
            linewidth=2, edgecolor="lime", facecolor="none",
        )
        axes[1].add_patch(rect)
        axes[1].text(
            x1, y1 - 4, label,
            color="white", fontsize=9,
            bbox=dict(facecolor="lime", alpha=0.7, edgecolor="none", pad=1),
        )
    axes[1].set_title(f"检测结果 ({len(boxes)} 个目标)")
    axes[1].axis("off")

    plt.tight_layout()
    if save_dir:
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        out = save_path / f"det_{Path(image_path).name}"
        fig.savefig(str(out), dpi=150, bbox_inches="tight")
        print(f"结果已保存: {out}")
    plt.show()
    plt.close()

    return result


# ======================== 3. 批量推理 ========================
def predict_batch(image_dir: str, save_dir: str = None):
    """对目录下所有图片进行批量推理，汇总统计"""
    model = YOLO(str(WEIGHTS))
    image_dir = Path(image_dir)
    images = sorted(image_dir.glob("*.png"))
    if not images:
        print(f"在 {image_dir} 下未找到 png 图片")
        return

    print(f"共 {len(images)} 张图片，开始批量推理...")

    results = model.predict(
        source=str(image_dir),
        imgsz=IMG_SIZE,
        device=DEVICE,
        conf=CONF_THRESH,
        iou=IOU_THRESH,
        save=save_dir is not None,
        project=str(ROOT / "runs") if save_dir is None else save_dir,
        name = "batch_predict-" + image_dir.name if image_dir else "batch_predict"
    )

    # 统计
    total_det = 0
    det_counts = []
    conf_list = []
    for r in results:
        n = len(r.boxes)
        total_det += n
        det_counts.append(n)
        for c in r.boxes.conf.cpu().numpy():
            conf_list.append(float(c))

    print("=" * 50)
    print("批量推理统计")
    print("=" * 50)
    print(f"  图片总数     : {len(images)}")
    print(f"  检测到目标数  : {total_det}")
    print(f"  有检测结果图片: {sum(1 for d in det_counts if d > 0)}")
    print(f"  无检测结果图片: {sum(1 for d in det_counts if d == 0)}")
    if conf_list:
        print(f"  平均置信度    : {np.mean(conf_list):.4f}")
        print(f"  最高置信度    : {np.max(conf_list):.4f}")
        print(f"  最低置信度    : {np.min(conf_list):.4f}")
    print("=" * 50)

    # 置信度分布直方图
    if conf_list:
        plt.figure(figsize=(8, 4))
        plt.hist(conf_list, bins=20, edgecolor="black", alpha=0.7, color="steelblue")
        plt.xlabel("置信度")
        plt.ylabel("数量")
        plt.title("检测置信度分布")
        plt.tight_layout()
        if save_dir:
            out = Path(save_dir) / f"batch_predict-{image_dir.name if image_dir else 'batch_predict'}_confidence_dist.png"
            plt.savefig(str(out), dpi=150)
            print(f"置信度分布图已保存: {out}")
        plt.show()
        plt.close()

    return results


# ======================== 主流程 ========================
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="YOLOv8n PVC管道检测 - 测试脚本")
    parser.add_argument(
        "--mode", choices=["eval", "single", "batch"],
        help="运行模式: eval=验证集评估, single=单张推理, batch=批量推理",
    )
    parser.add_argument(
        "--source",default=None,
        help="图片路径(single模式)或图片目录(batch模式)",
    )
    parser.add_argument(
        "--save-dir", default=None,
        help="结果保存目录（可选）",
    )
    parser.add_argument(
        "--weights", default="D:\\仿真1\\runs\\yolov8n_pvc\\weights\\best.pt",
        help="自定义权重路径（默认使用训练最佳权重）",
    )
    args = parser.parse_args()

    if args.weights:
        WEIGHTS = Path(args.weights)

    if not WEIGHTS.exists():
        print(f"权重文件不存在: {WEIGHTS}")
        print("请先运行 train.py 完成训练")
        exit(1)

    if args.mode == "eval":
        evaluate()

    elif args.mode == "single":
        if not args.source:
            print("single 模式需要指定 --source 图片路径")
            exit(1)
        predict_single(args.source, args.save_dir)

    elif args.mode == "batch":
        source = args.source or str(DATASET_DIR / "val" / "images")
        predict_batch(source, args.save_dir)
