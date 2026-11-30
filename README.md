# OCR Desktop Demo

基于 PP-OCRv3 的 PyQt5 桌面 Demo，提供图片识别、DET/REC 训练、固定测试集评测和运行记录查看。本仓库只包含 Demo 界面与调用脚本，**不包含 OCR 算法实现、模型权重、数据集、训练/评测产物和算法解析文档**。

## 仓库内容

| 路径 | 说明 |
| --- | --- |
| `ocr-desktop/` | PyQt5 工作台：识别界面、训练对话框、历史记录和样式 |
| `ocr-desktop/app.py` | 主界面与识别、评测任务入口 |
| `ocr-desktop/training_ui.py` | 训练参数交互 |
| `ocr-desktop/train_job.py` | 独立训练进程，调用算法层训练器 |
| `ocr-desktop/history_ui.py` | 历史训练与评测记录 |
| `ocr-desktop/workspace.py` | 路径与本地设置 |
| `project/demo.py` | 命令行整图 OCR Demo |
| `project/evaluate.py` | 固定测试集指标计算 |

## 运行前提

Demo 本身不附带算法和权重，运行识别、训练或评测前需要准备以下本地资产，并保持与本仓库相同的相对目录：

1. **算法包**：将原项目的 `Lib/` 放到仓库根目录，使其与 `ocr-desktop/`、`project/` 同级。`project/demo.py` 会从 `../Lib` 导入算法实现。
2. **权重与配置**：将 DET、REC 检查点及对应 `hyps` 配置放到：
   - `project/models/det/best.pth` 和 `project/models/det/hyps/`
   - `project/models/rec/best.pth` 和 `project/models/rec/hyps/`
   - 可选方向分类权重 `project/models/cls/best.pth`
3. **训练数据**：训练界面默认从 `OCR_DATA_ROOT` 读取数据，目录结构需包含 `model_1/split_data/ocr_dataset` 和 `model_2/split_data/ocr_dataset`。可以用环境变量覆盖默认路径：
   ```powershell
   $env:OCR_DATA_ROOT = "D:\path\to\ocr\dataset-root"
   ```
4. **评测数据**：`project/evaluate.py` 默认读取 `project/datasets/svhn/test`，也可以通过 `--dataset` 指定自己的测试集。
5. **Python 环境**：建议 Python 3.13、PyQt5 5.15+、PyTorch 2.x。其余依赖包括 OpenCV、NumPy、PyYAML、Pillow、imgaug、Shapely、pyclipper、RapidFuzz、natsort、tqdm、six 和 cryptography。

> 没有 `Lib/`、权重或数据时，工作台界面仍可启动，但识别、训练和评测会提示缺少文件。

## 快速开始

```powershell
# 可选：指定 Python 解释器；不设置时默认使用 PATH 中的 python
$env:OCR_PYTHON = "C:\path\to\python.exe"

# 启动桌面工作台
.\ocr-desktop\start.cmd

# 或直接运行
python -B .\ocr-desktop\app.py
```

命令行整图识别：

```powershell
python -B .\project\demo.py --images .\your-images --output .\project\results\demo
```

评测：

```powershell
python -B .\project\evaluate.py `
  --dataset .\project\datasets\svhn\test `
  --results .\project\results\svhn `
  --rec .\project\models\rec\best.pth
```

## 工作台功能

- **识别**：拖入或打开 PNG/JPG/JPEG/BMP 图片，Ctrl+Enter 开始识别，可查看文字框、复制文本或导出 JSON。
- **训练**：选择 DET 或 REC，从已有 PP-OCRv3 权重微调；界面显示进度、日志、每轮验证指标并支持停止。
- **评测**：使用当前 DET/REC 权重运行固定测试集，输出检测精确率、召回率、F1、裁图识别准确率和端到端 F1。
- **运行记录**：分别查看训练和评测历史，打开结果目录、对照指标或恢复权重。

训练结果写入 `ocr-desktop/training-runs/`，评测结果写入 `ocr-desktop/evaluation-runs/`，两者均已被 `.gitignore` 排除。

## 说明

本仓库用于展示 Demo 的交互与调用链路。完整 OCR 算法、模型训练配置、权重、测试数据和算法解析请使用本地项目资产。
