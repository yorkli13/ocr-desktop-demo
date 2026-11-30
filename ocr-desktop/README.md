# OCR 工作台（PyQt5）

本地 Windows 工具，使用 PP-OCRv3 做图像识别、检测和识别模型训练，以及固定测试集评测。

本目录只包含桌面界面与任务调度代码。识别、训练和评测依赖同级 `../Lib` 算法包、`../project/models` 权重与训练数据，这些资产不包含在本仓库中。

## 启动

```powershell
# 可选：指定 Python 解释器；不设置时使用 PATH 中的 python
$env:OCR_PYTHON = "C:\path\to\python.exe"

.\start.cmd
# 或
python -B .\app.py
```

依赖 PyQt5、PyYAML、PyTorch 和算法包的运行环境。当前验证环境为 Python 3.13、PyQt5 5.15.11、PyTorch 2.7.0 和 CUDA 12.8。训练优先使用可用 GPU。

## 工作流程

- **识别**。将一张 PNG、JPG、JPEG 或 BMP 图像拖进窗口，或按 Ctrl+O 打开。按 Ctrl+Enter 开始识别，可选中结果行查看对应文字框，复制文本或导出 JSON。
- **训练**。打开「训练模型」，选择 DET 或 REC。应用从 `OCR_DATA_ROOT` 读取训练集和验证集。按需调整轮次和数据增强，首次默认 500 轮，批量大小为 8。训练从本地已有 PP-OCRv3 权重微调。界面显示进度、日志、每轮验证指标，并支持停止。
- **评测**。应用训练得到的 best.pth，或从「加载权重」选择已有 .pth。点击「评测模型」，用当前 DET 和 REC 权重运行固定测试集。结果包含检测精确率、召回率、F1、标注框整串识别准确率和整图端到端 F1。
- **运行记录**。训练与评测分别列在两个标签页。可打开结果目录、对照历次评测指标或重新应用训练权重。最近选择的权重、训练轮次和各分支增强设置会在重启后恢复。通过「加载权重 → 恢复默认权重」可切回基线。

## 路径与输出

- `workspace.py` 定义数据路径、输出路径和桌面设置。
- `OCR_DATA_ROOT` 可覆盖训练数据根目录，默认路径见 `workspace.py`。
- 权重默认从 `../project/models/det` 和 `../project/models/rec` 加载，并需要保留对应 `hyps` 配置。
- 训练结果写入 `training-runs`，每次运行保留 best.pth、last.pth、划分清单、hyps、训练日志和运行状态。
- 评测写入 `evaluation-runs`，每次保留完整整图预测、标注框识别明细和包含权重路径的指标 JSON。

## 项目入口

- `app.py` 包含主界面和识别、评测任务的调用。
- `training_ui.py` 和 `train_job.py` 分别负责训练交互和独立训练进程。
- `history_ui.py` 负责查询历史运行和恢复权重。
- `workspace.py` 集中定义数据路径、输出路径和桌面设置。
- `style.qss` 定义工作台和训练、历史窗口的公共样式。
