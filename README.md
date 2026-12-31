# 地表图鉴 · 卫星图像地表分类

[公开源码与提交记录](https://github.com/gestDkk/eurosat-landcover-lab)　[EuroSAT 作者主页](https://github.com/phelber/EuroSAT)

输入一张 RGB 卫星图，TerraCNN 给出一年生作物、森林、工业区、住宅区、河流、海洋与湖泊六类中的前三名。模型在本机运行。适用于图块初筛，不能定位物体或识别任意照片。

## 先选一种启动方式

- **拿到课程压缩包**。先完整解压到本地。已附 4,836 张图的离线子集、三组原始日志和模型，安装好依赖后直接启动，无须重新训练。
- **从 GitHub 克隆**。仓库提供源码和复现方法。首次下载原始数据需联网，运行下方的数据准备和训练命令生成模型。

Windows 电脑安装 64 位 Python 3.11。可在文件夹内先双击 `setup.cmd` 安装依赖，成功后双击 `web.cmd` 或 `logs.cmd`。也可在项目目录打开 **命令提示符 cmd**，逐行执行下列命令。Windows PowerShell 请把激活行换成 `.\.venv\Scripts\Activate.ps1`，或直接使用 `.\.venv\Scripts\python.exe` 代替 python。

```bat
python -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install -r requirements.txt
python src/prepare_data.py
```

本次使用 Windows、Python 3.11.2、PyTorch 2.6.0+cpu、torchvision 0.21.0+cpu、TensorBoard 2.19.0、Flask 3.1.2、Pillow 11.3.0、NumPy 2.2.6。不需要 CUDA。其他系统请用 Python 3.11 和对应系统的激活命令。

## 复现与检查

从仓库首次运行时用第一行训练。压缩包已有结果，跳过第一行。命令在项目根目录执行。

```bat
python src/train.py
python src/evaluate.py
python src/predict.py dataset/demo/River_525.jpg
python src/benchmark.py
python tests/test_system.py
```

默认输出 `models/`、`runs/`、`results/`。脚本拒绝覆盖已有训练。压缩包里如需重跑，指定新目录。下面用的是独立副本，第二次请换一个目录名。

```bat
python src/train.py --output replay01
python src/evaluate.py --checkpoint replay01/models/best_model.pth
python src/predict.py dataset/demo/River_525.jpg --checkpoint replay01/models/best_model.pth
tensorboard --logdir replay01/runs --host 127.0.0.1 --port 6007
```

仅复核训练流程可运行 `python src/train.py --experiment E2_fast --epochs 1 --output replay_short`。短训练不替代三次正式实验。种子 2027，CPU 四线程，批量 64，16 轮，交叉熵、AdamW 和余弦退火。硬件和库版本不同可能造成数值差异。

## 看曲线和网页

开两个 cmd 窗口，分别进项目目录并激活环境。第一个运行

```bat
tensorboard --logdir runs --host 127.0.0.1 --port 6006
```

访问 [TensorBoard Scalars](http://127.0.0.1:6006/#scalars)。选中三个实验，把 Smoothing 调到 0，取消忽略离群点，展开 Loss 和 Accuracy。横轴 Step 对应 Epoch。

第二个运行

```bat
python src/app.py
```

访问 [本机网页](http://127.0.0.1:5000/)。网页自动请求一张演示图进行首次推理。点“重新选择”，上传 `dataset/demo/` 的文件，再点“开始识别”。支持 JPG、PNG、静态 WebP，最大 10 MB 和 1600 万像素。页面显示类别、概率、Top-3 和后端耗时。置信度低于 70% 时提示复核，分数高也可能出错。用 Ctrl+C 结束各自进程。

- `GET /health` 检查服务，`GET /model-info` 查询模型，`POST /predict` 接收表单字段 image。示例命令为 `curl.exe -F "image=@dataset/demo/River_525.jpg" http://127.0.0.1:5000/predict`。
- 模型是 `models/best_model.pth`，与获选实验权重逐字节一致。使用 `torch.load(..., map_location="cpu", weights_only=True)` 读取，核对类别与归一化配置，加载到 TerraCNN 后切换至 eval 模式。推理和测试共用 `src/model.py` 的预处理。请仅加载可信的模型文件。
- 演示录屏额外启动独立服务，参数为 `--port 5001` 和 `--port 6007`，与默认端口使用同一份模型和日志。

## 数据如何准备

作者在 [Zenodo 7711810](https://zenodo.org/records/7711810) 发布 RGB 原包。若自动下载失败，可手动将 [EuroSAT_RGB.zip](https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip?download=1) 放在项目根目录，执行 `python src/prepare_data.py --rebuild`。详见 [来源和筛查方法](dataset/SOURCE.md) 及 [原始许可](dataset/EuroSAT-LICENSE.txt)。Contains modified Copernicus Sentinel data (EuroSAT RGB).

- 原始影像以目录名为标签。固定种子分层抽样，检查格式、尺寸和 RGB 模式，按解码像素去重。64 位差异哈希的距离不超过 2，且缩略图的平均绝对像素差不超过 3 时，排除后遇到的近似图。合格后保留每类 806 张，训练 560、验证 120、测试 120、演示 6。完整划分在 `dataset/dataset_manifest.csv`。
- `dataset/tiles.zip` 保留选中原件，不用二次解压。`samples/` 是 12 张样例的副本，`demo/` 是 36 张独立演示图的副本。目录副本不额外计数。`audit.json` 保存抽样和校验信息。
- 分组是按图片进行的，未按地理区域完全隔离。只在该子集内解释结果。样本极相似的水面可能被保守排除。

## 这次训练的实测结果

| 实验 | 初始学习率 | 随机翻转 | 最佳轮 | 验证准确率 | 该轮验证损失 |
|---|---:|---|---:|---:|---:|
| E1_base | 0.001 | 关闭 | 15 | 96.67% | 0.109921 |
| E2_fast | 0.003 | 关闭 | 16 | 97.08% | 0.095334 |
| E3_flip | 0.003 | 水平和垂直各 50% | 16 | 97.08% | 0.096139 |

先比较验证准确率，同分选验证损失低的模型。E2_fast 第 16 轮获选，独立测试答对 690/720，Top-1 为 95.83%，Top-3 为 100%，宏平均 F1 为 95.82%。河流有 15 张被误判，主要背景为农田或树林。详见 `results/test.json` 和 `results/test_predictions.csv`。每个实验的 JSON 对应同名 runs 子目录。六项测试检查服务、模型、日志与各项输出能否相互印证。

## 常见问题

| 现象 | 处理办法 |
|---|---|
| 提示没有模块，或 TensorBoard 缺少 pkg_resources | 确认当前环境为 .venv，按 requirements.txt 安装固定版本，包含 setuptools 75.8.0。 |
| 找不到权重 | 先解压完整提交包，或在源码仓库运行数据准备与训练。 |
| 没有曲线 | 在项目根目录启动，核对 runs 路径，选择 Scalars 并展开对应图表。 |
| 端口被占用 | 网页加 --port 5001，看板改为 --port 6007，访问相应地址。 |
| 图片判错 | 检查是否为卫星图、主体是否明显，查看前三名。River_1333.jpg 是供讨论的真实错例。 |

## 可选容器运行

已生成模型后可在根目录执行以下命令。本次验证以 Windows 本地 CPU 为准，未验证 Docker 守护进程。

```bat
docker build -t landcover-lab:v1 .
docker run --rm -p 127.0.0.1:5000:5000 landcover-lab:v1
```

基于 PyTorch、torchvision、TensorBoard 和 Flask 的公开接口实现。使用生成式 AI 辅助选题、编写和调试代码、执行实验、整理文档和制作演示。实测指标由代码生成。
