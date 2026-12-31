# EuroSAT RGB 影像与使用说明

取自 Patrick Helber、Benjamin Bischke、Andreas Dengel、Damian Borth 发布的 [EuroSAT](https://github.com/phelber/EuroSAT)。下载于 2027-01-01（北京时间），[Zenodo 7711810 的 RGB 文件](https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip?download=1)，校验值见 src/prepare_data.py 和 audit.json。

作者将数据集按 MIT 许可开放，原文随附于 EuroSAT-LICENSE.txt。Contains modified Copernicus Sentinel data (EuroSAT RGB). 本项目保留六类原始 JPEG，另外生成划分清单和可视化。展示和再分发时保留许可、作者、来源及 [Copernicus 数据署名和使用条款](https://dataspace.copernicus.eu/terms-and-conditions)。本次仅用于课程，未采集个人信息或将网页上传图用于训练。

原始目录名给出每块图的主类别。六类涵盖农作物和森林、工业区和住宅区、河流和海湖三对容易混淆的场景。每类等额抽样以便在 CPU 上比较，也避免大类主导准确率。近重复筛查未覆盖所有视角变化或相邻地块，本划分不能证明跨地区泛化。

参考 Helber 等 2019 年 [EuroSAT 论文](https://doi.org/10.1109/JSTARS.2019.2918242) 及 2018 年 [Introducing EuroSAT](https://doi.org/10.1109/IGARSS.2018.8519248)。
