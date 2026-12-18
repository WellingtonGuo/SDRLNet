# SDRLNet

**Spatial–Spectral Decoupled Reinforcement Learning for Single Multispectral Image Super-Resolution**

Quanyi Guo · Yuchang Si · Xin Tian · Rui Liu

四波段单幅多光谱图像 ×4 超分辨率。输入按 R、G、B、NIR 排列。空间分支先恢复高分辨率伪全色影像，光谱融合分支在逆扩散过程中接收多尺度结构条件，并根据上一时刻的空间和光谱误差调整重建。

[数据准备](options/data) · [网络结构](sdrlnet/archs) · [训练配置](options/train) · [奖励模型](sdrlnet/rewards) · [评估配置](options/test)

## 安装

使用 Python 3.10 或更高版本，在仓库根目录执行。根据本机平台预先安装相应的 PyTorch。

```bash
python -m pip install -e ".[iqa,logging]"
```

仅运行 M2P、参考网络、离线奖励或普通推理时可以使用基础依赖。

```bash
python -m pip install -r requirements.txt
```

## 训练流程

训练和测试使用 BasicSR 风格的 `-opt` YAML 入口。代码不依赖 BasicSR 注册器。数据目录、权重目录均相对启动目录解析，配置继承路径相对当前 YAML 文件解析。

|阶段|输入|输出|默认迭代|初始学习率|
|---|---|---|---:|---:|
|M2P|配准 MSI 和真实 PAN|四波段聚合网络|20,000|0.0001|
|Reference|LR 和 HR MSI|冻结参考策略的初始化权重|100,000|0.0002|
|GRPO|仅 LR MSI|优化后的扩散策略|30,000|0.00001|

按 [M2P 配置](options/train/m2p.yml) 和 [参考网络配置](options/train/reference.yml) 准备数据。配对目录使用同名 NPY 或 TIFF 文件。将四波段 MSI 放入各阶段的 LR 目录，真实 PAN 放入 datasets/m2p/PAN，四倍分辨率 MSI 放入 datasets/reference/HR。运行前两阶段。

```bash
python train.py -opt options/train/m2p.yml
python train.py -opt options/train/reference.yml
```

按 [GRPO 配置](options/train/grpo.yml) 将 SatMAE 权重放到 `weights/satmae.pth`，MANIQA 由 pyiqa 加载。按 [拟合配置](options/data/fit_hsiqa.yml) 准备训练集清单和 HR 影像，拟合四波段 NR-HSIQA。将训练和测试的 LR 影像分别放入 `datasets/grpo/LR` 和 `datasets/test/LR`。

```bash
python -m tools.fit_hsiqa -opt options/data/fit_hsiqa.yml
python train.py -opt options/train/grpo.yml
python test.py -opt options/test/test.yml
```

项目提供独立的离线奖励实验。其 IQA 和光谱特征使用局部统计量，实验结果应与论文奖励分开报告。

```bash
python train.py -opt options/train/grpo_local.yml
python test.py -opt options/test/local.yml
```

## 目录

|位置|职责|
|---|---|
|sdrlnet/archs|M2P、SRB、RCE、VAE、四级编码器、Zero Conv、RCM、RMA|
|sdrlnet/diffusion|加噪调度、高斯转移、概率比和 KL|
|sdrlnet/rewards|四分量奖励、SatMAE、四波段 NR-HSIQA|
|sdrlnet/data|波段读取、配对变换、合成退化、分布式采样|
|sdrlnet/engine|DDP、EMA、检查点、随机状态、实验日志|
|sdrlnet/models|训练控制、轨迹回放、整图和分块推理、指标|
|tools|数据拆分、镶嵌、切片、参考统计拟合与轨迹导出|
|options|训练、推理和数据准备 YAML|
|tests|数据、调度、奖励、回放与三阶段集成测试|

## 发布范围

这是依据论文方法实现的 PyTorch 工程。训练数据、预训练权重和作者实验的原始检查点不随源码分发。具体实现见[扩散调度](sdrlnet/diffusion/schedule.py)、[特征提取](sdrlnet/rewards)和[评价指标](sdrlnet/models/metrics.py)。

运行自动化测试的命令为 `python -m unittest discover -s tests -v`。测试使用临时目录和合成图像。

许可和上游署名见 [LICENSE](LICENSE) 与 [NOTICE](NOTICE)。第三方模型及数据适用各自的使用条款。
