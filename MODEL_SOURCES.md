# GoPilot 使用的模型与研究来源

[回到项目首页](README.md) · [训练过程](19路训练.md) · [BibTeX 文献](references.bib)

GoPilot 的 19 路新版从 Leela Zero #116 继承基础棋力。训练时冻结该网络和原版 GoPilot 的特征提取网络，只更新一个有 10,883 个参数的适配器。因此，报告中从原版到迁移起点的提升包含外部预训练的贡献。要看蒸馏和自弈的增量，请把迁移起点、蒸馏版和 PPO 版分开比较。

## 实际使用的七套权重

| 来源 | 网络标识 | 在实验中的用途 |
| --- | --- | --- |
| [OpenAI CLIP](https://github.com/openai/CLIP) | [ViT-B/32 · timm 固定修订](https://huggingface.co/timm/vit_base_patch32_clip_224.openai/tree/a6f597a30f7b82c51704746581f9a4e41421e878) | 桌面模式识别空点、黑子和白子。GTP 引擎对战直接接收着法，不调用视觉模型。 |
| [Leela Zero](https://zero.sjeng.org/index.html) | #116 · 10×128 · `39d46507` | 新版冻结基座。提供最近八个局面的特征、策略和价值，训练与推理均使用。 |
| [Leela Zero](https://zero.sjeng.org/index.html) | #57 · 5×64 · `c83e1b6e` | 第一轮对手和后续换色评测对手，每手最多 24 次访问。 |
| [Leela Zero](https://zero.sjeng.org/index.html) | #75 · 6×128 · `66650b15` | 第一轮对手，每手最多 8 次访问。 |
| [KataGo](https://katagotraining.org/networks/) | `kata1-b6c96-s175395328-d26788732` | 第一轮、换色评测及演示视频的对手，每手最多 6 次访问。 |
| [KataGo](https://katagotraining.org/networks/) | `kata1-b10c128-s1141046784-d204142634` | 第一轮对手，每手最多 3 次访问。另用原始网络输出生成蒸馏标签。 |
| [KataGo](https://katagotraining.org/networks/) | `kata1-b18c384nbt-s9996604416-d4316597426` | 只在赛后估目，未参与训练和比赛选点。 |

Leela Zero 的编号来自官方网络表。尺寸依次表示残差块数和通道数。引擎版本为 [Leela Zero v0.17](https://github.com/leela-zero/leela-zero/releases/tag/v0.17) 和 [KataGo v1.18.2](https://github.com/lightvector/KataGo/releases/tag/v1.18.2)。#116 在 [PyTorch 实现](gopilot/student19.py)中加载，评测对手由各自的本地引擎运行。不同引擎的访问次数不等价。

## 权重与数据如何取得

- **视觉模型**　[加载器](gopilot/clip.py)读取 `timm/vit_base_patch32_clip_224.openai` 的 `open_clip_model.safetensors`，修订为 `a6f597a30f7b82c51704746581f9a4e41421e878`。模型由 OpenAI 训练，使用 [timm 模型卡](https://huggingface.co/timm/vit_base_patch32_clip_224.openai/blob/a6f597a30f7b82c51704746581f9a4e41421e878/README.md)提供的 [OpenCLIP](https://github.com/mlfoundations/open_clip) 格式文件。
- **Leela Zero**　[基座下载脚本](external/fetch-19.sh)和[对手构建脚本](external/build-leela.sh)以解压后的 SHA-256 作为网络标识。[比赛校验](gopilot/exam19.py)还核对两份对手压缩包的哈希。
- **KataGo**　[构建脚本](external/build-kata.sh)固定了三个网络的完整下载路径和压缩文件 SHA-256。[采集参数](runs/course19-teacher/parameters.json)记录 B10 权重、引擎和配置的摘要。
- **项目产物**　仓库包含项目训练的原版网络、视觉分类头与文本特征、19 路适配器及检查点。部署文件 [student-19.pt](weights/student-19.pt) 依赖 [policy-19.pt](weights/policy-19.pt) 和另行下载的 #116。第三方预训练主干、引擎源码和可执行文件均未随仓库分发。
- **教师数据**　[96 局样本](runs/course19-teacher/README.md)由本地 B10 从空盘自弈生成。每手记录动作、策略分布、价值和领先估计。蒸馏采用策略和价值，领先估计仅随样本保存。没有导入 KataGo 官方训练集。第 1–80 局用于训练，其余 16 局用于验证。

<details>
<summary>本次使用文件的 SHA-256</summary>

```text
CLIP ViT-B/32     e6d1bd7789aa45192b3bf90570a789b478bae1b74ebcce7eddd908e83a2b7c31
CLIP BPE .gz      924691ac288e54409236115652ad4aa250f48203de50a9e4722a6ecd48d6804a
LZ #116 解压后    39d465076ed1bdeaf4f85b35c2b569f604daa60076cbee9bbaab359f92a7c1c4
LZ #57  解压后    c83e1b6e0ffbf8e684f2d8f6261853f14c553b29ee0e70ff6c34e87d28009c43
LZ #75  解压后    66650b159e9da469130453ea5730bd265dc81db00a19e6110ee20fc16597830e
KataGo B6 .gz     48d6754de3c4754f95bf6a5ca40957a49e5e915aaaeede133a17b9ccf8fa5fcb
KataGo B10 .gz    3d8a24697ba25fe4da39af4c2b6bd405907b0ad8295322f5a550fa2d8fe4a2f4
KataGo B18 .gz    9d7a6afed8ff5b74894727e156f04f0cd36060a24824892008fbb6e0cba51f1d
```

</details>

## 第三方许可与致谢

感谢 OpenAI、timm、OpenCLIP、Gian-Carlo Pascutto 及 Leela Zero 社区、David J. Wu 及 KataGo 社区和参与分布式训练的志愿者。

- **CLIP**　仓库附带的 [BPE 词表](assets/bpe_simple_vocab_16e6.txt.gz)来自 [OpenAI CLIP](https://github.com/openai/CLIP/blob/main/clip/bpe_simple_vocab_16e6.txt.gz)，保留 [OpenAI 的 MIT 许可及版权声明](assets/LICENSE-CLIP.txt)。另行下载的模型文件所对应的 [Hugging Face 模型卡](https://huggingface.co/timm/vit_base_patch32_clip_224.openai/blob/a6f597a30f7b82c51704746581f9a4e41421e878/README.md)标注 Apache-2.0。
- **Leela Zero**　[引擎许可说明](https://github.com/leela-zero/leela-zero/blob/v0.17/README.md#license)列明 GPLv3 或后续版本及组件例外。在[官方网络档案](https://zero.sjeng.org/index.html)中未找到这三份历史权重单独的许可声明，故未把引擎源码的许可标到权重上。
- **KataGo**　[引擎代码许可及例外](https://github.com/lightvector/KataGo/blob/v1.18.2/LICENSE)与[官方神经网络许可](https://katagotraining.org/network_license/)分别列出。上表三个网络均出自官方 kata1 网络表。若另行分发网络文件，请查看对应的权重许可与声明要求。

## 论文与方法

1. Radford et al. (2021). [Learning Transferable Visual Models From Natural Language Supervision](https://proceedings.mlr.press/v139/radford21a.html). CLIP 图文编码。
2. Wu (2019). [Accelerating Self-Play Learning in Go](https://arxiv.org/abs/1902.10565). KataGo 的自我对弈训练。
3. Hinton, Vinyals & Dean (2015). [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531). 教师分布蒸馏。
4. Schulman et al. (2017). [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347). 新版适配器的 PPO 更新。
5. Silver et al. (2018). [A general reinforcement learning algorithm that masters chess, shogi, and Go through self-play](https://pubmed.ncbi.nlm.nih.gov/30523106/). 原版树搜索与自我对弈的方法参考。项目未使用 AlphaZero 权重。
