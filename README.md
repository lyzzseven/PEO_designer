# PEO 涂层智能设计程序

根据《可研报告_副本》技术路线开发的本地研究软件。包含中文界面、Python 算法库、命令行、数据和模型持久化。已有真实膜厚模型可直接预测；完整性能流程使用隔离且明确标记的模拟数据演示。原报告和原数据库均未修改。

## 启动

在 Finder 中双击 **run.command**，或在终端运行：

```sh
cd /Users/liuyang/Desktop/试验项目/peo_designer
./run.command
```

浏览器地址是 <http://127.0.0.1:8765>。仅监听本机，不向云端上传数据。终端按 Ctrl+C 停止。若服务已经启动，直接打开该地址即可。

启动脚本优先使用项目 `.venv`，其次使用本机已有且验证过依赖的 `/Users/liuyang/.venv/bin/python`。本机 pyenv 默认 Python 存在架构不兼容，因此未使用该解释器。换电脑时，用兼容的 Python 3.10+ 创建独立环境：

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python server.py --open
```

如端口冲突：`.venv/bin/python server.py --port 8766 --open`。

## 推荐操作

1. 右上角选择“真实文献·膜厚数据”，查看已接入的 55 个样本、7 个独立研究及模型；进入“正向预测”载入样例即可预测膜厚。
2. 选择“模拟数据·完整流程演示”，可直接体验 11 项输出、反向设计、两阶段多目标优化和主动实验推荐。这里所有数字均为人工公式生成，不是实验结论。
3. “反向设计与优化”设置上下限、最大化/最小化方向。没有训练标签的指标被禁用。无预测可行解时返回最接近约束的设备可实施候选，并明确显示“可行性恢复”，不会宣称达到性能要求。
4. “主动实验推荐”读取当前选择的性能窗口，推荐后自动登记待实验编号。
5. 在“闭环与模型进化”选择实验编号，输入实验批次、测试协议和实测结果，再训练进化版本。仅验证集表现不劣于旧版时晋级；否则保留旧版并保存候选记录。
6. 接入自有数据时切换“我的实验数据”，下载 JSON 模板。填入真实测量值后导入；至少需要 5 个独立研究/实验批次，才允许划分训练、验证、测试。未知数值填 null，不可把未知浓度填成 0。

完整流程的演示模型已预先完成源域预训练和渐进迁移。真实膜厚模型从零训练，因为当前目录中没有足够且独立的适配源域数据；没有借用模拟权重来制造真实预训练结果。可在训练页上传真实源域 JSON，程序将检查源域/目标域分组是否重叠。

## 已实现的六个部分

| 需求 | 实际实现 | 代码 |
| --- | --- | --- |
| 预训练迁移学习 | 源域 CNN–LSTM–MultiheadAttention 预训练；冻结 CNN/LSTM、解冻 LSTM、全局低学习率微调；固定物理量缩放避免迁移时标签尺度错位 | `peo/model.py` |
| 正向预测 | 三阶段工艺路径和电解液/基体特征；显式缺失掩码；带均值和方差输出头的深度集成；物理正则 | `peo/model.py`、`peo/physics.py` |
| 反向设计 | 条件表格 DDPM 生成工艺路径作为优化种子，再通过正向模型和约束筛选；数据不足时明确退回代理模型搜索 | `peo/diffusion.py`、`peo/workflow.py` |
| 多目标优化 | NSGA-II 非支配排序、拥挤度、锦标赛、SBX交叉、多项式变异；MOPSO 外部档案、非支配 leader、个体最优更新 | `peo/design.py` |
| 约束采集与深度集成主动策略 | 按研究分组 Bootstrap；分离认知与噪声不确定性；约束 EI、探索价值、成本、最小距离和批次多样性 | `peo/design.py` |
| 闭环与模型进化 | SQLite 事务回流、重复提交阻止、新样本微调、DDPM重训、固定验证集晋级、版本/哈希/来源审计 | `peo/store.py`、`peo/workflow.py` |

## 模型与算法细节

输入支持 1–3 个实际阶段，每阶段含正/负电压 V、设定电流密度 A/cm²、频率 Hz、占空比 %、持续时间 s。静态特征含基体牌号、电解液类别及明确化学身份的 g/L 浓度。现有文献只有单值工艺时只编码一个阶段，绝不复制成虚构时序。所有缺失值以数值占位和 presence flag 区分，标签用 masked Gaussian NLL，不填补标签。

CNN 使用逐阶段 1×1 卷积进行特征投影，LSTM 编码阶段顺序，多头注意力捕捉阶段关系。静态化学组分走独立 MLP；它不是报告中设想的化学图卷积，也不是 SEM 图像 CNN。输入各阶段实际时长，但本版尚不支持任意长度的原始放电传感器曲线。

每个集成成员输出 μₘ、σ²ₘ：认知方差为 Var(μₘ)，噪声方差为 E(σ²ₘ)，总方差为两者之和。按研究/实验批次进行 cluster bootstrap，避免同一研究中的相关样本被当作完全独立样本。

主动策略使用随机正权重标量化多目标效用，计算一维 EI。**这不是 EHVI。** 约束采集值为：

```text
CAF(x) = I(设备可实施) × PoF(x)
         × [ EI(x) + λ × normalized_epistemic_uncertainty(x) ] / estimated_cost(x)
```

成本代理是 `1 + 总处理秒数/600`，可替换为真实实验成本函数。PoF 使用边缘高斯与指标独立近似；指标相关会造成偏差，当前不提供校准保证。没有已观测可行点时使用 PoF 引导的可行性恢复，仍受设备边界、最小 PoF、去重和批次多样性限制。没有候选达标时允许返回空集合，不绕过约束。

新模型以固定验证集上的共同指标、按物理尺度归一化的 MAE 均值比较。初始测试集只在首次训练中报告，不参与版本晋级；后续进化不重新报告测试成绩。新批次默认进入训练集，原研究分组的验证/测试归属冻结。验证集长期反复用于选择也会产生选择偏差，正式评估应另行安排前瞻性独立实验批次。

## 工艺边界与报告目标

`data/config.json` 是可编辑配置。按用户选择，设备窗口使用**示例值**，包含功率密度、总处理时间和总盐浓度限制，不代表任何实际设备已批准的工艺窗口。默认可设计盐为 Na₂SiO₃、Na₃PO₄、KOH 和 ZrO₂；其他盐保留其原化学身份供文献数据编码。水合盐和水玻璃不折算成无水盐。

报告的目标窗口为：总厚度 40–60 μm、结合层 5–10 μm、过渡层 20–40 μm、表层 10–20 μm、硬度≥1200 HV、盐雾≥1000 h、结合力≥80 MPa、热循环≥100次。三层窗口的任意组合未必满足总厚度，因此另外有层厚和一致性正则。模型预测并不硬性满足等式；候选仍需截面和性能实测确认。

- 未知设备参数的历史样本可以训练，但无法确认满足当前设备窗口。
- 预测候选距离训练集过远会显示外推提示；固定阈值 0.25 是编码空间启发式，不是经校准的风险水平。
- 单值“设定电流”与“峰值电流”保持区分；未明确口径的电流不会强转为平均电流。
- 硬度不等同于耐磨性。`wear_rate_mm3_nm` 是独立标签，不能把数据库里的磨损体积直接当磨损率。
- 盐雾/热循环寿命标签表示实际定义的失效时点。“1000h仍未失效”是右删失数据，不能按精确寿命1000h训练。本版尚未实现删失似然，须保留在外部原始记录或另建生存分析模块。

## 真实数据接入情况

自动读取同级工作区中的：

```text
literature_agent/datasets/peo_thickness_v1/training.csv
literature_agent/datasets/peo_database_v1/export/model_candidates.csv
```

55 条经核定膜厚用于真实模型，保留 DOI、样品标识、测量定位和工艺定位。分组以 study_group 为准。测试集只有一个独立研究，当前留出误差不能代表跨全部材料体系的泛化能力。

更完整的数据库中还有 Rp、腐蚀电流、孔隙率、粗糙度及磨损体积。界面已盘点其测试协议，但**没有未经统一就并入现有11项输出**。例如：表面/截面孔隙率不是同一量，SBF与Hanks腐蚀测试不可直接混合，磨损体积不可无载荷/滑程地转成磨损率。后续应为兼容协议建立专用输出配置或分开数据集。

真实数据中没有硬度、盐雾寿命、结合力和热循环寿命的足够配对标签，因此这些指标只在模拟模型中可运行。导入实验数据即可训练相应输出；其物理定义、测量方法、载荷/介质/温度必须统一。

## 与报告完整研究方案的差距

本程序已打通用户要求的六个功能模块，属于可运行、可扩展的研究原型。以下内容需要进一步数据和科研实施，不能把接口存在视为完成了科学验证：

1. 默认物理训练项仅为物理值域和总厚度/层厚和正则；法拉第上界默认关闭，只有电流口径为 `time_averaged_measured`、效率和有效材料参数有依据时才可启用。
2. 八类关系提供可计算函数：法拉第、PBR、晶粒长大、体积分数、菲克第一定律、塔菲尔、Mott–Schottky、菲克第二定律残差。尚未建立含空间坐标、浓度/电位场、边界条件与物性系数的完整 PINN PDE 求解器。
3. 反向 DDPM 是条件**工艺向量**扩散；尚未实现报告提出的 SEM 条件 U-Net 图像生成、图像→工艺双向网络或孔隙分割。
4. 不直接控制 PEO 电源或实验仪器。闭环的实验步骤由研究人员执行，软件负责建议、记录、更新和版本比较。
5. 未实现长期服役场模型、复杂构件电场/尖角适配、可变长高频曲线、多模态 XRD/XPS 图像融合及严格预测概率校准。

## 数据格式

示例（省略的工艺项为未知，不自动补齐）：

```json
[
  {
    "sample_id": "lab-2026-001",
    "study_group": "independent-batch-001",
    "data_kind": "experimental",
    "alloy": "AZ31B",
    "electrolyte_family": "silicate_phosphate",
    "stages": [
      {"voltage_v": 300, "current_a_cm2": 0.02, "frequency_hz": 1000,
       "duty_pct": 20, "duration_s": 600}
    ],
    "chemistry_g_l": {"Na2SiO3": 8, "KOH": 2},
    "outputs": {"thickness_um": 42.5},
    "protocol": "截面SEM，5个位置，单位μm",
    "provenance": {"operator": "填写", "date": "2026-11-26"}
  }
]
```

study_group 必须反映真实独立性。来自同篇文献/同批相关试样的数据不可用不同编号伪装为独立研究。源域数据采用同结构，分组不得与任何目标域研究重叠。

## 命令行

下面示例使用本机已验证的解释器；换电脑后改成 `.venv/bin/python`。

```sh
/Users/liuyang/.venv/bin/python cli.py summary --dataset literature
/Users/liuyang/.venv/bin/python cli.py train --dataset demo --demo-pretrain --epochs 60
/Users/liuyang/.venv/bin/python cli.py import --dataset experimental --input experiments.json
/Users/liuyang/.venv/bin/python cli.py predict --dataset literature --input process.json --output prediction.json
/Users/liuyang/.venv/bin/python cli.py inverse --dataset demo --input design-request.json --output candidates.json
/Users/liuyang/.venv/bin/python cli.py recommend --dataset demo --output next-experiments.json
/Users/liuyang/.venv/bin/python cli.py feedback --dataset demo --input feedback.json
/Users/liuyang/.venv/bin/python cli.py train --dataset demo --evolve
```

`design-request.json` 示例：

```json
{"targets":{"thickness_um":[40,60],"hardness_hv":[1200,null]},
 "objectives":{"hardness_hv":"max","porosity_pct":"min"},
 "population":48,"generations":12,"swarm_steps":10}
```

## 文件与验证

- `data/experiments.sqlite`：原始导入、推荐、反馈、版本和事件日志。
- `data/models/*.pt`：本机生成的权重；`*-ddpm.pt`：完整工艺数据对应的条件生成模型。
- `data/models/*.json`：训练数据哈希、研究划分、支持指标和验证/初始测试报告。
- 模型文件使用 PyTorch 本地序列化，只加载本程序自己生成的权重；界面不接受模型文件上传。

已验证 Python 3.10.19、PyTorch 2.4.1。运行测试：

```sh
/Users/liuyang/.venv/bin/python -m pytest -q
```

12 项核心测试覆盖分组隔离、缺失编码、已知 Pareto 结果、真实数据适配、模拟/真实隔离、不确定性分解、权重存取、迁移阶段、设备边界、事务反馈、DDPM、物理量纲和模型进化。

服务器运行时可执行显式的 HTTP 验收：

```sh
/Users/liuyang/.venv/bin/python tests/http_acceptance.py
```

该验收会向 **demo** 数据集写入模拟建议、反馈和模型版本；不修改真实数据集。已跑通真实/模拟正向预测、DDPM反向设计、实验推荐、模拟结果回流和增量版本晋级。界面首页已通过无头浏览器截图检查。

## 算法参考

- [PyTorch transfer learning tutorial](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html)
- [Lakshminarayanan et al. Deep Ensembles](https://arxiv.org/abs/1612.01474)
- [Ho et al. Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239)

具体实现边界以上述代码和说明为准，不声称复现论文中的全部实验结论。
