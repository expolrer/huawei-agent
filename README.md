# huawei-agent

OpenNero 双臂货架仿真实验。货架上有 36 款商品，每款按前、中、后三个位置摆放，共 108 件。实验分为抓取交接、视觉扶正和深度强化学习三部分。

旧版 Fetch 单臂环境的源码、开发日志和版本还原工具见 [RoboBenchMart 开发档案](robobenchmart/README.md)。

## 实验设计

- **抓取交接**。用 9 款商品各 30 条示教训练基础策略，再用其余 27 款各 20 条示教微调。两套权重在相同初始场景、相同扰动下配对评测。
- **视觉扶正**。根据目标姿态生成抓取、翻转、落座和松爪轨迹，在物理仿真中检查末端朝向、商品稳定性、接触和邻物位移。
- **强化学习**。以深度、目标实例掩码和本体状态训练 PPO 策略。强化学习与视觉控制器分别验收。

本仓库用于仿真与评测。原始采集数据、权重、实物重建网格、机器人资产和运行环境单独管理。

## 实验结果

抓取交接完成 1,080 对同场景测试。基础策略用 270 条示教，微调再加入 540 条。首试成功率从 80.74% 升至 81.85%，允许重试后从 92.96% 升至 94.63%。原 9 款最终多成功 21 单，追加 27 款少成功 3 单。详见[分组结果和控制器对照](reports/pick/README.md)。

传统视觉扶正在新货架上固定参数测试 216 次，通过 211 次，32 款双向全部通过。调整 6 款参数后，按商品合并未改动的 30 款和复测的 6 款，得到 216/216，其中 213 次无需重置初态。见[扶正验收记录](reports/upright/README.md)。

外力推倒测试使用同一款牛奶的 10 组扰动，13 个版本中最好通过 4 组，最新的 `axpitch_2332` 通过 2 组。详见[外力推倒测试](reports/upright/README.md#外力推倒测试)。

PPO 在 36 款商品、每款 5 种倒伏条件下独立评测。第 535 轮和第 668 轮均通过 76/180，5 个场景由失败转为成功，另有 5 个由成功转为失败。详见[强化学习评测与训练记录](reports/ppo/README.md)。

## 查看结果

在仓库根目录执行以下命令即可核对汇总和生成中文报告。该步骤只使用 Python 3.11 标准库，不需要显卡。

```bash
python tools/verify.py --complete
python reports/pick/view10.py
python reports/pick/compare.py
python reports/upright/verify.py --whole-shelf
python reports/upright/verify.py --require-pass
```

打开 [抓取交接报告](reports/pick/results.html) 的本地副本，或直接查看 [按商品和货架位置统计](reports/pick/per_item_10.csv)、[逐单记录](reports/pick/orders.csv) 与 [权重哈希及实验摘要](reports/pick/stats.json)。

首试率以全部订单为分母。重试挽回率只统计实际进入重试的订单。安全检查中止且没有重试的订单计入最终失败。基础与微调使用相同种子，按商品和排分别重复 10 次。每组 10 次中随机选 2 次注入抓空、滑脱或分布外位置，每种异常共 72 次。

## 代码目录

| 路径 | 主要用途 |
| --- | --- |
| [work](work) | 商品尺寸与质量配置、三排货架、液体表现、场景构建与检查 |
| [watch12](watch12) | 深度和目标掩码编码、动作生成网络与训练协议 |
| [shape30_20_1227](pick36_1226/shape30_20_1227) | 示教筛选、几何估计、状态历史、基础训练与增量微调 |
| [wide10](pick36_1226/shape30_20_1227/wide10) | 随机场景、力反馈和重试、匹配对照、轨迹审核、首试和重试统计 |
| [nero3020_standby](nero3020_standby) | 标定、双向倒伏轨迹求解、物理验证和验收记录 |
| [nero3020](nero3020) | 外力推倒的初态、规划参数和回放脚本 |
| [turn88_eval1](turn88_eval1) 和 [watch88_1227](watch88_1227) | PPO 独立评测的仿真代码和 180 组固定初态 |
| [turn88_ppo2](turn88_ppo2) 和 [upright_monitor_1227](upright_monitor_1227) | 强化学习、双卡采样、奖励项及状态监控 |
| [split88_1226](split88_1226) | 仿真物理、相机、评测与 GPU 互斥调度 |

## 复现实验的条件

原实验使用 Linux、Isaac Sim 6、CUDA、PyTorch、NumPy 和 SciPy。源码保留实验目录结构及场景、轨迹、模型的一致性检查。需要另行准备匹配的 OpenNero 机器人描述、货架与商品资产、标定数组、场景清单、采集数据和模型检查点。仅使用本仓库即可复算已发布的订单统计。重新运行物理仿真需恢复对应的运行目录和历史校验记录。

- 货架场景使用 `work/portable/hybrid/yam108.usda`。商品的质量和接触参数是仿真假设，实机实验前需重新标定。
- 通过 `nvidia-smi --query-gpu=index,uuid --format=csv` 核实设备编号。训练脚本按 GPU 0 和 1 分配，评测脚本按 GPU 2 分配。设置 `TRAIN_GPU_0_UUID`、`TRAIN_GPU_1_UUID`、`EVAL_GPU_UUID` 和指向仿真 Python 所在目录的 `ISAAC_BIN`。可选的 `EVAL_WAIT_PID` 用于等待已有任务退出。
- 抓取交接的主要入口为 `train3.py`、`wide10/continue10.py` 和 `wide10/score10.py`。前者训练两套权重，后两者按计划评测并根据轨迹凭证汇总。使用 [已冻结的场景列表](pick36_1226/shape30_20_1227/wide10/cases.json) 比较同一输入。
- 扶正求解入口为 `vsolve33/build10.py`，物理回放和审核入口为 `standby.py`、`receipt33.py`。PPO 的 `turn88_ppo2/dispatch.sh` 用于恢复已有训练状态，依赖先前的断点和队列互斥标志。

## 如何理解抓取结果

基础权重的 27 款商品未提供动作示教，但定位模块使用了它们的标准视图、槽位和深度几何信息。评测反映整套系统在新包装上的迁移表现。抓取后的抬升、转向、保夹和松开由控制器参与。原始 108 单的消融只关闭动作残差，保留视觉定位、几何估计和保护逻辑。报告将这个对照与扩大扰动后的重复测试分开统计。

提交与审核约定见 [CONTRIBUTING.md](CONTRIBUTING.md)。

[旧技能迁移与训练来源](docs/transfer.md) · [视觉扶正验收](reports/upright/README.md) · [抓取交接对照](reports/pick/README.md)
