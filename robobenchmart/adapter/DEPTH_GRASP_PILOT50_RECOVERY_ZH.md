# 深度抓取 50 组补采记录

32 服务器实验根目录：`/work/robot/robobenchmart-dexgraspvla/data/depth_grasp_pilot50_v03`。

原始 `episodes/plan.json` 固定 50 组、41/9 划分。每条记录用完整任务身份合并，逐条检查 NPZ 帧同步、深度有效图、初始目标实例 mask、有限状态和动作、带物退出验收记录。

| 记录来源（相对实验根目录） | 唯一通过 |
| --- | ---: |
| `episodes` | 40 |
| `repair_missing_v02/closer_standoff` | 6 |
| `repair_verified_rear_v01/verified_rear` | 1 |
| `repair_isolated_cola_v01/episodes` | 1 |
| `repair_isolated_berry_v01/episodes` | 1 |
| `repair_isolated_milk_v01/episodes` | 1 |

47 号 Cola Zero 用预设姿态 2、独立初始化规划器、原任务身份正式录制 293 帧；带物退出余量 38.16 mm。未纳入无渲染探针结果，保留之前的拒收记录。

最后补齐的两条均为第 3 层第 3 排：

- 17 号 MilkCoffeeCan，列 8，验证集，种子 20261131。较早试验出现侧碰。正式补采改用原场景内的分段伸入、横移夹取中心 2 mm、12 步渐进闭爪，共 303 帧，退架余量 37.07 mm。
- 33 号 BerryEnergyCan，列 9，训练集，种子 20261147。较早试验在接近或闭爪时碰侧邻物。正式补采使用分段伸入、横移夹取中心 3 mm、12 步渐进闭爪，共 296 帧，退架余量 39.37 mm。

保留了全部拒收记录，两条最终录制均使用原任务身份、邻物及到位随机误差，无需放宽两倍时间拉伸限值。只有 50 条都读回验收后才按原划分发起 1 轮训练，对应 `verified_pilot50`。

## 首轮训练结果

全部 50 条已逐文件读回、核对哈希和原计划，共 11,204 帧。GPU1 已完成 1 轮，训练 41 条（9,151 帧）、验证 9 条（2,053 帧），检查点内的 AdamW 状态证实执行了 572 次更新。噪声预测 MSE 分别为 0.21498705、0.10711109。正式权重：`verified_pilot50/model/latest.pt`，SHA256 `572bede6a971fa1fe2b1ca323510899cc90c6bd59c0656e83e7d52ffac5b77b7`。单轮 MSE 不是闭环抓取成功率。

`eval_deployment_v05` 已部署并核对 36 种商品、108 个实例和 540 回合，仿真真值 mask，只评抓取及带物退出。入口绑定正式 50 组检查点，并为第 2、3、4 层提供独立预检协议。

预检结果在 `evaluations/preflight_three_layers_v01/results.jsonl`。第 2 层 CocaColaPETProxy、第 3 层 MonsterEnergyDrink 各运行 600 步未抓牢；第 4 层 GenericRedWineBottle 在第 385 步触发底盘漂移保护。三个回合均正常写出终态，无基础设施异常；仅验证部署链路，不能据此推算正式成功率。正式 540 回合未启动，GPU1 上的本次训练和预检子进程均已退出。
