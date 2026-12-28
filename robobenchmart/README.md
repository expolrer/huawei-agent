# RoboBenchMart 旧环境开发档案

这里保存 Fetch 单臂货架实验的适配代码、实验记录和可还原的源码版本。当前 OpenNero 双臂方案见[主项目](../README.md)。

## 从哪里开始

| 阶段 | 开发内容 | 入口 |
| --- | --- | --- |
| 2026 年 10 月 | 固定底盘和升降柱，采集 Fetch 抓取示教，训练单品与多品策略 | [适配器和上游版本](adapter/README.md) · [掩码监督](adapter/mask_supervision/) |
| 11 月至 12 月 | 以深度图、实例掩码和本体状态训练动作策略，分析起提、轨迹漂移与闭环修正 | [阶段交接](adapter/DECGRASPVLA_HANDOFF_20261118_ZH.md) · [架构](adapter/DEPTH_GRASP_DIT_AND_VISUAL_SERVO_ZH.md) · [采样复核](adapter/DEPTH_GRASP_SAMPLER_AUDIT_ZH.md) |
| 12 月 | 36 款商品的倒伏识别、夹持、翻转与松爪，检查邻物接触和稳定性 | [扶正代码](adapter/shelf_recovery29/) · [双机实验记录](adapter/shelf_recovery29/HANDOFF_29_96_ZH.md) · [形状迁移矩阵](adapter/shelf_recovery29/SHAPE_TRANSFER_MATRIX_36_ZH.md) |
| 12 月 | 首排抓取交接、固定路线和扰动测试，验证相机观测与控制器输出 | [抓取交接](adapter/front8_88/) · [流程](adapter/front8_88/PIPELINE88.md) · [三机记录节选](adapter/THREE_HOST_PROGRESS_ZH.md) |

## 版本溯源

原工作目录没有可导出的 Git 提交链。本目录按模块导入工作副本，另从实验快照中还原版本差异。Git 提交时间对应本次归档。实验日期见原始记录，快照中的时间来自磁盘修改日期。历史记录中的运行状态和队列指令仅用于复盘。

在仓库根目录运行以下命令，用 Python 标准库校验全部版本、查看某个模块的版本列表。选择一行的完整哈希或至少八位且唯一的前缀，即可将源码还原到新位置。

```sh
python robobenchmart/history/recover.py --verify
python robobenchmart/history/recover.py short_bottle_trial96.py
python robobenchmart/history/recover.py short_bottle_trial96.py --sha HASH_PREFIX --output recovered_trial.py
```

[版本索引](history/versions/)按模块名去重。`observed` 中每一项依次给出节点编号、最早和最晚的有效修改日期、同内容副本数。无可用时间时日期为 `null`。索引顺序只用于压缩，不表示开发先后。校验使用公开版本的 SHA-256。如需改动适配器，请在副本上开发，保留还原所需的基准源码。

## 复现条件

- 上游 RoboBenchMart 代码和资源版本见[适配说明](adapter/README.md)。需要单独准备对应的仿真依赖和模型资源。
- 公开目录使用示例路径与地址。运行历史脚本前请配置本机路径、设备和输入数据。机器运维、凭据与数据传输工具不纳入公开档案。
- 原始示教、权重、标定实测值、原始传感器记录及运行环境保存在私有存储。复现实验时以对应批次的参数、种子和记录为准。
