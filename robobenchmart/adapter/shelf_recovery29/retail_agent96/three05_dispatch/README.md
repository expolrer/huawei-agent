# 96 商超拣货：三件订单

- [输入](input.json)：Qwen2.5-0.5B-Instruct 只收到商品编号提示与用户订单，没有商品姿态。
- [约束解码](decoded.txt)：A 表示黑咖啡，B 表示梅酒。调度器核对数量，按 [库存](inventory.json) 展开 [任务表](tasks.json)。
- [仿真配置](fixture.json)：首排咖啡横倒，第二排咖啡和梅酒瓶直立。
- [实际判定](decision.json)：第一件到位后从头部与腕部深度观测判定是否倒伏。[对照记录](routes.json) 使用相同的调度表验证两个姿态分支。
- 机器人按已知站位进站，使用 7 轴单臂和夹爪。当前版本为仿真 Python 状态机，采用标定货位和传统深度视觉，无 SLAM，不依赖 YOLO 或 ROS 2。

96 工作目录：/work/robot/robobenchmart-dexgraspvla/recovery96_handoff.mERjjfOq/recovery29-96/runs_96/retail_agent_3pick_v01

本次输出 three05。完整链路依赖该目录中的项目环境、仿真资产、在本地加载的语言模型和已标定技能。脚本入口为 run_settle.py。单个订单只启动一个仿真实例，须使用未存在的输出目录。录像会保留中止的回合，须以最终检查为准。梅酒瓶放篮后至少检查 90 帧，最多等待 900 帧（仿真 45 秒），连续 30 帧的瓶身中心最大两点距离不超过 5 毫米后才允许复位。

该入口用于固定的三件订单，首罐倒伏。姿态对照测试验证技能选择，未测试所有商品的任意姿态。

```bash
../../sim_runtime_v01/venv/bin/python -Bu run_settle.py new_run '我要两罐黑咖啡和一个梅酒瓶'
../../sim_runtime_v01/venv/bin/python -B verify_order.py new_run
../../sim_runtime_v01/venv/bin/python -B finished_demo.py new_run/episode
../../sim_runtime_v01/venv/bin/python -B delivery_receipt.py new_run
```
