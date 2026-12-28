# 96 商超三件拣货仿真

工作目录：/work/robot/robobenchmart-dexgraspvla/recovery96_handoff.mERjjfOq/recovery29-96/runs_96/retail_agent_3pick_v01

## 启动

在工作目录中使用项目虚拟环境。输出目录必须未使用，且 GPU 及项目锁均须空闲。不要并行开第二个物理仿真。

```bash
../../sim_runtime_v01/venv/bin/python -Bu run_three.py 订单目录名 '我要两罐黑咖啡和一个梅酒瓶'
```

此入口针对本次三件订单。若推理与库存校验不一致、货位不是预期组合，入口会停止。资产、已归档的扶正预检、相机参考和模型在 96 项目内，不能仅复制脚本后单独运行。

- planner.py 用本地 Qwen2.5-0.5B-Instruct 在目录候选中约束解码商品编号与数量。订单不传物体姿态。校验器检查原句中的商品和数量，调度代码按订单商品顺序和货列由浅至深展开。输出在 order/input.json、decoded.txt、tasks.json。
- inventory.json 记录 36 列共 108 件的实例名、货架坐标、尺寸、工位及待机姿态。第二排、第三排分别向内移动 3 和 6 毫米，首排不变。
- chain_three.py 负责仿真状态机。此场景将首罐直接初始化为指定横倒姿态；保留后两排和其他列。fixture.json 与语言模型输入独立。此回合面向已校准的首罐倒伏工况；不要将姿态识别对照误当作任意姿态的抓取覆盖测试。
- drive_head.py、redock.py 以已知坐标控制底盘和升降柱。仅出生时设置初始位姿。后续用速度和位置指令离站、对位、进站，不使用 SLAM。
- inspect_coffee.py、static_can.py 使用头部、腕部深度和标定参考检测倒伏并估计罐体轴线。调用既有扶正技能，退架后走 wide01/path.json 对应的篮上方路径，经实时夹持、碰撞和跟踪检查后由 basket_release.py 松爪、检查支撑并回位。
- next_pick.py 调用既有传统深度视觉抓取，仅使用 pick 接口，不调用原回合中移走已抓物体的逻辑。place_upright.py 配合 upright_motion.py 计算独立的直立持物转运和放篮路径。
- 当前视觉路线用已知货位和几何轮廓定位，不是 YOLO 商品身份分类。仿真接触和位姿用于执行保护、碰撞检查与结果核验。
- order_movie.py 录制两台独立审阅相机，annotate_order.py 按实际阶段记录生成带订单面板的回放。视频可以是中止回合；不能据文件存在判断任务完成。

## 核验

```bash
../../sim_runtime_v01/venv/bin/python -B verify_order.py 订单目录名
../../sim_runtime_v01/venv/bin/python -B highlights.py 订单目录名/episode
```

保留 episode 目录内的原始 scene.mp4、frames.jsonl、drive.json、handoff.json、second、third 和验收记录。只有 completed.json、逐件证据和录像帧数均通过复核后，才可将整单标为完成。order_review.mp4 为 20 fps 原速版，order_fast.mp4 为可选的变速预览，fast_frame_ids.json 保存原始帧编号。
