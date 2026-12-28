# 29 号原货架：两种倒伏物体的夹持反馈

| 场景 | 闭爪末尾 160 ms 双指负载中位数 | 轻抬后的视觉反馈 | 实际操作结果 |
| --- | --- | --- | --- |
| CherrySodaCan | 左 40.685 N，右 40.278 N | 夹爪相机移动 6.14 mm；物体匹配未通过，只有一个视角有足够的匹配点 | 保持夹持。独立仿真记录物体移动 6.20 mm；这项记录未进入反馈判定。未重抓、未松爪。 |
| 可口可乐 | 左 2.818 N，右 2.726 N | 夹爪相机移动 0.241 mm；按实测手部运动预测物体应移动 0.126 mm，RGB-D 估计移动 0.064 mm；低于 2 mm 视觉容差 | 保持夹持，无充分的抓空证据。未重抓、未松爪。 |

负载来自各夹指全部接触的法向冲量总量除以仿真步长，不输入接触物体的身份。RGB-D 使用机器人相机的标定与实测外参，比较目标配准位移和刚性夹持时的预期位移。仿真的物体身份和夹持真值用于独立核验；已有仿真路径保护仍开启。

检查了 29 项目 `audits/recovery_v02` 下的 241 个可乐、Cherry 和罐体相关运行目录。选读已执行闭爪的正式回执和独立审计，去掉同一可乐运行的重复记录后，三段未夹住的闭爪均因推到邻列 Sprite 而停止，无可确认且适合原样重放的夹空或单指顶物片段。没有再次执行这些会碰邻件的动作，也没有把单元测试的重抓建议记为实机或仿真成功。

离线使用 Cherry 已录的机器人相机帧，分别检查 4 帧和 11 帧序列，两个序列的首段匹配均不足，仍应补观测。临时换抓位的 288 次低位姿态筛查全部未通过夹爪到位检查，未执行绕行或开爪。

## 29 上的证据

以下目录均在 `/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02`：

- `cherry_grasp_feedback.U02CLJ39/replay/disturbance_receipt.json` 和 `recovery_annotated.mp4`：实际闭爪与轻抬。
- `cola_grasp_feedback.GU75fhdW/replay/grasp_feedback_audit.json` 和 `recovery_annotated.mp4`：实际闭爪与轻抬。
- `cherry_feedback_temporal_offline.WHxkPh4s/temporal_feedback.json`：离线连续帧核验。
- `cherry_staging_aisle_retry.wyZ5ZLl5/replay/disturbance_receipt.json`：落点姿态预检。

## 原入口补观测复验

`probe_disturbance.py --can-grasp-feedback` 在原 Cherry 场景的已核验轻抬段后，按反馈保夹、保持原来的手臂指令，再采七帧。最后三张腕部深度图均支持目标随动，帧间估计的位移差最大 0.316 mm。暂停未出现夹爪碰撞或邻件接触；未继续扶正、重抓或松爪。本次原入口日志和录像位于 `cherry_feedback_cli.Fo6uYPin/replay/`。

抓空判定接到单次张爪、避让、重定位和再次闭爪的路径检查。原档案未发现允许原样重放的独立夹空案例，这一物理分支尚未实跑。可乐保持原保护：轻抬未完全脱离初始支撑，未加大幅度。
