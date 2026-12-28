# 满架碰撞复核与视觉扶正

## 机身与运动连杆复核

独立静置 PASSIVE_STATION_SHAPES=1，29 stationaryShapes29.K50YcC3z，96 stationaryShapes96.FfYM4t94。四个站位各 1200 物理步，108 件受支撑，未记录误碰。每站读取 11 个非臂部件的 19 块碰撞体，篮筐按 9 块独立建模，头部使用各自采集站位。audit_pregrasp_shelf.py 在原 --snapshot 命令上增加 --station 对应目录；实测 torso_lift_link 与原路径 FK 基准的矩阵元素最大差 1.91e-6。仅排除肩部直接安装关节与其父连杆的组合。

|物体|运动连杆至机身最小距离 mm|最近运动连杆|采样索引|
|---|---:|---|---:|
|酸奶瓶，接近至退架|8.0519|upperarm_roll_link|0|
|酸奶瓶，12° 回位至撤手|12.0736|shoulder_lift_link|3100|
|苹果汁，接近至悬停|2.0389|shoulder_lift_link|5380|
|牛奶咖啡，接近至悬停|8.0528|upperarm_roll_link|0|
|西柚汽水，接近至悬停|11.3243|shoulder_lift_link|6280|

苹果汁第 5380 采样经逐部件复算为 torso_lift_link，动态复核关注肩部与升降柱。以上为存档轨迹离线采样，头部、底盘及升降柱固定。

## 满架实测连杆形状与目标间距

audit_pregrasp_shelf.py 的 --snapshot 按存档关节角插值、相对坐标变换，检查肩至两指 10 个连杆中的 36 对非父子连杆，以及除两指外 8 个连杆到商品的距离。倒伏实测位置仅供事后核对，闭合后假设刚性夹持，张开后假设商品静止。接近时每指预留 5 mm。各例最小臂内间距 34.4749 mm（腕屈伸连杆至掌部）。下列为夹指以外最小商品间距，均在掌部：

|主机及存档|阶段|mm|
|---|---|---:|
|29 hoverSweep29.u10lYvMi|接近、退出、6° 与 12° 回位及水平退手|23.6536|
|29 seatA29.QGs0tLv4|接近至回位悬停|22.1973|
|29 autoMilk29.U0PJic4u|接近至回位悬停|23.5252|
|96 heel96.qXJcHcTx|接近至回位悬停|27.2578|

仅上述范围离散采样无相交，不含躯干或底盘自碰、动态夹持、真实松爪。货架及其他商品另查，原酸奶 6° 与层板、邻品仍干涉。源 dry_grasp.json b8f0896eac… 仅是酸奶名义轨迹，不含 12° 变换，不可作为新轨迹执行许可。

## 酸奶瓶回位与独立落架

29 上 audit_pregrasp_shelf.py --stock-reference matchStand29.GQSPhKNd --snapshot contactPose29.7xSBiRPI --yogurt-landing hoverSweep29.u10lYvMi。两条路径均依原视觉估计和原外凸包解算，再用测得的倒伏姿态、实际复合碰撞体离线核对，邻品仍为各自整体外凸包。采用水平退手。

|回位偏航|下放 mm|持物距邻品 mm|掌部距层板 mm|右指开爪距邻品 mm|
|---|---:|---:|---:|---:|
|6°|4.010|3.120|相交|张开 4.911 后相交|
|12°|4.010|2.934|2.220|4.463|

12° 时水平撤出末端最靠内的右指在前沿外 24.14 mm。相较前次原位悬停直接张开，此处先下放，故相交行程不同。

独立物理试验 yogurtGravity29.B1BNaZOi/vision/YogurtDrinkBottle_tip/{collision.json,motion.npz}，PASSIVE_YOGURT_DROP=1 PASSIVE_MARGIN=1mm。机械臂在数据集起点，瓶子以 12° 方案推算的释放位姿零初速度自由下落 0.480525 mm。108 件满架，100 Hz 1200 步，非预期接触 0，初倾角 0.322°，末秒 100/100 步受支撑、最大倾角和位移跨度均为 0，末位置相对初始布置横纵偏差 +0.150/−0.270 mm。未包含实际夹爪释放。288 项本地测试中 287 通过、1 跳过。

## 倒伏后实测姿态与悬停张爪扫掠

运行 audit_pregrasp_shelf.py --stock-reference 静置目录 --snapshot 倒伏目录 原视觉目录...。29 静置 matchStand29.GQSPhKNd，96 静置 footStand96.4syq1cmw，倒伏与视觉目录见下一节。两机复算正常退出。

使用倒伏后 108 件姿态、107 件邻品各自整体外凸包、目标及肩至双指十个连杆的分段碰撞体。接近段每指预留 5 mm，夹持后按刚性附着，从原轨迹至悬停每段取 20 份；悬停时每个指段取闭合到初始开度两端凸包构造完整直线扫掠，二分定位首次外包络相交。下表单位 mm。

|对象|持物至邻品|臂至邻品|臂至货架|单指张开行程|张爪至邻品|
|---|---:|---:|---:|---:|---:|
|酸奶原 6°|3.1455|0.4458|2.5077|15.959|右指约 4.477 后相交|
|苹果汁|3.3222|2.8855|1.6019|12.919|24.0936|
|牛奶咖啡|1.3165|6.7939|1.8879|15.159|6.8061|
|西柚汽水|3.1201|9.5973|2.0786|14.351|23.7234|

四例张爪均未扫到货架。酸奶原位直接大幅开爪存在风险，应优先复核换向释放；外凸包接触不能代替实际物理接触。此处没有下放、动态松手或退手，不是完整恢复验收。

## 满架倒伏后的双指接触复核

验收看松爪后能否独立站稳，以及恢复全程目标和机械臂都不碰其他商品、机械臂不碰货架。允许指垫夹持目标和目标受层板支撑。冲量、首触差不参与评分。保留执行保护。

独立运行 CONTACT_POSTHOC_GEOMETRY=1，外部扰动后静置 500 物理步，未驱动机械臂。四件的根位置和倾角与各自存档差为 0 mm、0°。posthoc_geometry.json 记录满架姿态、目标复合碰撞体和手部几何，仅供离线核对。29 首次 postPose29.EWCoaxMY 因局部 os 导入遮蔽失败，修正后用新目录保存。

在各机运行根目录，以仿真环境运行 posthoc_grip_review.py，依次传入以下同机目录：

- 29：contactPose29.7xSBiRPI hoverSweep29.u10lYvMi seatA29.QGs0tLv4 autoMilk29.U0PJic4u
- 96：contactPose96.3FN7jVrh heel96.qXJcHcTx

对照：原始深度点重新拟合，允许微小俯仰与偏航，保持抓取相对变换，再由存档几何计算指垫首触。固定商品、理想对称驱动、原 EncoderLimitedClose。以下为右减左首触偏移（毫米）。

|物体|原拟合|微倾拟合|闭爪逻辑 原 / 微倾|
|---|---:|---:|---|
|酸奶饮料|−0.1793|+0.2537|完成 / 完成|
|苹果汁|−1.0918|−0.1500|编码器保护停止 / 完成|
|牛奶咖啡|+0.0380|+0.2976|完成 / 完成|
|西柚汽水|−0.2609|+0.1360|完成 / 完成|

仅固定接触计算，不含自由滑移、手臂路径和松爪。不能计入完整恢复成功数。未改变线上视觉拟合或轨迹准入。

## 连续变向负载复核

独立固定指垫试验 PASSIVE_ROTATING_LOAD=1、PASSIVE_FIXTURE_UM=40。由各自原始 dry_grasp 的抓取终点、退架路径和回位悬停路径重建末端方向；每个关节区间按 20×5 个仿真步插值，在商品质心施加相对重力差值，重力大小不变，末姿另保持 150 步。夹具不移动，商品自由响应；不含机械臂实际驱动、加减速惯性、邻品和落架释放。酸奶沿原 6° 路径，非新 12° 释放路径。只读原候选，未更改准入。288 项测试中 287 通过、1 跳过。

| 独立目录 | 实际步数（全程双指接触） | 底部原点最大漂移 mm | 最大转角 ° |
|---|---:|---:|---:|
|29 orientLoad29.2LRA1ZRi 酸奶|19551|0.044|0.056|
|29 orientApple29.iXd9J4ez 苹果汁|23551|0.191|0.276|
|96 orientGrape96.JtAaQQRx 西柚汽水|27551|0.068|0.093|
|29 orientMilk29.UbHdxsn1 牛奶咖啡|14351|0.060|0.031|

原始文件为各目录 vision/<物品>_tip/static_gravity.json 的 rotated_load 记录。四组未触发保护，无整臂动作。

## 独立静态双指承重试验（无机械臂指令）

- 29 loadStand29.bxAEhsD6 记录 36 种复合碰撞体、质量、质心、原摩擦和指垫。stock_contact_audit.py 的 PASSIVE_GRAVITY_FIXTURE 在独立 CPU 物理世界复制一个自由商品和两块固定指垫，按已存视觉夹持相对变换初始化，在横卧、45°、直立三种方向独立静置，每种 150 步、100 Hz。每个回合均无层板和邻品；另有满架静置对照。仿真真值只供诊断，不接入实际策略。287 项测试中 286 通过、1 跳过。
- 原计划原地初始化 jig29.Oph0SGJd，凸包相切 tangent29.n2AsZVyQ、tangent96.CzedbtYn 均首步触发保护。isolate29.AiiSNaXv 酸奶无重力时两侧仍约 92 N，单侧分别仅 1.22 N 和 0 N，几何相切的求解器间隙分别 -0.245、-0.080 mm。按单侧首帧标定夹具，PASSIVE_FIXTURE_UM=10 时 fixtureFit29.eniPAZFj 酸奶横卧转动 5°、直立滑脱；fixtureFit96.957q0X0Y 西柚汽水三姿态都滑脱。
- PASSIVE_FIXTURE_UM=40：各姿态全程 150/150 步双侧接触，三姿态末帧最大相对角度变化与峰值单指载荷如下。原始记录见对应运行目录 vision/<物品>_tip/static_gravity.json。
  - 29 load4029.0N7Izi7d 酸奶 0.066°、19.20 N。
  - 96 load4096.3KNwGwle 西柚汽水 0.061°、18.58 N。
  - 29 apple4029.yjx0dd3I 苹果汁 0.159°、25.48 N。
  - 29 milk4029.tiPDV6n3 牛奶咖啡 0.031°、21.63 N。
- 40 微米仅为固定夹具接触求解器的预紧偏置，非机器人位置指令。未修改机械臂执行准入、冲量验收、50 N 保护或原始摩擦。该项不是运动中夹持或完整扶正。

## 满架邻品与酸奶释放退手：独立离线几何复核

- audit_pregrasp_shelf.py --stock-reference 对应的静置场景为 29 matchStand29.GQSPhKNd 或 96 footStand96.4syq1cmw。与各候选 row_gap3.json 相同，按第 300 步 107 件物理外凸包建模，用倒伏后所记录的 3–4 个相邻商品中心作平移校正，近邻最大校正约 0.005 mm。阵列只供离线测距。其余商品按静置姿态。已核对肩至两指十个连杆。预抓余量每指 5 mm，原候选到悬停为止，刚性附着。
- 机械臂到邻品、目标到邻品最近距离（mm）：苹果汁 2.793/3.347，酸奶 0.446/3.149，牛奶咖啡 6.794/2.593，西柚汽水 9.594/2.822。酸奶悬停张爪时右指外包络与后件相交；只横移 -3 mm 仍有落架掌部碰架与沿原路径反退时扫瓶的问题。
- 29：python audit_pregrasp_shelf.py --yogurt-landing --stock-reference matchStand29.GQSPhKNd hoverSweep29.u10lYvMi。原瓶底 XY 不变，回位平滑追加 6° 偏航至 12°，下降 4.010 mm 到支撑面，80 个张爪区间后沿夹爪轴的水平投影反向退出。回位段目标到邻品最小 3.244 mm、掌部距货架 2.101 mm、右指距邻品 4.463 mm；完全张开退手时两指离静止瓶体不小于 15.909 mm；结束时最靠内右指在层板前沿外 23.74 mm。已复算。仅名义逆解与离散外包络，不含实际驱动、持物滑移、松手后动力学、全程自碰或控制器验证，未接入执行器。

## 四条候选路径：按夹紧预测开度预收双指（离线）

- audit_pregrasp_shelf.py 以原运行目录为参数，读取其 vision 下的 URDF、货架、目标模型和 dry_grasp.json。从接近末点反算货架坐标变换，用退架各段已存夹爪坐标系交叉检查，最大矩阵元素误差 <2e-15。原路径每段等分 20 份。用 URDF 碰撞 STL 凸包到完整货架三角网格的最小距离，包含层板边沿与立柱；并非用局部网格的最大差异代替净空。
- 四组前臂最小净空 6.40 mm，腕屈伸 6.46 mm，腕旋转 2.39 mm；最窄的是接近末点的左指。下表为原左指净空、预收每指、预收后左指净空、接近阶段双指到视觉定位目标凸包的较小净空，单位 mm。预收量为双指预测夹紧行程较小值减 5 mm，前 200 个插值采样渐进预收，再闭合到原夹紧位置。货架检查含闭爪段，目标距离只截至主动闭爪前。

| 原目录 | 原左指 | 预收 | 新左指 | 距目标 |
|---|---:|---:|---:|---:|
|29 hoverSweep29.u10lYvMi 酸奶|0.251|10.96|2.361|4.920|
|29 seatA29.QGs0tLv4 苹果汁|0.526|7.92|4.179|4.245|
|29 autoMilk29.U0PJic4u 牛奶咖啡|1.107|10.16|3.823|4.732|
|96 heel96.qXJcHcTx 西柚汽水|0.715|9.35|4.064|4.931|

仅几何对照，未更改既有执行准入规则或指令。接下来需检查邻品、实测执行滞后与带载夹持，不能计为扶正成功。

## 采集初姿下的六向局部碰撞轮廓核查

- 29 depthStand29.QhF3H9dK、96 closestArm96.xuoFfUX6 和 assemblyStand96.pO6Xt3Sa，证据为各目录 vision/DuffBeerCan_tip/envelopes.json 和 collision.json。均为独立静置，满架 108 件受支撑 1200 步，0 误碰。286 项测试 285 通过、1 跳过。
- CONTACT_DEPTH_CHECK=1 使用 2 mm 间隔的六向射线，分别取可见面和各物理凸包的最前面。针对只有物理投影或物理表面比可见面提前超过 3 mm 的位置，每方向最多抽 192 点，用最近三角面复核。CONTACT_ARM_ASSEMBLY=1 在当前姿态合并肩至双指 10 个可见部件、剔除退化面。3 mm 仅为复核采样筛选，不是验收容差。最近面为无符号距离，关节内部及开孔均可能入样，不用于直接缩减碰撞体。
- 单件到装配后最大采样距离（mm）：前臂旋转 53.71→39.47，腕屈伸 16.01→16.01，腕旋转 23.00→2.50，掌 4.04→4.04。双指在本分辨率没有上述多余投影候选。前臂最远点在局部 (113,-14.53,-1) mm；需确认外部可达性后再做分段。肩水平转动关节 44 mm 位于安装侧，不含躯干。19 个旋成瓶体最低环仅半径约 0.3 mm，物理支撑仍保留平底，未修改视觉素材。
- 只读分析，未更改控制器、机械臂模型或原始验收规则。

## 96 独立对照：Duff 罐底轮廓

- profile_collision.py 独立开关 CONTACT_DUFF_RIM=1，仅对 duff_can_rotated.glb 使用原网格最低 1 微米内的 64 点凸包底环和罐脚过渡面，保持支撑面高度及质量、质心、惯量。实测底环直径 53.77 mm。285 个单测中 284 通过、1 跳过。
- rimStand96.nT1vIkFO/vision/DuffBeerCan_tip/envelopes.json，三排 Duff 在 518 个采样方向上最大内缩从 footStand96.4syq1cmw 的 2.0823 mm 降至 0.5940 mm。静置 1200 步，108 件均有支撑，无误碰。
- 对照 footFall96.5ou8VVqm 原场景 Duff 倒落至 z=0.01155 m；rimFall96.unSytBZl/vision/full_shelf_visual_readback.json 末帧 z=1.41141 m，倾角 90.10°，层板仍支撑 108 件。DuffBeerCan_tip/disturbance_contacts.json 和 surface_contacts.json 均在第 331 步命中首排 AmberLagerBottle，物理接触末次为 800 步。未通过零碰撞，机械臂命令数 0。与同列第二件最小间隙 1.55 mm，无载。此试验独立于原 36 组，不覆盖原结果。

## 倒伏首碰与扶正阶段分开核对

96 footFall96.5ou8VVqm/vision：逐列合并 800 步 disturbance_contacts.json、surface_contacts.json 的目标接触对，取两种方法最早命中。cola 和 lit 分别对应 CocaColaPETProxy、LitEnergyDrinkClassic；仅把实例尾号 0 的指定首件列为目标。36 列中 7 列无目标与其他商品接触，17 列只碰邻列，12 列既碰邻列也碰同列后件。28 列先碰邻列，仅 GenericRedWineBottle 先碰同列后件（第 320 步，邻列第 337 步）。邻列 29 列均有物理及网格证据，同列后件物理 12 列、网格 11 列。事故由外力触发，机械臂静止。

第 800 步仍有目标接触记录的 10 列：AmberLagerBottle、BerryEnergyCan、CherrySodaCan、GingerAleCan、GrapeSodaCan、MineralWater、MonsterEnergyDrink、SakeBottle、SpritePETProxy、WheatBeerCan。其余 19 列曾碰但结束时已不接触；如另做恢复阶段检查，需要重新核对当时的邻品位姿、层板支撑和夹取空间，不能把先前接触从全程记录中抹去。

四份 dry_grasp.json 从接近末点到回位悬停，逐段检查 7 轴连续线性插值（每段 20 个采样，20 Hz，含段间和最终停止）。退架路点数、最大关节速度 rad/s、最大加速度 rad/s²：29 seatA29.QGs0tLv4 苹果汁 17/0.0410/0.820，hoverSweep29.u10lYvMi 酸奶 13/0.0569/1.352，autoMilk29.U0PJic4u 牛奶咖啡 7/0.0690/1.616；96 heel96.qXJcHcTx 西柚汽水 16/0.0678/1.752。均在过道转正。仅离线轨迹诊断，未执行带载关节动作，不计扶正通过。

## 苹果汁瓶首触后的双指轻触、张开与退手（29，局部物理仿真）

- coupledA29.hbeircBu：闭合几何直接初始化时两个刚性指垫穿入约 0.85/0.67 mm，第一步 591 N 触发保护。原始 coupled_seat.json 已保留，汇总 case 字段缺失在后续版本修复。separateA29.5YjKzYYQ：独立消除左右初始重叠后，直接 scene.step 导致未保持的原机械臂第 8 步碰到层板，未通过。后续恢复 StationHold 站位保持和原机器人全程接触审计。holdSeat29.5nsspK4E 两指无载，不计作已验证松爪。
- lightTouch29.SGyfN5k1/vision/AppleJuicePET_tip/coupled_seat.json SHA256 80fc9a0a29596bfdb51570ac676e3f2abf808bdb97f0b2f306ce59014890d0c2。基于 seatA29 的 26° 偏航、4.5° 侧倾、底缘首触位姿。两指初始各退让 0.850/0.775 mm，再按本场景初测间隙收 0.010/0.061 mm。第 2 步两指有求解器载荷 0.078/2.069 N，第 3 步右指仍有无载接触，之后脱离，无重触。0.2 s 张开，退手末端最近右指距前沿 12.558 mm。100 Hz、945 步，末 100 步持续支撑、最大倾角 0°，相对名义瓶底 XY 偏差约 (-0.017,-0.011) mm，未发现目标碰邻品、指垫或机械臂误碰。
- 仅局部初值试验：原臂保持采集初姿，运动的是复制网格的运动学指垫，完整退手臂形状用 FK 逐步做碰撞检查。轻触参数来自本回合间隙，非部署策略；尚未验证真实关节驱动下的整段夹持、带载回位和释放。

## 苹果汁瓶张爪与反向退手（29，重力轨迹叠加）

- exitProbe29.bZDy3kxz 初版按整数物理步取样，不用于判断接触变化时刻。exitBlend29.xA9CoU0x 改用平移插值和相对旋转向量插值。vision/AppleJuicePET_tip/seat_exit.json SHA256 58e08171e7bda19b9acffe7cbc95cbc6690c946afbd5ed1a6b617ad2e77f9cfb。按 26° 回位、4.5° 侧倾的名义首触姿态重建夹爪，满架自由回正轨迹独立生成，机械臂只在规划世界中复核，arm_commands=0。
- 夹指从每侧约 32.99 mm 线性张至原采集开度（每侧约 45.91 mm），160 个区间。瓶身保持至张开后再回正的对照通过。与回正同步开始时，0.50/0.35 s 张开分别在 37.50/45.94 ms 右指接触加深；0.25 s 在 73.44 ms 右指重触约 0.0063 mm。这是对目标瓶身的接触诊断，不是碰撞邻品。0.20 s 在当前采样下通过，随后沿回位路径反向撤手，288 个扫掠点无碰撞，最近为右指，最终离层板前沿 12.559 mm。
- 本次仅做几何比较，不代表实际驱动可同步达到指定开度，也不含手指施力对瓶身回正的影响。下一步检查带指垫耦合的释放动力学。

## 苹果汁瓶首触后自由落稳（29，独立重力仿真）

- gravitySeat29.bmj0ByUm/vision/AppleJuicePET_tip/collision.json SHA256 40ad4967ff6d7ce420e5d581800438983924dc16785285d6c634530b958e145d。同目录 motion.npz 保存全架 108 件位姿。PASSIVE_SEAT 读取并核验 seatA29.QGs0tLv4 的 dry_grasp.json，按首触原点与悬停方向设置苹果汁瓶初值，初速度和角速度为零，底部几何间隙 -0.0111 mm。保持原站位，机械臂始终在初始位，不进行夹持。
- 100 Hz 共 1200 步，4.50002° → 0°。末秒连续 100/100 步支撑，最大倾角 0°，位移跨度 0 mm；相对原位横向 -0.143 mm、纵向 -0.038 mm。非预期接触 0。只验证这一初值下的被动稳定性；仍需带夹爪的释放与撤手检查。

## 苹果汁瓶回位：首触几何对照，未执行松手

- 在过道内先对齐货列再转腕。29 laneUp29.mdoeFu8M 直立回位失败（24° 时掌部碰架）；96 laneLean96.ypPuwBxh 向侧方倾斜 4.5°、偏航 24° 后通过悬停。29 dropA29.gA0tA52S 同姿态下降 0.45 mm 即掌部先碰层板，不能以悬停代替落架。
- 29 seatA29.QGs0tLv4，CONTACT_TIP_GRID=inclined、CONTACT_CENTER=heel、CONTACT_HEEL_BAND=witness、CONTACT_LANE_RETURN=lean、CONTACT_TOUCH_PROBE=seat。原位抓取、斜退、过道转正、对列、侧倾 4.5° 回位。附着几何按 0.1 mm 下降并查中点，首次接触即停止。25° 下降 1.15 mm 首触为 gripper_link 与 mixed_shelf，不通过；26° 下降 1.65 mm 首触只有 AppleJuicePET:0:2:11:0 与层板上表面，未检出机械臂碰架或邻品接触。vision/AppleJuicePET_tip/dry_grasp.json SHA256 acca28b94609437b1099bad7cf25d9f237df01456cec88d955f1402f0b2ac73c。
- 首触探测独立于悬停关节轨迹，仅用于几何诊断，不下发动作。仍需核验张爪净空、瓶底由边缘支撑转为面支撑、撤手和物理稳定性。

## 苹果汁瓶倾斜退出、过道转正与回位干涉

- 29 incApple29.vIMTZ9vE：CONTACT_HEEL_BAND=deeper、CONTACT_TIP_GRID=inclined。绕瓶底抬起瓶口，倾斜退出后绕中心转正；保留各段携物、关节、货列和前沿检查。4 个携物候选中 3 个走完 lift + 17 个退架点 + right_in_aisle，另 1 个在第 17 点关节分支跳变。回位无解，未发关节命令。vision/AppleJuicePET_tip/dry_grasp.json SHA256 19af8fda268720b09d03cb2da399f9ef3aaa61afe36304a8ea5151f997391f29。
- 96 flatApple96.8PdCZwUS：进爪时减小手腕倾斜，48 个候选均无 IK，保留原 -8° 进爪。SHA256 442189a5492319b503c613841d842b1cc13f584ace9eae756975d300e13ba82e。
- 29 witnessA29.BaAL5QBq：CONTACT_HEEL_BAND=witness，距底 38 mm、-62°、0.78。回位 18° 时第 247 个扫掠采样碰到 mixed_shelf，gripper_link 接触点约 (1.0167,-0.2508,0.9792) m、法线 (0,0,-1)，前沿 y=-0.251172 m、层板 z=0.979782 m。其余 FCL 见证点含凸体外推，不能都当作物理实测。SHA256 0124c35cd7a07579e4c48125c3f5381d6c790c1acd492e687725443e6ceb488c。下一步只在过道调整回位姿态，核对掌部净空、后排避让和落架松手可行性，不视为已扶正。

## 向底部倾腕的几何预演

- 29 heelDeep29.cUvEgdjv：AppleJuicePET，CONTACT_HEEL_BAND=deeper，距底部 38 mm；4 个候选通过双指几何与开爪进入检查并进入搬运检查（-62°/0.78、-65°/0.80 双侧、-65°/0.78）。抬升终点无接触，水平退架终点与 mixed_shelf 重叠 8.1075 mm，候选均被拒。下一步应检查过道端点与长瓶转向所需净空，不放宽夹指要求。arm_commands=0，vision/AppleJuicePET_tip/dry_grasp.json SHA256 f622c565ba13e399358826220f0b673cf8ac98bbac9ac1cfc33c769b0b49672c。

- 29 heelBand29.qUYaWjzL：AppleJuicePET 改为沿轴从底部 38/48 mm 选点，原 35 mm 端部约束保留。48 个中 17 个通过 IK（均为 38 mm），7 个指尖穿透或接触不确定，10 个缺双侧内垫接触。SHA256 9493334c3f19d3505d54e6f68dbfc99a12376eb808e656241b5abd152f1f2551。
- 29 heelFine29.AfQ7qfIL：38 mm 处 0.89–0.94 倍半径退距，48 个中 30 个通过 IK，22 个指尖穿透或接触不确定，8 个缺双侧内垫接触。SHA256 cdb74bb4db1b908fe40c8204543d0bb8776de00b3f9aa972f9f77b58ce5e845f。

- CONTACT_CENTER=heel、CONTACT_TIP_GRID=auto、CONTACT_LANE_FIT=1、CONTACT_REFINE=1。夹指翻转时让倾角同步反号，保持手腕偏向物体底部。角度、插入量、抓点同时变化，不能单独归因于倾腕。未变更执行准入。
- 96 heel96.qXJcHcTx：GrapefruitSodaCan 通过几何预演，第 5 个侧抓候选，轴向偏置 -22 mm、接近角 -62°、插入系数 0.95、倾角 -8°，退架 tip 共 16 个路点，回位偏航 24°。vision/GrapefruitSodaCan_tip/dry_grasp.json SHA256 4acc09ba8d9eeb4142c5378dc790bfe3ba4d210dae3463ab0b1775fc2b46923c。仅到悬停，未发关节指令。
- 29 heel29.0b9hzvyf：AppleJuicePET 的 48 个侧抓候选均无可用 IK，36 个有碰撞对，12 个未返回碰撞对。dry_grasp.json SHA256 a1a966a3a2a664189b4217f7e20b8e43c1e66fc4f1573679d31b62d3e675658d。

## 牛奶咖啡罐、苹果汁瓶、西柚汽水罐分段对照

- 29 autoMilk29.U0PJic4u：CONTACT_TIP_GRID=auto 选中 monotone，复现 96 牛奶咖啡罐的抓点参数、7 个退架路点和回位偏航，arm_commands=0。vision/MilkCoffeeCan_tip/dry_grasp.json SHA256 69a178bee1987b60f3e89c2e1aa5ba13f4af4007ddb60ed5474c183e41715e7d。当前仅预演到悬停，未验证实际闭爪、载荷、落架与释放。

- otherTip29.cdzEX3YN、otherTip96.KacQMd0d：满架原站位，每件初始与倒伏 800 步未检出非预期接触。每件 48 个侧抓候选均无通过的 IK。bodyTip29.tZaNPBvI、bodyTip96.RvBLTcKK 改用 CONTACT_CENTER=body 及 CONTACT_LANE_FIT=1；苹果汁瓶和西柚汽水罐仍无可用解，碰撞对涉及货架。broadTip29.OkrOzxW5 更宽的角度组合每件仍 48 个 IK 拒绝，不能据此断定超出臂展。
- 牛奶咖啡罐：bodyTip96 的候选带向底部移动 7.142 mm，7 个 IK 成功，4 个进入携物预演，被严格短瓶模式以 expected a short horizontal bottle 拒绝。milkBody96.mU52gFWE 使用水平退架规划，首个侧抓候选通过，偏置 -7.139 mm、角度 -68°、插入半径比例 0.83、闭合轴 -8°；抬升、7 个退架点、过道转正和 12° 偏航回位悬停。dry_grasp.json SHA256 6fef912d22bef667f096dbbaf1d3716550581f0f98907f71d9a56b286c266109。未发关节指令。
- 新增预演选项 CONTACT_TIP_GRID=auto，按原短瓶高度、水平轴及姿态条件分流，其他形状走原 monotone_retreat，保留两条路径上的碰撞检查；未修改执行准入。

## 酸奶瓶回位检查（29，只读）

- 已通过 interpolated_hover_geometry_verified，tip_sweep.json SHA256 `dc625efd6ccc9cf6cbf131d5fb7d46cc8d19a5aa83ecd37984ce45178c4252ee`。回位 1460 插值点，measured 原位及 ±1 mm 各 2920 次检查通过。回位最大倾角 0.02021°，终点 0°，距计划悬停点 0.00941 mm，最小关节限位余量 0.5834 rad。arm_commands=0。

- 审计目录：`audits/recovery_v02/hoverSweep29.u10lYvMi/vision/YogurtDrinkBottle_tip`。dry_grasp.json SHA256 与上次 tipSweep29 相同。动作前 108 件有支撑，before_motion_contacts.json 未记录碰撞。视觉拟合 203/207 点。
- 将固定中心回位的 13+60 个采样区间各细分 20 次，核对原始节点、全臂货架约束、关节范围、携物路径及相对悬停目标的瓶底位姿。刚性夹持预演不包含落架、松手或自由站立。

## 酸奶瓶插值路径复核（只读仿真）

- 29 tipSweep29.JtwYAPqv：vision/YogurtDrinkBottle_tip/dry_grasp.json 仍为 b8f0896eaca485384d6ab367d61eb4bdf68fd674d09dc15fd021f4a2fb848688；同目录 tip_sweep.json SHA256 7af60788c52bbbd714d39b4088263828a399e66721412cb8ce120aaf9cb50db6。CONTACT_TIP_AUDIT=1 仅在几何预演后使用独立检查器，不发送仿真关节指令。
- 原位及沿夹指轴 ±1 mm：开爪进架 396 条插值、2376 次检查；刚性夹持假设下抬升、13 个退架路点、过道转正共 15 段 2420 条插值、14520 次检查。FK 最大中心误差约 0.010 mm。第 9 个退架点倾角 50°，10 至 12 为 45°，第 13 点恢复 90°，之后才转正至 0°。不能把第 9 段作为转正阶段。未模拟接触载荷、实际闭爪和松手。
- 旧酸奶瓶执行器仅准入 7/8 个退架点，旧轨迹凭证不适用。新路线需要独立版本逐段核对凭证、顺序和姿态，不能沿用旧回执。

## 酸奶瓶倒伏：双机通过抓取至回位悬停的几何预演

- 固定原站位、满架、分段碰撞体、同一外力扰动。29 yogurtRefine29.tGCb27Ui 水平直退 419 次几何检查后受阻。96 yogurtGrid96.9yZ6DTEF 与 29 yogurtPairs29.WQ2xImHS 允许横向绕行，1545 次后仍受阻，29 记录了同列第二件 YogurtDrinkBottle:0:3:11:1 和 mixed_shelf 两种阻挡。29 yogurtUpper29.DNH9zgTq 增加 80 mm 向上搜索余量仍失败（3831 次）。均未下发动作。
- CONTACT_TIP_GRID=1 只在几何搜索中增加瓶口朝上退架候选，不改原执行准入。29 yogurtTip29.Ua0NbUti 与 96 yogurtTip96.qjn81mC0 均得到 grasp_and_hover_geometry_checked，vision/YogurtDrinkBottle_tip/dry_grasp.json SHA256 同为 b8f0896eaca485384d6ab367d61eb4bdf68fd674d09dc15fd021f4a2fb848688。vision/full_shelf_visual_readback.json SHA256 分别为 db70d75cb46ca0c3eafe150cafc12bd1151f47be5cf073ad76d2b582a0f2604e、799d64dc9b893ebe393fef5856f66e94efd9dfbeef7c497132f5e1f52760577b。
- 第 8 个候选通过：轴向偏置 -18 mm，接近角 -68°，插入半径系数 0.83，闭爪轴倾角 -8°。抬高 28 mm，外移 12 mm 后绕瓶底每 5° 抬瓶口至 45°，向货架内侧横移 30 mm 同时退至过道；恢复原过道姿态，接原扶正和回位悬停，回位偏航 6°。13 个退架路点，212 次瓶身几何探测。初始倒伏 90.26°，扰动 800 步无误碰。机械臂实际指令为 0；新轨迹还需要独立开爪进入、闭合承重、带载操作与松手退架验证。未借用旧单凸体酸奶瓶的执行回执。

## 汤力水完整通过，黑咖啡罐横移复位预演

- 96 wideSweep96.rcRTKVx2：每指 45 mm，离线 2 条路径 × 5 个偏移 × 2712 个端点和中点全部通过。vision/full_shelf_visual_readback.json SHA256 93eaf0b93413d9681e921ea464a9b4cd1d810da3cfe1d783331cae7662d5395d。
- 96 wideActual96.QD8cmMK4：CONTACT_TONIC_CENTER_OPEN=45mm，保持原有分段退手、跟踪补偿和完整碰撞检查。外力扰动，TonicWaterCan 89.7685° 至 0°，全臂完成回位、张爪、1356 条撤手和独立站立，最小退架净空 18.399 mm，最终相对名义中心 (+0.386,-1.496) mm，独立站立 7650 步/100 Hz。21970 物理步含扰动、95277 次表面检查均无误碰。vision/full_shelf_visual_readback.json SHA256 5a7aa7f373d9bf4d1e0f803f0156a1bc5347f8ed08d80ffed773191bf6705255；vision/TonicWaterCan_tip/release_substeps.jsonl.gz 核实 21170 行及 SHA256 435b3cc067df69c28453a26e32f87ec4a05333f38dc012d91490ad2c20cbbe2a。尚非机械臂自身触倒。
- 29 padCycle29.atLgACQu 慢推仅滑动；continuousPad29.4CKsoTyB 原高度连续侧推撤指预测擦罐；highPad29.eoYpzd2Y 抬高 19 mm 后完整推离，罐底/层板摩擦 0.3，峰值倾角 0.385°，终点位移 (+37.740,+2.912) mm。shiftVision29.qkBG7ORq 基于双目深度独立拟合 (+37.790,+2.831) mm，偏差约 0.095 mm。使用原始碰撞形状复制指垫，非整臂实测。
- 29 returnPad29.aRqXni6M、alignPad29.VNiz6zRN、midPad29.fA3LuTEX 首触高度/方向未通过。samePad29.cnFDAvRr 反推碰到第二罐，保留失败。crossPad29.mxtkQqhW 单平移不能纠正推力方向；yawPad29.tk46IyDt 改腕偏航后退指阶段左指预测擦目标。marginPad29.90OS0vxo 将视觉回位预留量改为 15 mm，前后两段指垫预演完成，邻品位移 0 m；复拍双头测得残差 (+14.949,+1.868) mm，回推后静置 100 步，直立。vision/full_shelf_visual_readback.json SHA256 0157e8436b93956a7330d1d4d86692b53e6ab214035fbe6b37cd864b6b72f06e。以 CONTACT_PAD_CYCLE、CONTACT_PAD_CONTINUOUS、CONTACT_PAD_HIGH、CONTACT_PAD_RECENTER 均为 1 运行。两段之间的连接仅作几何检查，未执行连续整臂运动，非倒地扶正；下一步需完整接入运行时视觉反馈和安全撤回。

## 44.5 mm 全撤手离线复核

- 96 centerSweep96.9qtfpkh3，vision/full_shelf_visual_readback.json SHA256 11963fa4ddf67ed45b0d4f09e490984729174dedc4a219817d3e25049b153d5a。零执行。基于浅下放回合实测落座的两组关节角、五种横向/纵向偏移，计划 1356 条指令各查中点与终点。指令路径 5/5 组无碰撞；实测路径 4/5 组无碰撞。实测偏移 (-1,0) mm 在索引 689（第 345 条指令终点）右指触第一罐，几何重叠 0.001787 mm，该组中止。不得作为已放行方案。下一轮检验 45 mm 或调整横向撤出段，保持每个偏移及两条包络完整检查。

## 汤力水落座后撤手起点

- 96 seatSweep96.EYCVOWoP 全档完整扫掠 900 秒超时，无完整回执。seatStart96.I4KgVel4，SHA256 87bfa2f378160d516bc40ba73fce94ad1000449209c8d86cfb07001445a03ef5：用实际第 93 步停止后的关节与视觉姿态做离线复核，零执行。原单指 45.71161 mm，五个偏移在指令路径第一个中点右指与同列后罐接触，中心深度 0.01267 mm。42/43 mm 分别在局部撤出 5.4/10.7 mm 处右指触前罐。44、45 mm 均通过局部 IK 和前 8/1356 条指令两条包络及五个偏移，未验证其余指令。独立 CONTACT_TONIC_CENTER_OPEN=1 仅用于原汤力水首罐分段退手，候选 44.5 mm，按原路径完整复验后才可执行。

## 真实机械臂侧触（仿真）

- 29 boundedTouch29.vhxN8yIl，vision/full_shelf_visual_readback.json SHA256 0680e42a6d03147d1d7a03a3723821e8fc0ab8bc917a65165392a0168bcf65b6。保持原始 48 点前缀，在九种位置重建首次接触索引 [40,42,43,47,48,50,54,55,56]，仅在该窗口内推进。第 1810 条指令触发立即退回。BlackCoffeeCan_tip/recovery_contacts.json 唯一命中为左指与目标罐（物理步 9048 至 9062），峰值 0.093635 N。共 3632 条指令，18960 步含静置、85167 次表面检测，其他商品位移峰值 0 m，无误碰；回位误差 4.65e-6 rad。未触倒，未计为扶正。帧保存在 BlackCoffeeCan_tip/shoulder_touch.npz。
- 后续版本在 stock_contact_audit.py 增加仅事后使用的 touch_history，记录首次接触、脱手倾斜、再次接触、最终自由站稳的时序，不把初始直立轻触算作扶正。

## 首触与开度实证

- 29 firstTouch29.zbuDIfrQ，vision/full_shelf_visual_readback.json SHA256 b4752a1afccce41ab6dc13167a96d3a62a81bf692a236aca3210a73b39da5eb3。到预计算第 48 点时几何证据约 0.00166 mm，实际 580 个指端样本峰值 0 N、无目标接触，倾角始终 0°。执行 3624 条指令，18920 步含静置，85047 次表面检查无误碰；回位误差 4.65e-6 rad。未发生触倒，不能算扶正。后续需在已筛过的接触区间内按实测接触而非名义相切终止。
- 96 jawAudit96.dUPxsv4R，SHA256 5bb6c8783b47fdb1516c55656e1d6d5e174a9ed2055018fcb56e9e4749b1146d。仅用绑定的调平回执在预计落座点测试，10 档开度、实测与指令两个包络、5 个位置，共 100 组。单指 35 mm 时指令包络有两个偏移出现左指碰目标；36 至 44.15 mm 各档均未复现右指碰后罐。需核对真实落座关节及第一步扫掠；未变更执行开度。

## 侧触前空载复核及汤力水实放

- 29 emptyShoulder29.CXSkvIqk，vision/full_shelf_visual_readback.json SHA256 76d7bce90458ee6b672813555f7c96eeb3e3b57b86a72bd40f59fb255c71f128。双目重建黑咖啡罐，九种偏移几何检查，空载往返 3508 条指令，18340 个物理步、83307 次表面复核，未接触商品或货架，回位误差 4.65e-6 rad。
- 96 normalAudit96.5q6AUJkV，SHA256 8149548e0179b5acc47b22828da622e4ce93a47faa4aabd5200f304d6c8c426d。索引 107 指令对应罐底低于支撑平面 0.233 mm，FCL 接触法向接近水平，返回 33.906 mm。仅将分段退手方案下放终点上调 0.10 mm，未改任何碰撞门槛。shallowCheck96.2PLkijmp，SHA256 448bdc390d7cb71fae2b0a2078105ad952f6644abd9eb4f55edb57e4b312c63f：预演下降 4.254 mm，五个偏移仅有层板支撑，实测与指令包络峰值分别 0.05004/0.13059 mm。
- 96 shallowActual96.w1Ahusj0，SHA256 af552a0f08ec21cec86fcc5b000f3d2fd121fe830b49f39a957db76b91d67188。实际下放，13480 步、55467 次表面复核无误碰，层板支撑 63 步，倾角 0.108°。指令包络撤手第 0 步预测右指碰同列第二罐，未执行张爪，仍在夹持，不算扶正成功。

## 汤力水下放拦截与侧触几何

- 96 splitActual96.zJqzw2WT，vision/full_shelf_visual_readback.json SHA256 4f2cfacfbdddc6b843cdb6682bc3857e7e9165c566d13c2319d95cc42acb6d00。实测调平 0.03956°，含扰动 12955 步无误碰。分段撤手、下放、释放几何预演通过；补偿路径复核在下放前拦截，实际未下放或释放。
- 96 landingPairs96.4PhDr897，SHA256 c21ee19c8933e4f9d946cb9360fc0a9a75c09a47b133718ab222cbedec6e4ef1。只读使用原绑定 fullEncoder96 调平回执重新做几何预演，未加入新准入哈希，arm_commands=0。active_view.contact_audit：原点和上下左右各 1 mm 的五组位置，仅 mixed_shelf 与目标接触；120 步实测路径预演均在索引 104 首次接触、最大 0.15 mm，指令路径均在 102 首次接触、107 超限，最大 32.91 至 34.91 mm，中心 33.9062 mm。名义下降仅 4.354 mm，需独立核对接触面、分段、法线和位姿，不将此判为已发生的物理穿透，不放宽门槛。
- 96 compoundShoulder96.2dv2xvSZ，SHA256 6d3aa2e7038b1240dac5d46f6277127e15ac90a128fc8100ce94fb224dbb5c6f；TonicWaterCan 第 2 层第 7 列首件侧壁几何预演通过，候选接触窗口 41 至 56。黑咖啡单视角不足。
- 29 stereoShoulder29.5wbMTOdB，SHA256 5866b29d00beeb75ae4cd955703bf777d789cecdab1b36114fd35540552e38a6。BlackCoffeeCan 第 3 层第 7 列，双头部合计 101 点，原位和静置末帧独立复核。左指侧触目标 74% 高度，9 个偏移预演通过，窗口 40 至 56。两项均 stationary_preview，零机械臂指令，未模拟手臂实际触倒。

## 黑咖啡实测撤手与分段撤出预演

- 29 fullEncoder29.ez2zDz1C，vision/full_shelf_visual_readback.json SHA256 78401c19bdc72b0a3de652e787081ad5214bd525b06c2ea3ec3c6d3bec58175b。模拟外力倒伏。完成全部 636 条空载撤手指令。18810 物理步无误碰，75034 次三角网格测试无相交。末 4278 步（42.78 秒）持续由层板支撑、手臂不承托，实测末倾角 0°，中心相对原位横向 -0.168 mm、纵深 -0.468 mm。原报告末端检查收到 9 维控制器数组而非 11 维规划器数组，原状态保留。
- 29 recheckExit29.EBNyEYM4，SHA256 2be6d671a902cdec51b1eab65e4d60c0c7533e7ce828d09a05f110d2c72b2eae。用上次撤手末端指令加实测跟踪残差、实测夹爪开度，按规划器顺序放回索引 [1,3,4,5,6,7,8] 和 [10,9]；其余两个头部关节不属于手臂。离线核验全部 10 连杆退出，最近右指净空 26.8275 mm。新在线核验直接取与 SharedExitCheck 相同的关节序列。
- 96 fullEncoder96.QgdHeU4f、diagnoseExit96.P9jMh7IH：确认汤力水右指在张爪撤出时预计擦到目标。splitFull96.3NPwkQQS 采用每外退 12.5 mm 同时横移 -5 或 -6 mm，四组共 100 mm 后净空约 17.7 mm。splitDry96.SlKAo7xG，SHA256 6ccbcbadd06bb2582dc553e78685124bf782133b35cdf5787b73419b5c187003，-5 mm 分段预演通过下放、开爪和撤出，未发指令。


## 已松爪独立站立：黑咖啡罐；汤力水罐仍夹持

均为 108 件分段货架的独立仿真，起因是模拟外力，并非机械臂真实碰倒。原始回送存档做盲估后与真值事后对比，黑咖啡和汤力水高度误差分别为 -0.043 和 -0.067 mm。腕部校验横向轮廓，固定相机以同一组射线联合辨别高度。起始货位中心来自双头部深度。下列 SHA256 均指 vision/full_shelf_visual_readback.json。

- 29 pooledLand29.4EWhQSq4，f22d5eb17e32ff56cd0e1ec366188c6843efedcf6706f87020326bd8ec7d89b4。黑咖啡从 89.854° 到 0°，全程 16080 步，物理与网格误碰均 0。vision/BlackCoffeeCan_tip/release_substeps.jsonl.gz SHA256 900223d25b5a773f881c00d1fe20d7b986f6481889477e4b230ebfdb9f4d9fb9 核验一致。末 1550 步均有层板支撑、无手臂承托且不在夹持中，100 Hz 共 15.5 秒；相对视觉原中心 -0.220/-0.374 mm。实际物理扶正通过。执行 90 条撤手指令后 withdrawal endpoint not verified，hand_withdrawn=false，不能视为已完全退架。
- 96 pooledLand96.SW0GEzVj，b5ab09479f3f48c1e16ffb41984a3c2926ed93a34d6a6711234007886fcdd2d2。回送定位通过，架外与架内的编码器偏差不同，与同姿态历史末 8 帧一致。改为仅在原 SHA 绑定的同姿态、同负载且读数重复时校准。
- 96 pairedLand96.WgafdOmr，94ec500259c7b131502c2ea19654c0c4770f37aa346b89c53a78b07395b794c5。汤力水罐实际调平到 0.040°，12955 步无误碰，未落座未释放。首条下放预演通过 18 段，9 条开爪撤手预演在 9.6 至 17.3 mm 间无连续 IK 分支。下一步检查撤手路径连续性和卸载后偏差，保留实际接触检查。

## 分段碰撞版：回送实测，尚未松爪

两台仿真都已退出，均在原货位上方 return wrist pose unresolved。以倒伏到扶正全程没有目标误碰其他商品、机械臂误碰其他商品或货架，且松爪后能独立站稳为准。没有按冲量大小筛选。两次均为外力倒伏，仍夹持，独立站立 0 步，不能记成功。

| 目录 | 末倾角 | 含扰动的物理步 | 可见网格相交测试 | 物理误碰 / 网格相交 |
| --- | ---: | ---: | ---: | ---: |
| 29 compoundBack29.bUwQ2Pbv 黑咖啡 | 0.2914° | 12770 | 46716 | 0 / 0 |
| 96 compoundBack96.ApZpewE7 汤力水 | 0.5543° | 12535 | 47642 | 0 / 0 |

vision/full_shelf_visual_readback.json 的 SHA256：29 为 4aaf04c344d1c4bca1d28920e6ac682d363637bfd5da89ad6b8b2bbf0a4814e5，96 为 1257b6f9cbae5a5faba130a59a41979c1ff412d18872d3de22c61a6ea3e39e4d。各自 vision/<商品>_tip/ 下的 recipe_return_aisle.npz 和 recipe_return_hover.npz 是同步图像，另有 disturbance_contacts.json、recovery_contacts.json、surface_contacts.json。

离线以通道末视觉姿态按腕相机变换外推，不用仿真真值。径向投影深度差小于 3 mm 的头部、右头部、腕部像素分别为 8/43/340 与 30/67/178。黑咖啡一路固定相机不足 25，汤力水在合并固定视角前即因腕部不足 240 返回。下一步优先补充可见罐沿的视角或多帧几何约束，独立验证高度后再落座。不能直接复用旧版悬停凭据。

## 七列第二阶段：实测夹持转正

29 黑咖啡 sixLift29.RX4KBvCv 抬升 26.30 mm，compoundTurn29.0A6K4WO4 SHA256 cba229c6588d3e8fdb7387ce1ec1a75b53fd9707f1f2d48d887ebcda591db18e；96 汤力水 compoundTurn96.hhOisD1s SHA256 373e22d4f083833795f0175bbbcfc681d67b64450eee4967ed249c08b345ec71。哈希均指 vision/full_shelf_visual_readback.json。保持原位姿、分段版 396 个商品碰撞分段及逐步物理/网格双检，模拟外力倒伏，并非机械臂实际撞倒。

- 黑咖啡、汤力水两次连续仿真各实际执行 133 条抬升、400 条退架、632 条转正指令。五段退架及转正末腕部视觉确认通过。物理后验分别 89.854°→0.297° 和 89.769°→0.310°，掌内滑移终值 0.250 和 0.206 mm。含倒伏分别 9500 和 9445 步，未记录目标与其他商品、机械臂与其他商品或货架接触。两件仍在架外夹持，standing_ticks=0。
- 两者回送预演 dry_sweep_checked。沿已核验竖直尾段截短，29 第 105/106 路点预计离板 5.27 mm，96 第 99/102 路点约 4.14 mm。已接入 --contact-upright 绑定各自证据，未实际运行回送。下一步验证夹持回到原位上方，再核对落座和释放，不能重用旧单凸体悬停记录。


## 新版七列复核

同一批 108 件共 396 段，29 与 96 后续 localReturn、实测进爪、实测闭爪和抬升均逐件比对规划器碰撞体及偏移数量，机械臂和商品同时检查 PhysX 与 FCL 可见网格。外力倒伏，非手臂触发。以下没有整回合成功。29 根目录 /work/robot/robobenchmart-dexgraspvla/audits/recovery_v02，96 根目录见下节。各目录主证据 vision/full_shelf_visual_readback.json，另有 vision/<case>_tip/{dry_grasp.json,disturbance_contacts.json,recovery_contacts.json,surface_contacts.json}，按阶段生成。

- 初筛 compoundScreen29.mjd8fNUr、compoundScreen96.Pfts7fB3。DuffBeerCan 未碰邻件但跌落层板，末端根坐标 z=0.01155 m，不能按原位在架物品恢复。其余六种传统视觉估计原点误差约 0.69–1.43 mm。MilkCoffeeCan、AppleJuicePET、GrapefruitSodaCan 无获准进爪路线；YogurtDrinkBottle 有五组双指几何匹配，四条搬运候选的单调退架搜索均未通过。不能沿用此前单凸体成功结果。
- localReturn29.lx98aKg7、localReturn96.07X9efAn：CONTACT_LOCAL_RETURN=1 在原回转角间隔内加入 6° 步长，回送允许连续局部 IK，再做全关节与载物扫掠。汤力水两机同一 SHA256 路径，6°、204 扫掠采样，黑咖啡 18°、212 采样。两条通过路线均不需要局部 IK 修补。均为几何预演至悬停。
- 29 BlackCoffeeCan：compoundEntry29.8iOosrY0 腕深歧义，精确径向轮廓 sectionWrist29.lgIW4ZKH 进爪通过。compoundHold29.yO7T44gM 实测 364 接近、117 闭爪，末 8 次持物确认，3205 步双检无误碰，未抬。SHA256 ac199249fddf3afc3042094347137ff03418a9149b5787a6e5ad690a63cff356。
- 96 TonicWaterCan：compoundEntry96.tYf4c66r、compoundHold96.fZxozMry 接近和闭爪通过；compoundLift96.o1FOs2qJ 两节点抬升 5.79 mm；sixLift96.BKbvvYBy 完整 6 节点 133 条抬升指令，抬高 24.44 mm，连续离板 583 个物理步，滑移约 0.53 mm；含倒伏 4285 步无误碰，未执行转正、松手。SHA256 92494f24978355aee67b2ad32faeef2f7946e9925ec2adf16d552b307897ce89。
- 下一步需独立核查五段载物路径（汤力水节点数 6/3/4/3/3/4/31，含抬升和转正），避免套用旧 7/8 段瓶体假设；29 黑咖啡需用本次持物证据先试抬。测试 245 项本地通过，另 1 项截面连续性已在 96 环境通过。

## 36 列分段碰撞体与双重检查

判定：实际扶正且松手后独立站稳，目标不碰其他商品、机械臂不碰其他商品或货架。允许目标受层板支撑和夹爪正常接触。碰撞不按冲量大小豁免。每物理步核对求解器接触与可见三角网格相交，任一命中记录碰撞；运动控制不读网格审计结果。机械臂检查肩到双指 10 个部件，物理接触额外覆盖所有机器人连杆。

96 证据根目录 /work/robot/robobenchmart-dexgraspvla/recovery96_handoff.mERjjfOq/recovery29-96/runs_96。旧版静置 shapeAudit96.IyRtndjA，旧版倒伏 surface96.3cmoDI7t 和 surfaceRest96.hOTdYkHP。31 种分段过渡版 ringStand96.zL6kD9rk、ringFall96.aIvDCNrD。36 种分段版初试 crossStand96.GTT9fS4O。芬达下部增加 10 mm 截面后静置 footStand96.4syq1cmw，倒伏 footFall96.5ou8VVqm。每个目录下 vision/base_readback.json、vision/<case>_tip/ 下的 disturbance_contacts.json 和 surface_contacts.json 为逐对依据（静置为 collision.json、motion.npz、envelopes.json）。保留原碰撞体和实验目录，分段为独立选项 CONTACT_PROFILE=1 CONTACT_SECTIONS=1 CONTACT_ASSETS 指向 preprocessed，双检 CONTACT_SURFACE=1 CONTACT_RECOVERY=1。尚未用新版完成动态扶正。支撑规划仍以整体凸包保守检查。

36 种共 108 件，每件 2–5 段碰撞体，质量、质心、惯量保持。静置 1200 步均受支撑，无商品间及机械臂误碰。芬达第三排峰值倾角 3.529° 降为 0.031°，首排瞬时 2.832°、终值 0.048°。肩及手指等 10 个部件为增加网格交叉检查，非更换机器人动力学模型。

每列单独复位，300 步静置、500 步外力倒伏，手臂不动。下表仅统计倒伏阶段是否碰其他商品，不是扶正成功率。旧 25 列双检命中，5 列仅物理，6 列无。新 29 列双检命中，7 列无。无糖可乐另有第 338 步两对仅物理受力（同列第二件、相邻西柚汽水第二件，间距 0.663、0.840 毫米），计碰撞。

| 商品 | 旧版 | 分段版 |
|---|---|---|
| SpritePETProxy | 碰撞 | 碰撞 |
| PepsiPETProxy | 碰撞 | 碰撞 |
| SparklingLime | 碰撞 | 碰撞 |
| SpringWater | 碰撞 | 碰撞 |
| MineralWater | 仅物理 | 碰撞 |
| TonicWaterCan | 碰撞 | 无 |
| GingerAleCan | 碰撞 | 碰撞 |
| CherrySodaCan | 无 | 碰撞 |
| GrapeSodaCan | 碰撞 | 碰撞 |
| ColaZeroCan | 碰撞 | 碰撞 |
| GrapefruitSodaCan | 无 | 无 |
| GreenTeaPET | 碰撞 | 碰撞 |
| OolongTeaPET | 碰撞 | 碰撞 |
| LemonTeaPET | 碰撞 | 碰撞 |
| BlackCoffeeCan | 无 | 无 |
| MilkCoffeeCan | 无 | 无 |
| BerryEnergyCan | 碰撞 | 碰撞 |
| CoconutWaterPET | 碰撞 | 碰撞 |
| OrangeJuicePET | 碰撞 | 碰撞 |
| AppleJuicePET | 无 | 无 |
| AmberLagerBottle | 仅物理 | 碰撞 |
| WheatBeerCan | 碰撞 | 碰撞 |
| DryAppleCiderCan | 碰撞 | 碰撞 |
| PearCiderBottle | 碰撞 | 碰撞 |
| LemonRadlerCan | 碰撞 | 碰撞 |
| PlumWineBottle | 碰撞 | 碰撞 |
| SakeBottle | 仅物理 | 碰撞 |
| KombuchaBottle | 仅物理 | 碰撞 |
| SportsDrinkPET | 碰撞 | 碰撞 |
| YogurtDrinkBottle | 无 | 无 |
| cola | 碰撞 | 碰撞 |
| lit | 仅物理 | 碰撞 |
| MonsterEnergyDrink | 碰撞 | 碰撞 |
| FantaSaborNaranja2L | 碰撞 | 碰撞 |
| GenericRedWineBottle | 碰撞 | 碰撞 |
| DuffBeerCan | 碰撞 | 无 |

29 axisSeat29.ugTOkPHF，vision/full_shelf_visual_readback.json SHA256 74ab429b7331969b4cec80ae03ba3bb852edc1279caab2e17e96a7ed94170e02。原单凸体 SpringWater，14 段后实测下放，层板支撑 61 步，90.016° 到 0.044°，恢复 21320 物理步无新增误碰；仍夹持，release_commands=0。倒伏第 31、68 步起分别碰 MineralWater 第一和第二瓶，整回合失败。外部扰动非臂碰。后续须在 29 迁移新版物理场景，重新审查多凸体规划与动态接触，不能套用原单凸体抓取验收。244 项本机通过，截面连续性测试在 96 通过。

## 满架几何与撤手复核

### 扩展八种商品

- openLocal29.Tuex1ON2 对 axisCarry29 进行离线检查，直退第 19 mm 右指重新碰到目标，指面穿入约 0.070 mm；延迟侧移 -6 mm 居中可行，-1 mm 偏移失败。earlyExit29.6ex2NPpy 启用 CONTACT_EXIT_LOCAL=1 CONTACT_EARLY_EXIT=1，每段向外 25 mm 同时横移 -6 mm，下降、张爪、完整退出几何预演通过，中心及四个 ±1 mm 偏移均通过。无实际放置命令。vision/full_shelf_visual_readback.json SHA256 aec5f386179f8b832828df2b2525d70bfc261144af8e49a0e453f9f187a0f680。新审计覆盖 300 初始步与 500 倒伏步，第 331、368 步实测邻瓶接触，故原场景后续即使恢复通过也仅作诊断。240 项本地测试通过。
- 后续执行需把 29 悬停和离线撤手凭据绑定，保留带载分段复查，使用 SpringWater.glb 做落点视觉复核，确认测得的在手关节偏差、下降、支撑、卸载和撤手。另须用机械臂实际触碰、保留全部 108 件商品、倒伏无外部接触的情形做端到端复验。酸奶瓶 encoderSeat29 归档确认起始倒伏未记录目标接触邻瓶，旧版正间隙含 arm_shelf，需新审计复核。

- 29 axisCarry29.YNNotKnF，vision/full_shelf_visual_readback.json SHA256 f779ae9a586b7a25d62b35266ccd992ae8aac70c9181f3b43104e6b62c574160。实际执行 14 段，退架后视觉 90.23°→44.24°→0.16°，回到货位上方 0.104°，物理后验 0.028°。视觉相对预定悬停点误差 (-0.723,+0.677,-0.326) mm。下降 3.769/3.619 mm 分别验证 16 段，均在开爪向外撤手 19.2 mm 无连续 IK。未执行下降、松爪或撤手。20640 恢复步无外部接触，未通过。
- 重要：此前 SpringWater 倒伏由外加扰动造成，机械臂出手前的 500 步里第 31 步起碰到 MineralWater 首瓶（位移 703.8 mm，落地），第 59 步起接触第二瓶。此前无误碰仅指恢复动作。stock_contact_audit.py 新增 disturbance_contacts.json，整回合纳入恢复前所有接触，独立保留恢复阶段统计，234 项测试通过；需实际重放。原事故应留作诊断，不能以成功扶正抹去先前碰撞。后续须另验证机械臂引发的意外且未触及其他商品的场景。
- 96 localBranch96.jEvvpLyk 解出连续关节，预演发现腕碰架。departFit96.5QNZ5P0D 启动缺带载参数，止于换抓。exitProbe96.mMcVPjCA 先外移 20 mm 上升 2 mm，全部退架与旋转回送路径预演通过，194 路点离线速率通过，未实际执行转正。SHA256 3e113255f54de7095b2cb0720e43aee8d59e57ee270436ec7f947fc6ab037918，使用 CONTACT_DEPARTURE=1 和本站形成的 CONTACT_AXIAL_TRANSFER。

- loadSense29.vKSFgun6 / loadSense96.sasgJjMA 各 144 条抬升指令，115 条增加实测关节增量的带物扫掠。连续离板 5.30/5.32 s，视觉升高 7.615/7.572 mm，实测升高 7.586/7.673 mm。6750/6815 步仅双指与目标接触，无外部碰撞。瓶仍横卧。JSON SHA256 73dd33498f3c9a08500d46582a6a7720a2b3e0f0c8608bf5fc0f84085f3b2d03 / cad00545f014f57fe179fb8bc700c1e615f206e122c8164535198264bcd6a6f2。
- 29 抬升后得到退架、转正、回到原列上方的无碰撞预演路径，偏航 30°，6 个退架段。已将 39 点转正段分 20+19 点，125 点回放段分 5 段。实际记录的 193 点在 20 Hz 下离线插值 14 段全部通过速率检查，231 项测试通过。可用 CONTACT_AXIAL_TRANSFER 指向本站 loadSense29 的 vision/full_shelf_visual_readback.json 检查原路径复现后再仿真执行；未执行转正或松爪。96 预演 lift 阶段 joint branch jump，需要单独求连续解。

- 换抓承重：axisLift29.D9SQKNf5 / axisLift96.z2aeNwmY 两站各 92 步预载后视觉确认，抬升第 34 条命令仍夹持，肩关节反馈差 5.20 / 5.21 mrad 触发原 5 mrad 同步误差停止。仅水瓶复验改为实测七轴同时匹配同一个已发出、已扫掠的路径点（5 mrad 内，当前指令差不超过 25 mrad），保留逐步碰撞和通道检查。
- loadCorridor29.CYNvxXI4 实际 6390 步无误碰，首次换抓承重离板 170 子步（1.70 s），相机确认瓶身上升 2.548 mm，物理记录 2.584 mm，掌端 2.934 mm，仍横卧。第二段起始偏差 5.92 mrad 被 vertical_probe_route 拦下。loadCorridor96.OZSpdOWm 实际 6290 步无误碰，离板 7 子步（0.07 s）后超过原路径走廊；末步双指均夹持。两站均未扶正。下一步基于带载反馈重新验证指令与实测路径、货架及夹持物的净空。JSON SHA256 a7b57b792877d9ad61e69c68ecf382d9a4c11b204eb78a1f53995578dfe13e55 / 5a0bdcf47171f531be55df699d6bcc293eb17753cb389e39454e68adb82d2bbf。

- 实际仿真换抓：axisGrip29.R1Nt5Uam / axisGrip96.OWi8ANWO，CONTACT_AXIAL_REGRASP=1。两站均完成开爪横移及保持共 92 步，重定位成功，闭合 101 步后末 8 步持续双指夹持。5570 / 5635 物理步仅双指接触目标。瓶仍横卧（90.21°），未试承重，未扶正。下轮必须使用本站的 vision/full_shelf_visual_readback.json 中 trials[0].active_view.second_grasp 验证复现；SHA256 0255f667109f8d3b3f6ccb42db2ad29cf55fd3d92059a6489e4f00609649c1ce / b3cf7566e66dfcacec39cfcdbb78156f19ca174b08ce130c3386a767d0eaee98。

- axisFit29.sgereTKh / axisFit96.CN3375K8：把视觉估计瓶轴投到掌坐标系 x=0，测得纵向 30.23 / 31.14 mm、侧偏 1.23 / 1.48 mm。对准指腹 z=20 mm，沿瓶轴换抓 32 mm，两个站位开爪扫掠和双指闭合预演通过。保留轴向、夹指方向各 ±1 mm 偏移复核。此处只完成预演。JSON SHA256 0814561431ecf85411f5be5bd9df421ecf7a252340509c22a50923a815736e24 / 927478a79486ccc3976cd3d6bdbfca76325b04bc1aaf3cd8b7ee968f3e92229b。

- padReach29.CFepJFYc / padReach96.uG0DA6YV：轴向换抓 32/28/24 mm，掌向加深 0/0.6/1.2/1.8/2.4 mm。两站分别 15/15 在闭爪预演被拒。96 轴向 32 mm 加深 1.8/2.4 mm 时居中通过、沿夹指轴 +1 mm 时预演穿入 3.65/4.39 mm；无实际换抓。实际均仅双指接触目标，未扶正。下一步比对规划与仿真指腹、瓶体碰撞几何及首次接触点。JSON SHA256 d5ea5787e5e78f224cfb6b633708a8d3735b36c56c825b30af5d5286215593c3 / 90ada05bb64317e3435005700bc3c92c26bfa288692ab6d96bd86a589d21aa2d。

- SpringWater 松爪后重新定位：rollFit29.PIqxWX0G / rollFit96.Jnmmxeqo。腕部深度跟踪 66/66 次有效，估计沿层板滚动 4.04/3.96 mm，重新拟合位置分歧 0.188/0.160 mm。两站各六组换抓预演均因指尖与目标瓶的接触被拒，未执行换抓。实际恢复过程 4605/4670 个物理步只有左右指与目标接触，无外部碰撞，瓶仍横卧。复核 JSON SHA256 383d4a8657106150a42ab7cc8943ab7d67736020b163094982ced7781d100145 / 239ed6933ec011648d2f866d35bab796e86115802cd67d41cea7abaade380f18。

- 沿瓶轴换抓准备：29 axPull29.sCiHyuYy / 96 axPull96.PasQbfOf 原 0.65 mm 减载路径仅实际拉回 1.93/0.84 mm，触发跟踪停止。改成前 20 步预抬指令 3 mm 分担重量，再 80 步沿瓶轴向货列中心移动 34 mm，保持 12 步。axEase29.PFVsmbSF / axEase96.kYRJPVAz 全程夹持和层板支撑；双指中点移动 33.16/33.12 mm，后验瓶中心移动 33.14/33.10 mm，视觉复核通过。轴向位移与负载下实际高度分开；3 mm 是上抬指令，不是物体离板高度。
- axOpen29.74bJHWwz / axOpen96.GmshEMU7 在相同动作后完成开爪 264 步，连续 613/599 物理步保持支撑且手指脱离，4605/4670 步未检出邻瓶或机械臂外部接触。独立复核 SHA256 972bcf4539086c4b9820801a9b20ca9c271a19dbedb2fe2f594f30cb16042f05 / 4b5a83c44bd6d3b2beed200d207e75ab984fd2090a60d96cff3da283abfce943。开爪后瓶身沿纵深滚动约 4.1/4.0 mm，旧视觉拟合在局部 y 轴达到 3 mm 上界，两次均未恢复定位。仿真位姿仅用于解释，不反馈给控制。

- 分段外移：stagedPull29.3yfTx0C4、stagedPull96.V4JRmlm5 纯水平预演分别在第 54/45 点遇层板，未执行。leadPull29.VGD9LuzR、leadPull96.pbiEtu6I 在 12 步外移 1.5 mm 时加入 0.25 mm 微抬，10 个姿态的实测及指令路径均通过。仿真各执行 13 条手臂指令（含起点），后续在静止加力期间停止，未进入主抬升。3055/3030 物理步仅双指接触目标，均未扶正。来源 JSON SHA256 0504601a2cf1bc6cd3d2aee5a839ff047c2d7add59f57bae18226b7000875f95 / fe39b2e67719ff4827e1f763d3cfb0fdf3a3c4ee6487e31db76bfacd648f6aa5。
- 末步左右指仍有 19.49/20.18 N（29）和 17.27/17.82 N（96），原报错把失抓和夹指偏移合并。按外移结束时腕部位移与下一条指令记录的指间差分估算，腕部外移 1.081/1.015 mm，双指中点外移仅约 0.410/0.232 mm，并非瓶体绝对位移。现已拆分错误并增加 FK 双指中点确认，224 项测试通过，新的中点门禁尚未在线复测。后续应先利用层板支撑沿瓶轴调整位置再换抓，或使用靠近几何中部的接触方案，不能只靠加力。历史 pivotProbe29 的 0.7 kg、轴向偏心 31.95 mm 给出水平静态所需约 0.219 N·m（仅后验解释）。

- 12 N 连续抬升：directRise29.3ikGnqHZ 保留六路点，采用 18 步平滑插值，外移 1.5 mm 覆盖前六步，没有第 2 路点停顿。10 个姿态每个 288+290 次扫掠通过。抬升第 49 子步，瓶底上升 8.144 mm，连续离板 11 子步。96 directRise96.3edZTVSw 因增量 IK 超限未发抬升指令，改成 12 步外移 spreadRise96.91zr34OA 后抬升第 46 子步瓶底升高 7.738 mm，仍接触层板。两条都未触及外物，未完成扶正。
- 重要更正：历史 slip_m 是物体坐标原点（瓶底）相对手掌的位移，不能直接解释为夹持处滑移。pivotProbe29.dEaE9z3k 在相同第 49 子步复现停止，瓶底位移 3.222 mm、相对转角 2.592°；由腕部与夹爪几何投影得到的轴向夹持中心（距底 73.706 mm）当时位移 0.698 mm、全程最大 0.795 mm。旋转项大小 3.335 mm，向量叠加而非标量相减。2774 物理步无外部接触。此为后验诊断，不把仿真真值送入控制。SHA256 4a73dd0100e05e4c4c9f9f93825562780a2a8cb8070f9a698a12c62018efdc59。后续优先平衡瓶身俯仰力矩与验证远端扫掠，不能仅放宽瓶底位移门槛。

- 泉水瓶近中部对照：29 midScreen29.cFqWPhDO / midEntry29.piaNB4Qh / midGrip29.BxsEQxF1 抓点距中部 43.96 mm，向中部移动 13 mm，腕部边界余量 8.70 mm。96 首次 midScreen96.wzMFgq8G 因候选角超限未执行；改用 8° 内的候选与不同接近方向，midPitch96.6zWWdFcv / midEntry96.6OIZQI85 / midGrip96.cBcdpn1p 抓点距中部 38.96 mm，向中部移动 18 mm，边界余量 3.83 mm。两边均通过空爪进架及连续 8 次夹持检查。
- 12 N，midLoad29.V1dmj8hX / midLoad96.jKFpbPSb：实际抬升阶段首次无层板支撑分别在子步 176、197，抬升至 7.436 / 7.235 mm 后滑移 3.017 / 3.019 mm 停止，未持续离板。3021 / 3074 步仅记录目标与手指几何接触，均未扶正。
- 20 N，mid2029.eSlnAR5c / mid2096.7JCNBFCM：29 第 +0.2 / +0.3 mm 假设预演与邻瓶干涉；96 加载第 3001 个总物理步邻瓶接触保护停止，最小正间隙 0.0012174 mm。两次都未执行抬升。旧几何统计只记录非正间隙，后续同时标记正间隙下已存在求解器反力的外部接触，无冲量大小门槛。建议先在低预载闭合阶段改善受力方向与避让，不继续加力。

- planeHold29.gBcfnKqN：保持向外 1.5 mm，六路点 10 × (264+266) 采样通过。实际第 63 条抬升指令第 311 个物理子步瓶体上升 8.626 mm，夹爪内滑移 3.015 mm，倾角变化 2.798°，层板未解除支撑。3046 步仅双指接触目标，未扶正。末帧右指接触距质心向瓶底 32.5 至 55.8 mm，下一步用视觉轮廓在货列约束内向中部寻抓点，不以仿真质心作控制输入。SHA256 4b61c758527db30ad2c2245c0e7b4fa70ebbc8123ad35b2d2c2b2abb22d2c00d。

- 泉水瓶平面接触复核（29）：保持支撑高度，沿闭合轴投影原始 ±1 mm 扫描。仅从双指几何重叠连续区间向两侧各扩两格，得到 -0.8 至 +0.1 mm 共十个假设，不按邻瓶是否干涉筛点。仅适用于本次姿态，不能作为传感器误差的普适上限。执行前核对腕部、两指夹持，全部假设都须实测起点和指令起点通过。planeDry29.7gB6gZ38 两路点预演通过。planePilot29.ok7VXPsx 实际执行 53 条，双指持续夹持，瓶体升高 5.903 mm，仍有层板接触；3000 步未碰邻件或机械臂碰架。planeFull29.axqyt37C 六路点末端回到原线时 0 和 +0.1 mm 假设与 MineralWater 干涉，未发抬升指令，2735 步无外部碰撞。

- 29 springProbe29.gkqWLw8S / planeProbe29.oRu6G8zI：两次各 2735 步，仅双指与目标接触，未抬升。夹爪闭合轴有 0.374 的竖直分量，原 -1 mm 假设会压入层板 0.373 mm；+1 mm 会与邻列 MineralWater 重叠 0.691 mm。新增只读平面对照保持支撑高度和闭合轴投影。按投影 -1 至 +1 mm 每 0.1 mm 采样，-0.6 至 -0.1 mm 六点双指同时相交且无外部重叠，+0.3 mm 起与邻瓶重叠。仅为几何假设，未用于控制或排除不利姿态。下一步结合实测双指与腕部深度复核可行位姿及整个抬升扫掠。第二次读回 SHA256 9f2834e76c54d80a42ec63115d6a21db7d33e9cb32a540b5a340204b572d7cc7。
- 96 moreAxial96.tgS4RmXo：四种合计 130 个候选，均未获准执行，0 运行错误。DuffBeerCan 49、DryAppleCiderCan 49 主要为双指未贴合或指尖干涉；PearCiderBottle 6 个中出现转向关节跳变；LemonRadlerCan 26 个中 16 个 IK 失败、4 个未找到无碰退出通道。均为预演，不计实机或仿真动作成功。

- 29 springOut29.0z6fTOwK：CONTACT_OUTWARD_LIFT=1 仅用于已核实泉水瓶握持的独立试验。1.5 mm 外移抬离预演通过关节及货列范围检查，但带载起点检查遇到未允许接触，未发抬升命令。2,735 物理步只有指面接触目标。recovery_contacts.json 中与 MineralWater:0:1:5:1 最小正间隙 0.09689 mm，原有夹指方向 ±1 mm 扰动覆盖该间隙，不可把正间隙说成已碰撞。下一步需核对各假设下实际阻挡对和腕部定位精度，不能仅修改抬升后路径。SHA256 eddd23b712266eab04d0c1ffb44a9313da54851fc594067dc8533e734af6b727。

- 29 batchGeo29.NBYoxCgr、96 batchGeo96.ml9pl8ms：首轮八种均未通过全路径预演，不发动作。苹果汁瓶四组候选通过进架与双指贴合但没有携物退出端点；橙汁瓶候选无法满足闭爪几何或 IK；黑咖啡和牛奶咖啡罐分别有持物关节分支跳变、偏航无解等问题。
- CONTACT_LANE_FIT=1 在 CONTACT_CENTER=geometry / CONTACT_REFINE=1 基础上按货列边界和倒伏轴移动候选带，仍检查各关节和指面。29 laneAxial29.KlGcPJul：运动饮料瓶越界候选从 32 降至 8，仍未通过。泉水瓶候选向瓶底平移 44.955 mm，连杆边界余量从 -23.038 到 +21.916 mm，进架和携物悬停预演通过。96 laneAxial96.i7gDZBZi：西柚汽水仍与货架干涉；樱桃汽水越界候选从 32 降至 4，虚拟搬运与邻列葡萄汽水重叠 0.326 mm，实际初始未检出接触，保留阻塞。
- 29 泉水瓶：第 2 层 5 列首排。springEntry29.PRZhTirO 实际张爪进架，348 命令、1,740 个物理步无碰撞；springEntry29.Jmlavp8V 启动参数误指不存在的历史证明文件，未进入仿真。修正路径后 springGrip29.2jATjQbl 通过 106 条闭爪指令，末 8 次夹持成立、2,270 步仅两指与目标接触。springLift29.8qUpwtcR 预加载和腕部定位通过，抬离前预测第 30 步与 MineralWater:0:1:5:1 干涉，未执行抬升。实测 2,735 步无禁止接触。
- 泉水瓶预演为 6 段回撤和 39 点转正，分段长度含抬升为 [6,5,5,5,5,3,5,39]，最大相邻关节变化 0.03278 rad。现有执行器只认原先已审核的路径形状，接入新路线前需进一步核对带载姿态和校验值。

- 29 encoderSeat29.xLDNwOIx：YogurtDrinkBottle 同版编码器卸载复测通过。89.742° → 0°，17,150 步，独立站稳 16.24 s，初始及动作无禁止接触，峰值关节变化 0.345 mrad。完成 90 条空手撤离命令，full_shelf_release_verified，已独立复核。vision/full_shelf_visual_readback.json SHA256 2b3f91a95db26d87ffe487ee3c9cff67bd505579b3337be19f622553349c290d。

- 96 encoderCan96.QVxZAR6m：WheatBeerCan 首次通过。本轮启用 CONTACT_ENCODER_UNLOAD=1，按实测关节在承载补偿方向上的漂移逐步消除补偿，不依赖物体真值。90° → 0°，15,145 步，初始及扶正均无禁止接触。两指松开后独立站立 8.94 s，verify_free_standing.py 复核一致。松爪阶段最大编码器变化 0.496 mrad（首条为参考），原试验 5.094 mrad。空手撤离第 20 条命令跟随偏差超限，腕相机移动 5.944 mm，未完成 25 mm 撤手。vision/full_shelf_visual_readback.json SHA256 9d1e1d8c881fefb32d794ed6b725d9fc3171512a1550ec5cfb0244b11087a334。
- 后续本地版本对编码器卸载后的空手斜退按关节跨度细分；使用上述 dry landing 的 13 个路点离线核对，原 90 条变为 402 条（均含 12 条终点保持），最大单步 8.616 → 1.723 mrad，原路径点全部保留，待实机服务器仿真验证。214 项测试通过。
- [36 件商品离线传统视觉拟合](FALLEN_VISION_36_ZH.md)：25 个无初始贴碰且未跌离层板的目标均已定位，机械臂动作单独计。

- 96 seatCan96.IR3OE7pM：仅在物理落地松爪阶段将目标与指尖的逐步冲量变化记为诊断，保留 50 N 单指上限和碰撞保护。WheatBeerCan 90° → 0°；初始及 14,215 步未发现禁止接触。开爪第 148 条命令左指卸载，149 恢复接触，第 161 条第 3 关节相对首条实测偏移 -5.094 mrad，控制器因 arm moved during opening 停止。末步两指仍接触，独立站立 0 秒，未通过。verify_free_standing.py 已复核，读回 SHA256 f191a5bd3ea4b127eabce6f85bac15b81cd4c78c8ac7dce4c664bfd5f1076ec4。后续检查负载释放过程的关节跟随补偿。
- 29 fallenStatic29.aWupOjKw：[36 列初始接触表](FALLEN_CONTACT_36_ZH.md)。36 个定向倒伏场景，0 个执行错误。25 个可继续筛选，3 个预先接触其他商品，8 个跌离层板。芬达视觉跟踪中断，未发出任何抓取命令。

- 96 liveCan96.J6TMyScH：修正上轮归因，斜退（上移 4 mm、偏航 8°）可通过 IK，阻塞来自拟合网格未显示双指接触。diagCan96.Y1jeiNgn 的 pad_audit.npz 末 100 步两指实际始终接触。改为实测夹持确认与虚拟开爪避碰分离，虚拟首样本只允许目标和两指接触，开爪不允许新增或重新碰撞。已下放至层板，左指脱离后旧冲量变化保护中止。14,149 步，没有禁止碰撞，未独立站立。SHA256 13ee857dc07196106fdf2d23d78996ddf476f8f4216da5248480e2a05b73f4ee。
- 29 geoScreen29.3r3KmUxK、offsetScreen29.d2ynxqYy：BerryEnergyCan 有通过进架及虚拟双指接触检查的候选，但携物预演与 CoconutWaterPET 干涉，未执行。berryStatic29.dcbflIla 的 disturbed_100.npz 与两次预演 SHA256 均为 13b3c539ef5a2dee9e2bc523c4de232ce32be9de117ee584d62bc60b88045172，实测动作前已接触后排及右侧邻列。拟合模型的 1.88 mm 重叠不是实测穿透量。
- 新增 before_motion_contacts.json，单列扰动后开始扶正前的初始接触，计入禁止碰撞但不增加动作步数。旧运行缺少该快照时不可反推为已做初始检查。

- 96 diagCan96.Y1jeiNgn：WheatBeerCan 90° → 0°，12,805 步未出现禁止接触。仍在夹持，独立站立 0 s，未通过。两个下放候选各预演 9 种撤手路径。直退在 17.3 mm 处失去连续解，横移 -4 mm 的候选在 23.1 mm 处失去连续解；开爪预演另报初始双指接触无法确认。未执行下放或开爪。vision/full_shelf_visual_readback.json SHA256 51099aa17880cba24c9faf6eaec0521d0581818e671f961a49ea3fadc5c19578。

- 29 reactSeat29.2oruPkmS：YogurtDrinkBottle 89.742° → 0.00°，17,045 个物理步，仅两个指面与目标接触，独立站稳 15.04 s，未碰其他商品或货架（允许瓶底支撑）。松开到停止腕相机移动 24.966 mm；90 条撤手命令后终点关节偏差超过 0.001 rad，控制器报告 withdrawal endpoint not verified，未确认完全退架。物理验收通过。vision/full_shelf_visual_readback.json SHA256 9adf76ad704fe3025b63c8806c792b7f92c232c8e46a28f959babc78aa03e225。
- 在单回合 vision 目录用 python3 -B 运行 verify_free_standing.py，复核逐物理步记录哈希、连续性、独立站立时长和禁止接触对。读取已结束且保存 release_substeps.jsonl.gz 的试验。

- 36 个货列的商品模型均已定位并核对高度，包括原生目录的 4 个模型。按高度 21% 至 76% 内半径变化小于 0.1 mm 区分 14 个等径主体和 22 个轮廓主体，仅供几何候选规划。静置无互碰和几何覆盖都不计入动态成功数。
- 动态结果看目标松手独立站立和全程禁止接触对：目标与其他商品、机械臂与其他商品、机械臂与货架。允许目标受层板支撑及夹爪抓取目标。冲量大小不作验收分数。抓持、支撑状态识别包含物理求解器在微小正间隙产生的承载反力。
- 96 reactCan96.oTm0NrSV：WheatBeerCan 直立悬停，预演中直退到 17.3 mm 找不到连续解，未松手。对照试验 diagCan96.Y1jeiNgn 共用预演与实际撤手的路径参数，保留直退并增加斜退候选。

所有试验均为独立仿真目录，未改原货架文件。29 根目录 /work/robot/robobenchmart-dexgraspvla/audits/recovery_v02，96 根目录 /work/robot/robobenchmart-dexgraspvla/recovery96_handoff.mERjjfOq/recovery29-96/runs_96。

- 静置对照：29 defaultMargin29.2x8qTK5L、mmMargin29.BLpAMVmi；96 mmMargin96.FWxG4WiM。保持碰撞形状、rest_offset、过滤组不变，contact_offset 20→1 mm。1200 个物理步、108 件、5778 对；29 默认三对商品有接触，新配置两机无接触，全程逐帧包围盒最小分离 2.8677 mm。原始数据见 vision/*_tip/motion.npz 和 collision.json。
- 开关 CONTACT_RECOVERY=1，入口 stock_contact_audit.py。仅从扰动后开始检查恢复动作，记录每个物理步非正间距接触；正间距预警另存。初始倒伏由外部扰动模拟，非真实手臂碰倒。观察数据不输入控制。旧保护停机不等于发生碰撞。
- 酸奶饮料瓶，CONTACT_CENTER=1 CONTACT_REFINE=1，29 postPlan29.csPobkzQ 与 96 postPlan96.oyAz5FDA 的 dry_grasp.json SHA256 同为 cc16a42b4bb398336e0be6f96bb2aec55cfc874ed096775917785d51713554ab。瓶身偏底 18 mm，-68 度，闭爪扫描 0.1 mm。退架终点向货架内侧偏移 60 mm 通过几何检查，15/30/45 mm 未通过。规划器报告的 522 mm 为异常估计，未用其数值作为实际穿透证据。
- 29 postEntry29.pIB0uAzg 张爪进架哈希 a723de283ee7a8de9b166c7306f9fdf8052094c343724112f8caa92ae0ae3d0d。29 postGrip29.HZlDMhhR/vision/full_shelf_visual_readback.json SHA256 e8080cf5ecf621d41adf0973818203ff9913936c8c48d0ec9cd8257b1c76f1b4。384 进架 + 126 闭爪，末八次持物；vision/YogurtDrinkBottle_tip/recovery_contacts.json 2550 步只有双指接触目标。pad_mesh.json 两指 PhysX 凸包顶点与 URDF 原始 STL 顶点对照最大最近距离 <0.000001 mm。尚未抬升，未验证负载转正、放回和松爪。
- 96 小麦啤酒罐 centerPlan96.e7IlOwFx、centerEntry96.iqrYzek9、centerGrip96.AU2aUYHT。420 步进架无碰撞；闭爪第 41 条指令罐体旋转 3.174 度，左指接触但右指未夹住，未碰邻件。bodyPlan96.XTg2cVc2 未通过规划。

## 按实际接触判定扶正

- 29 seatRelease29.FknWQdhq，vision/full_shelf_visual_readback.json SHA256 edb4d5cb42972447c0484d98ac16928ce686ae58e9ffe73316483bb3140b0ac8。14698 步，双指仍夹持。核对 release_substeps.jsonl.gz 的 SHA 和逐步记录：第 14695 至 14697 步，on_deck_support 为真（求解器反力），physical_support 为假（旧版仅看几何重叠），瓶底原点 z 从 1.379789 到 1.379788，仍未松手，撤出指令 0。该版本将缺少几何重叠误报为失去支撑。已修正分开记录几何接触和求解器支撑；有指尖反力仍判定未放开。未将此前无原始证据的 139 步中断归为同一原因。204 项测试通过。下一轮使用 29 reactSeat 和 96 reactCan 独立目录验证，尚未实跑这两处改动。


- 29 triLevel29.9ZmTjBJc，校正后下放 100 条指令，层板支撑读数连续 58 步，视觉复核水平偏离 0.055 mm，开爪已执行 139 条指令，此时两指约 1.92/1.94 N。旧支撑字典过滤了微小冲量，下一步没有支撑读数，未获独立站立。历史终态 0.0343°，15391 物理步仅两指接触目标，未记录原始逐步支撑，不能断言是实际离地还是过滤造成。
- 96 padHover96.jRhXBOAU，末端垂直下降段按视觉预测截短一个 3.42 mm 步，完整回架 432 条指令，12325 个物理步，0.504°。padLevel96.e6amhq78 相同路径，三视角确认高度；横向原位用罐体圆柱段拟合，三视角中心差最大 0.045 mm。持罐返回后第 3 轴实际相对命令角差 0.00641 rad，旧 0.005 rad 检查停止。3 段动作（调平、下放、松爪）均未执行。新代码用最后 8 个静止指令下的实测关节偏差中位数校正，判别是否继续漂移。原 96 轨迹离线复核通过，未做新控制的物理回放。
- [货架 36 列后倾空间](SHELF_REAR_CLEARANCE_ZH.md)：首件固定原位水平坐标，按每一列的实际前后件凸包检查后倾。几何预检用于规划，不替代实际接触记录。
- seatRelease / padLevel 起启用单独的接触结果字段 contact_verdict，同步 task_success。保留原阶段诊断和 release_substeps.jsonl.gz。只对进入三视角落座的回合，在检查松爪时区分支撑冲量和实际接触。撤手前要求张爪、连续支撑且夹指脱离；最终看连续一秒无夹持站立与整段碰撞记录。202 项本地测试通过。

- 29 triSeat29.Masnet3T/vision/full_shelf_visual_readback.json（SHA256 ef4db10aed3a0c61fb947a1b702ddfa0ec569dd2cef2a9b4acf5d255b324a5dd）。contact_triangulation 实跑验证：同一组射线当前高度、下降 6 mm、上升 6 mm 的 1 mm 匹配计数，头部 36/20/23，右头 55/34/36，腕部 281/281/264。估计瓶底原点 [1.081199,-0.224313,1.381700]，原位参考 [1.081486,-0.224329]。13745 步仅双指触及目标，仍夹持，候选落点净空小于 2 mm，被 candidate_floor_heights 拒绝。现有本地代码已在三视角确认后接入 level_hover 校正至 4 mm 并再次检查姿态；该调平动作尚待实跑，不以此记录宣称释放。197 项本地测试通过。
- 96 padRight96.SUeoXQFI/vision/full_shelf_visual_readback.json（SHA256 a172cd925612d8bf7efda569f3728c4db8e0c7a76b3f8f604f9e78ef04b4b814）。WheatBeerCan 8 段退出、632 指令转正。共 10165 步仅双指接触目标，90° → 0.356°，未放手。共用函数状态名 yogurt_held_upright 是历史名称，实际物品以回合身份为准。放回预检第 137 步目标与货架预测重叠 0.3 mm，预测终点比期望低 4.09 mm，未执行该回架路径。需要按腕部观测的夹持偏差重算带货路径并检查全程净空。

- 29 rayReturn29.AXNi5qqd/vision/full_shelf_visual_readback.json（SHA256 25c662a8fed9f1f1faf934317c2659ce8b4bd8933cc737ac7624f9c7851d2647），同目录 YogurtDrinkBottle_tip/recovery_contacts.json 与 recipe_return_hover.npz。实际返回 738 条指令，累计 13745 步仅双指接触目标。终态 0.405°，未松爪。腕部深度可观察采样从 531 降至 285，预测位置 279.85 分、下移 6 mm 为 292.85 分，离线 refine_held_profile 和 bounded_wrist_refit 均 unresolved。下一步从进架前的可辨识视角连续跟踪到落点，结合头部观测验证高度，不将仿真真实位姿用于控制。

- 同一回合中，倒伏目标被扶起、放手后在层板上独立站稳，且全程目标不碰其他商品、机器人不碰其他商品或货架。直立按 5° 内持续 1 秒观察。接触点 separation <= 0 即记录，不以冲量大小豁免碰撞；正间距候选分开记录。位置偏差、受力、滑动等保留用于诊断。未完成放手验证不算成功。
- collision_coverage 在两机原始 mmMargin 记录中复查了全部 108 件商品、货架及机器人碰撞过滤，肩至双指 10 个部件各有 1 个碰撞形状。新运行先检查覆盖，再执行物理步。196 项本地测试通过。
- 29 postLift29.h2oyqU34 试提，rayRight29.se2T73jY 抬升 25.62 mm、7 段退出和转正，89.742° → 0.464°，10055 物理步未触邻件，仍夹持。fixed_center 路径按两个不共享端点的段计数，保留关节连续性检查。
- 96 padAudit96.7Nuh5RgD 对比 padTight96.5oKWWxaz：闭爪前目标与两指接触预留改为 0.1 mm，闭合滑移 1.77 → 0.075 mm。padLift96.cymQmkNt 试提 4.37 mm；padExtended96.RC5OfPkz 使用原规划 6 个抬升点，实提 23.01 mm，3825 个物理步中仅夹指触及目标，罐体仍横放。
