### 96 前沿接触读数与 29 四分步开爪

本组均为仿真对照，已退出，完整验收 0/2。165 项测试通过。邻件峰值位移 29 为 0.00888 mm，96 为 0.01199 mm。

- 29 fineServo29.IjdHGfM2 c9f2220c8192e1c22cc87acee33c699bfe85207e886c7ce72d919a9b144ce3ea：CAN_FINE_UNLOAD=1 复用 40% 预紧行程后四分步。执行 30+132 条，指令 0.154023，低于原速停止前 0.186676，步数不等于进度。下一步前右指估计接触深度 0.284677 vs 历史最低 0.182505 mm，超 0.1 mm 增量。中心误差 0.09690 mm。减速未解决，避免继续靠细分步数调试。
- 96 edgeShape96.2xntfhEK / edgeIdle96.ut8c5Y28 满架静载：罐为凸包、货架为三角网格，原 contact_offset 各 20 mm、rest_offset 为 0。对照只改目标罐和货架检测距离各 1 mm。其他 107 件最大位移均 2.256 mm、最大倾角 6.663/6.651°，最大倾角为后排 2 L 芬达。静载对照 SHA fa6bfb70b256f666de72c46cfd6fae0bdd18f3cf67c9d2745463305800b3793e。从开局切换的 edgeServo96.jHaNU3dV 偏差 7.15 mm / 16.78°，原抓取轨迹被拒，未发接近动作。
- 96 aisleEdge96.mSGMfxaP a9b39de4ca30ec316a931344d852f582e527f814ebbe0cd33ede88becb28a3d9：CAN_AISLE_EDGE=1 只在持物退架并转正后改变仿真接触距离，对应静载签名锁定。与 midServo96 的 701 个释放子步逐步对比，罐位置、速度、角速度、指位最大差均为 0。旧日志 352 步异常接触，新日志为 0，最大分离仅 0.003 mm。前沿接触报告异常不是这次停车的原因。仍在第 701 子步左指冲量突升至 0.022043 Ns，接触点高度由约 1.4725 m 跳至 1.4486 m，未松开。后续应检查指垫沿罐身滑移与受力点切换，并分离几何估计和真实接触变化。禁用手动改姿态或放宽门槛。

### 双指中心闭环及货架接触方向复核

两台均已退出，完整通过 0/2。均在前一版 9 N 预卸重上启用 CAN_MIDPOINT_SERVO=1，96 另启用 CAN_GENTLE_SEAT=1，在已重新筛查的下降末段最多四次各 15 μm 保持夹持下移，原支撑、碰撞、力和运动限制保留。

- 29 midServo29.L36Vr84J 40614b78d0c5edfb5628453964d9002748af30ad62cc2c69c0bd58ba2fc3191d：完成 30 步预卸重及 81 步开爪，FK 复算中心漂移 106.89 μm 超过 100 μm，下一条前停止。两指仍接触，邻件峰值位移 0.00888 mm。
- 96 midSeat96.MlujRpzx 34ecb0c6d5cc940103e283d7cc659c2893b4bdc80ea47ef22697aad9796c3d2a：落座末段执行两步，重新连续支撑 40 子步后，完成 30 步预卸重和 110 步开爪，第 701 子步左指冲量回升停车。邻件峰值位移 0.01199 mm。重要：deck 由整个货架实体名称归类。第 185 子步起出现 separation=4.438 mm、向上冲量占比仅 0.508 的可疑接触，701 子步中有 352 步只有可疑接触，不能作为持续承重证据。旧日志的百分比是所记录竖向冲量与重力冲量的比值，并非完整受力分解。

can_load_comparison.check_deck_points 已加保守拒绝，要求每个记录的货架接触分离量绝对值 ≤0.4 mm、冲量向上分量占比 ≥0.98，作用于静载对照前五步和后续全部子步。165 项测试通过；校验回执后离线重放新门槛 29 全部 555 步通过此项，96 第 185 步拒绝。未在新门槛下在线重跑。下一步核对货架碰撞子形状、接触偏置及罐底位置；29 需检查闭环滞后和速率饱和。

### 夹持预卸重与指间中心反馈

CAN_TRANSFER_FIRST=1 在 9 N 版本开爪前 30 步保持夹爪指令不变、掌心目标下移 0.45 mm，总竖向指令仍为 1.5 mm。两组均已结束，完整通过 0/2，均未开始松爪。

- 29 leadSeat29.4VDNHWTc cba814ab5069e88094b897811b2d33b69eeb10601f1f65969c78420042390290：预卸重 23 步，实际下发下移目标 0.345 mm。层板竖向冲量折算重量比从落座末 40 子步 4.11% 到预卸重最后 15 子步 15.35%。第 24 步前左指接触深度 0.26418 mm 相对最小 0.16241 mm 超 0.1 mm 增量保护。实测 FK 两指中心偏移 −97.914 μm，仅看开度时补偿请求 −12.55 μm，漏掉手整体运动。
- 96 leadSeat96.Sm2UoozO 47f6e2b9eda86634966ed2257091488a4561ac1a19404be9c359194744e4719a：首次接触在下降序号 132（22×6 条下降已结束），持续支撑 54 子步后首条预卸重指令第 2 子步失去支撑，速度 +1.825 mm/s。夹爪指令不变，问题在开爪前已出现。下一步需要在已筛查的下降段内更早卸重，不能跳过持续支撑检查。

新增 CAN_MIDPOINT_SERVO=1（依赖 CAN_PROJECT_PAD）按实测臂关节与左右指 FK 原点算闭合轴中点误差，仅对有接触阶段做限速反馈，保留 0.6 mm 总补偿、15 μm/步、0.1 mm 中点漂移门槛及接触保护。163 项测试通过，29 的 23 个观测样本逐条离线复核，末四步反向修正各 +15 μm，尚未闭环验证。两组使用外部扰动，非机械臂真实碰倒。

### 在线三视角、虚拟指垫对中和 9 N 释放

CAN_HOVER_THREE_VIEW=1 + CAN_HOVER_CENTER=1：回送末端腕部独立确认与三路拟合一致，双指实测均衡。在碰撞规划副本中分别内移两指 0.4/0.6 mm 求横向中点，两次相差限 25 μm；绝不执行虚拟开度。原开度重新检查双侧接触、下降与退出。两罐在线通过，均持物直立接触层板。29 hoverCenter29.yWuegHEe 5d360db8472cdb60a3e74c2fef8b7f12f4e971092c7fe64c3b6233021c2410b7，估计横向修正 0.096 mm，62 个支撑子步。96 hoverCenter96.wLTQgXQt 9bc7a99cf79e285d44a34f98f738435632a76b94529eac30d4c91a159646fa64，修正 0.177 mm，54 个支撑子步。均因旧卸载预紧行程 10–14 mm 不适合 9 N 停止。

新增 9 N 分支单独要求 9 至不足 10 mm、双指 9–10 N、力与预紧行程换算差 ≤0.15 N、实测开度/命令一致及连续支撑 ≥40 子步。原分支门槛不变。161 项 CPU 测试通过，实测 9.515/9.217 mm 对应两条曲线验证通过。独立复演均已结束，完整通过 0/2。

- 29 softRelease29.azTbXAmT 27111ae5a68304f3879ddd716293d44c43772b88581d32df82d2cbac2c7aa656：可乐罐 29 条开爪命令完成，第 30 条前左指规划接触深度从历史最小 0.155824 到 0.262776 mm，增量 0.106952 mm 超 0.1 mm。实际已执行 145 子步未触发载荷对照超限。
- 96 softRelease96.p1MWW4Eo c15600422f970ce5e28ed6666cac3933085c626c59eb6f1d2a443d601da6533e：小麦啤酒罐首条开爪指令第二子步失去支撑，竖速 +2.265 mm/s。

离线按 center_load.jsonl 最后 40 个 lower 子步的层板竖向冲量绝对值之和 × Hz / mg 取均值：29 为 4.11%，96 为 2.80%。持续接触不等于承重。后续优先独立测试夹爪不动、沿竖直方向先转移载荷，再开爪，并检查指垫相对位移。物理真值仅作离线验收和保护，不用于动作反馈。外力扰动，未验证机械臂碰倒。

### 二次夹持 9 N 仿真对照（CAN_REDUCED_PRELOAD=1）

保留 50 N 上限、双指夹持与原碰撞检查。29 softGrip29.KwqPBktT，63a96700fc18fc690f7e317ad829d35ba8bf46c4819d30036f9b3497da7028d6；96 softGrip96.eEO56MbS，1248537ee686eabc198e843ee758e2682136b2abb83f04b19c7f71a78740f2f4。均结束，0/2，尚未下降释放。转正前后两指半差 μm：可乐罐 +182→−441，小麦啤酒罐 +420→−424。相比 12 N，转正后绝对值小约 140 μm，转正过程的变化幅度未减。

29 最后一段 return_4 腕部拟合位置分歧 0.752530 mm 超过 0.75，腕部独立偏移核验通过。96 悬停通过，下降预检仅左指几何接触 0.364 mm，双指门槛拒绝。独立离线用保存的拟合均值反推先验，原腕部结果复现，再用同一帧三视角重新拟合：29 匹配像素 581/31/64，位置分歧 0.706115 mm；96 635/31/78，0.032800 mm。新增 CAN_HOVER_THREE_VIEW=1 仅在最后回送使用，要求腕部偏移独立确认、三视角门槛通过且两估计相距 ≤0.5 mm，未做在线验证。96 几何问题仍需复核。

### 开爪限幅投影对照（仅仿真）

CAN_PROJECT_PAD=1，配合下节的静载对照和竖向分离。0.6 mm 限幅、每次最多移动 15 μm，夹持中未补偿差值超过 80 μm 即拒绝。159 项测试通过。两机结束，均未达到松爪后稳定 1 秒和撤臂验收，0/2。

- 29 projectPad29.c4iZdYDK，回执 a2413a8230b67f3f267c27a55a29797fefde604e9b131250374eb046d0558961。ColaZeroCan 完整 160 步，指间中心峰值漂移 37.65 μm。第 161 步请求 -671.635 μm、输出 -600 μm，末子步左指冲量 0.017586 Ns 触发 pad total or transient rose；前一步左右指 0.581/0.251 N，邻件峰值 0.00874 mm。
- 96 projectPad96.DwofhiDk，回执 23579f32d2c4f5628431ee4ce04db31b52d0bf65cf6489b7c1ccbb85c9dfcfa3。WheatBeerCan 完整 149 步，指间中心峰值漂移 54.39 μm，第 150 次请求 -696.179 μm 被拒，左右指 1.297/0.843 N，邻件峰值 0.0174 mm。

两种罐末段编码器均显示左指相对起点增加约 0.83 mm、右指减少约 0.53 mm。补偿需求持续增长，不宜再放宽保护。下一步在二次夹持、带载转正、落座各节点检查左右指不对称量和掌心对中，优先减小开爪之前积累的偏差。

### 直立卸载接触对照（仅仿真诊断）

CAN_LOAD_REFERENCE 指向同品种静载记录，启动与运行时核对 SHA。仅在直立落座、连续确认支撑后启用。保留原单点超限记录；同时审查层板合力冲量、单点变化、静载集中度、竖向速度、整指回升与瞬时变化。保留每指 50 N、掌心补偿 0.6 mm、失去支撑及复碰保护。158 项 CPU 测试通过。外部冲量造倒，非机械臂碰倒。

- 96 loadCheck96.yqz8rN2a，回执 67590a831ac55d16830b05efedd6d674f0ba82130edd81e533b6200e05b12f89。小麦啤酒罐开爪前 17200 子步一致。执行 134 条指令（670 子步），旧指垫/层板阈值分别触发 50/2 子步。末次已执行补偿 -597.512 μm，第 135 次请求 -600.606 μm 被拒，左右指仍为 2.357/2.049 N，邻件峰值位移 0.0174 mm。未自由释放或撤臂。

- 29 loadCheck29.5Vkv9CaJ，回执 aa1781773cc40ae9c0c60e5b02836f0fa24fdc36b0ec7a764602ab7331c5413c。ColaZeroCan 开爪前 17055 子步一致。157 条完整指令、785 子步全程层板有支撑，旧层板阈值超出 12 子步。第 158 次请求 -604.615 μm 被拒，末次执行 -592.490 μm；实际指间中心最大漂移 34.02 μm。左右指 0.740/0.545 N，邻件峰值位移 0.00874 mm。

两机对照均已结束，完整验收 0/2。下次优先验证补偿在限幅内趋稳时指间中心能否保持，保留超限记录和全部安全检查。

### 竖向分离卸载及无手直立静载对照

CAN_VERTICAL_ONLY=1 + CAN_PAD_FEEDBACK=1，按实际 URDF，在带载驱动上仅扣除竖向 1.5 mm，保留差动控制。与原试验排序后开爪前 17055/17200 子步一致。两机都已停止，均 held=true、层板支撑、未撤臂、无邻件碰撞，完整通过 0/2。

- 29 verticalSeat29.FLeUFXuz，回执 7cdade950e55bbee6891b171a51d84c5988e3f2723083ff4ccb45c9cb8988c04。开爪 147 条完整指令，指间中心最大偏移 25.19 微米，737 子步连续有层板支撑，最后 40 步竖向接触读数均值约罐重 45.1%。第 148 条指令触发层板单点 0.017667 Ns；末步只有两个有效点 0.000951/0.017667，载荷集中 94.9%，左右指 1.393/1.258 N。峰值邻件位移 0.00874 mm。
- 96 verticalSeat96.75BYPVOe，回执 ef250f088d6837b8653fe0cef9c882081b37448c173253966e952203027f2b5c。开爪 11 条完整指令，中心最大偏移 12.07 微米，57 子步支撑，第 12 条左指下侧单点回升 0.004312 Ns，整指 12.25 降到 11.43 N；邻件峰值 0.0174 mm。与层板门槛是不同问题。

CAN_UPRIGHT_DECK_AUDIT=1，原满架、无扰动、不抓取，各 100 Hz 共 500 子步。audit_can_support.upright_reference 排除前 10 步与 459 个睡眠样本，余 31 个连续子步竖速均 <=1 mm/s，不存在其他受力接触。以下为 vision/deck_idle.json：

- 29 uprightDeck29.GUgLtKKS SHA256 65e8252c1b4bdcc1f4a0cf844456386a320eebf3ff261ebededec56bb6f86b45。29/31 超 0.015 Ns，最大单点 0.017924，平均合计 0.037185，mgΔt=0.037187 Ns，最大总量超静载 0.000219 Ns。
- 96 uprightDeck96.78KAMqri SHA256 cc363a0a908b2a5906a4afc61636d2dde69340e31796f653eb83f2a4188c1e56。31/31 超 0.015 Ns，最大单点 0.024386，平均合计 0.049917，mgΔt=0.049919 Ns，最大总量超静载 0.000180 Ns。

静载单点门槛会误报，但 29 卸载末步接触集中度远高于无手直立对照上限 48.2%，不能直接认定无风险。下一步独立仿真对照需保留旧判据逐步记录，区分稳定支撑、单点载荷集中与额外冲击，联合检查总量、速度、位姿及接触持续性；96 另查指垫内多点载荷分配。未改在线门槛。157 项本地测试通过。同一步内复用 contacts 的改动尚未在完整带载回合验证耗时。

### 座位卸载对照：整组关节偏差不应同比撤除

CAN_SEATED_BIAS=1 配合 CAN_PAD_FEEDBACK=1，按夹爪弹簧预压比例撤销关节驱动残差，保持原开爪速度。audit_can_support.py 复核回执及压缩子步 SHA、指宽对齐；开爪前 17055/17200 子步与原记录排序后一致。均已退出，完整验收 0/2。以下层板竖向接触读数除以罐重仅用于同窗口比较，不是测力计校准结果。

- 29 seatBias29.MpfkAdAh 回执 92c6b44e9bf757036dd0b46f836432b700b6c7dfc63230b60655f5de2216f4c0。开爪第 191–230 物理子步层板读数 4.37%→28.78%；230/230 持续接触，第 47 条命令前 opening adds, deepens, or regains a contact，未记录具体碰撞对，不断言实物碰撞。该时刻驱动中被撤去的横向分量对应约 189 微米，实际指间中心最大偏移 127.42 微米，罐体最大平移 0.152 mm。
- 96 seatBias96.78wEJii4 回执 f0dc596c39d22c93a5832ef7d84900b24010bf18ed788ee181da18c6006ed805。第 17–56 子步 3.23%→8.54%，第 12 条命令左指单点增量 0.004201 Ns 停止。对应被撤横向分量约 69 微米，最大指间漂移 28.19 微米。实际左指下侧同高度附近两点发生压力转移，不宜和可乐上下两点视为同一变化。

can_pad_feedback.vertical_schedule 仅离线：以带载指令为起点，按 torso 坐标 gripper_link FK 解纯竖向变化。全量撤除所需偏差峰值 0.00739/0.01122 rad 超 0.005 被拒。统一上限 1.5 mm 后，用两份回执和实际 URDF 验证，29/96 保留竖向 1.636/2.893 mm，预测横向分量峰值 3.73/3.59 微米，步长峰值 46.0/54.6 微弧度。155 项测试通过。尚未接入物理执行。下一步保留原差动反馈、实时几何和力门槛，先预检组合调整；手指完全脱离后才允许 160 条恢复指令，按已验证无载路径撤出，补充记录几何拒绝对和深度。

### 双罐差动补偿物理回放：两次均在左指单点冲量回升处停止

namedPads 两端先因固定索引假设在开爪前停止，无最终开爪指令。改为检查实际关节名称；mappedPads 两机实查头部 0/2，臂 [1,3,4,5,6,7,8]，左右指 [10,9]。CAN_PAD_FEEDBACK=1 在已验证座位上用上一帧编码器测得的相对差动量限幅补偿，0.3 mm/s、最大 0.6 mm，保持原有保护。152 项 CPU 测试通过。

- 29 mappedPads29.jAWX8ycE，回执 SHA256 134d6e95abcb9dcb4c1f94c2a4cf4df9c0277a9d1fdc40f0afa1dc9c69c39528。17055 个最终开爪前子步排序后与原试验完全一致。136 条完整指令实测 FK 最大指间中心漂移 14.40 微米。第 137 步左指峰值点 0.012547→0.017906 Ns，增量 0.005359 Ns；同期该指合冲量 0.021676→0.021487 Ns。邻件峰值位移 0.00874 mm。
- 96 mappedPads96.bjY0187M，回执 SHA256 1a2fd6060761b50d8098a34600ee021bd808ee139ef7c2fa3729f77a474f7cf8。17200 个开爪前子步同样一致。11 条完整指令实测最大漂移 10.82 微米。第 12 步左指峰值点 0.059118→0.063155 Ns，增量 0.004037 Ns；同期该指合冲量 0.122510→0.114489 Ns。邻件峰值位移 0.0174 mm。

两份压缩子步证据 SHA256 与回执一致，末态均 on_deck_support=true、held=true、hand_withdrawn=false、target_neighbor_contact=false，完整验收 0/2，两个进程均退出。不要在已补偿轨迹上再加同量补偿。后续应查多点压力分配与腕姿、接触面倾斜的关系，避免把最大单点回升直接等同于整指加力，也不据此更改保护。

### 双罐开爪：按名称校验指序后重算

audit_can_opening.py 读取下面两份 SHA256 锁定的回执及各自 vision/fetch_basket_lift800.urdf。两机实查 dataset_station.FINGERS 为左、右，StationHold 按此序记录，SharedExitCheck.jaws 也按左、右名称索引。先转换成右、左再计算 (右指增量-左指增量)/2，正方向右指到左指。旧离线假设错误，padFeedback29.VQ4GYmB7 和 padFeedback96.22KjPQmM 在最终开爪前按进程身份终止，未计结果。新版 namedPads29.sCZ3UQM0 / namedPads96.19KUShuS 按关节名对齐并比对读数后才执行补偿。151 项 CPU 测试通过。

- 29 无糖可乐罐 137 条指令，沿开合轴指间中心最大漂移原始 460.84 微米、同帧 24.64、延迟一帧 22.19。延迟版末帧右/左外移 132.49/134.49 微米；最大内移 8.55 微米。
- 96 小麦啤酒罐 11 条指令，相应为 28.62、3.87、3.55 微米，延迟版末帧右/左外移 9.69/11.91 微米；最大内移 1.95 微米。

这是固定原编码器轨迹上的几何估计，未模拟补偿后的夹爪动力学。下一步在放置位校核实际关节序、前一帧差动补偿的限幅、整臂路径及指垫接触，再验证层板承重、开爪脱离和退出。原指令与当前脚本均不修改任何仿真保护。

### 双罐直立开爪实测：均已停止，完整验收 0/2

两次均外力扰动、正常完成仿真程序，回执均为 upright_release_guarded_stop。两罐均夹持转正并返回落板，停时 held=true，withdraw_commands=0，不能计入独立站稳或撤臂。证据为下列目录 vision/full_shelf_visual_readback.json 和 vision/*_tip/{center_load.jsonl,second_grasp_substeps.jsonl.gz}。

- 29 jointRelease29.xW1wIv4U，回执 SHA256 56d1696bab17cea314eec969a74ee5301d44d714a8f8897f0f9e710d3de7500c。ColaZeroCan 落板连续 65 子步，开爪命令 138 时 deck_ns=0，层板支撑中断。审计网格间隙 0.000587 mm，不能据此当作有支撑。该子步左指最大单点冲量从最低 0.012680 回升至 0.017893 Ns，也超过 0.004 Ns 增量。邻件峰值位移 0.00874 mm。
- 96 jointRelease96.HmraMKfj，回执 SHA256 33eb4f31691912b52653d9f3596694ec2fc9d4393c293bfe88acc195a6d9eeca。WheatBeerCan 落板连续 49 子步，开爪命令 12 时左指最大单点冲量从最低 0.059118 回升至 0.063265 Ns，超出 0.004 Ns 增量。左指合力从开爪前 12.35 N 降到 11.43 N；三点载荷重分配与整指加力应区分。邻件峰值位移 0.0174 mm。

后续优先核对开爪驱动和实际关节、卸载中层板承重及多点接触变化，保持单点和整指两套记录。不得用离线网格间隙替代实时支撑。

### 双指与视觉联合估计：落板后松爪检查

原落板记录 ringSeat29.7ZOd573u / ringSeat96.H9ODf8pL。29 的 seatOffline29.iWWl9x16 通过；96 的 seatOffline96.g4ViRoko 在第 5 个保持采样缺右指接触，仅更新高度或直接取双指中心（padOffline96.lRpLFn3Y）又未通过三相机固定射线检查。

两端统一在双指力对称度至少 90%、双侧接触且偏差在 0.25 mm 内时，沿指间轴等权融合视觉与 FK 接触中心，不改高度、倾角、仿真物体或放置目标。29/96 修正量分别为 (+0.03628,-0.02670,0)、(-0.04771,+0.04151,0) mm。同一位姿通过三相机射线、5 个保持位姿的松爪几何和撤臂路径检查。离线结果：

- jointSeat29.pD1fgpU0 SHA256 739ad8305cd48aa018380906133afe60b747f4e52c50a3a42b7487d18153e4f9
- jointSeat96.IeHJLMY4 SHA256 f89c9ab3629a391f3e455627132861f9b35095d194afd7a2172c38ef19acc12b

147 项 CPU 测试通过。--seat-proof 绑定各自落板及离线证据，实时复查悬停、支撑至少 40 子步、位姿差不超过 1 mm / 0.25 度、原始及融合视觉和撤臂方向。侧卧比较仅限首次移位阶段，最终直立松爪仍按每接触点 0.015 Ns。实测目录 jointRelease29.xW1wIv4U 和 jointRelease96.HmraMKfj；以实测回执判定是否通过。

### 直立落板实测，最终松爪前停止

两份 vision/full_shelf_visual_readback.json 及各自 second_grasp_substeps.jsonl.gz 已核对，子进程退出。侧卧换抓对照，非完整验收。无糖可乐与小麦啤酒罐均通过带载回架及落放预检，下降132步，均在 held_at_deck_contact 被 supported wrist view does not confirm a level bottle 保护停止，未开爪。仿真真值不进控制。

- 29 ringSeat29.7ZOd573u SHA256 f2c5554fcabacb001bcdc22aaa6ecc7621141d2a45727731a4bfb9e7fc8480bd。带载2604步，连续支撑65物理步，峰值0.002860 Ns。罐底与层板间隙已从上次0.603 mm降到约0。完整环拟合后 held_height_candidate 与 fixed_rays 三路高度支持通过，但非固定射线和仅修正高度的位姿还未通过。
- 96 ringSeat96.H9ODf8pL SHA256 aa8cce7b4e2f5fbf71e57adf232557ff79ab4526799fa7adb96d90b65c741523。带载2644步，最终连续支撑49物理步，峰值0.003413 Ns。腕部高度向下6 mm仅差2.75分。环拟合三路高度支持通过，但仅修正高度位姿未过固定射线。离线 seatOffline96.g4ViRoko SHA256 3d690b70882728b9873947a4d56914329de01178ad7f9c38e0a75dfdf24dfe39，实测关节和指间距下，完整环拟合第5个姿态失去右指接触；仅修正高度通过5姿态开爪几何检查，整臂离架余量24.91 mm。不得将不同位姿的单项通过混算。

下一步：29 同版本 shared_wall_batch --audit-hover 指向 ringSeat29 以复核 archived_seat。应联合指垫位置与可见罐壁做受约束拟合，再同一位姿核验视觉和开爪。can_home 已加入三相机中段圆弧独立测原位。最终开爪前删除侧卧补偿的代码、match_seat、full_exit 已有，尚未接入 seat_witness 参数，必须先确认实测落板视觉通过。146项本地测试通过。

### 满架两罐：从悬停复算到完全撤离（离线，不计物理成功）

seatCheck29.imc4M5x3 无糖可乐：实际下放 126 步未接触，停止时底面离层板约 0.603 mm（物理只读核验，不反馈）。seatCheck96.22bMKrSw 小麦啤酒罐：未下放，直退 23 mm 右指与罐体静态重叠 0.104 mm，指端仍在层板内 52 mm。两组从同一悬停归档的 transfer_return_4.npz 和 upright.npz 复核，仿真深度整数毫米档取中点，按商品网格截面拟合。此处为传统视觉恢复，不是 DiT 训练输入。

ringExitAudit29.DmHcScIb / ringExitAudit96.tpLgs1gy：完整位姿更新后无糖可乐通过，小麦啤酒偏移 (+0.267,+0.232,+0.404) mm，第 5 个落稳姿态仅左指接触，拒绝。改为保留夹持中心和轴向，仅使用拟合高度，横向分歧限 0.5 mm、三维限 1.5 mm、直立限 0.25°。两组均通过 grounded_release_geometry_checked，arm_commands=0。各目录下 vision/full_shelf_visual_readback.json：

- 29 heightExit29.EOADSE96，SHA256 2b7cb531d1bb34bf6255d3dc092eddd594d1ae0a259f7c6f59b89996ac918ba6。高度 +0.7468 mm，直退 3 × 25 mm，最小末态净空约 6 mm。
- 96 heightExit96.2Eqm26tD，SHA256 cc37bc4de7d6ff612ad6d70b9eae8c943691f461cc8a4c2edae1fb09f50ab54f。高度 +0.4044 mm，4 × 25 mm，每段横向 -4 mm，最小末态净空约 25 mm。

本地 144 项测试通过。下一步沿用原 --hover-proof 等准入重放到层板持续支撑，落稳时再核对拟合横移不超过 1 mm。尚未实测最终松爪、独立稳定 1 秒和整臂退出。首次侧卧松爪的支撑比较不能用于最终直立释放。

# 商超货架恢复：29 / 96 分工

两台主机使用同一份 3 层 × 12 列 × 3 排满架场景、标定和碰撞规则。包里是仿真资产与当前实验，不依赖训练权重。

| 主机 | 本阶段任务 | 独立产出 |
| --- | --- | --- |
| 29（operator） | 红酒瓶：在架承托、换取夹持/侧向约束，保留原货列与逐关节保护。 | 保存视觉位姿假设、实测接触、回位位置和撤手后站稳证据。 |
| 96（operator，RTX 3060 12 GB） | 可口可乐瓶：以已验证的虚拟搬运和回位为起点，先确认实测进爪和夹持，再做放稳与撤手。 | 按 SKU、层、列和扰动记录结果；一张卡单队列，输出到 96 本机独立目录。 |

瓶类首版优先，罐体和其他物品先归档。两台不重复同一套试验。首版必须在当前满架场景、原示教初值下，将指定瓶恢复到原货列允许区域，手与瓶脱离后稳定站立，并保留全过程录像与逐步证据。

## 冻结规则

- 横向相邻货列净空标称 125.19 mm；层板两端余量不小于相邻货列净空。共 108 件、36 个首排工位。
- 机械臂基座随底盘水平正对目标列；名义首件中心、距层板 60 mm 的基准点统一到 `torso_lift_link` 坐标 `[1.0, 0.0, 0.21235192714]` m。这个点是工位对齐参考，不是硬编码抓点。
- 同水平位置换层只改变升降柱；同高度换列只改变底盘水平位置。三层仿真升降位置 0.05 / 0.45 / 0.85 m，最大行程 0.90 m。每个工位保留采集时实际测得的 7 臂关节和夹爪初值。
- 开始恢复后锁定底盘和升降柱；原扰动造成的邻物偏移按现场几何纳入避障，不自动搬回。恢复动作不得新增邻物碰撞。
- 只用 RGB-D、相机标定、货位和传统几何定位来规划；仿真真值用于碰撞核查和结果审计。成功须松爪、机械臂离开，目标在原货位允许区域独立落稳。继续原传统抓取前回到示教待机位并重新观测。

## 历史基线

29 已在最新场景验证全部 36 个工位的对齐误差不超过 0.25 mm。红酒瓶由约 22.2° 扶至约 1.2°，但仍靠夹爪支撑，瓶底中心在层板前沿外约 13.9 mm。转腕中间姿态的 10 个候选均未通过双指夹持筛查。下一步先找可承重的双指接触，再验证移回、松爪落稳和从原待机位重启传统视觉抓取。

96 已从 OPERATOR 校验解包，实验在本机磁盘运行。用 96 的本机标定生成樱桃罐轨迹，以 29 的独立标定复核同一扰动。两台均在闭爪后确认双指夹持，试抬第 23 步触发滑移保护。96 加测记录为：罐体始终接触层板，夹爪相对罐体滑移 3.02 mm，邻物最大位移 0.87 mm。先解决承重，再测试完整搬运。塑料可乐瓶在第 2 层第 1 列首排倒伏约 90°，RGB-D 检出候选，但未确认可用抓姿，下步先验证多视角深度拟合。两台保持原碰撞与站稳标准。

- 29 红酒瓶证据：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/full_shelf_wine_wrist_axial.EQwT8dlU/work/full_shelf_visual_readback.json`
- 29 红酒瓶中间姿态筛查：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/wine_mid_pivot_pad_screen.KlI40CcQ/work/full_shelf_visual_readback.json`
- 29 樱桃罐交叉验证：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/cherry_physical_close_lift.4SsnsFd1/work/full_shelf_visual_readback.json`
- 96 樱桃罐受力与离板时序：`/work/robot/robobenchmart-dexgraspvla/recovery96_handoff.mERjjfOq/recovery29-96/runs_96/cherry_lift_load_trace.op4DzhhM/work/full_shelf_visual_readback.json`
- 96 可乐瓶定位筛查：`/work/robot/robobenchmart-dexgraspvla/recovery96_handoff.mERjjfOq/recovery29-96/runs_96/cola_supported_pad_screen.fgq5pHUj/work/full_shelf_visual_readback.json`

### 新对照

- 29：在瓶身近直立后做一次 3 mm 向内掌推。三组视觉位置假设均通过虚拟碰撞检查；物理回放将瓶身从 0.89° 扶到 0.38°，但在距瓶底约 24.2 cm 处的推力未带来可确认的瓶底内移，末态仍靠手支撑。后续候选应降低接触高度或用双指承重。日志：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/wine_inward_support.JHOLMkwB/work/full_shelf_visual_readback.json`。
- 96：只在目标点贴近原货列裁剪边界时扩展横向搜索，从三个固定视角补足连续前景。倒伏可乐瓶的拟合点从 155 增到 339，三个视角均支持拟合；仿真离线审计 339 点均来自指定实例。初始扰动也碰到了邻列雪碧，恢复规划仍须避开它的实际位置。视觉复核：`/work/robot/robobenchmart-dexgraspvla/recovery96_handoff.mERjjfOq/recovery29-96/runs_96/cola_lateral_checked.zQcwqcuP/work/cola_cola_pivot_threshold/connected_depth_refit.json`。
- 96：同一次筛查中，可乐瓶有 24 条候选通过双指虚拟接触与接近路径检查；搬运阶段 23 条未找到连续逆解，1 条出现关节分支跳变，未执行候选闭爪。下一对照先在保留避障的前提下退到货架外，再尝试旋正回放。完整日志：`/work/robot/robobenchmart-dexgraspvla/recovery96_handoff.mERjjfOq/recovery29-96/runs_96/cola_lateral_checked.zQcwqcuP/work/full_shelf_visual_readback.json`。

### 路径修正与物理复核

- 96：旋正段改为围绕瓶身中心插值，不再沿瓶底两端点连线。可乐瓶找到完整的虚拟夹持和搬运路径：水平退架、货架外升高及旋正、从额外 30° 偏航回到原货位上方。该配方尚没有松爪步骤。日志：`/work/robot/robobenchmart-dexgraspvla/recovery96_handoff.mERjjfOq/recovery29-96/runs_96/cola_centered_aisle.JHFPuBIL/work/full_shelf_visual_readback.json`。
- 96：实测接近第 126 步，百事瓶相对接近前移动 1.59 mm，超过 1.5 mm 门槛，夹爪未闭合。对照用同一扰动静止 203 步，未检测到邻物位移。停止时的接触证据是百事瓶与层板，尚不能判定是直接碰撞还是间接影响。保护日志和 `recipe_guard_stop.npz` 位于 `/work/robot/robobenchmart-dexgraspvla/recovery96_handoff.mERjjfOq/recovery29-96/runs_96/cola_approach_contact_trace.Ve5M6pkz/`；静止对照在同级 `cola_neighbor_baseline.ulvo5Ovz/`。
- 29：固定腕姿下移的三个候选没有通过。8 mm 下移与 4° 转腕联动通过三组视觉位置假设、每组 160 个碰撞采样；真实物理步进到第 48 步，瓶身由 0.89° 增到 1.60°，倾角保护停止，仍保持掌部支撑。未执行下一步向内推。日志：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/wine_lower_coupled.Bce2HG7g/work/full_shelf_visual_readback.json`。

### 接近路线与低位支撑复查

- 29：按 2 mm 一段降低接触，前两段通过，实测接触高度下降约 3.7 mm；第三段倾角触发保护。另用前两段接 3 mm 向内推，动作通过，最终倾角 0.81°，但 RGB-D 未测到瓶底内移，仍由掌部支撑。日志：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/wine_two_steps_inward.z8sYBzHn/work/full_shelf_visual_readback.json`。
- 96：反向腕姿和偏移 19 mm 的夹点也通过完整虚拟路线，但实测接近仍让百事瓶移动 1.57 mm，未闭爪。另在同一场景验证朝空侧倒伏的情形：可乐瓶倾角约 90.15°，410 个拟合点全属目标，最近三件邻物的初始位移均低于 0.1 mm。两个候选通过虚拟夹持与初始抬升；缩短退架、抬起后向本列中心横移 45 mm，都未解开后续退架的逆解。日志在 `runs_96/cola_alternate_close.QAq14X7F/`、`runs_96/cola_outer_edge_aisle.RQMILT9g/` 和 `runs_96/cola_outer_recenter_aisle.XhwdBJTZ/`。
- 满架恢复验收现在单独要求松爪、撤手、连续 20 个仿真子步独立站稳，并在原货位标定范围之内；站到邻列不算通过。原局部扶正诊断的计分口径保持不变。
- 29：改为在红酒瓶仍倾斜 22.17° 时直接找双指夹姿，得到 12 个通过虚拟双指接触的候选。新增 2 mm 掌部脱离阶段，三组视觉假设各 50 个采样均通过；后续关节直达接近仍会再次擦碰瓶身，因此未执行脱离或闭爪。接下来需绕开瓶身，再沿夹爪轴对准并伸入。日志：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/wine_tipped_departure.PfbRTNxH/work/full_shelf_visual_readback.json`。

### 分段进路与立柱避让

- 29：掌部分离、绕行、沿夹爪轴伸入的三段式进路得到一条通过虚拟进路及带物回位至原货位上方的配方。物理分离阶段实测手掌向外约 1.77 mm、向上约 0.86 mm，瓶体移动约 0.31 mm、转动约 0.86°，45 条指令结束后仍与手掌接触，未继续接近或闭爪。虚拟记录：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/wine_tipped_staged_axis.6F0tbv4z/work/full_shelf_visual_readback.json`。物理记录：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/wine_staged_physical.QdvmM2TJ/work/full_shelf_visual_readback.json`。
- 96：针对外侧倒伏可乐瓶，斜向上退架推进到第 12 个采样后，虚拟碰撞记录为瓶身碰到货架。该位置与满架 CAD 的外侧立柱重合。按立柱内缘增加横移后，又在横移第 18 个采样后撞到同列第二瓶，左右指方案结果一致。应联合规划横移和向外退，不再把这两个动作完全串行。日志在 `runs_96/cola_outer_diagonal_aisle.noAbkJxO/` 与 `runs_96/cola_outer_post_clearance.QOEbHXNz/`。

### 联合退架与掌托内倾

- 29：每次按实测 RGB-D 姿态重新规划内倾，9 段把瓶身从向外 0.83° 引导到向内 6.40°。层板前沿仍比瓶底中心靠内约 13.56 mm。向上和沿货架法线短程撤手均通过虚拟筛查，但物理仿真中分别在约 1.06°、1.07° 的瓶身转动时触发保护，仍有掌部接触。向上撤手的复核显示主要是侧倾，向内倾角只变化约 0.08°。没有独立承托，也没有执行闭爪。记录：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/wine_inward_rest.HXSativI/`、`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/wine_inward_rest_normal.EL8i6CmZ/`。
- 96：对空侧倒伏可乐瓶，在货架坐标下联合搜索横移、上抬和外退；959 次瓶身几何检查找到 10 段退架走廊，连同机械臂逐段逆解、旋正及回到原货位上方的虚拟检查通过。物理仿真在闭爪前分别以 1.74 mm 和降速后的 1.60 mm 同列第三瓶位移停下；同扰动静止对照的 233 步未检测到邻物位移。日志：`runs_96/cola_outer_corridor_search.JlvEG545/`、`runs_96/cola_outer_corridor_close.fYJvD1Ve/`、`runs_96/cola_outer_corridor_slow_close.ZiYhVQ2p/`、`runs_96/cola_outer_corridor_baseline.i0m8OJW6/`。

### 掌托交接与邻物对照

- 29：保留经三组深度假设确认的浅掌托后，再筛双指闭合。绕夹爪轴转腕找到 5 个夹距合适的候选。加密角度采样解决了单段关节步幅问题，仍需向外补偿以保持浅接触。补偿搜索扩到 6 mm 后，`下移 12 mm + 转腕 -15°` 的 6 个关键帧保持了掌托，但虚拟闭爪被指尖穿透门槛拒绝，未执行闭爪。记录：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/wine_supported_roll_out6.CJsJLWJb/`。
- 29：复核发现浅掌托的模型接触点在距瓶底约 29.0 cm 处，不能用掌部坐标原点投影得到的 24.2 cm 来替代。绕实际接触点转腕后，下移 24 mm、转腕 15° 的候选两侧接触点距夹爪中线各约 33.7 mm；前 8 个关键帧通过，第 9 个所需向外补偿超出现有范围。未执行转腕或闭爪。记录：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/wine_supported_contact_anchor.H7pvPXQf/`。
- 96：腕部距目标中心至少约 250 mm 时往返 233 步，未检测到邻物位移。近架物理进路的逐子步记录显示，同列第三瓶开始移动时，记录到的是该瓶与层板的原有接触，没有对应的新接触对。分段进路通过虚拟检查，但实测第三瓶仍移动 1.68 mm，依旧未闭爪。记录：`runs_96/cola_outer_mobile_control.IXEbWyMj/`、`runs_96/cola_outer_substep_trace.p87Z77FF/`、`runs_96/cola_outer_staged_close.MMXOO30q/`。

### 终点指垫核查与数值步长对照

- 29：先检查终点，再验证完整掌托转腕。单独校正夹爪中心 ±1.5 mm 仍未转成双指夹持；联合俯仰、转腕的 24 个终点以每指 0.15 mm 间隔重扫后依然未通过。首个越过 3 mm 指尖穿透门槛的最小记录为 3.004 mm；这不是合格夹持，不执行闭爪。记录：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/wine_supported_dense_jaws.iyOFsSCR/`。
- 29：保持掌托内倾至 6.40° 后，用同一终点筛查再查 24 个夹持组合，仍没有通过的终点；没有绕过保护执行闭爪。记录：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/wine_inner_lean_grasp.izcRuyCs/`。
- 96：在原 100 Hz 物理步进下，第 124 步暂停并保持到第 233 步未见位移；第 132 步暂停后仍在第 172 步触发第三瓶保护，最大位移约 1.74 mm，其中约 1.73 mm 向上。换为 200 Hz、控制仍为 20 Hz 后重新规划，只用通过碰撞检查的开爪段做对照。第 1 步立即保持与继续前进的两组，都在第 2 步观测到同一矿泉水下沉约 1.80 mm 并停止；暂停后的实际关节变化只有约 0.0000034 rad。半步长结果独立保留，不用于宣称原协议通过或确定原异常成因。记录：`runs_96/cola_outer_pause_mid.kKx17bs9/`、`runs_96/cola_outer_pause_control.D35qABhs/`、`runs_96/cola_outer_refined_clock_near_static.ORChaw1d/`。

### 三轴姿态与罐体深夹对照

- 29：为红酒瓶筛查加入第三轴转腕，共检查 20 个候选，没有通过的闭爪姿态。最接近门槛的候选中，右指尖先接触瓶身，虚拟穿透达 3.004 mm 时左指仍无接触；没有执行闭爪。优先调整夹持几何，让两侧指垫更早接触，保留现有 3 mm 门槛。记录：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/wine_supported_cross_axis.WFHn3XDX/work/full_shelf_visual_readback.json`。
- 96：樱桃罐深夹后，筛查中距指垫中线最远的接触点从约 23.8 mm 减至 19.9 mm。物理闭爪确认双指接触，但试抬第 22 步右指载荷低于 0.35 N，夹爪相对罐体滑移约 2.87 mm，罐体未离板，邻物最大位移约 0.87 mm。下一对照评估改变承重方向，不放宽保护门槛。记录：`runs_96/cherry_deeper_pad.v1CFFBq5/work/full_shelf_visual_readback.json`、`runs_96/cherry_deeper_pad_physical.QkXDNPrt/work/full_shelf_visual_readback.json`。

### 分指对照与层板承重扶正

- 29：同一红酒瓶场景复筛 20 个腕姿。7 个超出夹距可用范围；另 13 个未找到通过终点。浅掌托仍存在的 42 个终点中，先闭左指、先闭右指都触发指尖碰撞保护。分指闭合本身未解决接触位置问题，未执行闭爪。下轮优先改变夹持点而不是扩大穿透限值。记录：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/wine_supported_split_jaws.g8JJ8gPr/work/full_shelf_visual_readback.json`。
- 96：由扰动标定反算，仿真樱桃罐重约 3.62 N；仅靠两指且每指限 1.5 N，无法验证离板后的稳态承重。改测由层板承重的滚起。固定底缘对照失败；逐步跟随最低支点后，向原货位平移 6 mm 的正向候选在三组横向视觉假设下各通过 103 帧的载物几何检查，虚拟终点横向偏差 5.03–7.03 mm、纵向约 -2.27 mm。反向路线会碰到邻近葡萄汽水罐，已剔除。正向保存了逐帧位姿，下一步需检查机械臂与夹爪路径，再物理回放和松爪验收。记录：`runs_96/cherry_deck_roll.exRrzOjC/`、`runs_96/cherry_rolling_contact_anchor.DWljLnxE/work/full_shelf_visual_readback.json`。

### 指垫对中与机械臂滚起

- 29：实测瓶轴对应约 46.50° 的平行对齐俯仰。直接试 12 个姿态未通过；在俯仰约 23.25°、滚转 -12°、轴向下移 26 mm 的候选中，按两侧首次内指垫接触位置向横向改正 5.93 mm、向外补偿 8 mm，三组视觉位置假设分别通过联动双指静态闭合几何，双指接触不再落在指尖。所需单指夹距约 32.02–33.07 mm，各假设分别求得。第一个接近关键帧（约 9%）仍无保持浅掌托的连续逆解，未执行新闭爪。下轮将侧移、转腕与下移拆段，检查是否存在从当前掌托连到该终点的路径。记录：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/wine_supported_axis_pad.gbncbeqe/`、`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/wine_supported_pad_recenter.84CogffI/work/full_shelf_visual_readback.json`。
- 96：同一樱桃罐的归档开爪进路重新通过 3×108 个几何检查点。每指额外收紧 0.15 mm 后，三组视觉假设共用同一夹距即可实现虚拟双侧接触。沿层板横移 6 mm 后，以随罐体转动的初始夹持误差核查，原滚动路线的右指会碰同列第二排樱桃罐。先横移再朝过道退 8–10 mm 能绕开这处干涉；退 10 mm 的路线通过 105 个关节位姿，最后通过时离直立约 17.86°，支撑最小边缘余量约 4.14 mm。下一步无连续逆解，日志无碰撞对，末端肘关节接近伸直但未达 URDF 限位。12/18 mm 退让会遇到层板前沿保护。视觉 CAD 的底缘几何表明，若质心在罐轴高度 65% 以下，17.86° 姿态有望借重力回正；这尚未做松爪动力学验证。记录：`runs_96/cherry_roll_arm_common_pad.1yA1i2ZQ/`、`runs_96/cherry_roll_arm_lateral_then_front.EI4WRVIx/`、`runs_96/cherry_roll_arm_setback_bracket.ukfP64gd/work/full_shelf_visual_readback.json`。

### 连续掌托回放与松爪窗口

- 29：按原 0.07 rad 步幅细分，从首段拒绝推进到约 91% 路径；最后一段再细分并引入已验证的 8 mm 终点补偿，连通全部关键帧。连续过点把 429 步缩为 358 步，保持原速度/加速度边界；三组 RGB-D 假设分别通过 716 次采样与中点检查，虚拟峰值掌托穿透约 0.590 mm。物理仿真实际执行到第 14 步，瓶身总倾角 6.46° → 7.19° 触发保护，仍保持掌托，未闭爪。RGB-D 复测显示沿货架横向侧倾约 -0.06° → -3.47°，前后方向内倾 6.40° → 6.31°；邻物最大位移约 0.006 mm，底盘漂移约 0.002 mm。下一步应复测最初几步的侧向接触，并将 RGB-D 拟合反馈用于短段重规划。记录：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/wine_supported_guarded_open.YFlvAt5U/work/full_shelf_visual_readback.json`。
- 96：分别从 8/9/10 mm 退让后的实测几何支点预测回正，名义剩余最小支撑余量分别降至 1.427/1.316/1.239 mm，均在执行松爪前被 2 mm 门槛拒绝。未执行松爪。罐身上段深度覆盖未生成候选；同一罐身中段的反向握法有 5 个候选通过开爪进路，但旧离板搬运的旋正段均没有逆解。保留这五个终点给层板承重滚动筛选，不以旧离板动作的失败淘汰它们。记录：`runs_96/cherry_roll_release_from_support.8WwiBjPv/work/full_shelf_visual_readback.json`、`runs_96/cherry_reverse_jaw.0wFvvWnr/work/full_shelf_visual_readback.json`。

### 静止对照与反向抓姿

- 29：原掌托状态保持同样的 14 步，不接近、不闭爪。仿真总倾角从 6.460° 到 6.454°，RGB-D 横向侧倾从 -0.063° 到 -0.065°。对照支持上一轮明显侧倾与开爪接近动作有关，而不是同等时长的静置漂移。记录：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/wine_supported_stationary_open.wIrmLnAd/work/full_shelf_visual_readback.json`。
- 29：后移横移与滚转时机后，整条几何路径仍在第 252 个命令、第二组假设达到该组掌托接触深度上限，未放行。前 24 步单独通过三组几何检查后分成每 6 步观测的短段。仿真执行 12 步，第一段后 RGB-D 横向变化 -0.025°，第二段后 -2.650°，视觉保护拦住第 13 步；静态总倾角此时约 6.85°，邻物最大位移约 0.007 mm。未闭爪。下一轮应分离最初的俯仰与降低掌托，找出哪种接触变化触发侧倾，再更新分段策略。记录：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/wine_supported_staged_prefix.DXtJdkVx/work/full_shelf_visual_readback.json`。
- 96：5 个归档反向抓姿重新通过开爪路径及起点共用夹距检查。最佳候选为 -57°、插入半径比例 0.57，朝过道退 9 mm 后通过 107 个滚起关节位姿，距直立约 13.89°，下一步左指碰撞对仍为同列第二排樱桃罐。另试把横移增加 3/6 mm，并减少过道退让：未消除该干涉，最佳仅至距直立约 22.83°。这两轮均未实际执行夹持或松爪；不再沿该方向追加横移。记录：`runs_96/cherry_roll_reverse_jaws.3s0zrSGO/`、`runs_96/cherry_reverse_roll_lateral.9Rrsgy2G/work/full_shelf_visual_readback.json`。

### 红酒瓶接近分量对照

- 29：同一视觉起点下，把触发侧倾前的动作分成绕掌托接触点转腕、平移两部分。纯平移（按货架轴约 -0.217/-0.350/-0.655 mm）在第 12 步复现约 2.40° 侧倾，证明触发不依赖转腕。首个转腕对照因时长不足没执行；保持原速度、加速度上限重排后，仿真执行 18 步，横向倾角仅变化约 0.05°，随后新 RGB-D 姿态未通过三组共同浅掌托检查，因此未继续。证据：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/wine_open_components.vq9Baid1/`、`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/wine_open_projected.UjZ3D0ek/`。
- 29：纯横向约 0.217 mm 的 4 步对照侧倾约 0.005°；纯向外约 0.350 mm 的 16 步对照侧倾约 0.028°。深度与高度合并的对照在第 12 步侧倾约 2.86°，视觉保护停止。仅向下约 0.655 mm 的几何路径无法保持共同浅掌托，未执行。下一步先保持接近高度，转入新接触姿态并重新核对掌托，之后才允许下移。未闭爪或验收落稳。证据：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/wine_open_depth_height.a6v94Op6/`。
- 96：对最佳反向抓姿的近直立段检查 9 组向货位轻推／松爪组合。仅较早姿态向内 1 mm 的夹持路径通过，松爪回正过程的层板余量仍只有 1.427 mm；其余轻推被同列第二排罐体挡住。没有执行实际松爪。证据：`runs_96/cherry_reverse_roll_reseat.bYtxjctx/work/full_shelf_visual_readback.json`。

### 恒高接近与罐轴转动

- 29：恒高接近的前 24 步预测高度变化约 -2.18 至 +0.39 µm。6.4° 内倾起点的仿真在第 12 步横向侧倾约 -1.57°，视觉保护停止；相比原分段路线的 -2.65° 有改善，仍未达到闭爪。完整新路在第 40 步超过该假设的浅掌托接触深度上限，未放行。证据：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/wine_supported_height_held.46uwfH2s/work/full_shelf_visual_readback.json`。
- 29：较小内倾起点的规划记录中，整段需要 373 步，超过 360 步预算，未执行整段。单独筛过的前 24 步进入仿真：第 6 步横向变化约 -0.035°，此后重新拟合，下一段在其第 5 个候选点触及新姿态对应的浅掌托上限，未下发第 7 步。证据：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/wine_supported_early_prefix.2bOXWhta/work/full_shelf_visual_readback.json`。
- 29：在同一较小内倾起点，第 7 步前以最新 RGB-D 复测并重新规划，接受约 0.040 mm 的水平向外补偿；该小段仍通过三组几何假设及连续速度/加速度检查。实际仿真顺利完成全部 24 步短段，四次视觉侧倾变化绝对值均不超过 0.071°，侧倾保护未触发；邻物累计最大位移约 0.007 mm。仅通过开爪前段，未执行完整 373 步、闭爪或松爪。后续以这个新稳定阶段为起点继续验证其余接近路径。证据：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/wine_supported_live_relief.2xfY4sEY/work/full_shelf_visual_readback.json`。
- 96：绕罐轴 +12° 时，过道退让 6 mm 的候选到约 19.85°，但保守重力力臂仅约 0.718 mm，低于 1 mm 松爪筛查门槛；±6°、-12° 没有更好的候选。退让 7/8 mm 可到约 13.89°，回正方向有保守重力力臂，但预计松爪后的最小边缘余量仅 1.410/1.253 mm，不满足 2 mm。两种均未松爪。证据：`runs_96/cherry_reverse_roll_axis_release.tD5OfMqi/`、`runs_96/cherry_reverse_roll_axis_bracket.SXQJAmif/work/full_shelf_visual_readback.json`。

### 完整接近重定时与罐端观测

- 29：局部重定时未提高 0.088 rad/s 和 0.248 rad/s² 上限。完整开爪轨迹压为 222 步，三组视觉假设各通过 444 次采样及中点支撑检查。仿真实测前 36 步，最大侧倾约 0.154°；第 37 步前局部补偿无法在原速度/加速度上限内接续，未执行该段。记录：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/wine_supported_adaptive_capacity.R18kgzWt/work/full_shelf_visual_readback.json`。
- 29：给在线修正预留时间并继承上一小段的偏移，完整轨迹 247 步，三组各通过 494 次几何检查。仿真执行 72 步，最大侧倾变化约 0.496°，全程累计邻物位移约 0.007 mm；最大继承的水平补偿约 0.12 mm。第 73 步前，当前 RGB-D 位姿的名义掌托深度约 0.793 mm，未通过 0.6 mm 起始接触门槛，未执行该段。下一步在接触变深前缩短视觉更新间隔并预留浅掌托余量。未闭爪，未证明物品离手落稳。证据：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/wine_supported_carried_relief.aD5jUIKG/work/full_shelf_visual_readback.json`。
- 96：朝罐端的开爪腕部往返路线通过规划；原路线与限制 25 步的较短单程路线都完成仿真往返，但全架最大位移均约 0.874 mm，超过本次跨时角度观测的 0.5 mm 门槛，未放行融合或罐端抓姿。较短版本增加同一时刻头/腕融合及回位后复核，仍保留原门槛。现有固定视角仅在指定端部带测得 7 点，低于 12 点要求。后续可先用固定视角中已满足深度点数的其他抓点筛查，不降低门槛。记录：`runs_96/cherry_end_view.TcwRNJYZ/`、`runs_96/cherry_end_view_short_sync.mYZqtzdS/work/full_shelf_visual_readback.json`。

### 接触预留与固定视角新抓点

- 29：将易失稳段改为每 3 步重拟合、预留 0.035 mm 虚拟接触余量。物理仿真仍停在第 72 步；第 73 步前不再是起始接触深度超限，而是需要超出 0.32 mm 累计补偿窗口。第 72 步视觉侧倾约 -0.639°。冻结场景 URDF 的关节正运动学表明，手掌相对起点高度在第 63 步约 +0.051 mm、第 66 步约 -0.001 mm、第 69 步约 -0.159 mm、第 72 步约 -0.357 mm；同期开始叠加横向位置与转腕分量。证据：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/wine_supported_contact_lookahead.u3uJnzqm/work/full_shelf_visual_readback.json`。
- 96：不移动腕部取像，固定视角在罐身轴向 +19/+16/-19 mm 处分别测得 7/13/85 个深度点。+16 mm 的抓点有 7 个候选通过双指和开爪进路几何；其中一个在过道退让 9 mm 时通过 110 个滚起关节位姿，到距直立约 10.917°。下一步左指会碰同列第二排。-19 mm 也有可用接近，但滚起不如 +16 mm。目前只验证几何。证据：`runs_96/cherry_visible_band.ANl25FfD/work/full_shelf_visual_readback.json`。
- 29：先恒高定向、再下降，在初次筛查中至 75% 通过；下一断点同时有掌托离开和只有目标掌托的深度拒绝，未发现可接受后段。在无新增接触的区间细分后，301 步整段通过三组视觉假设各 602 次几何采样。物理仿真执行 72 步，侧倾变化最大约 0.187°，低于上组的 0.639°；再执行仍需超出 0.32 mm 累计补偿窗口，未闭爪。下一步从实测当前关节和 RGB-D 姿态重规划后续接近，而不是累加旧参考偏移。证据：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/wine_supported_orientation_support_boundary.v922WPIh/work/full_shelf_visual_readback.json`。
- 96：+16 mm 抓点、6 mm 退让可到约 16.87°，有回正力臂，但回正途中层板余量约 1.765 mm；9 mm 退让可到约 10.92°，余量约 1.316 mm。退让 5.5/5 mm 的余量分别为 0.766/1.266 mm；4 mm 的保守回正力臂约 0.443 mm，低于 1 mm。未执行松爪，不能算恢复成功。证据：`runs_96/cherry_visible_band_release.ixEbTcJd/`、`runs_96/cherry_visible_closer_landing.ep7X2AOf/work/full_shelf_visual_readback.json`。

### 红酒瓶视觉重规划与樱桃罐回位

- 29：用第 72 步后的 RGB-D 瓶心与瓶轴重规划。单根瓶轴无法观测绕轴转角，原算法误加了约 86.95° 自旋；改成最短转动后，接续起点偏差由约 32.40 mm 降至 0.665 mm。剩余 253 步和双指闭合终点通过三组视觉假设的几何检查；这轮只实跑前 72 步，余段须从停稳后实测瓶姿接续。证据：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/wine_supported_retarget_min_swing.6xmTobLF/work/full_shelf_visual_readback.json`。
- 29：同一场景实跑 72 步接近、10 步减速与静置，再以停稳的 RGB-D 位姿规划。新起点偏差约 0.636 mm，249 步余轨迹及静态双指终点通过几何；实际再执行 42 步，累计 124 步。第 125 步前重拟合报告掌托深度约 0.686 mm，超过 0.6 mm 门槛，停止于闭爪之前。下一轮需在接触变深前重规划，保持原保护阈值。证据：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/wine_supported_retarget_braked.t8r5DSpK/work/full_shelf_visual_readback.json`。
- 96：樱桃罐现有最佳几何候选距直立约 10.92°。另在近直立段试向货位平移 1–3 mm，有的与同列第二罐干涉；可行候选仍未同时满足回正力臂与 2 mm 层板余量，未执行松爪。下一轮优先改变承重路径，而不是降低验收门槛。证据：`runs_96/cherry_visible_remaining_grasps.ziwuOvXc/work/full_shelf_visual_readback.json`、`runs_96/cherry_visible_terminal_reseat.X4i1q9O0/work/full_shelf_visual_readback.json`。

### 第二次停稳与支点转向

- 29：第 112 步启动第二次减速，10 步后停稳，仍保持掌托；视觉横向侧倾变化约 0.236°，邻物累计最大位移约 0.008 mm。此时新轨迹起点误差约 0.257 mm，剩余 238 步预算。围绕新瓶姿复筛的 19 个闭爪终点都未通过浅掌托门槛，仿真停在第 122 步，未闭爪；既有第 124 步是未加第二次制动的对照。下一轮应记录终点各假设的掌托深度，按接触余量细分终点，不继续照搬旧闭爪位置。证据：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/wine_supported_two_brakes.xvlI7DDq/work/full_shelf_visual_readback.json`。
- 96：保持原 6 mm 退让，从罐体在层板上的支撑中心向两侧各转 8°。负向在距直立 29.77° 后无连续逆解；正向通过 104 个关节位姿至 10.92°，下一段罐体与货架干涉。正向末态推演的回正力臂约 11.46 mm，但松爪回正途中最小层板余量仅 1.742 mm，仍未达到 2 mm。没有执行夹持或松爪。证据：`runs_96/cherry_steer_at_support.mBD0vG1g/work/full_shelf_visual_readback.json`。

### 细分闭爪终点与靠内转向对照

- 29：第二次停稳仍实跑至第 122 步。原闭爪候选的名义掌托深度约 0.380 mm，超过当下约 0.354 mm 的上限；直接向外 0.5 mm 又只剩约 0.018 mm，低于 0.035 mm 的最小支撑深度。按 0.075 mm 细分，向外 0.225 mm 的终点通过三组 RGB-D 假设下的浅掌托及联动双指闭合几何。余段在约 52.84% 处的 10 个候选均有逆解，但浅掌托未通过，其中 5 个无接触。余段未下发、未闭爪；下一步在中段按深度响应细分接触位置，而不是迁移已通过的静态终点。证据：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/wine_supported_fine_endpoint.SllVYut1/work/full_shelf_visual_readback.json`。
- 96：保持正向转向 8°，把过道退让由 6 mm 缩到 5.5/5 mm。两条路线分别在距直立 14.89°/15.88° 后被左指与同列第二罐的碰撞检查拦截；相应松爪推演的层板余量约 1.244/1.743 mm，都低于 2 mm。未执行松爪。此后应改指位或滚起方向，不再单独缩短退让。证据：`runs_96/cherry_steer_closer.lp0C46xu/work/full_shelf_visual_readback.json`。

### 中段接触细分与夹持带复核

- 29：在过浅与过深的候选之间补查接触位置，5 个关键位姿用到了细分，原来断在 52.84% 的规划接到了 100%。余段重定时为 221 步，低于 238 步预算；整段复核在第 52 步拦住第二组视觉假设，掌托深度约 0.3641 mm，超过该组约 0.3626 mm 的门槛，未下发余段、未闭爪。实际仍到第二次制动后的第 122 步。下一步给关键位姿预留接触余量并重检插值，不上调门槛。证据：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/wine_supported_depth_bracket.mR5RinVE/work/full_shelf_visual_readback.json`。
- 96：保持 6 mm 退让和 +8° 支点转向，检查沿罐轴 +13 mm 与 -19 mm 的两个可见夹持带，分别有 7/3 个开爪进路候选，按指垫对中各取两条检查滚起。+13 mm 最佳到距直立约 14.89°，之后左指碰同列后罐，松爪推演余量 1.677 mm；-19 mm 最佳到约 26.80°，之后右指碰同一后罐。未夹持或松爪。证据：`runs_96/cherry_steer_alternate_grasps.NaOd7ne1/work/full_shelf_visual_readback.json`。

### 插值余量与转腕对照

- 29：给中间关键位姿留 0.020 mm 掌托余量后，22 段方案排成 222 步，已通过原来被拦的第 52 步。整段检查在第 221 步拦下第二组视觉假设，掌托深度约 0.3697 mm，超过约 0.3626 mm 的门槛。32 段、0.030 mm 余量方案需要 291 步，超过剩余 238 步预算，未进入整段复核。新余段均未下发，实际停在第 122 步；下一步优先用已经单独验明的双指终点约束最后一段，而不是加密整条路径。证据：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/wine_supported_contact_headroom.4565V0ot/work/full_shelf_visual_readback.json`。
- 96：保持 +8° 支点转向和 6 mm 退让，分别增加绕罐轴 +12°/-12° 转腕。正向至距直立约 13.89° 后，罐体与货架的几何检查拦截；松爪推演余量约 1.507 mm。负向至约 20.84° 后无连续逆解。都未执行夹持或松爪。证据：`runs_96/cherry_steer_clocking.O45wFLMt/work/full_shelf_visual_readback.json`。

### 锁定闭爪终点与层板前沿复核

- 29：锁定静态双指筛查通过的 0.225 mm 向外补偿，不让终点求解切到别的距离。22 段仍排成 222 步，在第 221 步复现约 0.3697 mm 掌托深度，表明只固定最后一帧不够。将最后两个区间加密反而需要 397 步，超出 238 步预算。实际仍止于第 122 步，未闭爪。下一步只校正末段超限采样附近的插值，保持精确终点并重检速度、加速度和全部三组接触。证据：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/wine_supported_pinned_endpoint.fXAErFue/work/full_shelf_visual_readback.json`。
- 96：对同一 +8° 滚起路线的 10 个已过避障的近直立位姿逐一做松爪推演。9 个有回正力臂但先触发 2 mm 层板余量门槛，另 1 个力臂不足。离线按原 CAD、原三组视觉位置继续推演支点几何，确认限制来自朝过道的层板前沿（负 Y），不是层板侧边。最佳候选最差假设会越过前沿约 4.10 mm；若保持同样的回正轨迹形状，必须向货架内多留约 6.10 mm，且仍要避开同列后罐。未执行夹持或松爪。证据：`runs_96/cherry_steer_release_window.6iOpDO76/work/full_shelf_visual_readback.json`。

### 末段插值通过与向架内绕行

- 29：只在余段第 217–221 步施加至多 0.015 mm 的向外修正，原路径前缀和最终闭爪位置不变。222 步通过三组视觉假设各 444 次碰撞及中点采样，最大掌托深度约 0.338 mm，双指终点重新通过几何检查。仿真从第二次制动后实际再执行 24 步，累计第 146 步：第 143 步后的视觉侧倾变化约 -0.440°，第 146 步后约 -1.164°，超出原 0.7° 门槛，未下发第 147 步或闭爪；该次续接邻物最大位移约 0.006 mm。下一轮应在第 141–146 步的变化窗口缩短观测间隔并检查接触点，避免只继续修改已通过的静态尾段。静态双指几何来自三组分别检查，首次双指接触所需的单指位置相差约 1.05 mm，后续实测闭爪还需共用一条安全闭合路径。证据：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/wine_supported_tail_trim.drbBQDXu/work/full_shelf_visual_readback.json`。
- 96：在已通过滚起前缀的两个姿态下，各试向左或右移动最多 8 mm、再向架内 6.5 mm 的平滑绕行。4 条都因左指与同列后罐干涉而中止几何筛查；最佳向架内约 4.19 mm，共通过 45 个试验采样位姿，尚未达到补足前沿余量的目标。没有执行夹持或松爪。下一步从已通过的靠内位置重新规划滚起角度，而不是硬走剩余的平移。证据：`runs_96/cherry_steer_inboard_detour.iCk5UkZE/work/full_shelf_visual_readback.json`。

### 单步掌托观测与回位后续滚

- 29：从第 138 步开始每次只下发一步，随后复测 RGB-D；另保存仿真的掌托接触点，仅用于事后审计。第 141 到 142 步，最大冲量接触点沿层板横向移动约 0.494 mm，RGB-D 侧倾变化从约 -0.362° 增至 -0.418°。第 143 步前，新观测的名义掌托深度约 0.620 mm，超过 0.600 mm 门槛，未下发该步，未闭爪。第 138–142 步最大邻物位移约 0.004 mm。本轮未复现三步一观测时的 1.16° 侧倾，支持在突变前减速，用新观测重新对准掌托接触点。证据：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/wine_supported_single_step.ySQuTCzT/work/full_shelf_visual_readback.json`。
- 96：从已验收的向架内 4.190 mm 处接续滚起，初始姿态通过，但下一滚起采样左指将碰同列后罐；退到较早的 3.362 mm 处接续，可由距直立 16.87° 转至 14.89°，再下一步仍受同一后罐干涉。两分支分别只有 1.567/0.739 mm 松爪推演余量，未夹持或松爪。证据：`runs_96/cherry_steer_resume_roll.PrhA7qSy/work/full_shelf_visual_readback.json`。

### 掌托窗口降速与 Lit 高罐基线

- 29：只拉长观测到接触点跳变的时间窗，原 222 步余段变为 234 步，仍在 238 步预算内。窗口内最大关节速度约由 0.0563 降到 0.0284 rad/s；整段通过三组视觉假设各 468 次几何及中点检查。仿真在第二次停稳后实际再执行 39 步，累计到第 161 步。最大横向侧倾变化约 0.682°，第 162 步前 RGB-D 名义掌托深度约 0.652 mm，超过原 0.600 mm 门槛，未下发或闭爪。换算到未降速的路径进度，已越过上轮的第 142 步停止位置；下轮应在累积接触变深前改变支撑点和接近方向，不只延长时间。证据：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/wine_supported_slow_contact_window.Il7bqrpI/work/full_shelf_visual_readback.json`。
- 96：恢复工具原先查找不存在的 `LitEnergyDrinkClassic.glb`。冻结货架的 `input_config.yaml` 实际引用 `lit_energy_-_energy_drink_by_mikhail_litvin_rotated.glb`，已核对 SHA256、175 mm 高度和名义尺寸，改为显式引用该资产，场景本身未改。原 nudge/tip 向外两组在同一工位都跌出货位约 1.05/1.09 m，固定货位视觉没有生成候选。反向同幅度对照最大采样倾角约 1.21°，最终约 0.82°、位移约 0.53 mm，未形成需要扶正的在架倒伏。均未执行抓取。后续应补充可重复的在架扰动，再验证定位、回位和站稳，不能把自稳计成恢复成功。证据：`runs_96/lit_grasp_catalog_verified.dDB9oj1e/work/full_shelf_visual_readback.json`、`runs_96/lit_inboard_recovery.pAxndpP1/work/full_shelf_visual_readback.json`。

### 第三次停稳与 Lit 横向扰动

- 29：第 155 步启动第三次减速，8 步后停稳。以停稳后的 RGB-D 瓶姿和实测臂位计算新的掌托接触点，规划起点偏差约 0.352 mm。191 步余段在剩余 197 步预算内，通过新几何和双指终点检查；实际再执行 9 步，累计到第 172 步。第 173 步前，+1 mm 视觉假设测得掌托深度约 0.606 mm，超过原 0.600 mm 门槛，未下发或闭爪。最新侧倾变化约 0.417°。该轮说明先停稳再更新接触参考能穿过上一轮第 162 步的障碍；下一轮应在触及上限前预测侧向假设的余量，用短段校正而非重复长制动。证据：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/wine_supported_late_reanchor.cGY4WS69/work/full_shelf_visual_readback.json`。
- 96：Lit 单次横向扰动的最大采样倾角约 2.47°，最终自行站稳。另按罐底侧缘枢转计算匹配的初始平动和角速度，试验中第 5/10 步均定位到了指定实例，离线像素纯度 100%、可见召回约 43%/39%，但未得到已核实的完整姿态；第 20 步罐体已离层板，最终下落位移约 1.0 m。两个对照均未启动机械臂恢复。证据：`runs_96/lit_lateral_recovery.zrGejpm9/work/full_shelf_visual_readback.json`、`runs_96/lit_side_pivot_recovery.1H0so92f/work/full_shelf_visual_readback.json`。

### 提前外移对照与 Lit 斜向侧翻

- 29：在第三次停稳后，对预计掌托深度接近 0.410 mm 的位置提前外移。第 168 步向外补偿 0.040 mm，把三组几何峰值压到最高约 0.386 mm；第 169–170 步继续保持该补偿，最高约 0.415 mm。第 171 步原候选预测掌托接触约 0.621 mm，满足余量且在原速度/加速度限制内的单步补偿未找到，停止于第 170 步，未闭爪。这一对照未超过原第 172 步纪录；下一轮应在更早的观测窗口分多步建立可接续的外移量，而不是增加单步幅度。证据：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/wine_supported_predictive_reserve.plp3eZoe/work/full_shelf_visual_readback.json`。
- 96：保持 Lit 底缘枢转能量，将侧翻方向朝架内转 35°。第 5/10 步分别约 34.3°/87.2°，视觉均观察到目标候选；第 20 步目标已离开货位区，最终位移约 1.018 m。没有执行恢复动作。该对照支持对离架情况单独处理，不计为在架扶正。证据：`runs_96/lit_diagonal_pivot_recovery.EECyubFX/work/full_shelf_visual_readback.json`。

### 分步浅掌托外移与 Lit 在架倒伏

- 29：在第三次停稳后的余段第 2–27 步平滑加入最多 0.120 mm 向外修正，不改变首尾位姿。191 步整段通过三组视觉假设的碰撞、运动约束及双指终点复核。实际仿真累计执行至第 173 步，越过此前的掌托深度阻塞点；第 172/173 步的视觉侧倾变化约 0.549°/0.732°，触发原 0.7° 侧倾保护，未下发第 174 步，未闭爪。第 173 步时邻物最大位移约 0.005 mm。下一步要改变支撑方向，外移只解决了部分接触深度问题。证据：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/wine_supported_staged_relief.jP7GEWbP/work/full_shelf_visual_readback.json`。
- 96：改用项目已有的单次肩部水平冲量而不是直接设置向上速度，Lit 约 89.88° 倒伏、位移约 36.23 mm 后留在原层板。补齐局部深度和层板测距模块后，三视角深度复核选中 285 个像素，离线审计均属目标，可见召回约 78.08%，目录拟合残差约 0.254 mm。108 个新抓姿候选均未找到可用逆解，当前腕姿也未通过双指内垫检查，未执行抓取。两次依赖缺失的原日志独立保留。证据：`runs_96/lit_shoulder_bump_plan_ready.dcHtV8wB/work/full_shelf_visual_readback.json`。

### 横向掌托对照与 Lit 上方进爪

- 29：在已验证的 0.120 mm 分步外移上加入约 0.060 mm 横向分量，方向由停稳后 RGB-D 侧倾确定。191 步仍通过静态碰撞、动力学和双指终点检查，但仿真第 171/172 步的侧倾变化约 0.538°/0.742°，比仅外移对照早一步触发 0.7° 保护；未下发第 173 步，未闭爪。因此这组横向平移不能替代原分步外移，后续应单独验证接触高度和腕姿对侧倾的作用。证据：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/wine_supported_lateral_restore.2eCkwDiA/work/full_shelf_visual_readback.json`。
- 96：沿用同一 Lit 在架倒伏和 RGB-D 姿态，从上方进爪筛到 6 个可达姿态，原深夹筛查是 0。再在可达方向细查 3 组插入深度，36 个新候选有 22 个可达，但仍无通过双指内垫接触与指尖穿透检查的候选。最接近的候选约 3.046 mm 指尖穿透，大于原 3 mm 上限；未进入进路或搬运，也未闭爪。证据：`runs_96/lit_shoulder_bump_upper_entry.2VH9Rj7W/work/full_shelf_visual_readback.json`、`runs_96/lit_shoulder_bump_upper_depth.wkijziJJ/work/full_shelf_visual_readback.json`。

## 96 解包和验收

### 12 月 12 日：双机并行分工

| 主机 | 优先执行 | 交付 |
| --- | --- | --- |
| 29 | 红酒瓶：沿用已验证的分段开爪进路，解决第 174 步前掌托接触过深。之后验证实测夹持、回原货位、松爪落稳，以及回到示教待机位后的传统视觉抓取。 | 逐阶段实测、保护触发点、闭爪和撤手后的独立站稳证据。 |
| 96 | 跨物体验证：先处理 Lit 的指尖与指垫接触，再复查樱桃罐的承重滑移和可乐瓶的邻物扰动。单卡按案例顺序运行，不改 29 的红酒瓶主线。 | 每个 SKU 独立保存视觉定位、候选筛查、受力与滑移、邻物位移、释放证据。 |

- 96 的 OPERATOR UUID 已核对为 `72FEDCF8FEDCB617`，归档和盘上交接文档均通过 SHA256 校验。重新运行 `align`，36 个首排工位全部通过：同列换层底盘位移 0，同层换列升降柱高度变化 0。证据：`/work/robot/robobenchmart-dexgraspvla/recovery96_handoff.mERjjfOq/recovery29-96/runs_96/align.qVBNScVH/run.log`。
- 29：下移掌托与向外补偿的对照实跑至第 173 步，横向侧倾约 0.577°，邻物最大位移约 0.0049 mm；第 174 步前，掌托深度约 0.611 mm，超过 0.600 mm 门槛，未闭爪。证据：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/wine_supported_lower_relief.04PorFAk/work/full_shelf_visual_readback.json`。
- 96：Lit 的上方进爪、转腕与细步长夹爪扫掠对照中，最接近门槛的指尖穿透约 3.0024 mm，仍超过 3 mm，未闭爪。下一轮改变接触带或进爪几何，不调整穿透门槛。证据：`runs_96/lit_shoulder_bump_fine_jaws.USvEUXdu/work/full_shelf_visual_readback.json`。
- 两台固定同一货架、对应示教工位、底盘和升降柱初值，传统 RGB-D 定位与运动规划使用相同验收标准。分别记录开爪接近、夹持与承重、原货位放置、撤手后独立落稳。结果只写主机本地，OPERATOR 保留交接归档。

### 29 夹持和撤手证据

- 樱桃罐轻抬探测现在要求实测双指开度离开空夹限位、双指持续受力和 RGB-D 随动同时满足，才确认夹持；视觉不充分先补观测。即使深度图中的目标没动，只要有指力或开度不明确也不自动重试。实测触及空夹限位、载荷低于接触门槛和目标不随动同时满足，才走已有的避障退回及重新定位流程。6 项判断测试通过，尚未在满架闭爪实跑。29：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/grasp_feedback_readback.m0pSfs5c/test.log`。
- 红酒瓶开爪掌托撤离现在记录先前接触、层板接触、持续脱离和站稳结果。单纯分离不算站稳；站稳还需另核原货位。4 项验收测试通过。同一满架场景实跑 9 段内倾后，第 15 条撤手命令使瓶身转动 1.075°，超过 1° 门槛，现场仍接触手掌，未闭爪、未落稳。证据：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/wine_palm_release_confirmation.woRVwX2h/work/full_shelf_visual_readback.json`。
- 接近对照在低位掌托上叠加既有 0.420 mm 预测余量，第 172 步侧倾约 0.427°，邻物最大位移约 0.0021 mm。第 173 步找不到同时满足预测余量和外移上限的接续，比只降低掌托少执行一步；未下发闭爪指令。下一轮应从仍合格的停稳姿态调整接触方向，而不是继续叠加外移补偿或放宽接触上限。证据：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/wine_supported_lower_reserve.bXk9DeNV/work/full_shelf_visual_readback.json`。

### 接触点横向修正与 Lit 微量居中

- 29：旧回放在第 171–173 步间出现最高冲量接触点沿货列侧向跳移。新对照只根据停稳后的 RGB-D 与已知网格估计掌托点，在低位路线叠加峰值 0.058 mm 的短段横向修正。191 步余段每组通过 382 个几何采样及双指终点复核；实跑第 172 步侧倾 0.736°，超过 0.7° 门槛，邻物最大位移约 0.0021 mm。未下发第 173 步或闭爪，比不加横向修正的低位基线更早停。此接触方向未改善侧向稳定性，应改抓握姿态或接触区域而非继续增加横向量。37 项测试通过。证据：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/wine_supported_anchor_lock.3UCGlaYe/work/full_shelf_visual_readback.json`。
- 96：原 Lit 扰动和同一组 64 个腕姿候选中，62 个有逆解，46 个完成微小居中后的虚拟夹爪重筛，全部仍被指尖穿透或不确定接触拒绝。最接近旧上限的同姿态也实际采用了约 -0.123 mm 居中，仍未通过。未执行接近、闭爪或松爪，保留 3 mm 门槛。证据：`runs_96/lit_shoulder_bump_fine_center.zJ9tqqqx/work/full_shelf_visual_readback.json`。

### 倾斜起点：沿 RGB-D 瓶轴径向退手

- 29：回到同一约 22.2° 倾斜状态，用视觉瓶轴与腕位计算朝过道的径向，取代旧的向外且向上方向。2 mm 和 4 mm 路径分别通过三组视觉位置假设；物理运行时持续监测层板承托、掌托接触、倾角变化和邻物。
- 2 mm 对照下，瓶体转动 0.591°（旧向外向上对照 0.857°），但 45 条指令后仍与手掌接触，稳定离手子步为 0。4 mm 对照在第 22 条指令达到 1.011°，触发原 1° 保护，此时仍接触手掌和层板。两轮邻物最大位移约 0.0077 mm，未进入再定位或闭爪。6 项检查通过。下一轮不要直接加长退离，应先寻找替代承托或双指交接，再撤掌。
- 29 日志：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/wine_tipped_visual_axis_release.BmmKngsj/work/full_shelf_visual_readback.json`（2 mm），`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/wine_tipped_visual_axis_exact4.Z6bNhTYx/work/full_shelf_visual_readback.json`（4 mm）。`wine_tipped_visual_axis_4mm.afN5YrEh` 启动参数漏传，实际为 2 mm 重复，不计作 4 mm 对照。

### 29 樱桃罐：层板承重滚动前的夹持实测

- 原货架、原扰动、原工位，复现 170 条接近和 54 条闭爪指令，平衡后双指实测约 0.55/0.73 N，腕部深度确认了同一目标，邻物最大位移约 0.874 mm，小于 1.5 mm 门槛。滚动只预设首个约 0.99° 位姿，在实测夹距上离线筛纯滚动与左右各 6 mm 横移前缀，三者在共同起点都未通过双侧指垫接触几何，因而不下发滚动、不抬离层板、不松爪。证据：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/cherry_supported_roll_prefix.erp4YHWN/work/full_shelf_visual_readback.json`。
- 闭爪后全图重识别受遮挡，色块不足以唯一定位。改用闭爪前后同步 RGB-D 连续跟踪，实跑 80 个内点，三路相机均有表面匹配，残差 P90 为 1.184 mm；拟合罐体原点更新 0.324 mm、轴向变动 0.396°。更新后同样在实测起始夹距拒绝，未执行滚动。19 项测试通过。下一步对照仿真实际接触点与模型在实测夹距下的两片指垫区域，区分点位偏差、指尖触碰与接触模型误差，不用放宽门槛替代定位。证据：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/cherry_supported_roll_tracked.5vJeMhOA/work/full_shelf_visual_readback.json`。

- 29 完成闭爪接触核验：仿真实测左右指接触在同一掌部坐标系的轴向 22.23 / 21.49 mm，均在内指垫有效窗内；规划掌坐标系与实测掌坐标系相差不足 0.001 mm、0.001°。相同实测夹距下，RGB-D 跟踪位姿在几何模型里只接左指；在离线反事实中，仅替换为仿真实测平移就恢复双侧内指垫接触，不需要替换角度。测得位置差主要沿罐轴，货架坐标差约 `[1.161, 0.256, 0.527]` mm。真值只用于解释误差，未用于规划或下发动作。本轮无滚动、无松爪，20 项测试通过。证据：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/cherry_closed_patch_audit.D1Naf5P8/work/full_shelf_visual_readback.json`。
- 同一批闭爪前后 RGB-D 的罐端内部深度覆盖不足。用边缘剖面试扫 ±3 mm，右头相机有效边缘仅 9 点、最优约 -2.75 mm；腕部最优约 -0.25 至 0.00 mm，无法共同支持稳定的毫米级轴向修正。未采纳两者或仿真真值作为控制补偿。下一轮优先在闭爪前增加可见罐端的观测；取像动作仍要通过固定工位、关节限制和满架避障。

### 29 樱桃罐：静置后双端取像

- 原场景逐条复核：静置时另一列运动饮料瓶位移约 0.874 mm，目标位置和罐轴不变。重新观测后，两个开爪取像往返各 75 条指令，未检测到新增位移或手臂碰撞，保留原 0.5 mm 取像门槛与 1.5 mm 累计保护。两个端面都保存下来；通用 CAD 拟合仍无法从混杂点云判断底端。记录：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/cherry_end_view_after_quiet.KcaoWERT/work/full_shelf_visual_readback.json`。
- 双端方案保留扰动后已跟踪的有符号罐轴，只从两个独立腕部深度端面估计轴向位置。两次回位检查都在两路固定相机上匹配 37 和 25 个原目标像素，匹配射线未测到位移。端面分别有 43 和 17 个平面内点，支持 +0.844 和 +1.399 mm，合成 **+1.122 mm**，未使用仿真真值。19 个离线候选中，7 个通过双指指垫和开爪进路；旧离板搬运均通过首抬几何但在后续逆解失败，未执行闭爪或搬运。后续应将这 7 个候选接到层板承重滚动的足迹和指垫筛查。5 项测试通过。记录：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/cherry_paired_end_fixed_return.82aVEDlD/work/full_shelf_visual_readback.json`。

### 29 樱桃罐：双端法线修正后的承重起滚

- 只用轴向平移时，7 条进路都可求共同虚拟夹距，但滚动起点预测与邻列葡萄汽水罐重叠约 0.521 mm，未放行。记录：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/cherry_paired_supported_roll.VLCTjyvB/work/full_shelf_visual_readback.json`。
- 用两路独立腕部端面平面复核，法线相差 0.517°、P90 残差各约 0.263 mm；相对原视觉拟合修正约 +1.079 mm 轴向位置、1.782° 罐轴，未输入仿真真值。仅改轴时固定相机在原抓握带不足 12 点；再融合两张端面腕图中的有色罐身点，保留 302 个去重表面点，+16 mm 抓握带有 102 点。
- 修正后 **7 条**开爪进路、共同夹距和层板承重首段同时通过，首段最小层板余量约 **8.02 mm**。另对两条候选延伸：向外退让 6 mm 可算 79 个关节位姿、到距直立 36.99°，下一步无连续逆解；9 mm 退让在层板余量 1.785 mm 时被 2 mm 门槛挡住。松爪区间未达到，未发出闭爪、滚动或松爪指令。11 项测试通过。下一步将同回合双端测姿接到实际闭爪和短段承重回放，不把几何通过当作实际扶正。记录：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/cherry_end_planes_fused_body.uia1hohd/work/full_shelf_visual_readback.json`。

### 29 樱桃罐：双端定位接入实际闭爪

- 同一回合完成双端测姿、开爪进路复核、实际接近 161 条和闭爪 54 条，双指接触持续满足夹持判据。左/右指末端载荷 0.810/0.617 N，实测单侧夹距 32.758/32.637 mm。闭爪视觉跟踪 57 个内点，P90 残差 1.277 mm；罐体模型更新 0.158 mm、0.144°。固定底盘累计位移约 0.002 mm。记录：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/cherry_live_end_supported_roll.mLk5FZ3H/work/full_shelf_visual_readback.json`。
- 闭爪后罐轴距直立 90.073°；最初约 1° 的支撑步跨过最低点换端，超过原 0.5 mm 支撑修正上限。改为仅生成实际首段，在近水平时按 0.2° 细分，并以平滑起停及采样中点复核，原支撑、碰撞和动力学保护保持。闭爪视觉归档可生成约 0.999° 的支撑首段。14 项测试通过。
- 细分版再次实测夹住，但三条首段在第零步均未验证双侧内指垫接触，未下发滚动、离板或松爪。该候选离线共同单侧夹距约 32.586 mm，实际两指比它分别多约 0.172/0.051 mm。下一步用实测夹距及同帧视觉核查接触几何的敏感度，再判断是否另换抓姿；不把理想夹距直接当成实际，也不为通过检查提高夹力。记录：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/cherry_live_end_support_switch.vCuhkSb1/work/full_shelf_visual_readback.json`。

### 双机首轮分工复核

- **29：负责动作实测**。继续红酒瓶扶正、撤手后独立落稳和返回示教位后重新定位；樱桃罐作为夹持与起滚保护的实测对照。本轮实跑樱桃罐接近 161 条、闭爪 54 条，两侧物理接触都落在内指垫。原 RGB-D 几何仅检出一侧；换离线共同夹距或将两指各虚拟收紧 0.30 mm，都不能覆盖名义位置及 ±1 mm 三组假设。全仿真真值位姿的离线几何也只检出一侧，不能仅归因于夹距或视觉平移。下一步核对接触几何与物理求解器的接触模型，再筛更稳健的抓姿。未滚动或松爪，14 项测试通过。证据：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/cherry_live_end_jaw_compare.cgXbumqj/work/full_shelf_visual_readback.json`。
- **96：负责跨物体验证**。优先 Lit，随后验证可乐瓶在扰动后的定位、夹持与邻物影响；不重复 29 的樱桃罐闭爪对照。本轮固定同一 108 件满架、示教工位和 Lit 扰动，把轴向夹持带由 -6/-13 mm 换到 +6/+13 mm，64 个候选均无合格逆解，未执行恢复动作。回到有 62 个可达候选的原侧，下一步排查指尖先碰罐身，沿用 3 mm 门槛。3 项测试通过。证据：`runs_96/lit_shoulder_bump_opposite_axial_band.tQiYwlKc/work/full_shelf_visual_readback.json`。
- 两台各用本机工作目录及 GPU 锁，以相同碰撞与落稳标准记录结果。96 的 OPERATOR 卷身份和交接归档、随包文档 SHA256 已再次核验；新结果不写回交接盘。

### 29 樱桃罐：同帧物理与规划接触对照

- 同一接近路线和 54 条闭爪指令复现稳定双侧内指垫接触，PhysX 左/右接触点分离量约 -0.011/-0.009 mm，末步载荷约 0.810/0.617 N。规划与实测指节坐标差低于 0.001 mm；均在仿真实测罐姿，仅用于解释误差。规划 FCL 对左指报重叠、右指报约 0.072 mm 间距；换上 PhysX 夹指凸包及罐体凸包，FCL 仍报右指约 0.083 mm 间距。说明单独换规划夹指网格或纠正连杆坐标，均不能让该闭爪帧满足严格双垫条件。未上调夹力、未起滚、未松爪。15 项测试通过。证据：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/cherry_live_end_contact_models.7U1egeEp/work/full_shelf_visual_readback.json`。
- 同组已通过原先静态筛查的备用姿态 -64°、插入半径比例 0.50（索引 13），三组视觉假设下最远端触点约 17.22 mm，距有效指垫前缘约 8.78 mm；原实测姿态对此预估约 7.22 mm。下一轮优先用内垫余量更大的姿态做同扰动对照，保持三组姿态与碰撞复核，不把 PhysX 载荷直接当成扫掠安全通过。

### 29 樱桃罐：指垫内侧姿态实测

- 在三组视觉假设和承重首段均通过的候选中，按左右指垫最小边缘余量排序，选中 -64°、插入半径比例 0.50（索引 13，余量 8.785 mm）。原虚拟首段层板余量约 8.026 mm，峰值速度/加速度 0.00624 rad/s、0.0237 rad/s²。物理回放执行 179 条开爪接近和 54 条闭爪；末 8 条左右力均值 0.770/0.460 N，右指持续低于原 0.50 N 夹持门槛，也低于微调入口 0.47 N。未触发微调、未确认夹持、未起滚或松爪。邻物位移峰值约 0.373 mm，底盘位移约 0.002 mm。16 项测试通过。证据：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/cherry_live_end_pad_interior.o46D5q64/work/full_shelf_visual_readback.json`。
- 闭爪前后 RGB-D 只读复算：-64° 有 54 个内点，中心位移 0.231 mm、转角 0.396°、P90 残差 1.525 mm，略高于原 1.50 mm 门槛；-57° 同法为 57 点、0.090 mm、0.163°、1.277 mm。未看到明显侧滑，但指垫内侧余量不能替代夹持与视觉质量。后续以实测夹持更稳定的 -57° 为基线，用近腕深度约束闭爪前横向对中；保留全部夹持、视觉和扫掠门槛。

### 29 樱桃罐：闭爪前腕部横向对中

- 只用已有腕部 RGB-D、标定、彩色目标历史和目录网格。按半像素中心回投，分别拟合罐身两侧的签名径向残差；各视点单独拟合常量偏差，不把整体深度/CAD 偏差当横移。少于 3 个近腕视点、视点最近相距不足 20 mm、罐身两侧支撑不足或方向/幅度不一致时，不提出动作。对 −57° 的 3 个接近帧，结果为 −0.402 / −0.584 / −0.298 mm，最近视点相隔 55.7 mm，保守建议沿最终腕部相机 X 轴 −0.149 mm。−64° 同口径建议 −0.150 mm。人工给视觉初值加 ±0.6 mm，残差变化约 ∓0.60 mm，方向正确。远端取像单独保存，其中一侧端面给出接近零的偏差，不与接近视点混算。
- 5 项测试通过。当前只产出对中建议，没有执行移动、闭爪或起滚，也未改变旧门槛。接入实时试验前，应验证腕部相机 X 与夹爪开合轴一致，对开爪修正段在 3 组初值下做全段/中点避障，修正后重新观测目标并检查闭爪。证据：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/cherry_wrist_centering_cpu.eZmLoFPK/centering_report.json`。

### 29 樱桃罐：开爪对中实测

- −57° 同一扰动回合执行 161 条接近指令，三个腕图建议沿腕相机 X 轴 −0.1488 mm。实测开合轴和相机 X 点积约 0.9999998；三组姿态各通过 24 个开爪碰撞样本（含中点）。执行 12 条移动、12 条静置指令，实测 −0.1478 mm，三维误差约 0.0016 mm，邻物最大位移约 0.522 mm。移动后目标复核有 75 个内点，P90 残差 0.878 mm、拟合中心差 0.184 mm、轴变化 0.430°，均在原核验门槛内。22 项测试通过。
- 对中后的实测末端位姿在三组闭爪扫掠中被指尖穿透或不确定接触检查拦下；实际闭爪 0 条，未滚动或松爪。现有记录未区分超 3 mm 与接触不可判定。下一步提取每组假设首次拒绝的指侧、位置和深度，用 0.15 mm 细步长在下发对中之前复核终点闭爪，并在实测末端再次核验；保留 3 mm 和原夹持力门槛。证据：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/cherry_live_end_open_center.5MA6okYN/work/full_shelf_visual_readback.json`。

### 29 樱桃罐：闭爪细扫与实际夹持

- 将 0.15 mm 虚拟夹爪细扫提前到开爪对中之前，修正结束后按实测末端再算。−0.149 mm 全量在两次检查的三组位置假设中均通过；实测后每组分别检查 88/95/93 个夹距，最大虚拟穿透 0.365/2.409/1.765 mm，低于原 3 mm 门槛。无需执行半量候选。实测开爪横移仍约 −0.148 mm，目标重新观测通过。
- 实际闭爪 55 条，最后 8 条均通过夹持，两侧仿真触点都在内指垫。左/右平均载荷约 0.776/0.657 N，未对中基线约 0.810/0.618 N。闭爪终点指令维持 31.947 mm，视觉跟踪 58 内点、P90 约 0.668 mm，基线为 1.277 mm。三个起滚候选仍在第零步被双侧几何接触检查挡住，未执行起滚或松爪。以实测罐姿离线比较，FCL 右指约有 0.083 mm 间距；用 RGB-D 估计姿态，夹距只在离线各虚拟缩小 0.30 mm 时，首次让三组横向假设同时报双侧内垫。没有把这一虚拟夹距作为控制指令。下一步区分实测承载与几何间隙：保留实测关节上的避障和层板支撑约束，单独核查既有内垫接触能否跨完整起滚扫掠保持，再进入物理验证。24 项测试通过。证据：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/cherry_live_end_open_center_fine_pad.nnWGEgzM/work/full_shelf_visual_readback.json`。

### 29 樱桃罐：承重起滚首次执行，罐体未随动

- 使用实测夹距做原避障、层板和关节检查，另用每指最多 0.30 mm 的虚拟余量验证内垫；虚拟值只进 FCL，不改变实际 31.947 mm 夹爪指令。三组姿态共通过 483 个起滚样本，最小预测支撑余量 6.60 mm。实际执行 80 条起滚指令、400 仿真子步，双指与层板接触持续，左/右力范围 0.616–0.781 / 0.641–0.854 N；邻物峰值约 0.522 mm。未松爪。
- 腕部实测沿计划轴转 1.000°，罐体却只向直立变化约 0.015°。罐体相对掌部滑移 0.951 mm，其中约 0.935 mm 沿掌部深度轴；RGB-D 拟合 P90 为 2.297 mm，也没通过 1.50 mm 跟踪门槛。已区分手臂执行和物体传动，不能将这一回合算起滚通过。下一步试能形成回正力矩的接触方向，先检查腕与罐的同步响应；不直接延长原滚动，也不加夹力。26 项测试通过，证据：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/cherry_live_end_contact_witness.fMXdvdOL/work/full_shelf_visual_readback.json`。
- 同一视觉罐姿的离线足迹：向原货列横移 6 mm、临近直立时分段向架内移 3 mm 的几何候选，层板最小余量约 4.50 mm，直立中心距原货位约 `[6.04, -0.08]` mm。这还没有验证机械臂逆解、邻罐干涉或松爪稳定，不用于下发动作。

### 29 樱桃罐：竖直夹指对照与前沿干涉

- 固定原 108 件满架、示教工位、视觉姿态和轴向 +16 mm 抓持带。−51°、−45° 各三种插入深度，6 个候选均在逆解阶段记录右指与货架碰撞，未执行候选接近、闭爪或起滚。27 项测试通过。证据：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/cherry_live_end_support_jaw_tilt.kWtjaw0V/work/full_shelf_visual_readback.json`。
- 用腕姿、原右指 STL 和货架网格直接复算，接触集中在名义层板面下面、向过道突出的前沿构件。把单侧开爪关节由 45.52 mm 分别收至 42、40、38 mm，−51° / −45° 仍碰；−57° 在插入比例 0.50 和原开口下有约 2.15 mm 静态网格净空。没有为改姿关闭碰撞检查。原起滚末 8 条指令的竖直合力估计平均约 0.113 N；按 3.62 N 重量、115 mm 罐身长与当前抓点的端缘支点估算，抬起一端约需 2.83 N，此估算未计入指垫力偶和动态。下一步保留 −57° 的可达开爪和闭爪路径，分离腕部转动与纯上向承托，验证能否在不让右指进入前沿、不增紧夹爪的条件下产生可观测的端部抬升。只在原扫掠、夹持和层板支撑均通过时试小段，不执行松爪。

### 29 樱桃罐：固定腕朝向的上托对照

- 两轮都复现 −57° 对中和稳定夹持：接近 161 条、闭爪 55 条，最后 8 条均通过，左/右均值 0.776/0.657 N，夹爪终点仍为 31.947 mm。首版矩形包络在零位就检查已转动的未来罐姿，因此两档都在第 5 个几何组合前停止，未下发上托。证据：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/cherry_live_end_support_rise.vYSRxHOQ/work/full_shelf_visual_readback.json`。
- 同步版按腕部当时的上移量限制罐体可能抬起的幅度，同时保留罐体不动、层板接触和横向 ±1 mm。0.60/0.30 mm 两档分别通过 31/37 组几何检查，随后在模拟上移约 0.019/0.015 mm 时，−1 mm 假设下失去双侧内垫判定。该失败发生在规划检查中，不是物理滑移，也不是邻物碰撞；上托、转腕、松爪均为 0 条指令。28 项测试通过。与此前纯转腕实测打滑合看，不应再缩短同一纯上托轨迹试错；下一步筛能保持下侧指垫接触的横向与上托组合，或另建侧向承托，而不是增加夹力。证据：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/cherry_live_end_support_rise_sync.8eTwUgzV/work/full_shelf_visual_readback.json`。

### 29 樱桃罐：斜托对照和近腕端面证据

- 固定 −57° 抓姿、原三组横向误差和 31.947 mm 夹爪指令。在 0.60/0.30 mm 两档上升量各筛三个横向分量（按实测开合轴求切向及两侧偏置），同时检查罐体静止、半程与全程平移。6 个候选均只在 −1 mm 假设下失去双侧内垫验证：0.60 mm 档约在模拟上升 0.019 mm，0.30 mm 档约在 0.015 mm，接近纯上托的拒绝点。实际复现 55 条闭爪、末 8 条均通过，未下发斜托、转腕或松爪。29 项测试通过。证据：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/cherry_live_end_coupled_support.9DZA9krJ/work/full_shelf_visual_readback.json`。
- 对归档三路 RGB-D 单独拟合罐端。闭爪前后，腕部可见同一正端面，内点 117/119，P90 平面残差 0.258/0.256 mm；两路固定头部视角未通过独立端面门槛。闭爪帧下，原视觉位置的轴向截距差约 +0.142 mm，强加货架 X 向 −1/+1 mm 后分别为 +1.136/−0.853 mm。这是可用于区分假设的新观测，尚未把相机标定与端面网格的误差纳入允许区间，因此没有据此缩小避障或接触门槛。下一步用近腕端面复核原双端定向，为这个罐体单独校准轴向误差范围；未经验证时保留 ±1 mm。

### 29 樱桃罐：固定货架深度校验与轴向候选区间

- 同一近腕帧使用已知货架前沿与层板网格作绝对深度参照；闭爪后斜托归档两区域分别匹配 85/141 条未遮挡射线，深度差 95 分位为 0.968/0.961 mm。使用同一 94 个罐端像素，将真实目录端面逐射线投影，在货架 X 向 ±1 mm 网格和罐轴 ±0.6° 扰动中按毫米量化区间评分，而非按零浮点残差排序。斜托归档的闭爪前/后兼容范围分别为 `[-0.25, +0.35]` / `[-0.25, +0.25]` mm，另一份闭爪归档为 `[-0.15, +0.35]` mm。两份闭爪归档中 −1 mm 对照均不兼容，仿真实测轴向差约 +0.028/+0.122 mm 均落在各自结果内；真值只作事后核对。较远的正端取像只有 14 个内端面点，未给区间。3 项单元测试通过。证据：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/cherry_end_depth_calibration.5o9HrjUN/depth_intervals.json`。
- 上述是同一罐体场景下的离线证据，不是已经接入的轨迹门槛。下次只在本回合固定货架、近腕端面和闭爪跟踪均通过时，将观测得到的货架 X 区间送入几何复核；无法区分时保留原 ±1 mm。射线证据只约束 X，不替代夹持、碰撞或层板支撑验证。本轮没有下发动作。

### 承重和跨物体验证分工

- **29，樱桃罐承重及扶正**：闭爪前后各用 94 个实时腕部深度像素，得到合并并放宽后的横向误差区间 `[-0.40, +0.50]` mm。55 条闭爪命令后，末 8 次持续双指夹持，左右平均力 0.776/0.657 N。6 条承托候选均在横向 −0.40 mm 且罐体随层板支点运动的假设下，约 0.083–0.085 mm 腕部上升处失去双侧指垫支持；没有执行上升或松爪。34 项相关测试通过。下一步用实测夹持状态筛查能维持两指接触的腕部运动方向，不再仅缩小定位误差假设。证据：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/cherry_live_end_depth_guard_rise.nHKo8Skc/work/full_shelf_visual_readback.json`。
- **96，Lit 后接可乐瓶**：已核对 OPERATOR 挂载 UUID `72FEDCF8FEDCB617`，检查时 GPU 无计算进程。复查 Lit 的细扫、居中和另一轴向夹持带三组归档，均未放行抓姿且未发机械臂或闭爪命令。居中组有可达姿态，但存在首次接触发生在指尖的记录。下一步优先筛选能让内侧指垫先接触的进爪几何，再按相同标准独立复验可乐瓶的邻物位移和退架。不重复 29 的樱桃罐闭爪试验。
- 双机统一使用同一满架资产与各自 36 工位标定，从对应示教机械臂初始位姿启动，固定底盘与升降柱。分开登记定位、夹持、邻物位移、回到货位和松爪后站稳；两台都只写各自本机实验目录。

### 29：原抓位小幅转腕对照

- 冻结满架 108 件、36 个已核验首排工位。樱桃罐使用对应示教初始位姿，底盘最大平移约 0.0015 mm。重新闭爪 55 步，末 8 步均通过双指夹持，平均力 0.776/0.657 N。闭爪深度延用实测区间 `[-0.40, +0.50]` mm。
- 在 0.30 mm 试抬中，比较 0.15° 和 0.25° 的沿扶正方向转腕，各用三个横向修正。六组各在 635 个已通过的几何假设检查后，均于第 12 个扫掠采样、约 0.083 mm 上升处只剩右指垫接触；触发条件是横向 −0.40 mm、罐体随层板支点转动并完全随水平位移。未执行试抬、转腕或松爪，35 项相关测试通过。水平修正在该随动假设下同时作用于腕部和罐体，不能单独补足相对接触余量；下一轮应先改变闭爪时左指垫相对罐体的位置或支撑受力方向。证据：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/cherry_live_end_depth_wrist_follow.WD7VFtsV/work/full_shelf_visual_readback.json`。
- 29 的满架归档复核覆盖 125 份报告中的红酒瓶、樱桃罐、可乐和 Lit 检查，未找到同时通过指定货位和独立站稳的正式恢复记录。现阶段目标位姿取自 RGB-D；动态邻物避障仍使用仿真场景碰撞几何。严格视觉闭环验收应以深度更新邻物障碍，同时保留仿真碰撞作为独立安全保护和事后审计。

### 29：另一侧抓持和后排遮挡核验

- 保持同一示教初始位姿、腕姿族和承托门槛。基于双侧腕部深度把抓持带由罐身轴向 +16 mm 改为 -16 mm（对应深度支持 102/172 点）。4 个候选通过开爪及初始承托几何；选中路径实测闭爪 55 次，末八次持续双指夹持，左右平均力 0.768/0.664 N，记录中邻物最大位移约 0.459 mm。闭爪跟踪 101 个内点、P90 0.653 mm。
- 同步取像前后，近腕罐端内部都只剩 42 个有效像素，低于 60；右头相机额外看到同一端 4 点，左头相机只看到另一端 3 点。不能依赖当前三路画面解开这处遮挡，未放行试抬或松爪。下一轮优先在正向抓持侧选用已通过开爪检查、左指触点更靠内的 -60° 候选，或在当前侧调整视角后重新取得绝对轴向约束；不降低像素门槛。36 项相关测试通过。证据：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/cherry_opposite_support_band.0hB6BFxz/work/full_shelf_visual_readback.json`。
- 另用原 +16 mm 抓持录像做同列后排 RGB-D 复核。进爪前的第二排在定点头部双路和腕部有 45/44/26 个径向壳层匹配点，最佳腕部取像单路 206 点；闭爪后变成 45/1/0，新近取像与闭爪间只在头部一路匹配到 16 个连续内点。第三排在腕部侧视可达 70 点，但同一时刻缺第二路；闭爪后每路均少于 24。该检查用于选择进爪前取像时机，不作为独立的放行凭证。证据：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/cherry_same_lane_depth.eahynzr7/neighbor_visibility.json`。

### 29：更靠内的左指接触和后排层板约束

- 原 +16 mm 抓持带，使用已通过开爪及承托前缀筛查的 -60° 候选，终点闭爪指令冻结为原 -57° 的 31.947 mm。虚拟左指触点深度约 17.084–17.089 mm，原候选为 18.681–18.782 mm。实测末 8 步持续双指夹持，左右平均力 0.855/0.575 N，原姿态 0.776/0.657 N。最大邻物位移约 0.458 mm。
- 闭爪跟踪有 54 内点，头部两路及腕部匹配 11/5/44 点，P90 误差 1.833 mm 超过 1.5 mm。分别用记录的开爪姿态和闭爪估计做离线罐端像素计数，得到 92/88 点，本次不是罐端像素不足。未执行试抬或松爪。下一步保留同步闭爪中间帧，用连续跟踪、首尾端面与独立视角核对终点，不放宽原误差门槛。37 项相关测试通过。证据：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/cherry_inner_left_pad_angle60.dQbENu6r/work/full_shelf_visual_readback.json`。
- 新增后排圆罐的层板约束拟合，只把标定层板用作在架直立的先验；RGB-D 决定横向位置与倾角。第 2 排静止参考的无约束结果在三路视角之间高度差约 17.74 mm；加约束后横向变化不超过 0.145 mm，保留了低残差拟合。第 3 排两侧腕部回放分别 70/53 点，轴向支撑约束拟合的 P90 约 0.438/0.210 mm；闭爪后缺足够视角。层板高度不是相机独立测得的结果，新拟合用于准备视觉障碍，不做运动放行。2 项单元测试通过。证据：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/cherry_neighbor_deck_vision.lorasank/deck_constrained_neighbor.json`。

### 29：多帧闭爪跟踪与保守障碍范围

- -60° 同一轨迹和夹力设置，闭爪第 9/18/27/36/45 步同步保存两路头部和腕部 RGB-D。首尾直配仍是 1.833 mm P90；六段短配准各保留 70–77 内点，最差 P90 1.398 mm。第 27、36 步直达终点的复核误差分别约 0.029/0.040 mm、0.058°/0.024°。但链式首尾中心变化 0.764 mm，超过 0.50 mm，未执行试抬或松爪。双指稳定夹持复现，末段左右力均值仍为 0.855/0.575 N。38 项相关测试通过。证据：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/cherry_angle60_closure_sequence.sMtwThFq/work/full_shelf_visual_readback.json`。
- 离线在同一 87 个腕部罐端像素重投影，同帧货架前沿与层板深度均通过静态校准。直接首尾估计与链式终点（包括两个锚点）均不满足深度量化区间。两估计间 11 点插值只有 0.1–0.6 系数兼容，中心相对开爪偏移约 0.344–0.476 mm：有值得继续复核的姿态区间，但不能单靠腕部罐端得到唯一三维解。下一轮须联合端面绝对深度和其他视角的刚体表面约束，不摘取一个能过门槛的插值直接执行。
- 同列第 2 排进爪前的三组取像均有至少两路独立支持，中心最大分歧 0.385 mm。将经层板约束的多视角拟合与名义占用求并集，再留 4 mm 余量，最大外扩约 6.43 mm。第 3 排以及闭爪后第 2 排视角不足，保留原边界并标记未核实，不批准新的自由空间。3 项相关测试通过，尚未接入运动执行。证据：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/cherry_visual_stock_union.6v03orlC/stock_occupied_union.json`。

### 29：头部与腕部联合位姿证据

- 新增 CPU 诊断：用固定头部相机前后对应点拟合小范围刚体位姿，再用同帧货架校准过的腕部罐端量化深度交叉验证。保留所有兼容假设，包含超出位移门槛、触及搜索边界的假设；诊断不批准运动。-60° 与 -57° 两份归档各有 16 个固定头部对应点和 89/94 个腕部罐端像素，两次均从 495 个候选中保留 99 个，位移区间上限分别约 0.608 和 0.579 mm。2 项单元测试通过。证据：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/cherry_closed_joint_depth.DJ8xQUaQ/`。
- 直接比较罐身 CAD 深度有系统偏差，在 -60° 对照中头部表面射线的中位残差约 -1 mm；改用固定头部相机同像素的闭爪前后深度差，不用绝对罐身深度替代端面定位。左右头部保留的共视像素分别为 26/8（-60°）、26/7（-57°）。离线对照用两视角各 P90 不超过 1 mm，兼容候选降至 42/48，但仍有 7/8 个超原 0.50 mm 位移门槛，最大 0.562/0.529 mm。两次仍不能放行；本轮未运行机械臂。证据：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/cherry_closed_differential_depth.Skhj1s5O/`。
- 优先补足闭爪后能看见不同侧面或罐缘的独立观测，而不是提高试抬门槛或只保留离原位最近的解。邻物仍按独立保守占用范围记录，不借这次姿态拟合缩减障碍。

### 29：开爪与持物的配对云台取像

- 同一 -60° 抓姿，基于视觉先验及八组平移边界检查两条云台路径。各在开爪和持物状态采集 `[-0.27, 0.22]`、`[+0.27, 0.22]` rad 的双头 RGB-D，再返回原位。共 464 条仅云台变化的控制命令，机械臂和夹爪分别保持当前指令；持物阶段连续通过双指检查，罐体相对该扫描起点最大约 0.0029 mm 平移、0.0012° 旋转，机械臂关节漂移约 0.0000045 rad。底盘最大平移约 0.0015 mm。40 项测试通过，未试抬或松爪。证据：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/cherry_angle60_paired_head_views.7A1uHmpq/work/full_shelf_visual_readback.json`。
- 新增按开、闭爪各自相机外参重投影并取差。第一组头部相机相对原视角平移约 323/313 mm，第二组约 27/24 mm；同一视角前后重复定位误差约 0.002–0.003 mm。原视角保留 41 个解释，其中 6 个超 0.50 mm；加入第一组后保留 39 个，仍超限 6 个；诊断上再加入第二组左相机得 19 个，超限 3 个，最远仍约 0.562 mm。第二组右相机有 8 个共视像素，但几何投影仅命中 7 条，标为覆盖不足，不当成位姿矛盾或成功，也不从正式检查中丢弃弱视角来放行。3 项 CPU 验证通过。优先在开爪前筛选能看到更多独立表面、且对剩余超限位姿具有区分力的云台角度。证据：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/cherry_paired_head_depth.AcH3wVjY/paired_head_depth.json`。

### 29：按剩余位姿差异主动选取云台视角

- 在同一固定站位和 -60° 腕姿上，预筛八个云台角度。以可见罐身、共视射线及三个剩余位姿中最难区分的一项光学深度差排序，选中 `[-0.12, 0.12]` 与 `[-0.38, 0.27]` rad。估计 P90 区分力分别约 0.550/0.523 mm。闭爪前后两组都实际采集成功；持物扫描中罐体最大平移约 0.0030 mm、旋转约 0.0010°，双指夹持保持；底盘最大平移约 0.0015 mm。42 项测试通过，未试抬或松爪。预测使用仿真碰撞场覆盖，实拍复核仍使用 RGB-D；不能把预测覆盖算成实拍覆盖。证据：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/cherry_angle60_ranked_head_views.tYujVDRc/work/full_shelf_visual_readback.json`。
- 原角度实拍保留 43 个候选、6 个超 0.50 mm。加入新角度的可核验实拍约束后保留 29 个、3 个超限，最大 0.562 mm；第二组右相机只见到 7 个共视像素，保留覆盖不足的结论。上一轮 RGB 像素重投影的门槛内外 P90 区间也重叠，不能独立区分。3 项 CPU 复核测试通过。证据：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/cherry_paired_head_depth.fNjwK3Em/paired_head_depth.json`。
- 暂不重复小幅调整同类云台角度。下一步独立检查罐体仍由货架承重时的低速滚正或推正路径，规划覆盖所有仍兼容的姿态，保留邻物、接触和独立站稳检查；现有试抬门槛不改。

### 29：全位姿假设的层板承重滚正与回位

- 在同版满架和示教初始站位重新取像。保留校验过的 101 个联合深度兼容位姿，包括超限者，再加入 13 个基准与边界假设；每个扫掠位姿以同一个刚体动作变换验证全部假设。无前撤的两条罐体路线通过了至距直立 4.498° 的几何检查；其中横移 -6 mm 的路线通过 185 个完整层板与障碍检查位姿，下一步某假设的前沿余量仅 1.867 mm，低于 2 mm。单独前撤会遇邻列葡萄汽水罐，部分较深前撤也会先失去层板余量。两条候选的机械臂前缀均在起始边界姿态上缺双指内垫接触，未执行闭爪、滚正或松爪。40 项测试通过。证据：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/cherry_full_family_deck_workspace.NIaVkx86/work/full_shelf_visual_readback.json`。
- 从扰动前 `upright.npz` 的两路头部 RGB-D 复算原位，47/56 个支持点，留出 P90 约 0.24/0.23 mm；拟合的原位比名义货位偏横向 -0.179 mm、前后 -0.531 mm。数据校准记载的 ±2 mm 是横向采集扰动，不是三维验收盒。无末段修正时，最好对准的规划路线终点仍偏横向 6.220 mm、朝外 2.782 mm。证据：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/cherry_upright_home_reference.s7VJ4Zer/upright_home_and_terminal_error.json`。
- 在距直立 25° 后缓慢向架内补约 2.782 mm，并向原货位横向补约 6.220 mm。51 个末段样本、114 个假设的层板承重几何检查均通过，最小边缘余量约 4.105 mm。它尚未验证这段的邻物间隙、机械臂可达、起始指垫或释放后站稳。下一步先用相同完整位姿家族验证近直立回架时的邻物和新初始接触，不能直接执行这个几何位姿序列。证据：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/cherry_terminal_inboard_support.MGFxsTW5/terminal_support.json`。

### 29：原货位与同列第二排的净空

- 用原直立位置的 RGB-D 拟合与三组同列第二排观测做平面复算：名义两罐投影仅剩 0.31–0.49 mm 净空；按已记录的保守占用范围则重合 4.17–4.32 mm。向外偏 6 mm 的投影才留出约 1.68–1.83 mm，但当前标定没有授权这一回位偏移。这是用于区分名义摆放与可核验净空的几何诊断，不是实测碰撞，也未修改成功标准。证据：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/cherry_home_neighbor_clearance.teuEoe7j/nominal_home_vs_rear_keepout.json`。
- 把末段回位与全部 114 组位姿假设的罐体、闭爪及机械臂几何检查接入同一只读运动筛查。42 项测试通过；实际重新完成取像，但筛查在 960 秒运行上限退出，没有最终 JSON，不能从当前日志定位哪一项筛查未结束。未执行候选闭爪、滚正或松爪。下轮应分别保存罐体净空、闭爪和臂路结果，使用同一观察和门槛，不重复无阶段记录的长任务。日志：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/cherry_full_family_home_corridor.2QYztDPX/motion.log`。

### 29：第二层第 9 列樱桃罐的回位路线定位

- 只筛罐体几何，分路线落盘。满架 108 件，示教初始关节与升降柱位置匹配，底盘最大平移约 0.00135 mm。只补前后方向的一条路线，194 个位姿各通过 114 组假设，最小层板余量 4.105 mm，罐体几何达到直立；末态仍偏横向 6.220 mm。两条在滚正途中向原位横移的路线在约 5.5° 被同列第 2 排拦住，首次拒绝的几何重叠约 4.36/3.93 mm。43 项测试通过。报告：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/cherry_home_payload_only.4N9Joid0/work/full_shelf_visual_readback.json`。
- 将横移延后到完全直立，先单独检查目标原位：静态原位通过全部 114 组，最小层板余量 29.816 mm。沿原路线 194 个样本滚正后，第一步横移即在边界假设 8 下与同列第 2 排产生约 0.0041 mm 的规划重叠，保持原检查门槛拒绝。44 项测试通过。下一对照应让直立罐先小幅朝外避开后罐，再横移并复原深度，重新检查三段全部扫掠与夹持；最终目标位置不变。这是仿真几何诊断，两轮均未下发恢复闭爪、滚正或松爪。报告：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/cherry_home_upright_slide.r7o9KLfJ/work/full_shelf_visual_readback.json`。
- 采用直立后朝过道退让 1 mm、向原货列中心横移 6.220 mm、再向内恢复原深度，首个退让距离通过。滚正 194 点、避让回位 33 点，共 227 个罐体位姿与 114 组假设的 25,878 次几何检查全部通过；两段最小层板余量分别为 4.105 mm 和 28.816 mm。终点保持扰动前 RGB-D 测得的原 XY 和直立姿态。46 项测试通过。报告保存货架坐标的完整罐体路线和起始位姿假设。底盘最大平移约 0.00135 mm，未下发恢复闭爪或控罐指令。下一步用该路线接续检查稳固夹持和连续机械臂逆解，并在物理仿真中验证松爪撤手后站稳。报告：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/cherry_home_upright_detour.vGhXuvOi/work/full_shelf_visual_readback.json`，SHA256 `80aff628c5cece18a55585cf35133bc1ac57c69a97dcd51590a8f4a30757832a`。

### 29：沿避让路线的夹持与关节筛查

- 用校验过的 227 点罐体路线，最新满架重新取像复现全部 114 组起始位姿。-57° 腕姿、0.5 插入比例，在第 94 个虚拟闭爪采样达到双侧内指垫，左右单侧夹距均约 31.686 mm。开爪进路对 114 组罐姿全部通过，每组还查开合轴正负 1 mm。48 项测试通过。
- 连续逆解已落盘前 24/227 个路点，21,090 次几何检查通过；最大虚拟指垫穿透 1.998 mm，最大关节解末端位移误差 0.0093 mm，最小层板余量 6.319 mm。筛查触及 960 秒上限（退出码 124），余段无结论，未执行恢复闭爪、持物或松爪。下轮应校验同一场景、罐姿、夹距与关节检查点，复核第 24 点关节和碰撞后接续。检查点：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/cherry_home_detour_arm.zJtq2Ukb/work/CherrySodaCan_cherry_pivot_threshold/deck_workspace_progress.json`，SHA256 `bfed8c4f68f97a2660372add7eafdb8aff7d7c6366bcdb1861e1325cb182f07c`。
- 从第 24 点重新核验同一场景、起始罐姿、闭爪设定和接续点的指垫及避障，通过后接算 48 点。本批正常结束：累计 72/227 个路点、64,866 次几何检查通过，接续点未重复计数。该点的规划罐身距直立约 60.98°；最大虚拟指垫穿透 1.998 mm，最大末端位置误差 0.0093 mm，最小层板余量 6.319 mm。50 项测试通过。仍未下发扶正动作。可从 `arm_batch_finished` 检查点继续，检查点：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/cherry_home_detour_arm_resume.ePcghpNY/work/CherrySodaCan_cherry_pivot_threshold/deck_workspace_progress.json`，SHA256 `c97a3900b23f5400cff6241feb90e78bbbfffa52b60c9d9f4d92866f64c0f7b7`。
- 从第 72 点接算，第 122 点（规划罐身距直立约 35.99°）因附着目标罐与承重层板接触而未找到逆解，此时 121 点和 109,554 次检查已通过。逆解仅在所有 114 组通过支撑面、层板接触深度和邻物检查后，才对求解器明确报告的目标罐与层板这一对接触临时重试；离开求解即撤销该例外，实际求出的关节仍须过原 8 帧中间点扫掠。没有放宽邻物、手臂或夹持门槛。原失败报告：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/cherry_home_detour_arm_next.Sm21deGL/work/full_shelf_visual_readback.json`。
- 56 项测试通过，按上述规则重试，第 122 至 137 点全部通过，累计 137/227 个路点、124,146 次检查，规划罐身距直立约 28.49°，控制仍未执行。添加了直立状态下松爪及空爪撤离的几何预检，对多组站稳位姿逐一检查，不用它代替物理落稳验证。后续正常从第 137 点接续，无需拒绝路点重试标志。新检查点：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/cherry_home_support_ik_retry.kK6pKl6T/work/CherrySodaCan_cherry_pivot_threshold/deck_workspace_progress.json`，SHA256 `ec8ae26178c5f47a73be8cdda469f371e2d873779f64c47e4924f65388c74eca`。
- 从第 137 点继续原 227 点路线，通过第 150 点；第 151 点（距直立约 21.49°）的 IK 明确报告左指与同列第 2 排罐碰撞。此处不是罐与承重层板误判，不纳入允许接触。原报告：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/cherry_home_detour_arm_finish.vLzYqXVi/work/full_shelf_visual_readback.json`。
- 保留前 137 点，将随后 12 点逐渐朝过道平移 2 mm，并在直立横移完成后添加 8 点恢复原深度。改动段及接续点 99 个罐体位姿全部通过 114 组假设（11,286 次），最小层板支撑余量 2.105 mm。左指通过原第 151 点，新路线累计通过 154/235 点、139,650 次臂路检查；第 155 点再次被同一个左指与后罐碰撞拦住。没有放宽任何保护，也未下发动作。继续向外平移会耗尽这条路线的支撑余量，下一步优先检查侧向让开后排的路线，或采用能缩短该指扫掠的接触方向，不从失败点盲续。58 项测试通过，搭好了完整臂路后才能启动的末态松爪与撤离几何预检，本次未满足启动条件。报告：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/cherry_home_earlier_outward_arm.b9avv6S8/work/full_shelf_visual_readback.json`，SHA256 `870fc68f5a9ef6c0b16cab703279fd7ff756cbd1be9f812d32b34e6bbec3355c`。
- 侧向对照：保留前 137 点，随后建立距原列中心 45 mm 的侧向路线，保持朝过道退让 2 mm，直立后再回原列和深度。416 点路线的改动段及接续点（280 点）全部通过 114 组罐姿，共 31,920 次几何检查，最小层板余量 2.105 mm。臂路跨过原左指碰撞区，累计通过 186 点；第 187 点未找到连续逆解，未报告碰撞对。原逆解报告：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/cherry_home_side_corridor_finish_roll.mk7L0Tto/work/full_shelf_visual_readback.json`。
- 用上一关节位置作为种子，在原关节限位及单步 0.12 rad 内做确定性局部求解，过原 114 组指垫、层板、邻物和扫掠检查。第 187–190 点通过，累计 190/416 点、172,482 次臂路检查，规划罐身距直立约 2.00°。第 191 点的局部末端位置残差 0.308 mm、角度残差 0.531°，超 0.5° 门槛；未见激活的关节限位，也没有新碰撞对，不能归因于碰撞。下一轮可保留通过的绕行前段，在近直立段小幅收回侧向偏置并重新核验罐与左指避障，不放宽跟踪门槛。60 项测试通过，未执行闭爪、扶正、松爪。报告：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/cherry_home_side_local_ik.geNW1ATL/work/full_shelf_visual_readback.json`，SHA256 `23c427275146a57b3ec800fb88de66e00439b10087a519073297a2dfd7721914`；检查点同次目录的 `work/CherrySodaCan_cherry_pivot_threshold/deck_workspace_progress.json`，SHA256 `c7b5b0a5a118b1818bb3f05da85a041801d55f499b9e0b97c5242df06cc12c5f`。

### 29：通过完全直立的关节路点

- 保留前 180 个已核验路点，对照最后约 7° 的侧向调整。向原列收回 8 mm 的方案通过 205 个改动罐体位姿及 114 组假设，但臂路只到第 188 点，下一点角度误差 0.593°，比未收回更早超限。反方向再让 8 mm 的方案通过全部 269 个改动罐体位姿及 114 组假设，最小层板余量 2.105 mm；臂路推进到第 193 点。原局部求解在第 194 个直立点仍有 0.5011° 角度误差，按原门槛拒绝。对照报告位于 `/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/` 的 `cherry_home_late_side_inset.lAzXPl5R/work/full_shelf_visual_readback.json` 和 `cherry_home_late_side_widen.mnBr7P61/work/full_shelf_visual_readback.json`。
- 以原位置、角度和关节限位作为共同约束复验第 194 点，得到 0.302 mm / 0.499° 的关节解，再通过全部原指垫、层板、邻物及中间帧检查。复验正常结束于 209/448 点，共 189,810 次臂路几何检查，最小实际求解层板余量 2.094 mm。62 项测试通过。继续从此检查点核验横移归列和恢复深度，保留 `--deck-workspace-arm-outward-detour-mm 2 --deck-workspace-arm-side-clearance-mm 45 --deck-workspace-arm-late-side-inset-mm -8 --deck-workspace-arm-local-ik --deck-workspace-arm-pose-feasibility`。仍未下发恢复闭爪、扶正或松爪。报告：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/cherry_home_upright_feasible.AG2ANpU8/work/full_shelf_visual_readback.json`，SHA256 `195ad6914351817338fbad10e0b3c0ef034a13bc909da1e9dc45eb70a0501ae8`；同次目录 `work/CherrySodaCan_cherry_pivot_threshold/deck_workspace_progress.json`，SHA256 `b133c69c58cc871a4a1f10c7e0b549f7d937d9778898b7f66b0a961518e67bf5`。

### 29：横移回列与物理夹持复核

- 从第 209 点接算至 233/448 点，共通过 211,698 次几何检查。第 234 点未报告碰撞，但最好的局部解仍给出 0.802 mm 位置误差与 0.501° 角度误差，分别超 0.8 mm 与 0.5° 门槛；前一点的肘部关节约 -0.000024 rad。保持衔接和姿态约束。报告：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/cherry_home_return_bridge.ZHvxbtgE/work/full_shelf_visual_readback.json`，SHA256 `8902f1f9f81e44971f4a0718ad5bd9d9acd8d84f596f0cc2cd333c78f4fbeeaa`。
- 单独在物理仿真用 −57° 抓姿试 2 mm 层板横移，只允许实际双指接触且 114 个新起点几何复核通过后才下发移动。两次都执行 161 次开爪接近、55 次闭爪，最后 8 次夹持有效；左右指力均值约 0.776 N/0.657 N，实测单指夹距 32.723/32.672 mm，大于规划虚拟夹距 31.686 mm。闭爪视觉跟踪 58 个内点，P90 残差约 0.668 mm。即使近腕端面的闭爪前后深度一致、现场附加裕量后将货架 X 向误差限制在 −0.40 至 +0.50 mm（保留其他轴和转角），第 1 个非名义位姿仍未见双侧内指垫，保护停止。因此实际横移 0 次、未松爪，不能检验罐体是否跟随。全过程记录的邻物最大位移约 0.522 mm。64 项测试通过。基线报告：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/cherry_physical_side_probe.m5tb4saL/work/full_shelf_visual_readback.json`；现场深度复验报告：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/cherry_physical_side_depth_probe.TAbahQd9/work/full_shelf_visual_readback.json`，SHA256 `86160e134c0f3de146995321fc8b55e320f3cb2cd2701aaec4ccd659e951d4e3`。下一轮优先用多视角分解剩余 Y/Z 和转角，不仅重试 X 向约束；回列臂姿的末端误差也需另行处理。

### 29：用配对视角核对闭爪后的前后与高度误差

- 回算卡住的边界位姿，相对闭爪视觉名义值的罐心偏移为货架 XYZ `[-0.400, -0.595, -0.600] mm`，该候选无额外转角。当前腕图有 186 条共同罐身射线，前后和高度调制的 P90 深度差分别约 1.09/1.34 mm，但罐身名义 CAD 光学残差中位数约 -1.29 mm；该绝对深度不能直接排除候选。两路固定头图中，一路层板校准不通过，另一路仅 7 条共同罐身射线。
- 依次采集开爪与闭爪时 `[-0.12, 0.12]`、`[0.38, 0.27]` rad 的同角度 RGB-D，开/闭爪各 196 条仅云台变化命令。持物拍照期间双指夹持保持，罐体最大漂移约 0.0029 mm、机械臂关节约 0.0000042 rad。第一目标角的左头相机有 23 条共同罐身射线且闭爪前后层板校准均通过；其余相机或角度因可见射线不足或校准失败未纳入。允许同一组开爪位置误差后，合格视角的前后深度差残差 P90：名义 0.262 mm，卡住的联合偏移 0.288 mm，单独前后 0.677 mm、单独高度 0.639 mm；两轴误差可在该视角抵消，不能因此排除联合候选。68 项测试通过；此次未横移或松爪。下一步保留两种位姿，筛查不同指垫接触带、腕角或其他可承托的接触方向；避免只重复收紧同一轴。报告：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/cherry_side_yz_views.H0PNBwiI/work/full_shelf_visual_readback.json`，SHA256 `0f8b3f6dca331e88f299aad1e14fd68ec10ebf7f977c3be67615cda80d0993b0`。

### 29：替代接触带与实测夹距的几何差距

- 在同一场景从 RGB-D 复核罐姿，保留前后、高度与转角差异，只用先前合格的闭爪轴向区间收紧货架 X。+16、−16、+10 mm 三个接触带各生成 19 个候选（含当前位姿）；分别有 7、4、7 个通过开爪进路。使用物理仿真实测的左右夹距 32.723/32.672 mm 做静态检查，18 个候选都在边界假设 1 仅有右指内垫接触。报告：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/cherry_side_measured_grasps.TR1lE9vV/work/full_shelf_visual_readback.json`，SHA256 `ef46152c585f44ce8c2d7da3d3f0047883683949dddf41e9a15bf3d4d56e7f8f`。
- 静态夹距对照中，单侧各假设缩小 0.15、0.30、0.45 mm 时没有全通过候选；0.60 mm 时模型夹距为 32.123/32.072 mm，三个带分别 7、1、4 个候选通过全部 114 组位姿。保留原 0.30 mm 几何接触见证范围及 3 mm 接触深度门槛，没有下发任何夹距或运动指令。65 项测试通过。下一步用已实测稳定的 +16 mm/−57° 抓姿做独立的静止力反馈校验，确认原夹力上限内实际指距能否改善；不要把虚拟夹距直接下发。静态对照报告：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/cherry_side_width_bracket.mHx7gYKV/work/full_shelf_visual_readback.json`，SHA256 `f3880a958f1d7d57c27765f7f9abb4aaadd4fc0fb9d9bb05de998c55dc13fe5c`。

### 29：固定手臂的夹力微调复核

- 两轮均复现了 +16 mm、−57° 抓姿：161 步开爪接近、55 步闭爪，夹持成立，左右实测约 0.778/0.654 N，实际单指夹距 32.723/32.672 mm。计划只下发一次 0.15 mm 收窄指令，但先用原 ±1 mm 位置假设、再用当前回合实测 `[-0.40, +0.50] mm` 轴向区间及完整 114 组位姿假设复核，两轮均未验证到持续双侧内指垫；后一轮在边界假设 1 拒绝。两轮实际收窄、横移和松爪指令均为 0。相关测试分别 66/67 项通过。下一步检查层板承托下先调整罐姿、再抓持的路线，不增加夹力上限。
- 报告在 29 的 `/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/` 下：`cherry_stationary_grip_trim.64MXfaS0/work/full_shelf_visual_readback.json`（SHA256 `5bf413579c8ba20456545c1fd60c6dc88b2b1dd252bf0152f5bc6a37d0f867a2`）与 `cherry_stationary_trim_measured_family.NYWDuYa8/work/full_shelf_visual_readback.json`（SHA256 `22cc1cbaeacf73f44fb9db65675069cfe94183b23de531ceadd91a1b8bfb12ef`）。

### 29：樱桃罐张爪单指推触

- 在原 108 件满架、2 层 9 列首排的示教工位上，用双端 RGB-D 重估倒罐姿态，选择背离原货位的罐端，由层板承重，夹爪不闭合。正面和左右偏转的 20 个候选没有合格的预接触逆解；其中 4 个 −45° 进爪姿态出现目标及相邻葡萄罐碰撞，1 个还报告层板碰撞。这里只能区分已报告碰撞和未解逆解，不能推断手臂整体够不到。离线用葡萄罐外包络与倒罐外端估算，横向投影只剩约 3.2 mm，不用于规划放行。71 项测试通过。
- 把触点偏向过道 12 / 20 mm、抬高 8 mm，在 16 个斜向候选中，−35° 水平接近的两个右指预接触终点得到逆解，记录未报告相邻葡萄罐碰撞。直接关节连线仍在第 111 / 113 个扫掠采样撞到目标，虚拟穿透约 3.7 / 6.9 mm。72 项测试通过。两个方案的实际闭爪和推移均为 0；初始关节按原示教定位，锁定关节最大读回误差约 7.45e−10，底盘平移约 0.00024 mm。
- 29 报告位于 `/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/`：`cherry_open_finger_end_contact.0brgYaH4/work/full_shelf_visual_readback.json`（SHA256 `1849cabc9e305e87b7d63e99584e6fafb45355e669b020ed8d1293b504be4b28`），`cherry_front_arc_end_contact.6NxOuuK8/work/full_shelf_visual_readback.json`（SHA256 `ac8b1f9c48930022009997c9021f1b5280b8d4e0f6254f7a3aad54a1a51dce41`）。
- 保留两个有逆解的终点，沿末端轴回退 40 / 75 / 110 mm 定预备位。六条分段关节连线仍未通过名义位姿：40 / 75 mm 方案在夹掌或左指扫到葡萄罐时拒绝，110 mm 方案夹掌扫到再外一列无糖可乐罐。六次 RRTConnect 都只给近似解。114 组位姿判据未放宽，因先挡在第一组，不进入首次接触检查；闭爪和推罐各 0 次，邻罐扰动后的新增位移读回为 0，任务进程已退出。73 项测试通过。下一步检查改变腕部绕进爪轴的角度及肘部绕行，或保留层板承重从过道侧接触罐身；不继续加长同方向直线。报告：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/cherry_front_arc_staged_contact.TiMfxCOn/work/full_shelf_visual_readback.json`，SHA256 `88c55c82fbcf756fe158bc6e26c482b76f27760f9e2e8d3e7f182178553f12b1`。

### 29：张爪滚转与精确关节进路

- 相同满架和首排工位，保留两条未滚转对照，用整段关节空间精确规划与原直连比较。两个对照终点仍有逆解；直连时夹掌与邻列葡萄罐有约 2.9 / 1.6 mm 的虚拟穿透，整段 RRTConnect 均只生成近似解。保持工作指触点，把另一指抬高的 8 个 55° / 85° 滚转候选均未求出合格逆解，其中 6 个明确报告工作指在 5 mm 预备位与目标樱桃罐碰撞；剩余两个没有确定碰撞对，不归因于机械臂够不到。75 项测试通过，未执行闭爪或推罐。报告：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/cherry_front_arc_rolled_contact.AkhdrQIl/work/full_shelf_visual_readback.json`，SHA256 `2895294a33b4541726fa1215ac01cad0825330492003dcef3a082c870d77e8e6`。
- 原触点和腕姿不变，沿入爪轴将滚转预备位由 5 mm 退至 12 mm。8 个候选有 6 个得到逆解。4 个右指对照的 RRTConnect 返回精确解，但旧抽样加三次样条重定时后的名义扫掠碰到目标罐，虚拟穿透 4.0–7.2 mm。两个有解的左指姿态直连时夹掌会碰到层板，路径规划只返回近似解。76 项测试通过，闭爪、推罐均 0。报告：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/cherry_rolled_retreat_contact.IcHCQKe5/work/full_shelf_visual_readback.json`，SHA256 `80826bb3466188808e4ce6f47e61746ae30574c93769200f3d810d15d664ae00`。
- 单独复验右指 55°、前移 12 mm 的候选。保留高层 `plan_qpos` 返回的 47 个轨迹点，只沿其折线作两倍细分，仍在名义扫掠第 122 个样本与目标相交约 5.8 mm，与旧重定时同量级。随后核查 29 所装 mplib：`plan_qpos` 返回之前已用 TOPP 的 SplineInterpolator；因此该结果只排除了额外抽样和样条是唯一原因，不能证明底层 RRT 节点之间本来就碰撞。77 项测试通过，实际闭爪、推罐均 0。报告：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/cherry_rolled_original_polyline.7wGk2O77/work/full_shelf_visual_readback.json`，SHA256 `7ee1cd2eed76dc549f2b43ea68a06aeb9296010b28ca6497f94601ce8620bac3`。
- 直接读取底层规划器的一组 3 个 RRT 节点，再对同一解调用 TOPP。TOPP 输出 47 个轨迹点，名义复核第 86 个扫掠样本中右指与邻列葡萄罐相交约 2.02 mm。原始节点初版按统一比例细分，未满足原加速度和时长约束，没有进入原折线碰撞复核。78 项测试通过，实际闭爪、推罐均 0。报告：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/cherry_rolled_raw_rrt_comparison.5v5S6z6t/work/full_shelf_visual_readback.json`，SHA256 `1336e44b3adb8465593430ab08c3ea25968bd12655b4e1db95cbd076f51ac2fb`。
- 增加保留原折线、逐节点停稳的重定时：同一解的 3 个 RRT 节点生成 62 个满足原动力学约束的样本。TOPP 名义扫掠仍碰邻列葡萄罐约 2.02 mm；原始折线在第 94 个扫掠样本碰目标樱桃罐约 6.0 mm。两条路径都未通过名义位姿，未进入剩余位姿和首次接触核验。可达终点不变，问题不只由插值引入；下一步应在绕行搜索过程中以更细粒度复核完整关节边，而不是继续重定时同一路线。79 项测试通过，实际闭爪、推罐均 0，29 仿真进程已退出。报告：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/cherry_rolled_raw_stop_at_knots.j0ECwcOk/work/full_shelf_visual_readback.json`，SHA256 `b906619988e938614102987919eee48585e9d156475f0369accd91ccd69ebf18`。

### 29：逐段避障的张爪预备位

- 在同一 108 件满架、原 2 层 9 列首排工位和 55° 右指腕姿下，以最大关节采样间距 0.006 rad 验证双向搜索的每条边。名义搜索检查 609 个状态、18 条边，剔除 7 条碰撞边，得到 3 个关节节点。该折线逐节点停稳后为 60 个控制点，完整扫掠按每组 209 个几何样本通过全部 114 组视觉位姿假设。
- 沿原定方向继续做虚拟寻触时，第 0 组位姿的第 16 个 0.2 mm 样本不满足浅接触、指尖前端和法向对齐的联合门槛，因此尚未放行任何接触或推罐。首轮 82 项测试通过。证据：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/cherry_dense_connector29.uKr5gUMs/work/full_shelf_visual_readback.json`，SHA256 `dc152d2f09f9a03c2199aa861d3b91c61fc1ee1abe64bc06a4234438bb8dd950`。
- 独立复现同一进路和 114 组复核后，用半速在物理仿真执行到预备位、采集腕部和头部 RGB-D、原路返回，共 263 条手臂命令，接触保护未触发。全架最大物体位移约 0.565 mm（目标罐），返回初始关节误差约 0.0000072 rad，底盘最大平移约 0.00153 mm、最大角变约 0.000232°。虚拟首触点的指轴坐标 30.07 mm 位于前端，但虚拟穿透 1.41 mm 超过 0.65 mm，法向对齐度 0.328 低于 0.55；未实际执行闭爪或推罐。83 项测试通过，GPU 进程退出。报告：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/cherry_dense_standoff_replay29.fBMwJOt9/work/full_shelf_visual_readback.json`，SHA256 `122127232e89d1bd5e6e6a41c4b24cda2dad5b04b672916a07b9ea474bd87535`。
- 同一回放目录 `work/CherrySodaCan_cherry_pivot_threshold/cherry_dense_standoff_rgbd.npz`（SHA256 `b6db825a3458c30db2b14750528a35c45742572b47aa444932c7b1a9a097bf92`）的腕部画面取得 34 个罐端内区深度点、平面拟合残差 P90 为 0.414 mm；头部两路均无合格内区点。下一步用到位后腕部平面重新定触点和推触方向，再过首次接触门槛，不直接延用原开环寻触。

### 29：到位后用 RGB-D 重算首次推触

- 保持 108 件满架和第 2 层第 9 列首排的原示教工位。复验同一无接触进路的 114 组视觉假设后，实际仿真到张爪预备位，在此位置用 34 个新腕部罐端深度点拟合局部平面（P90 0.414 mm，轴向截距相对远视约 +0.490 mm），其中 25 个点支持罐端内区。用实测手臂和指距估计指尖，保留全部原 114 组位姿，另加入 1 个近视实测位置，不以此放宽避障。
- 从端面法向和现有指尖前向之间选进给方向，得到 4 条候选。3 条在切向对中阶段第 11 / 13 / 19 个几何样本首先碰到邻列葡萄罐，均为朝架内约 4.3–7.0 mm 分量的调整。未横移的候选第 36 个样本先碰目标；指轴坐标 30.78 mm 虽在前端，但虚拟穿透 1.81 mm、对齐度 0.052，超出 0.65 mm / 0.55 门槛。未下发横移、闭爪或推罐。应改试从过道侧调整腕姿和清空路径，不再重复该朝邻物的平移。腕部姿态可由观察得到的端面继续确定，接触由独立几何与物理保护核验。
- 实际无接触往返 263 条命令，返回关节误差约 0.0000072 rad，最大库存位移约 0.565 mm，底盘最大平移约 0.00153 mm。86 项测试通过，仿真退出。报告：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/cherry_visual_retarget29.Rp000OqI/work/full_shelf_visual_readback.json`，SHA256 `ce29517ab94a6603f971c9ea3317de7ca657d84c41f95008ac219260408a5300`。同目录 `work/CherrySodaCan_cherry_pivot_threshold/cherry_dense_standoff_rgbd.npz` 的 SHA256 为 `b6db825a3458c30db2b14750528a35c45742572b47aa444932c7b1a9a097bf92`。

### 29：过道侧回撤与转腕分支

- 用预备位腕部深度选择靠过道、位于罐端内区的触点。对六种进给方向和腕转角，先朝过道回撤 5 mm，再绕右指指尖转腕。名义几何都通过 34 个回撤样本；随后六种局部转腕均无法在原关节分支内满足小步长逆解门槛。未到达新的预接触位姿，也没有证明这些终点全局不可达。实际执行的仍是通过 114 组的原无接触往返（263 条手臂命令、无接触记录），未执行新的回撤、转腕或推罐。88 项测试通过。报告：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/cherry_aisle_wrist29.0UIncPX5/work/full_shelf_visual_readback.json`，SHA256 `4eea708f8fb3561c8b9dad721946e1c9f27bc6413ce3727a0050dfd4daf5fb1a`。
- 将扰动前后罐心的视觉坐标投影到测得的端面法向：向内平移约 98.15 mm 时横向残差约 -0.058 mm、前后残差约 -0.505 mm。这只验证法向作为移动方向与原货位相符，不验证沿途支撑、避障、姿态和松手后落稳。
- 按原非手臂关节锁定，为上述六个转腕终点分别寻找不同逆解分支。六个均未取得合格逆解，无明确的碰撞对，因而未进入替代关节段连接。89 项测试通过，实际回放仍只包含 263 条无接触往返命令，未执行推罐。报告：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/cherry_aisle_global_branch29.2oXkHys0/work/full_shelf_visual_readback.json`，SHA256 `44c9a27d9e3c4564eb44846f8cfe97b4e75bc4a2e5427b24fce44fbc33ed8f34`。
- 用冻结 URDF、预备位关节记录和腕部相机外参回算肩到腕的必要伸展距离。六个腕姿即使允许肩部任意偏航，最短距离仍为 759.6–820.0 mm；两段连杆最大跨度只有 673.5 mm。旧可达预备位约 628.9 mm。不能继续把夹爪轴转向端面法向来解决首次接触。优先复验相对端面内法线保留约 30–40° 偏航、再选小幅转腕或触点来避开邻罐；两个视觉触点的条件性跨距余量约 30–89 mm（未求逆解、未验证碰撞，不作动作证书）。
- 离线视觉邻物核对：用同一次预备位的两路头部加腕部深度、已知货列和葡萄罐目录模型拟合邻列首罐。三路拟合误差约 0.882 mm；腕部加任一路头图，相对三路的 XY 差分别约 0.009、0.045 mm；仅两路头图深度不足。相对仿真真值的事后 XY 差约 0.267 mm，层板参考 Z 差约 2.12 mm。该回合证实腕部画面可提供此邻罐的平面避障位置，尚未用它替代碰撞规划中的仿真邻物几何，也不能据此省去腕部取像或沿垂向缩小安全范围。
- 将此核对封装为 `visual_upright_neighbor29.py`，只读发布货架清单、预备位 RGB-D 和罐体目录几何。核实清单包含 2 mm 仿真生成抬升，扣除后使用层板参考 Z 579.782 mm；实测拟合 XY 为 `[719.678, -219.866] mm`，三路误差约 0.809 mm、表面点覆盖约 98.45%。去掉任一路头图约改变 0.009–0.046 mm，去掉腕图则深度不足。2 项 CPU 测试通过，视觉位置未写入运行中的碰撞世界。报告：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/cherry_visual_neighbor29.bUij5cUl/neighbor.json`，SHA256 `ca91fe3f04d7d239999956c2d9bbff90c7942b403b7ea5e4493be72d4af379a3`。

### 29：斜向推触的卷边与邻罐限制

- 保持指尖腕轴相对端面内法线偏航 30–40°，进给另用端面法向和腕轴的混合方向。到预备位的 114 组进路全部复验，实际无接触往返 263 条命令。12 个斜向腕姿有 11 个合格逆解；先筛名义接触的 22 个关节分支均未达标准，没有进入新关节连接或推罐。最接近的是偏航 35°、滚转 +15°、第二个可见端面点：深度 0.270 mm、对齐度约 0.447，仍低于 0.55。91 项测试通过。报告：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/cherry_oblique_contact29.IOdNwhdI/work/full_shelf_visual_readback.json`，SHA256 `afcfce5d239a83a24ad773f438f33a5ab42cd2add66544fcda4b0842daa77a9e`。
- 离线复核要求新仿真稳定画面与归档三路深度、相机内外参逐项完全一致；只替换规划模型的预备位关节，不发手臂或接触命令。8 个卷边附近对照的 7 个有逆解，+15° 对照最佳浅接触 0.267 mm，实际几何触点距端面中心 29.81 mm（超出 26.65 mm 内盘），轴向位置约 -0.173 mm，法向与罐轴对齐度 0.085，方向确实接近罐壁切向而非端面。92 项测试通过。报告：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/cherry_oblique_archive29.uqefqkQ6/work/full_shelf_visual_readback.json`，SHA256 `a1a3c4c5626bdb785351fd5420b7fe7ed5552ceba48c3316e64cdc6cf7207898`。
- 改用实测端面内盘的三个落点，组合得到 12 个斜向预备位。12 个均无合格逆解，每个都记录右工作指与邻列葡萄罐碰撞。离线未发手臂或接触命令，93 项测试通过，仿真已退出。报告：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/cherry_center_disk_archive29.Svzw31ys/work/full_shelf_visual_readback.json`，SHA256 `53498fe49db11fd328cbf503139e917a5392f54fe5996fa1fd34e478a5a042b0`。本场景不再单纯追加端面腕姿；优先用层板承托下从罐身重新抓持，单独核验实际回正、原货位和松手后站稳。

### 本轮并行实验

- **29 / 樱桃罐**：按冻结回放完成 161 步开爪接近、55 步闭爪、80 步受保护起滚，新增 400 个物理子步的接触力与力矩记录。全程未离板、未松爪；罐体只回正约 0.015°、相对掌部滑移约 0.951 mm，邻物最大位移约 0.522 mm。层板竖向支撑力中位数 2.77 N；以层板冲量加权接触中心为参考，有 163/400 子步的双指合力矩沿扶正轴为负。下一步把接触点移到能提供持续回正力矩的罐身位置，先离线筛查，不增加夹力。29 项测试通过，原回放脚本校验通过。数据：`/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/cherry_roll_wrench29.veilkFZR/contact_wrenches.json`，SHA256 `331188460398ce4acc54525680aa20551ae0d18504a5db6e4a2fc6d70b2ff980`。同目录 `work/full_shelf_visual_readback.json` 保存实际动作记录。
- **96 / Lit**：沿用同一扰动、原侧夹持带、腕转和居中规则，仅调整进爪深度，64 个候选中 57 个有逆解。首次接触沿掌深度轴的中位位置由约 28.98 mm 移到 28.70 mm，仍全部先碰指尖；3 mm 门槛下未放行任何闭爪，未发手臂或闭爪命令。首次尝试加载旧依赖时出现 `dry_grasp() got an unexpected keyword argument 'jaw_sweep_step_m'`；保留旧日志，补用已验证依赖后在新目录复跑，3 项测试通过。报告：`runs_96/lit_shoulder_bump_deeper_pad.moBHmyJ1/work/full_shelf_visual_readback.json`，SHA256 `3cc22a5a6e35dafdef3b04950a98f2f616a5f335cabea221a1e9b1f3327e8cb5`。下一试验改变进爪方向，避免只加深或放宽接触阈值；通过后再复查可乐瓶。
- **96 / Lit 进爪方向**：原带上对 −54/−51/−48° 各筛 32 个组合，全数无合格逆解。96 个候选的逆解筛查均记录到一侧手指与货架碰撞，未执行接近或闭爪。报告：`runs_96/lit_shoulder_bump_shift_entry.iMHxqGq8/work/full_shelf_visual_readback.json`，SHA256 `06228a65c37e646fbd84561f1683ee325c73572d156485a23d8a6586d9c5fec0`。下一步以已知可达的 −57° 为基准绕夹爪闭合轴小幅调姿，先验证内垫接触和层板净空，再检验分段进爪。

### 29：罐身首触与抬掌补偿

- 同一满架、同一扰动；重新生成场景并与归档三路深度、相机内外参完全比对。传统 RGB-D 拟合决定罐轴与罐身触点；目录几何在转正 1° 后的最低点集合只用于估计正向力臂，不将它当成固定或实测铰点。机械臂、底盘和升降柱不发动作，原邻物和层板碰撞保留。原腕姿完成首个候选的两条分支，均由掌部先碰层板。剩余候选未跑完，结束该组后才释放 GPU 给抬掌对照。部分记录：`cherry_body_support29.Rjn2rU7n/work/CherrySodaCan_cherry_pivot_threshold/oblique_archive_progress.json`，SHA256 `abe85f90e5cdb8eba929bd1c80ed5cff62cc2f4d73ac31055d50af4f8aa0e32e`。
- 抬掌使 8°/18° 两种腕俯角的活动指尖先触罐身；接触点高出预期约 10 mm，指尖法向竖直分量向下、力臂为负。另一轴向候选两种腕姿因闲置手指和罐体的碰撞无合格逆解。97 项测试通过；报告 `cherry_raised_palm29.gknJ6aAz/work/full_shelf_visual_readback.json`，SHA256 `75950317d59e10ff685b548c3ecf0e0994490758ceb8f861b67f3465c2d91b3b`。
- 按已核验首触偏差分别向下补偿 10.27/10.19 mm 后，8°/18° 在名义姿态的四条分支均通过浅接触、掌深坐标和正向力臂门槛；最小力臂约 13.07–13.34 mm，向上法向分量约 0.23。原观察位到接触预备位的四条关节连接均未在搜索预算内通过，并未进入 114 组误差姿态的完整核验。98 项测试通过，报告 `cherry_body_lowered_tip29.ycIH2Ix1/work/full_shelf_visual_readback.json`，SHA256 `3aa17110147bd754a6d70b40b38cb673b040c4d8ab8442d0e08d522ba42aa546`。
- 改从数据集的待机关节初值出发。第一次限时无完整报告；增加阶段快照并避免重复构建相同碰撞体后，8°第二条分支在名义姿态找到了 5 关节路点、274 采样点的进路。第二次达到时限时，持久快照记录前 20/114 组已通过同一进路和首触；剩余未核验，不能运动放行。98 项测试通过，仿真退出，无手臂或接触命令。接续核验应复用此分支关节路点及同一套深度/碰撞证据，保留已通过样本的对应关系，不重新搜索。这一路径全过后才做限力物理起滚。快照：`cherry_body_station_probe29.6bTIbrDv/work/CherrySodaCan_cherry_pivot_threshold/oblique_archive_progress.json`，SHA256 `d13b4e1f8856a6eb7fdf65f77d1341e0a22feebfadbd508ee28bc805e9d3e5cd`。
- 核对前 20 组快照哈希、原碰撞实现、三路 RGB-D、待机关节初值、同一接触目标和路点，未重复搜索。从索引 20 继续，新增 94 组完成路径与首触核验，累计 114/114 组。101 项测试通过。完整证据 `cherry_body_station_resume29.UoIfQWDY/work/full_shelf_visual_readback.json`，SHA256 `34a7195ad1fcf37d316d7cd16afaa47e7892f917811f200fa6edb3b9681f7cec`。该报告为虚拟筛查，未下发手臂命令。
- 复用同一组关节路点，按原段减速后完成开爪物理仿真往返：1123 条手臂命令，机械臂与货架/货物接触 0，货物最大位移 0.874 mm（非目标），底盘最大平移约 0.00153 mm，返回待机的臂关节最大误差约 0.00000668 rad。预备位腕部深度得到 80 个局部罐身点，拟合 P90 残差约 1.388 mm，最近观测点距计划触点约 1.848 mm。104 项测试通过。报告：`cherry_body_station_replay29.KlIl1SL8/work/full_shelf_visual_readback.json`，SHA256 `a95b05deb059cc7bf775d55f69febfc2c9c09e85269969933132326993ee12d3`。同次采集的 `CherrySodaCan_cherry_pivot_threshold/cherry_body_station_wrist_rgbd.npz` SHA256 为 `c531014a931e429f8494ecec29c69b861837f954f4588f97ae50670a976b6886`。下一步在该预备位重新用实时 RGB-D 核对接触输入，再限速、限接触深度做罐身首触与短起滚，监测目标响应及邻物，未到释放或回位验收。
- 短行程物理仿真两次复现无接触：实时腕深度均保有 80 个罐身点。指尖规划前进 3.140 mm，腕部外参沿进给方向实测 3.026 mm、横向误差约 0.004 mm；目标无可确认转正，夹爪未闭合。第二次只附加形状核查：在相同规划和实测关节下，终点规划模型重叠 0.739 mm，PhysX 实际形状仍相隔 0.390 mm。单独替换右指和罐体的对照显示，右指形状约贡献 0.236 mm 差异，罐体的形状/定位组合差异更大，不能归因于腕部少走。107 项测试通过。原试推报告 `cherry_body_short_touch29.tk5Fddr4/work/full_shelf_visual_readback.json`；形状核查报告 `cherry_body_gap_audit29.QbPTX2mH/work/full_shelf_visual_readback.json`，SHA256 `45776261d10e74d2a9f0de779040e4a0a73492d9309b7b266d469c21f03f46b8`。诊断读取仿真物理形状，不替代实时 RGB-D 定位。
- 基于实测间隙拟加 0.598 mm（8 小步）；执行前对原 114 组视觉误差逐组核对短进给的全部采样，索引 1 已超过预设规划重叠预算，整组不放行。手臂/触碰/闭爪命令为 0，并非试推突破。108 项测试通过，本任务 GPU 已释放。报告 `cherry_body_gap_bounded29.mTDAH3CQ/work/full_shelf_visual_readback.json`，SHA256 `217a2fde5c4b6c1566577dac7160172508fb5a2266073a023813be83a9c0fc86`。后续先把右指固定碰撞几何与仿真实际形状对齐，再用新腕部深度在已发布的目录模型上复核罐身，不使用仿真物体位置来调度动作。复核首触和邻物净空后才做物理起滚。
- 用预备位深度、层板射线校准和目录罐体模型复核：右头、腕相机的旧名义罐身表面相对观测分别偏近约 1.72、1.49 mm（留出射线中位数），原 114 组没有一组同时支持两路相机。按训练/留出像素分区从 338 个层板支持候选中选择，得到视觉平移 `[+0.5,+1.0,-1.0] mm`，保留原罐轴。右头/腕部留出 P90 为 0.593/0.586 mm，三项测试通过。报告 `cherry_standoff_recenter29.0ZDOX5uR/depth_family.json`，SHA256 `ce0a76ceaffc009e9d521a37bf34706222e98a59a54db16c5f0c30924d75b00e`。重定位后的两路各自验证支持 92/114 组，仍保留全部 114 组。失败索引 5 和 7 接近阈值，额外一个近腕视角复核前不据此剔除；证据 `cherry_recentered_support29.CEY7l029/depth_family.json`，SHA256 `c43c5b485e635e7be17ec3bca42eb4204dcc8ec7dac6e6ce7a931d4ef072a303`。
- 右指固定碰撞形状已在规划关节变换中对齐，仅替换右指与目标罐对的几何查询；货架/邻物检查仍用原保守模型。未取物体仿真位置调度。旧末端路径在新中心接触的法向朝下（`cherry_calibrated_body29.CdAG55Xf`）。局部下移 1 mm 的名义首触转为朝上、正向力臂 12.8 mm，先通过 7 组，索引 7 的进给对齐仅 0.351（门槛 0.55）；`cherry_calibrated_local29.YfMjzn4z`。另四组向上偏置中两组名义首触通过，但分别在索引 7 和 5 拒绝。103 项测试通过，无机械臂、接触、闭爪命令。报告 `cherry_calibrated_steer29.d62TTgNd/work/full_shelf_visual_readback.json`，SHA256 `417b2b8cce8582becb44dd86ff541dda402b51dd0c81a648cf970b7ba1afc2b9`。
- 三处既有腕部观察中，约 95° 的视角在训练/留出像素中都观测到索引 7 的单向深度偏差，留出中位数约 +1.41 mm；索引 5 无可靠单向反证。报告 `cherry_additional_wrist29.YodkjtEH/depth_family.json`。三条直接换视角路径在虚拟碰撞检查中拒绝（`cherry_new_contact_view29.s9GKNDHZ`）；拆成先向过道退、再抬腕、最后横移后，候选通过原始与重定位各 114 组路径检查。仿真局部往返 355 条手臂命令，机械臂无接触，货物最大位移约 0.006 mm，返回原预备位后沿已验路径回待机。新视角实测夹角 29.89°。106 项测试通过。报告 `cherry_staged_contact_view29.PdVtiikY/work/full_shelf_visual_readback.json`，SHA256 `43afe80bb99028ae08d1d4a3b0948c5f39fc3c879495898eb3710616413f08a7`；图像 `cherry_new_contact_wrist_rgbd.npz` SHA256 `b68731421279fa3300a237f3b4aeb3db60c1eb0d3ac9b2261d7b2bca83766526`。
- 新视角含 428 条罐身射线，其中 90 条覆盖目标接触带；新名义中心的留出 P90 约 0.55 mm。索引 5、7 在该独立视角的留出 P90 分别为 1.31、1.04 mm，二者仍有足够支持，保留全部 114 组。4 项测试通过。证据 `cherry_fresh_wrist29.jF810s8h/depth_family.json`，SHA256 `a8bef3e6150d4baf736ff87d3cb154d7445ce53f1098eeb9dc2eb8896052061e`。基于保留位姿的四组绕指尖转腕也未放行：−8°/−4° 预备段已有接触，+4° 在索引 5 首触法向朝下，+8° 在名义位姿的对齐仅 0.499（门槛 0.55）。103 项测试通过，无试推，GPU 已释放。报告 `cherry_clocking_fresh_view29.ilHrXbXZ/work/full_shelf_visual_readback.json`，SHA256 `99b199a7b8276e05d76124237d1665d15256c4ef162d98661d3cbebd8043d004`。应换支撑/接触方案并保持瓶体分支，不仅在同一指尖扫角度。

### 29：红酒瓶的承重足迹与原货位张爪

- 用固定货架边缘、目录网格及原九段 RGB-D 位姿计算瓶底可承重区域，而不是用瓶身中心线是否过层板边缘代替。6.4° 内倾状态的 1 mm 足迹带在货架深度轴约为 −247.52 至 −236.30 mm；瓶底中心仍在前沿外约 13.56 mm，按 0.28–0.60 倍瓶高的轴向重心敏感性假设，投影余量约 −7.74 至 +3.31 mm。当前内倾不能保证撤掌后自行站稳。虚拟扫掠中向内约 16 mm 且接近直立是达到至少 2 mm 承重余量的首个已测试位移，不等同回到货位中心。3 项 CPU 测试通过。报告 `wine_deck_support29.C1EUJ3ml/support.json`，SHA256 `61661c26b8e7133c5149fb71165a2cc8c492db9ab1794a1fd84b437533ef8431`。
- 对原 `wine_tipped_staged_axis.6F0tbv4z` 配方的货位上方悬停接续落地。三种高度都完成连续下降；旧滚动件开爪规则要求任一侧松开时立即双侧无接触，在一个侧偏假设拒绝。证据 `wine_landing29.pyRV1jP6/work/full_shelf_visual_readback.json`，SHA256 `15eba37053e0fc3417c21a932f34e461b2a0fcba0fd0838fbef45c2604b03106`。
- 对原货位附近、距直立不超过 0.25° 且所有重心投影余量至少 2 mm 的瓶底，用逐样本单调卸载替代滚动件的突然脱离判据：允许两侧依次失去接触，不得发生接触加深、重新接触或其他碰撞。3.85 mm 下降的 16 个节点通过，末点底面在层板上约 0.148 mm，名义最小承重余量约 16.73 mm；5 组位姿误差各 5 个落稳样本通过 86 个开爪采样及 13 个全开撤离节点。12 项测试通过，无仿真手臂、闭爪或松爪命令；仅落地/撤手几何配方，物理必须先确认触地和独立承重。报告 `wine_grounded_release29.3GBlZa9Q/work/full_shelf_visual_readback.json`，SHA256 `ca3c6a4e10def826f571010a25068d593a01305d5f8a36a5540816c0575a038c`。前段掌托转双指和物理搬运仍未验收。

### 当前分工与本轮复核

- **29：红酒瓶近瓶口接触复核，兼顾樱桃罐。** 用同一步的 RGB-D 瓶轴、瓶底估计与仿真物理触点比对，低位路线和横向补偿路线的掌部触点都集中在瓶底以上 289.2–289.5 mm，约为 310 mm 瓶高的 93%。以各自末段首次接触为参考，末次掌部触点的冲量加权货列横移分别约 0.74 和 1.25 mm；最后侧倾 0.577° 和 0.736°。这两条旧记录只用于诊断，未重跑或闭爪。下一对照在同一工位筛查瓶肩或瓶身可接触区，先过携物净空、浅掌托和双指承重检查，再接原货位的落地/卸载配方。证据来自 `wine_supported_lower_relief.04PorFAk/work/full_shelf_visual_readback.json` 与 `wine_supported_anchor_lock.3UCGlaYe/work/full_shelf_visual_readback.json` 的 `late_retarget_feedback`。
- **96：Lit 内指垫接触，其后做可乐瓶。** 固定原侧 −57° 进爪及原夹持带，绕夹爪闭合轴 ±6°，把旋转中心设在目标截面中心，保持径向插入量；不同于上一轮改变进爪方向。32 个候选中 16 个有合格逆解，两个方向各 8 个，都因指尖先接触未放行，首次违规深度约 3.005–3.852 mm。4 项测试通过，手臂/闭爪命令为 0。报告 `runs_96/lit_shoulder_bump_closure_axis.HHrTh48j/work/full_shelf_visual_readback.json`，SHA256 `72344ce3cad3089bba42139f3984417b6a48e18d1a3b3f1eb4bdec3d28fba13b`。停止重复调整接近角，下一对照应针对首触指尖的干涉位置验证先半开进爪、再对称闭合是否有净空；保持原接触门槛。可乐仍由 96 负责，接续外侧立柱和同列后件的退架净空问题。
- 两台共用冻结满架、原货位对齐和同一套验收标准：RGB-D 锁定目标，实际夹持或承托，邻物不被推移，回到原货列允许区域，松手后站稳并安全撤离。各自在本机文件系统保留独立结果，阶段通过后交换配方做独立复放，不改 OPERATOR 上的原交接包。

### 29：内倾后承托短推

- 同一红酒瓶、第 4 层第 1 列第 1 排和原 `nudge` 扰动，扰动帧与第 9 段内倾帧均与冻结参考 SHA256 一致。RGB-D 测得保持掌托的内倾约 6.397°。3 mm 向架内短推在三组视觉假设各通过 49 个几何采样（含路点间中点），最大掌部预测接触深度约 0.514 mm。物理仿真到第 14 条短推指令触发原姿态/平移联合保护；仿真读回总倾角由 6.460° 增到 6.749°，仍有掌托。双头 RGB-D 拟合瓶底深度从 −264.736 mm 到 −264.751 mm，无可确认的向内进展；邻物最大累计位移约 0.008 mm，底盘最大位移约 0.002 mm。未闭爪、未撤掌，未通过归位或站稳。
- 首次进入短推执行前报 `execute_checked() got an unexpected keyword argument 'trace_palm'`，未发短推指令，原 `wine_rolled_slide29.bSEYAQpS/motion.log` 保留。只移除旧执行器不支持的记录参数后，3 项测试通过，在新目录完成上述物理复核。正式报告 `wine_rolled_slide_compat29.eVV41L4e/work/full_shelf_visual_readback.json`，SHA256 `05913a2d9a18cbfeae9cc93194585a2090db214a3679d94a11008796c8943db1`；末帧 `GenericRedWineBottle_nudge/after_rolled_slide.npz` SHA256 `896c27095957b4648a7a017dbe07e632562d80e4209e2e3e3fc33a8669225d77`。本任务仿真已退出。
- 不继续增加高位直推行程。用已归档的承重足迹和五个候选轴向重心做准静态估算：高约 289 mm 的水平推触，压力中心到达承重区内侧边界时，推力仅约为瓶重的 2.7%–6.5%；若在 100 mm 高度施力，同一几何下估计约为 7.7%–18.8%。这是力臂对照，并非实测摩擦。下一步先检查更低的瓶身接触面能否从现有掌托姿态连续到达，检查过程中保持层板与掌部接触、邻物净空和原倾角保护。

### 29：原始外倾姿态的掌托与双指筛查

- 原始扰动帧 SHA256 与原批次一致。外倾约 22.2° 时，仿真记录起始掌部接触冲量约 0.01296 N·s，触点对应 RGB-D 瓶轴高度约 293.8 mm。用 RGB-D 位姿比较规划与 PhysX 几何，两者均给出名义约 0.352 mm 的浅接触；用仿真物体真值位姿作离线对照，刚体凸包间仍有约 0.016 mm 间隙。接触求解器确实有载荷，不能用“碰撞规划返回空”替代撤掌实测。真值位姿只用于审计，没有进入候选筛查。
- 起始掌托下直接筛 24 个候选，均未通过。根据瓶轴在掌坐标的读数，完全对齐需绕闭合轴约 74.75°；独立筛查 12 个较小分段候选（约 33.6°、44.8°、58.3°），其中 6 个入口几何不适合夹持，其余也没有通过浅掌托与双指闭合的组合检查。两次累计 5 项测试通过，没有下发手臂或闭爪。证据 `wine_initial_support29.RpiJGRBw/work/full_shelf_visual_readback.json`（SHA256 `85dfc52fed612dc90f0b4ea43b1dd50f0fb3e7d03b3539dc52c09c8ee626ddc4`）与 `wine_initial_axis_stage29.DxVNjFIq/work/full_shelf_visual_readback.json`（SHA256 `e3cb37f828d9709d91852f60113d38abb9f82b9f57f6b9d7d40a6b73740f0305`）。不继续把高位掌托当作闭爪中心，优先寻找低位瓶身接触或独立承托。
- 红酒瓶、樱桃罐的三视角实测阶段短片在 `recovery_video29.0ZbWwSFP/video/recovery_checkpoints29.mp4`，20.5 秒，30 fps，615 帧。是实际仿真检查点的定格串联，不是连续录像；同目录 JSON 记录每个画面的源帧与 SHA256。两件物体均未达到完整归位和放手站稳。

### 29：沿瓶轴降低承托点与静止对照

- 同一红酒瓶、第 4 层第 1 列第 1 排，扰动帧 SHA256 仍为 `7b2bb449b9104aa83be65aa0d367dbd7ffadedb0d0d062748ee31df05e67eed2`。从 RGB-D 名义浅接触几何估计实际掌托点，并用该点而非掌部原点定义下移。8 mm 固定腕姿或跟随瓶体轮廓法线都未使整个接触区下降满 4 mm，12 mm 跟随法线没有连续浅接触路线。12 mm 固定腕姿找到 47 条指令的路线，三种视觉位姿假设各通过 94 个路径及中点检查，终点预测接触区最少下降约 10.56 mm，峰值掌部预测接触深度约 0.428 mm。
- 物理执行第 5 步触发 0.7° 侧倾保护，RGB-D 独立读回侧倾约 −0.725°，邻物最大平移约 0.006 mm，仍有掌托。没有执行全段、闭爪、松手或归位。报告 `wine_lower_palm29.lVeJya8A/work/full_shelf_visual_readback.json`，SHA256 `f0577e5c8962f634616bae7e5d10b548b70b2b4a705c0dbb2f93132cff57b0fe`，停机相机帧 `GenericRedWineBottle_nudge/after_lower_palm_29.npz` SHA256 `0b7a43ca8015d15888ed7a7402c4d171ac2cb6186488dc39f19661e4a3b9bd89`。
- 匹配场景、起始画面、视觉位姿和时间预算，仅把 47 条下移指令换为定姿（加 12 步保持）。59 步完成，仿真实测最大侧倾约 0.467°，末帧 RGB-D 变化约 −0.463°，保持掌托，未触发保护。两轮各 2 项测试通过，仿真退出。对照 `wine_lower_palm_stationary29.mM18PFg9/work/full_shelf_visual_readback.json`，SHA256 `1096369f70b1404f529d0476fd89e9dc6b795f77d6dd2f93d94b6678454bdcb4`。有起始漂移，但高位定姿和下移的侧倾响应不同。下一检查应区分短段中的掌托触点侧滑与瓶底旋转，先验证能减少横向拖拽的接触路径，不延长原下移。

### 29：接触点转腕和层板支点对照

- 在同一外倾瓶姿用 RGB-D 推定掌托点作转轴，不向下拖动原掌部接触点。−4°、+4°、−8°、−12° 的三种位置假设能连续维持浅掌托，原触点的预测货列方向漂移至多约 0.266 mm，但终点接触区向瓶口上移约 1.4–13.7 mm。+8°、+12° 两条均在约 +5° 失去合格的连续逆解或浅掌托。6 条均未放行、无手臂及闭爪命令，3 项测试通过。报告 `wine_anchored_contact_roll29.oeGfUCeT/work/full_shelf_visual_readback.json`，SHA256 `7e30a8d044e74dfe29aca3e8bc4a7671d1bcbd08bf3cfd15a2f81193ab0217bc`。
- 只加离线受力记录，重放原下移与定姿两轮；原扰动帧 SHA256 一致，分别复现第 5 条指令保护停止、59 条定姿指令通过。受力数据仅用于诊断，未馈入控制。比较两轮共同的前 23 个物理子步：掌部货列轴平均力约 0.0614 N/0.0620 N，相对层板受力中心的平均深度轴力矩约 20.57/20.91 mN·m；平均掌部横向力没有增加。第 19 子步两轮的侧倾已相差约 0.270°，层板受力中心仍一致；第 23 子步下移轮侧倾 −0.730°、定姿轮 −0.294°，下移轮的层板受力中心同时出现约 34.17 mm 横向切换，定姿轮支点不变，未记录邻物接触。先有侧倾差，再观测到支点跳变，不能把跳变单独判为起因。
- 4 项测试通过，两轮均未闭爪或放手站稳，仿真已退出。日志目录 `wine_palm_load29.4GQTdgOx`，`lowering/GenericRedWineBottle_nudge/offline_palm_deck_load.json` SHA256 `42590c4be0cdff25ad186e19194a72641b708f9bac72eb456f7d4110f86d8375`，`stationary/GenericRedWineBottle_nudge/offline_palm_deck_load.json` SHA256 `830f4569bd119c81a0ddd204b03b24e6982016101b39c1263ddf9db941ad3fe3`。下一步优先建立可持续的层板承托区，再做低位接触交接；不再只扫上部腕角或按平均横向力做抵消。

### 29：红酒瓶内移与扶直的完整几何路线

- 仍从同一 `nudge`、第 4 层第 1 列第 1 排启动，复现 9 段内倾后的 6.397° 姿态与原始 RGB-D 帧哈希 `33340b6c32dd0f6f2088491516324490ab90d379fd43d07d0aae502c5108e6ac`。1.5–2.5 mm 内移配 ±0.2/0.4° 倾角的 12 个局部候选，预测最小承托余量最多改善 0.094 mm，低于原阶段放行要求，无新段动作。2 项测试通过，报告 `wine_deck_step29.NhFUEmth/work/full_shelf_visual_readback.json`，SHA256 `45721bbf1ce1737b9f45adea7d102a9d924c2f638f9786bb1db3fbbde5b3ab07`。
- 全路径几何对照：只先扶直，最小静态承托余量会从约 −7.74 mm 降至约 −14.06 mm；保持 6.4° 只内移，短程不能扩大当前有效支撑区。改为一边内移一边减少倾角，最终货架深度对准原货位。30.30 mm 路线的 30 个新增逆解节点与中点全部通过三种横向姿态假设的层板、邻物和浅掌托检查。深度误差另按 ±0.5 mm 分别重算承托区；五个轴向重心假设下，路径最差约 −7.762 mm，终点最差约 +16.238 mm。3 项测试通过，仍有掌托的旧前缀之外没有下发新路线或闭爪，尚无物理归位、放手站稳结果。报告 `wine_deck_return_preview29.itlJwAwb/work/full_shelf_visual_readback.json`，SHA256 `f20c7144afa38ccadc890a3b16b862609b29122d8164db206f10dd43f0269d1b`，包含完整关节和瓶姿路点。
- 下一步从实际 6.397° 的 RGB-D 与同一关节读回出发，按限速/限加速度把前两个节点细化为短段，逐采样复核支撑和避障，再比较实测瓶底内移与倾角。每段重新取像；没有跟随、失去掌托或出现侧倾立即停。尚未跨过独立承托阈值时禁止撤掌。完成原货位容差和持续站稳前，不记恢复成功。

### 29：实测原路线前段并修正掌托运动方向

- 原完整路线只实测前两节点（瓶底计划内移 2.02 mm），原始扰动与 9 段内倾的 RGB-D 帧 SHA256 均一致。18 条限速指令和中点对三种假设各 36 次几何检查通过。实际完成 18 条运动指令后，在保持阶段第 28 条指令触发原姿态/平移联合保护。仍有掌托，未闭爪。RGB-D 瓶底读回内移为 −0.106 mm（没有向内跟随），视觉扶直量约 −0.030°，邻物最大累计位移约 0.002 mm。4 项测试通过。报告 `wine_deck_return_prefix29.hSAHTlpp/work/full_shelf_visual_readback.json`，SHA256 `032d82724e0708be445bef4e1e065dd41bd01e249defa330b77f8a58c0232f61`；末帧 `after_return_prefix29.npz` SHA256 `4635c75df2cd47b7c99815cf11cd54e4f6dcac87a63b78847bf134ca3d2024ec`。
- 由两帧腕相机外参对照：腕部实测转角约 0.426°（计划 0.427°），腕相机向过道移动约 0.849 mm（计划 0.831 mm）。不是手臂未执行：对约 290.5 mm 高的掌托点，原计划前两节点实际上向过道退约 0.142 mm，无法从该接触方向提供向架内推力。修正规划要求每个节点的掌托点向架内至少推进 0.04 mm。
- 新路线保留约 1° 的终点内倾，前两节点预测掌托点内移约 0.196 mm。前三种假设的端点及中点累计通过 26/30 节点；第 27 节点在 −1 mm 横向假设下触及同列第二瓶，网格重叠约 2.83 mm，未放行。已通过的第 23 节点距名义位置约 7.07 mm，最差承托余量 +2.30 mm；第 26 节点约 4.04 mm、+9.43 mm，预计内倾约 1.72°。这两点只作中间承托候选，须再核数据集位置容差与实测落稳，不能替代正式归位。5 项测试通过，修正版未下发新动作。报告 `wine_inward_palm_preview29.ZIS9J7jo/work/full_shelf_visual_readback.json`，SHA256 `11db53626bd7ba9d04da6a5a1e129a71f8d6921dd32702eb8f4917d2279d3537`。后续应以相同输入重新保存通过的关节前缀，再限段实测，不执行第 27 节点。

### 29：向内掌托实测与同起点定姿对照

- 复现原 6.397° 内倾帧和修正后 26 节点，保留第 27 点后瓶冲突，已校验通过的关节前缀另保存于 `verified_prefix_arm_rad`。只放行前两节点：16 条限速移动指令及中点均通过 3 个假设（各 32 次采样），预测最大掌托接触深度约 0.515 mm。实际在第 20 条指令的保持阶段触发侧倾保护（从首次记录到停机，侧倾变化 −0.767°、前后倾变化 +0.019°）；仍有掌托。RGB-D 瓶底内移 −0.077 mm，无跟随。腕相机外参独立回算，近瓶口接触带向内移动约 0.149–0.220 mm，确认不是上一版掌托方向反了。未闭爪或撤掌。报告 `wine_inward_palm_prefix29.gCtaml6u/work/full_shelf_visual_readback.json`，SHA256 `eae56e7fc282b6a452f86e5ed313a5981383c221065b4d946957243d0dde8849`；停机帧 `after_return_prefix29.npz` SHA256 `fc83d5f985fbbe9cdabc115527d432909d3ca9e0f4931e11b8c39e24fd3b2d9d`。
- 定姿对照使用同起点相机帧 `33340b6c32dd0f6f2088491516324490ab90d379fd43d07d0aae502c5108e6ac`，用保持指令替代移动，完成计划 28 条、140 个物理子步。共同前 98 子步侧倾变化为 −0.036°，明显小于推进时 −0.767°；全程最大侧倾变化仅约 0.042°，掌托未断。6.4° 内倾姿态不是在短时静止下自行失稳，原单掌高位推进没有可靠侧向约束。两轮各 6 项测试通过，GPU 已释放。对照 `wine_inward_palm_hold29.D2CBOTnF/work/full_shelf_visual_readback.json`，SHA256 `1ae911b7c6bc927528eb8e09914c24c994a1f69c078c928fe636530ec5c2fd82`。
- 下一步不再增加同一单掌推进幅度；从此短时稳定的定姿，用瓶颈真实截面尺度检查能否先建立内指垫侧向约束，再做移回与落稳。29 的货架布局清单和 36 工位标定只提供名义货位和初始位姿，不提供红酒瓶训练集物体位置容差；距名义位置约 4 mm 仍按中间承托位处理。

### 29：定姿夹持和按指尖证据选择转轴

- 6.397° 内倾定姿，RGB-D 掌托点距瓶底约 290.53 mm；目录同带半径约 12.04–13.52 mm。固定腕姿，从实际单指开度约 46.34 mm 扫到可检验的下限，三个横向位姿均只在右指尖先接触并触发原穿透门槛。触点光轴深度分布约 27.22–30.71 mm，未进入有效内垫上限 26 mm，不能直接闭爪。2 项测试通过，闭爪命令为 0。报告 `wine_neck_handoff29.yfyi4MAT/work/full_shelf_visual_readback.json`，SHA256 `f66c87fdffdd6eae002d342bd7b9a5dd961ccf71b36306e7a149da4b2559fe3b`。
- 把实测右指尖触点绕视觉掌托点变换，单轴 ±8° 内无法给内垫留出预设余量，未下发转腕。3 项测试通过，报告 `wine_neck_pad_roll29.Zu0yETx3/work/full_shelf_visual_readback.json`，SHA256 `6845645b89ec3e9d617e2320b9f3ad5b73be851f2641c655e0b10c1946e0777f`。
- 按同一触点的横向向量求组合转轴，掌坐标方向约 `[0.536, 0.844, 0]`。6° 路线对三种位姿各 168 次扫掠通过浅掌托，最大预测深度约 0.590 mm；但重新做闭合碰撞检查时，新首触仍在右指尖区，范围 26.90–30.70 mm。旋转旧触点位置的几何估计不能替代重新闭爪扫描。8° 路线第 36 条虚拟指令超出其原掌托接触深度上限，未进入闭合。4 项测试通过，新转腕与闭爪指令均为 0。报告 `wine_neck_coupled_pad29.sQjsq51O/work/full_shelf_visual_readback.json`，SHA256 `a0a089e8289e0bf0b7409f4430ab4438f611d8aadb516f833ca5017ecf1ef6cc`。下一试验应在瓶体坐标下区分最先碰到的瓶颈、瓶肩或瓶身部位，重新设计进爪接触带，不继续加同一个转轴角度。

### 29：按瓶体坐标定位右指首触

- 用三组 RGB-D 瓶姿将首次碰撞换算到瓶体坐标。固定腕姿时，右指先碰到距瓶底约 213.90 mm 的瓶肩下缘（目录半径约 25.5 mm）；组合转轴 6° 后，首触仍在约 213.43–213.50 mm。原掌托点约 290.53 mm，目录窄颈区从约 222.81 mm 开始。基于触点最小高度和 2 mm 余量，沿瓶轴上移约需 10.914 mm，仍在掌托点可用上移的几何范围 17.469 mm 内。6 项测试通过。报告 `wine_finger_band29.tBNyIsrA/work/full_shelf_visual_readback.json`，SHA256 `22d8c93a0c90f8d82c79bfdd323994b8a84821f2f165551694863935cf4b6253`。
- 筛查约 10.914/14.914 mm 两段沿瓶轴抬腕，按目录半径变化补偿掌托径向位置。两段关键帧都到达终点，但加密扫掠分别在第 50/60 条虚拟指令碰到原有掌托深度门槛（约 0.616/0.666 mm），未进入闭爪筛查。7 项测试通过，新增抬腕与闭爪命令均为 0。报告 `wine_raised_neck_band29.lckQXPTr/work/full_shelf_visual_readback.json`，SHA256 `1801eb3331dc9391464814e403e070696b0fa6b6ca310b4c40b0f5861ec6cc8d`。下一轮先用同输入检查这两个端点的双指闭合；仅在端点能越过瓶肩并获得共同内垫接触时，才局部修补原浅掌托约束下的中间路径。

### 29：抬腕终点与横跨瓶轴的夹持对照

- 从同一 6.397° 内倾与原扰动复现两种抬腕端点，先检查闭爪。10.914 mm 抬腕后右指首触高度约 224.30 mm，14.914 mm 后约 228.34 mm，都已越过先前的瓶肩下缘；但末端指尖接触仍约 27.13–30.70 mm，超过内垫上限 26 mm。两端都没有共同双指内垫路径，因此未再修中段、未下发抬腕或闭爪。7 项测试通过。报告 `wine_raised_neck_terminal29.BMKCljVx/work/full_shelf_visual_readback.json`，SHA256 `c727621d243d406210e97bec80e307c4d8287dcbd9f7db9cd1e586295cc0ed89`。
- 对两个抬腕终点，沿实测瓶轴求从当前伸入方向到横跨瓶轴的最短转腕，完整转角约 46.50°。每端检查 60%、80%、100% 三档，并重新求逆解、扫指垫与浅掌托。完全横跨的两档都被浅掌托限制拦下；60% 和 80% 存在保留浅掌托的解，但闭合预演仍由指尖碰撞拦下。6 个终点无共同双指夹持，未下发新动作，8 项测试通过。报告 `wine_transverse_neck_terminal29.CCdzIAls/work/full_shelf_visual_readback.json`，SHA256 `1de8246eb7fa7ab408809491c0dc79881f3711b212f625ae913eb17cd45b029a`，仿真已退出。下一步不再要求原掌托与完整双指夹姿一步同时成立，先验证有层板承重时，能否以原单开合指令建立一个内指垫侧向约束，再有保护地交接到双指夹持；仍须完成原货列内定位和松手站稳才算恢复。

### 29：右内指垫的共同闭合终点与浅掌托进路

- 从旧横向夹姿报告中选取已有右内指垫见证的姿态：抬腕约 10.914 mm、横跨瓶轴目标的 60% 转角、向外补偿 0.5 mm。停止在危险接触之前，三个位姿假设能够共用同一条 122 采样的对称开合轨迹，终点单指开度约 28.252 mm，右侧接触位于有效内指垫，另一侧未触发碰撞，掌托深度约 0.164–0.183 mm。此验证只证明单侧约束，不等同双指夹住或可承重。首次报告读取因缺 `json` 导入在仿真前退出，补齐导入和回归测试后，新目录端点结果为 `wine_single_pad_transfer_retry29.0pYL1YRD/work/full_shelf_visual_readback.json`，SHA256 `99403f1826cc41c455f1f49b8eb73e9d4a1b9806e7aa1340236e6bbaf5ee1267`。
- 保留同一端点与浅掌托关键帧，逐点停顿需要 391 条指令、超过 360 条上限；连续重定时在原 0.088 rad/s、0.248 rad/s² 限制内使用 246 条指令。三组位姿各 492 次节点和中点检查全部通过，最大预测掌托深度约 0.577 mm。9 项测试通过，保存完整手臂路径及共同夹爪路径。报告 `wine_single_pad_timing29.qtMw0xmF/work/full_shelf_visual_readback.json`，SHA256 `9f75f554922a924f64e1095b1befbff364636e810a239b4f90542b97bd11712a`。同一内倾起始 RGB-D 帧哈希一致，新路径和闭爪尚未下发，仿真已退出。下一轮从同一工位分段执行抬腕，分别核对实时目标、浅掌托、邻物和侧倾；实际到达前不开始任何闭爪，右指接管后才验证双指与归位。

### 29：右内指垫进路实测，保护在修正前触发

- 从同一第 4 层第 1 列首排、同一 `nudge` 和冻结的 6.397° 内倾帧启动。固定和自适应两种模式均实际执行 6 条新开爪腕部指令，仍有掌托；侧倾相对变化约 −0.109°、邻物最大位移约 0.006 mm。新 RGB-D 拟合瓶底中心相对起点变化约 0.318 mm，其中高度约 −0.313 mm。第 7 步前，名义掌托深度估计 0.636 mm，超过既有 0.600 mm 起始门槛。无第 7 步、闭爪或松手动作。
- 自适应模式在判定当前起始掌托是否合法后才算向外补偿，因此两轮都在进入补偿之前停下。这不是补偿路径已执行且无效，也不是侧翻。后续不要从停机帧直接绕开门槛重启；应在仍合格时先留出接触余量，验证较早的短步反馈和转腕过渡，满足原扫掠、夹持及撤掌标准才继续。
- 9 项测试在两轮各通过一次，29 仿真均退出、GPU 无本任务进程。固定版报告 `wine_single_pad_physical29.eIrsDSYh/work/full_shelf_visual_readback.json`，SHA256 `f020378a1d9688c249eb8a49a09706686d157cbeb656afc0fac804ff2c002b7b`；自适应版报告 `wine_single_pad_adaptive29.pW0kPhPh/work/full_shelf_visual_readback.json`，SHA256 `58224fd0ab6b8bd5d8f135c2ad66d4282b388d330ce662cb133ef781b944f98e`。

### 29：提前减压和左右相机独立拟合

- 从同一 6.397° 瓶姿开始，12 步向外减压 0.120 mm；三组各 24 次扫掠均保持浅掌托，预测终点最大约 0.413 mm，实际掌托持续、侧倾仅变化 −0.032°。保持偏移转腕，按 3 步取像；再走 6 步后，下一段实测 RGB-D 起始接触深度估计 0.651 mm，过原 0.600 mm 门槛。总计 18 条手臂指令，未闭爪，邻物累计最大位移不到 0.005 mm。报告 `wine_single_pad_unload29.4fMQXnCX/work/full_shelf_visual_readback.json`，SHA256 `4a555c5f9df48ec372ff49d8285aea05f6ffc1b1a1f1ee2bed68c7182c28a8f3`；9 项测试通过，仿真退出、GPU 释放。
- 同一跨相机目标分割按左右头部相机重新拟合。最终帧两路各有 106、84 个目标点，各自的侧倾增量为 −0.366°、−0.338°，共同支持向同侧转动，不是仅合并拟合跳变。高度变化两路分别 −0.289、+0.032 mm，不作为确证。上一帧两路侧倾仅约 −0.018°、−0.041°，变化集中于转腕第 4 至 6 步。下一轮优先在此区间按接触法向和实时侧倾限制增量，必要时改转轴或建立独立横向支撑；不继续只增加初始退让，也不放宽接触门槛。

### 29：限制掌托点横向位移

- 用实测腕相机外参回算，首个侧倾区间的瓶颈接触带内手腕固定点横向进约 +0.045 mm（在约 280–301 mm 高、不同径向点估计下一致），并非瓶身同幅度同向运动。用初始 RGB-D 拟合和目录网格求掌托点，修正轨迹初段该点的横向漂移，逐步撤去修正，保留原夹持终点。前三段仍由实际视觉、碰撞与支撑门槛放行。
- 限速后轨迹为 296 步，前 8 个采样预计横移最大从 0.0274 mm 降至低于 0.0001 mm。实际完成 12 步减压及 6 步转腕，侧倾约 −0.213°，小于上轮 −0.352°；下一段接触深度估计仍为约 0.607 mm，超过原 0.600 mm 上限，未闭爪。包含锚点修正和重定时两项改变，不能把变化只归因于其中一项。10 项测试通过。报告 `wine_single_pad_anchor29.YC9rykXZ/work/full_shelf_visual_readback.json`，SHA256 `e6033297a49a5d728b49f883e2b76085e30a43ef593fc1bcef5b91ad0710287c`。
- 同一修正轨迹仅将初始退掌从 0.120 mm 增到 0.160 mm。第一段预测最深终点 0.379 mm，实际仍持续托住；转腕 6 步后侧倾约 −0.224°，下一步接触估计 0.610 mm，仍过上限。两轮都在 18 条手臂指令后退出，不再单独加大退掌。应将抬腕和改变指向拆成独立分段，先验证新支撑姿态能保持，再做指垫接管；不能把更浅的静态起点当作转腕中始终有余量。10 项测试通过，GPU 已释放。对照报告 `wine_single_pad_anchor_reserve29.XwSBTwpS/work/full_shelf_visual_readback.json`，SHA256 `c8f0320c42b359b1dc12235d2d685879cbe9ef819dbedab6def8488ddea5b085`。

### 29：拆分沿瓶轴抬腕与转腕

- 将已验证端点所需的 10.914 mm 轴向移动拆成六段，每段约 1.819 mm，先保持腕部朝向，再以抬腕后的 RGB-D 单独规划旋转和闭爪。第 1 段三种位姿各通过 24 次节点/中点扫掠，最大预测掌托深度约 0.581 mm。实际执行首 3 步后，新的 RGB-D 掌托深度估计 0.656 mm，超过原 0.600 mm，停在第 4 步前；没有转腕和闭爪。侧倾变化约 −0.088°，仍有掌托，邻物累计最大位移不到 0.003 mm。根据腕相机外参回算，瓶颈接触带沿瓶轴移动约 0.120 mm、同时向瓶身偏约 0.023 mm，实际腕部角度只变了约 0.008°。说明单独抬腕也会出现接触变深，不只发生于横向转腕。11 项测试通过，仿真与 GPU 任务退出。报告 `wine_split_handoff29.jId3Sq7I/work/full_shelf_visual_readback.json`，SHA256 `aa8672165956338d450e8615ce6bfef66af83214bc17da90caa5a4dafaa5b73d`。
- 保留沿瓶身轮廓的标称路径，禁用额外向内补偿做对照。首段约 0.909 mm 的中点有浅掌托解；到 1.819 mm 的终点时，6 种补偿在三个横向假设下共 18 次均因无掌托接触拒绝，而非逆解或分支失败。没有执行抬腕前缀或闭爪。11 项测试通过，GPU 释放。对照 `wine_split_outward29.4bka9kHv/work/full_shelf_visual_readback.json`，SHA256 `2af90bf159b6d686e1853d49c1dc91b616e6338123f74e50de17ff5b8742fd2c`。现阶段向内补偿与完全禁止向内补偿都有反例；下一步应换承托/侧向约束方式，不在同一高位掌托上反复调阈值。

### 29 / 96：分工恢复与逐关节货列约束

- 29 红酒瓶：保持层板和手掌双支撑，筛右指尖在肩部作不承重限位。三个姿态的首触深度、位置进入筛查，但径向接触法向的横向分量为 −0.952 至 −0.965，会推动瓶子向已观测到的侧倾方向，并非侧向约束。没有闭爪，13 项测试通过。报告 `wine_tip_guide29.wRyE2uoH/work/full_shelf_visual_readback.json`，SHA256 `042f63aae0e4744d2fc9b32f63704c94ddf47c21019fc1106bc33411fdae2147`。
- 96 Lit：原可达转腕方向的 24 个精准进深修正版均无满足碰撞约束的逆解。报告 `lit_optical_insertion96.DYkrJpmH/work/full_shelf_visual_readback.json`，SHA256 `3b6dbff9abc569bdd496c41f178632aaf564a1bbd302cca415c499cfcd4ad164`。原 96 依赖问题只出现在独立预检和调用入口，已固定兼容版本，未覆盖旧结果。
- 新约束用冻结场景的架前、架后、邻列净空中线和上下层板定义货列。每个七轴关节子连杆和夹爪的局部坐标系都转换到货架坐标，逐采样检查进入架前平面的关节位置和相邻关节连线；靠侧边、上下或后壁至少留 2 mm。在路径的起点、关节点及中点全部检查，连杆实体厚度和物体避障仍由原碰撞系统核验。96 在候选逆解、开爪路径和搬运几何中执行；29 的物理仿真在发命令前检查计划并在每个控制步读回。
- 96 对同一 Lit 扰动用已有可达角度复核：16 个有逆解，右侧货列禁区拦下 8 个（腕部连向夹爪，最差低于 2 mm 余量约 0.548 mm）；其余 8 个仍过不了指垫检查。9 项测试通过，未下发新动作，GPU 已释放。报告 `lit_reachable_frames96.s2nlU7Z1/work/full_shelf_visual_readback.json`，SHA256 `f29a86c1effd399cda5a52cc989afad99fd302945ca75cfd326ab4df98d30591`。
- 29 在红酒瓶物理步骤启用逐关节计划和回读检查：23 段合计 817 条手臂指令通过；这些步骤的关节和夹爪坐标系原点均未进入架前平面，指尖与瓶子实体接触仍由原系统监测。抬腕复现首 3 步后因原掌托上限停止，未闭爪。15 项测试通过，两台仿真均退出。报告 `wine_shelf_frames29.Hr4iodgj/work/full_shelf_visual_readback.json`，SHA256 `a23fa010f71422e8e40ba3d7f534c71df9456e05b5fe32fc4c7f8e5d09dc8cec`。

### 瓶类首版：分段扶正、重新观测，再按放置端反推夹持

- 32 的 D133 源码 `natural_recovery.py` 确认了测开爪间隙、修改夹爪中心并重新碰撞检查的做法。移植动作顺序和证据标准，不移植杯子的尺寸、受力、腕角。该杯案例本身的原始最终挂杯指标未成功，不计瓶类成果。瓶子要分别记录指垫与掌托释放、层板承重、原货列和撤手后独立直立。
- 29 红酒瓶左侧限位：虚拟单指首触开度右 38.902 mm、左 22.084 mm。横移 5 mm 后仍是右指先碰；横移约 9.91 或 10.91 mm 能让左指在各个视觉假设下先接触，但三种假设没有共用的浅触夹距。记录 `wine_opposite_guide29.zbInknBQ`、`wine_measured_guide29.XDqZr3pl`，没有执行闭爪。按照 D133 先移动到开爪观察位、再重估夹距；9.91 mm 路线三组各 34 次扫掠通过，仿真实际执行首 3 步后因掌托接触未持续停止，尚未到观察位。记录 `wine_guide_observation29.QjaszMhP/work/full_shelf_visual_readback.json`，SHA256 `b678de37a37798ad2ddac8289f38b6a53e68449fb5c8f363877f7826f11c5cfc`。
- 96 可口可乐瓶：原第 2 层第 1 列首排、同一外侧扰动的归档进爪在新逐关节约束下仍通过，但与曾触发邻瓶位移的轨迹完全一致，不直接复跑。更早进入 75 mm 直线段的 120 步替代路线和原夹持终点、离架旋正及回位悬停几何均通过。报告 `cola_long_staging96.TLok5c3z/work/full_shelf_visual_readback.json`，SHA256 `0f39a3d03766dac6446347fa1a18ada531770ccb9b077bbc5e745e854a65492e`。实测复核经校准、三组各 240 次开爪扫掠及逐关节检查后，在第 17 步停下，腕滚转关节跟踪误差 0.02646 rad 超过 0.025 rad，邻物位移 0、未闭爪。报告 `cola_long_physical96.8M0VEcED/work/full_shelf_visual_readback.json`，SHA256 `cf26b53f8d2113b32469875dff0012fc6ba361b5da668f75db0adb9605954b4b`。初次启动的 `sim_config` 兼容错误发生在仿真前，普通步长改用入口默认值后验证；未改系统或仿真频率。
- 96 同一新路径半速复验，三组各 480 次开爪扫掠通过；实际推进到第 49 步时腕滚转误差 0.025057 rad，仍超过原 0.025 rad 上限。没有闭爪、邻物位移为 0、无逐关节越界，GPU 已释放。下一步优先针对腕滚转跟踪调整连接段时序，再用新观测核对指垫，不能因几何回位通过而跳过实测。报告 `cola_long_tracking96.gsUSpGck/work/full_shelf_visual_readback.json`，SHA256 `14ef5c79fd58cfb67ce0b39cac6e009d544f38f7b387ad72262b9f05d504db4d`。
- 96 三倍慢速：腕滚转跟踪峰值约 0.022935 rad，全途中两次 RGB-D 检查确认目标。第 281 条进爪指令时同列第三瓶位移 1.678 mm，仍触发 1.5 mm 保护，未闭爪、未归位。报告 `cola_long_tracking3_96.mLEDnZgU/work/full_shelf_visual_readback.json` SHA256 `732844e7f1e0c6f4c173f423148f8bd8695e941d80e172f77aac6e05f2f213ba`。同扰动和数值时钟、368 条静止指令的对照中，该瓶位移为 0；说明不是经过相同时长必然发生的沉降，是否发生直接碰撞仍要看原始接触记录。报告 `cola_time_matched_hold96.JoAG6Ync/work/full_shelf_visual_readback.json`，SHA256 `1a0dab29c0035f1b67d1477698a62846969c6cfae7b3643d828c7455cd0616c8`。
- 29 直线观察位回读：第 3 步腕部横移约 0.217 mm、转角约 0.021°，瓶身中心位移约 0.071 mm；该段报告有轻微掌托冲量，但终点没有掌托。固定腕姿追随瓶身轮廓的三组新路径在终点预计过度接触（至少一组见证约 12.37–15.79 mm），未执行任何新增横移动作。报告 `wine_contour_guide29.m1ztUIyN/work/full_shelf_visual_readback.json`，SHA256 `a42f75b3a373d07942a063ec9719a4f7d5c87a0a9c89f66443fcc90a30270905`。
- 29 重新以实际掌托点而非腕坐标原点做圆弧，随轮廓转过半程所需腕角，保留光学视角用于后续辨识。原推压过深的失败改为在 75%–87.5% 路径处无法覆盖三组假设下的共同浅掌托窗口。未执行补充横移动作或闭爪；20 项测试通过，GPU 已释放。报告 `wine_roll_contour29.tmbrxCye/work/full_shelf_visual_readback.json`，SHA256 `9d7aae9eab67253393b91e5ba46276e01bfe219d79546d77a871ca3eff2698e2`。
- 96 在第 281 步复现相同的 1.678 mm 停止。保存最后 150 个物理子步的原始接触（含零冲量点），第三瓶开始移动时和后续只有层板受力接触、与同列第二瓶有正间隙的零冲量候选；未见机械臂或目标瓶直接接触。位移主要向上（约 1.668 mm）。静置对照不动，不能归为自然沉降，也不能据此取消邻物保护。报告 `cola_long_raw_contact96.B6Oybgpd/work/full_shelf_visual_readback.json`，SHA256 `acc8e28ff51616fbab53faeacadb17abf99d89b3ed1270d400316364590d141b`。
- 96 用相同取像时机到第 251 条指令后保持现有臂姿；其后实际关节最大变化 0.002095 rad，第三瓶仍从第 252 步开始移动，到第 281 步的位移和连续推进对照一致（1.678 mm）。说明触发状态在继续推进前已经形成，暂停不是补救方案。下一轮把替代进路放到第 251 步之前，或用同时间的远处取像对照查仿真触发条件；保持原保护。报告 `cola_near_pose_hold96.ROSf2BlX/work/full_shelf_visual_readback.json`，SHA256 `d746ce34797e7a30ddddddb9a48f82c7de22d361623da8babba6af183e2eea4c`。
- 96 将取像改到第 154 和 223 步，均确认目标，但邻瓶仍从第 252 步开始偏移、在第 281 步到 1.678 mm。报告 `cola_early_frame96.PKGjBzEu/work/full_shelf_visual_readback.json`，SHA256 `af6baa0c087a5dace7c24d16c82afc03ff17fd42a1ec8acbb6b4496751226680`。改成 110 mm 直线段，连接采用碰撞规划器，271 步虚拟开爪路线和回位悬停均通过，最终夹持姿态与 75 mm 版一致。实测第 703 步出现邻瓶位移，到第 732 步停下（1.774 mm），无逐关节越界或闭爪。两条路线的实际触发姿态七轴最大差约 0.00048 rad。报告 `cola_far_physical96.HqaCv1gy/work/full_shelf_visual_readback.json`，SHA256 `2e90b6a3c6839b6f4da31f95354556bd45c38855035e8a427a3f72fef2a0f99a`。
- 96 在同一末端邻域短程绕行，腕滚转最大偏置 +0.060 rad 并在到达抓姿前撤去。新的实测触发腕滚转比原路线不同约 0.0594 rad，其余轴差均小于 0.002 rad，第三瓶仍触发 1.595 mm 停机，无闭爪。仅改腕滚转无效，下一轮应针对上游肩肘构型检查。报告 `cola_wrist_bypass96.99wpgbas/work/full_shelf_visual_readback.json`，SHA256 `202e19c70cae24216d9c91d43a5eebcd58abf8e706498a0e4a6629c3b3b64b8b`。
- 96 回位底面距层板约 4.0 mm，三组下降分别通过 16/17/17 路段。直退 13.5 mm 处失去连续逆解，斜向最多 15.4 mm。向本列横偏、抬腕各 4 mm，并在初退 6 mm 后渐加 −8° 偏航，找到 25 mm 连续逆解并通过逐关节检查；完整释放扫掠在初始双指接触核查处仍拒绝。没有发释放或退手机械臂指令。报告 `cola_yaw_setdown96.1DxAf8gB/work/full_shelf_visual_readback.json`，SHA256 `cbaf2af600ee45208451150f61488a72e64853bb167ad7ce649c17786743220c`。
- 29 混合绕移与直移，在 68.75% 处丢失共同浅掌托，未发新增动作或闭爪。21 项测试通过。报告 `wine_blended_guide29.oor3JNVd/work/full_shelf_visual_readback.json`，SHA256 `db954d13d6d57dd14ad73ca7e3b09a429b27aa5786e3de7f4620b8c5b297ff26`。
- 29 在同一约 9.91 mm 的左指限位路线，以掌托接触点为轴，在过渡中分别加入 ±2.5° 俯仰，保持首尾姿态不变。两条均因在三种视觉位姿下无法延续浅掌托而未放行，新增横移和闭爪均为 0。22 项测试通过，GPU 已释放。报告 `wine_guide_pitch29.6Dw1YR2A/work/full_shelf_visual_readback.json`，SHA256 `0f10812bd051bc891b7c514452cb0c6110c4f48aa54567dba2a36858af0282cb`。下一轮换低位承托，不重复微调高掌托俯仰。
- 96 先保持夹爪路径不变，用七轴冗余在触发区偏移肘部约 15.91 mm；三种视觉位姿各 1626 次开爪扫掠通过，实测仍在第 732 条指令因第三瓶位移 1.774 mm 停止。报告 `cola_elbow_bypass96.XM9AwjVU/work/full_shelf_visual_readback.json`，SHA256 `e1b7a7fc5c6cbae178fe3f089c7e25776e13e8cb7ffb77b07c70f8ed75ed5ded`。
- 96 再把夹爪中段沿货架竖直方向抬高 8 mm，回到原抓姿；规划路线距原触发点至少 4.325 mm，通过逐关节约束和三种视觉位姿各 1626 次开爪扫掠。实测在第 737 条进爪指令因第三瓶位移 1.739 mm 超过 1.5 mm 保护而停，闭爪 0 次，未持物。12 项测试通过，GPU 已释放。报告 `cola_tcp_bypass96.KtfxdsKT/work/full_shelf_visual_readback.json`，SHA256 `dd9c6de657f7d3ae893ceb1452546c80ddfd29c459f926afcb64624b6aecfab1`。下一轮优先区分货架支撑和相邻瓶的接触传递，保留邻物停机门槛。
- 96 同一 110 mm 配方、等时长原位保持和远端空手运动分别执行 821 步，均在第 390/569 步取像并确认目标，邻物最大读回位移均为 0。远端腕部规划距离目标中心至少 221.0 mm，最大关节行程 0.748 rad，逐关节检查未进入货架，三种视觉位姿各 1642 次开爪扫掠通过。两项均为对照，不执行闭爪；各 12 项测试通过。报告 `cola_far_timed_hold96.qHQk2AcM/work/full_shelf_visual_readback.json` SHA256 `41740ab4543087794970e3909e34176bf7b62193ed5263a9068d4efd68e43614`，`cola_far_remote_motion96.9IcOclfF/work/full_shelf_visual_readback.json` SHA256 `170ff4ecb094affa0a16f6c1d198efbcb04443c00a85a0c3bfda421d1bd85c94`。
- 96 离线对比接近的原路线与抬腕路线：第三瓶向上超过 0.1 mm 分别在第 3511/3538 个物理子步；与第二瓶首次出现非零冲量分别在第 3527/3554 个物理子步，均晚 16 步。现有记录没有显示手直接碰第三瓶。时间、常规取像及远离货架的关节运动均未单独复现，后续固定同轨迹前缀记录层板和三瓶的位姿与相邻接触载荷，定位近架区间；仍不能把后续瓶间冲量当作首因，也不能取消邻物保护。
- 29 保持红酒瓶原外倾扰动，用视觉掌托点为固定点，筛选 ±6°/±9° 俯仰与 ±6° 径向转动组合；7/8 条几何路线到达终点，但在三种视觉位姿下承托带均未下降，最接近的候选仍约上移 1.3–1.6 mm；另一条在 60% 失去连续浅掌托。未下发新增手臂或闭爪，9 项测试通过。报告 `wine_low_compound29.wDwmrsht/work/full_shelf_visual_readback.json`，SHA256 `3288010dadc25557b923b41dd78b1b0a5bf8f64250b2b044de8558e033d31e8c`。不再对同一高位支点只加转角；改用不同接触位置时需同时保留旧支撑，或先证实层板可独立承重。
- 96 对原 8 mm 绕行的第 580–737 条指令新增只读物理审计。修正脚本入口后录得 790 个物理子步、0 取证错误；评测结果 SHA256 与无审计的原回放完全相同，仍因第三瓶移动 1.739 mm 在第 737 步保护停止。层板的世界位姿无变化，夹掌至层板的最小接触候选分离约 11.55 mm，手臂至三瓶、手臂至层板均无记录到的接触冲量。把窗口向前扩后，第三瓶已在第 3469 子步移动约 0.153 mm，第二、第三瓶首次非零接触冲量在第 3474 子步；后瓶间载荷并不是最早变化。首瓶最大移动约 0.037 mm，第二瓶约 1.319 mm。测试 12 项通过。`cola_near_contact_trace96.rXEnmrAL/near_contact.json` SHA256 `26e11ba1a1076aac6015b1053390f83b79a152939391c5ff9461e3220dd1b55d`。下一轮应隔离接触求解起因与瓶间后续放大，不能以沿用的保护被触发作为直接撞瓶证据，也不放宽保护。
- 29 增加同一 108 件满架的泉水瓶瓶身抓持入口，固定第 2 层第 5 列首排的示教工位。只有 RGB-D 核对目标仍倾斜且瓶底在可恢复货位窗口内，才进入逐关节、双指和搬运预检。0.195 m/s 等效冲量对照的采样倾角峰值 5.76°、末帧 2.62°，瓶底移动 0.728 mm，末帧也没有可靠深度拟合；0.290 m/s 对照第 5/10 步约 27.59°/115.70°，第 20 步掉出货架，末帧偏离起点约 0.687 m。两者均未抓取或闭爪，不计自稳或掉落为恢复。各 5 项测试通过。报告 `spring_body29.S2CYkRx7/work/full_shelf_visual_readback.json` SHA256 `dc4d4c100d74100e11b64156d079cb50eb5a58a0e2a9fdd6292894cbcb87d082`；`spring_body_pulse290_29.ox9Gr9bC/work/full_shelf_visual_readback.json` SHA256 `93163b35bdcc3932d326a2e59f4e9285f84122c749e4c3a2d96cedd87310e96b`。
- 96 独立数值对照：保持同一物理帧率、扰动、进爪轨迹、碰撞和邻物门槛；原始状态及规划通过后，只把同列第二、第三瓶的 PhysX 位置求解迭代从 15 提高到 30，并读回确认。12 项测试通过，新增 835 个子步审计无采集错误。两次取像均确认目标，但第 746 条进爪指令因第二瓶位移约 1.752 mm 停止，夹爪未闭合。原配置在第 737 步、第三瓶约 1.739 mm 停止。求解迭代会改变异常表现，没有消除位移，不把此配置作运行修复。报告 `cola_rear_solver96.ooFrHvRK/work/full_shelf_visual_readback.json` SHA256 `97c420aaa3e5cdcac42ff95d7f1c96b314a020fe848547c95e54153fafe2cfc6`；同目录 `near_contact.json` SHA256 `613021173b66b033b3f078b66c60d9f17da0f9e65c1103e6b13c030d01d55a48`。
- 29 朝外 0.240 m/s 等效冲量的单次中间对照也掉架：第 5/10 步约 15.53°/38.92°，第 20 步时偏移约 684.5 mm。未闭爪，5 项测试通过，停止反复增加该方向扰动幅度。报告 `spring_body_pulse240_29.Sj0pqNyW/work/full_shelf_visual_readback.json` SHA256 `078fa79fd0513e92481d3caf272af6eeaf507f3311572e08fd4f4870e3ed5f04`。
- 29 对三组各 6 张保存的 RGB-D 画面做原方案和新方案独立回算；新方案只在旧拟合失败且有两路种子时，扩展到当前深度帧内同一前排货位的连续表面。仍保留层板裁剪、深度边缘、多相机几何一致性，不使用仿真物体位姿驱动。0.195 m/s 末帧旧方案只有 42 个变化点未出姿态，新方案获得两路共 319 点，估计倾角 2.796°，独立仿真实测 2.620°；低于试抓条件，正确不进爪。两组掉架后的 8 张末段画面均未给出可试抓姿态。离线结果 `spring_visual_refit29.6dbvzt91/pulse_195.json` SHA256 `46ce405c8c9e36b51942449b99dd70aa2ea97f7d604afc365f94a23138d964ad`，同目录另有 `pulse_240.json`、`pulse_290.json`。5 项测试通过。这一视觉修正尚未完成带物动作验证。
- 96 原 8 mm 绕行路线再做两次只开放进爪的数值对照。腕、掌和指碰撞形状的预测接触距离分别从 20 mm 改到 10/4 mm，读回 `rest_offset` 始终为 0；无形状、层板、邻物位移门槛或执行指令改动。第三瓶仍分别在第 760/772 步位移约 1.774/1.595 mm 并触发原 1.5 mm 保护。各 12 项测试通过、闭爪 0 次。说明预测接触窗口影响触发相位，不能消除异常；不继续缩窗或把此数值改动当作恢复策略。报告 `cola_wrist_contact96.VmDMctA9/work/full_shelf_visual_readback.json` SHA256 `fe977f6219b6dce6b539c79e340e30490000a2ab885f5c644d0ead07caa3c6f4`；`cola_wrist_window4_96.gGO0uvps/work/full_shelf_visual_readback.json` SHA256 `526d6156b18a0c9fd31ad00cdf299ee63ba3a8bfef23924539cd0593e55ecfa2`，原始接触记录分别在两个实验根目录的 `near_contact.json`。
- 29 同一泉水瓶朝架内做一次 0.240 m/s 等效冲量，末帧留在原架、实测倾角回到 2.176°，瓶底相对原点移动约 1.616 mm，第二瓶位移约 0.108 mm，未执行恢复。报告 `spring_inward_29.MqrNTUE8/work/full_shelf_visual_readback.json`，SHA256 `57d8348461bebc50c93a69163811d1268e8802813333a8ab46b02866ab254617`。
- 29 另建 17° 斜靠初态，仅作仿真几何诊断，不计入物理碰撞回放。22/32/42 mm 向外偏置都与后瓶重叠，因此未设置这些初态；52 mm 通过 24 个邻物与层板的初始碰撞网格检查，瓶底最低带有 9 个点位于层板边缘内至少 2 mm。实际静置仍向外滑落，末帧距原位置约 572 mm，邻物最大位移约 0.080 mm，无手臂或闭爪。6 项测试通过，报告 `spring_staged_supported29.aC0YwVlO/work/full_shelf_visual_readback.json` SHA256 `b1c062ebec73e88d05b8ad80a4dcb479bb33a02f0178027389f36e66f1e8df75`。几何有落脚点不等于能提供静态承托，不再按同一角度反复筛泉水瓶。
- 29 红酒瓶从原扰动复现有保护的扶直，把夹持试验从固定终点改为初次扶正后及 9 段前滚后的 10 个独立检查点。9 个检查点在闭合时右指尖先碰肩部，首触距瓶底约 213.90–220.92 mm，其余一个触点不满足原浅掌托限值（约 0.605 mm）。未发现三种 RGB-D 位姿共用的双内垫闭合，未发闭爪；扶直段邻物最大位移约 0.0057 mm。15 项测试通过。报告 `wine_intercept_pads29.EEVaTWza/work/full_shelf_visual_readback.json` SHA256 `83627b2ef14eb12107eb33820b0d65b6d10d614b4dcbac792836a245648274d4`。提前闭爪不解决这个肩部干涉，需换接触方式。
- 96 恢复原 PhysX 设置，从开爪路径第 137 个采样开始向上及朝过道绕行，终点仍是原抓姿。两条原下降曲线虽有连续逆解，却分别在距离旧扰动点约 2.35/2.56 mm 处再次经过，达不到 12 mm 的绕行判据，未执行。报告 `cola_wide_evidence96.SQcOFIIk/work/full_shelf_visual_readback.json` SHA256 `6fcfe864d70784d40be2953d2e35899d6dd98ec29f9e3aba285cb82a23c358b9`。
- 96 延后下降后，抬高 38 mm、向过道退 24 mm 的路线距旧扰动点至少 12.121 mm，三组 RGB-D 位姿各通过 1626 次开爪碰撞检查，并通过逐关节货列约束。同一 27 mm 备选仍过近而拒绝。实际在第 793 条进爪指令因第三瓶位移约 1.739 mm 触发原阈值而停，闭爪 0 次。13 项测试通过。报告 `cola_late_descent96.ukyPkdEL/work/full_shelf_visual_readback.json` SHA256 `5f11b62479adc5e94e66ac5b9a26af7f1b703a7b3dd4b7edb4acbc273986c010`。近架异常不只在旧末端邻域出现；继续改变接近方向或抓姿，不把更晚停机当作恢复成功。
- 29 与 96 使用同样的可乐外侧扰动、原满架和各自的冻结校准，独立筛查偏上 19 mm 抓带及中段较正面的入爪，各取相反腕向。四组均各有 18 个端点未得到合格逆解，当前腕姿也没有共同内指垫。29 偏上带一侧明确碰到层板：夹掌、左指、腕屈及腕滚连杆；另一侧不能仅凭没有碰撞日志就判够不到。所有组新进爪/闭爪均 0。报告 29：`cola_high_band_reverse29.eZ6vLj35`（SHA256 `fe1dcfc7aa7e3f5efbf7b395834a66b7b24e9505f476dc291af01446fd253751`）、`cola_center_front_reverse29.fQMF1vH2`（SHA256 `1ba9f2700b72f824a43970360da81ea4c1d308661ce0a8894b7c24ae805eb11d`）；96：`cola_high_band_forward96.TnVsktRE`（SHA256 `f50c639367c26aed5bed930108efd033b0f85644f8fc42292af6cde23a95e6b1`）、`cola_center_front_forward96.54AguBbb`（SHA256 `7a379a4722aed540e8790b6c1294aec8898adcf4513ffb9d67184a5d3b0bdffd`），各为子目录 `work/full_shelf_visual_readback.json`。
- 96 用已核验的低位配方做局部种子，在新 RGB-D 瓶轴上移动 4 mm，实际候选抓带从 −19 mm 到 −15 mm。三种视觉位姿的双指检查、120 步开爪路径及携物到原位上方的规划都通过，独立几何先落盘。实测第 281 步第三瓶约 1.678 mm，触发原阈值，闭爪 0 次。13 项测试通过。`cola_axial_continuation96.oYTz5mAA/work/full_shelf_visual_readback.json` SHA256 `556a8046760f84446b2920e188af6141cce6cca3b65c5ea992648495f917f598`。局部续接能获得新抓姿，不必重新盲扫；下一次在轨迹进入货架前先比较新旧走向，不能仅凭新终点就当作消除了原接近问题。
- 29 用自己的标定独立重建低位 −19 mm 正向抓姿，没有读取 96 的关节命令。一个候选得到逆解、双指几何、开爪路径及携物回原位上方的规划均通过；实测与 96 一样在第 281 步因第三瓶位移 1.678423 mm 停在闭爪前。6 项测试通过。报告 `cola_lower_independent29.b0WV9Pgb/work/full_shelf_visual_readback.json`，SHA256 `ad243126bd8fb83a2a2f6284cb35bbce6a1d194229b062782cf956c53b4bd1b3`。此问题可跨主机复现。
- 96 新通道由抓姿向后连续求逆解，用第 252 步邻瓶首次位移超过 0.1 mm 附近的 16 个实际臂姿作为离线剔重依据；要求整个新路径及中点距该组状态至少 15 mm 的夹爪位置距离和 0.055 rad 的关节向量距离，仍须通过原碰撞检查。原 300 点预算不够，上下方案分别需要 336/341 点；只增加此独立试验的时长预算，不提高速度或加速度。上方方案因最小夹爪距离 13.691 mm 被拒；下方最小距离 56.675 mm、关节距离 0.164 rad，通过逐关节货列约束，但左指提前碰目标瓶约 0.5 mm。16 项测试通过，报告 `cola_distinct_timed96.XoWpzWbd/work/full_shelf_visual_readback.json`，SHA256 `04af174444c22741858c964914a14fe6b09713f831f010f987de7673dd71f7e0`。
- 96 保持下方通道与原抓姿，只改变进路俯仰。反向俯仰先由左指碰层板；中性俯仰仍先由左指碰瓶，名义穿透约 0.4 mm。两者都通过离线剔重但被原碰撞检查挡下，均未发进爪或闭爪。各 17 项测试通过。报告 `cola_distinct_guardpitch96.8Y4NMulG/work/full_shelf_visual_readback.json` SHA256 `e7f1b5cd8837dab022ea4bfbee65de03eb36f58654398db7814143d6f2ae5833`；`cola_distinct_neutral96.f8TRdtMA/work/full_shelf_visual_readback.json` SHA256 `2dbb5107a7c7503dc842dc9d6b1532dce96312af230efe1a88d69cbd6466cd28`。下一步改中段空间位置或进爪方向，不再沿同一通道夹角微调。
- 96 改走过道侧折线，最小夹爪位置距离 47.56 mm，但第 448 个开爪扫掠点左指与目标瓶重叠约 0.397 mm，未执行。29 在本机低位抓姿上将接近分为预备位停稳、下方进爪两段，最小夹爪距离 56.89 mm；第 423 个扫掠点左指与目标瓶重叠约 0.474 mm，明确在离开预备位之后，未执行。报告 `cola_aisle_dogleg96.MQK9zrXu/work/full_shelf_visual_readback.json` SHA256 `d06944de6fe431a9646ea4fd0eb6e4332499ccc72c53f5074767b604e60193ae`；`cola_separate_staging29.7GTMtiUO/work/full_shelf_visual_readback.json` SHA256 `a1c41343ba0318e0f7fb15afb2d7282a3b7a3d2e4e785754c86f46402483bfae`。
- 末段改为沿原抓轴直进 35 mm、在架外调整走向，原最终抓姿不变。两台独立路线的最小夹爪距离分别约 18.93/17.99 mm，但关节向量距离 0.04862/0.04598 rad 未过原 0.055 rad 剔重判据。使用新路点作中心做肘部冗余调整；历史停机判据始终用真实旧臂姿。96 保存原时间安排后，肘部偏约 5.40 mm，最小关节距离约 0.06885 rad、夹爪距离仍约 18.93 mm，通过三组各 634 次开爪扫掠和携物回原位上方规划。951 条慢放指令的峰值速度约 0.0612 rad/s、加速度约 0.457 rad/s²，低于原 0.9 和 2.5 门槛。
- 96 实际闭爪前仍在第 662 步因第三瓶移动 1.678423 mm 停下。新旧触发分别在第 633/252 步，实际触发臂姿窗口最小关节向量距离 0.51396 rad，但停机前 150 个物理子步的三轴位移向量与逐子步原始接触完全相同。旧路线和新路线都未闭爪，不将同幅位移归为同一腕姿触发；后续优先隔离仿真接触状态变化，不再沿相同抓姿重复绕行。20 项测试通过，报告 `cola_optical_fixed_timing96.VqHQo8vV/work/full_shelf_visual_readback.json` SHA256 `11d962810f13efd41001b46ead8da0456d4b0e5f14ef5d586070a71e54b7423b`。
- 29 从自身标定与停机记录生成校正路线，通过三组各 634 次开爪扫掠，最小夹爪/关节距离为 17.989 mm / 0.06744 rad。独立物理回放同样在第 662 步因第三瓶位移 1.678423 mm 停止，闭爪 0。13 项测试通过，两台进程均退出。报告 `cola_optical_fixed_timing29.epfLOwES/work/full_shelf_visual_readback.json` SHA256 `28bc763528117829e30e1f07da09ce974107c3517cc55e2ea6bdd4e765329f83`。
- 96 在原满架和原 100 Hz / 20 Hz 配置上只开启 PhysX 增强确定性，并从运行中的场景读回。冻结路线仍在第 662 步停止、第三瓶约 1.678 mm，150 个子步的位移、接触和实际关节记录与默认设置完全一致。13 项测试通过。报告 `cola_solver_determinism96.Eabd8248/work/full_shelf_visual_readback.json` SHA256 `a9a3499839f500fc48faec1dcd31141f11e950d824a9fd35f987b095ad9e0bc1`。另单独改求解器类型，原轨迹与实测初始目标相差 10.260 mm / 5.659°，进爪前拒绝；报告 `cola_solver_alternate96.XaPssx7S/work/full_shelf_visual_readback.json` SHA256 `a5d21e611e6b9c601b10353071469fae85e6444dc6183fbacbdcaa0b5d7db88c`。
- 29 在同场景只关持续接触流形缓存；扰动后的 RGB-D 初态相对原配方差 1.119 mm / 2.748°，原轨迹拒绝执行。报告 `cola_solver_nopcm29.KnUnQP37/work/full_shelf_visual_readback.json` SHA256 `749be0a172938b22a1780b5456d103dfd42dc22b649140f038000e412b861a91`。分六步连续求解将重定位腕角误差从约 0.173° 降至低于 0.001°，但夹持带候选仍碰层板，未进爪。14 项测试通过，报告 `cola_nopcm_seedsteps29.hSTzbM48/work/full_shelf_visual_readback.json` SHA256 `4c8c0533c96376835f97148a48fe26d0f4c6700dfeb63327b778dec60f038553`。
- 29 在关闭缓存的数值对照中重新选择抓姿，三组各 702 次开爪扫掠及双指与回位上方几何均通过；物理回放第 6 步因矿泉水第 3 瓶移动 1.847 mm 停止，未闭爪。这不是可用的求解器改法。报告 `cola_nopcm_fresh_grasp29.3kEjXVd9/work/full_shelf_visual_readback.json` SHA256 `95780b026786841401f36add5811a1666deb21f19f8ed0e5c46c36f0b61715d8`。
- 同一关闭缓存的新瓶姿，29 原位保持对照未发进爪或闭爪，同样在第 6 条保持指令由同一矿泉水瓶的 1.846999 mm 位移触发保护。机械臂最大跟踪偏差约 0.00000246 rad、底盘最大移动约 0.000954 mm。6 项测试通过，报告 `cola_nopcm_stationary29.cYsLfsJP/work/full_shelf_visual_readback.json` SHA256 `3dbfa0e1ed4ac0f37e95fe56f79cec7b9515e738753a29cebeabff78f144a445`。这组矿泉水运动无需进爪就能出现，不能据此把默认配置下第三瓶的异常也归为静置漂移。保留默认求解配置，后续在独立前置测试对照载货接触稳定性，而不是重新设基准掩盖位移。
- 原求解器扩展追踪：96 开爪复放在第 619 条指令、子步 3095 首次记录三瓶同时唤醒。此时左指与首瓶第一次生成一条预测接触记录，几何间距 39.704 mm、冲量为零；第二、第三瓶之间仍有 1.065 mm 间距且无冲量。第三瓶开始上移约 0.153 mm，之后在第 662 条指令移动到 1.678423 mm 并触发原保护。先前报告中的 633 是末尾短窗口内看到的变化，不是实际最早唤醒时间。这里记录的是同时发生的事件，不把零冲量预测接触认作直接撞击。
- 29 在相同满架、原始参数下原位保持 959 条指令，未进爪或闭爪，三瓶全程静止，邻物最大位移 0。96 加一组原位保持对照：第 619 条指令只唤醒三瓶，不设位置或速度，不发进爪或闭爪。第三瓶随即上移约 0.153 mm；第 648 条保持指令时第二瓶移动 1.932 mm，触发同一 1.5 mm 保护。唤醒本身足以在这个仿真初态造成邻瓶漂移，但超限瓶与正常进爪不同。不能用强制休眠、重置位移基准或放宽门槛绕过。下一步先验证同一满架中载货在唤醒后能否重新稳定，并区分预测接触生成与实际碰撞，再复放可乐闭爪及撤手流程。
- 三组物理回放均结束，无审计采样错误。报告及原始追踪（各运行目录下 `work/full_shelf_visual_readback.json`、`activation_trace.json`）：96 自动唤醒 `cola_activation_trace96.nYhkDdeE`，SHA256 `fb27ee701fd41d4c91ccb8ccfc1489493198b0cde072b3f2ae8f7949e7afcd29` / `d76fca70de22ee4ec3c642848da9fcac744e31552cd96ba3e42a08d9430c219e`；29 静置 `cola_activation_static29.hYP1sL9z`，`ad62c00be07b34f497d2937e10502c83035a9f9b7c8c3078503f3bdad9d42e49` / `72ace35ed707cdc07d30bdda9209d15e6442aa948ec21030b967bedbbd8ae3c3`；96 原位唤醒 `cola_stationary_wake96.GMCzeZAg`，`2592dbac082a6ff5589fb63f26144af50fffdc050835f0855481ad05ddf9c538` / `f5c6b999049a12c39dc3e3ec43f90d4495b9cb4e8699b82f8a5637fbb8525aa1`。
- 96 原冻结近架和静置唤醒日志进一步定位了第二、第三瓶之间的首个明显冲量。分别为第 620 条指令、子步 3100/3096，接触点的正向间距约 0.282/0.294 mm，冲量模长约 0.0353/0.0350 N·s；发生在第三瓶开始升起约 50 ms 后。以报告中的接触求解记录描述，不将预测接触等同于实体相交。
- 固定场景、工位和路线，在开始发命令前仅将可乐同列三瓶的 PhysX 速度求解迭代从 1 调为 4，位置迭代仍为 15。读回证实写入本身未唤醒三瓶。29 原位显式唤醒后重新休眠，邻瓶峰值 1.087 mm，全 959 条保持指令通过。96 和 29 独立接近均通过 959 条开爪指令及临近 RGB-D、指垫检查。两台均在 619 唤醒，控制步末邻瓶峰值 0.789 mm；实际物理子步记录第二瓶峰值 1.186 mm、第三瓶 1.092 mm，均低于原 1.5 mm。没有更换货架、复位邻物基线、放宽运动或碰撞门槛。
- 报告与追踪：29 原位唤醒 `cola_velocity_wake29.yE8ppNJD`，SHA256 `4fe65e912487e987c1a8d54bf77f74f019474c1969ad86a1530e6d8a0fa3da3c` / `218c3b10e710f3021d44cf53e15b1243e88ae1385a5d66a10bde8c0089e31bc4`；29 完整接近 `cola_velocity_approach29.Gh5FQ4ML`，`c4762d1013bdcc95c6ba6000386292f341c0ba176e7da56ea77cc139b0d3f990` / `b7b7c718ae0b9d131aa091e39d01760eb264bf81b050cd59abe4c7f896351810`；96 完整接近 `cola_velocity_approach96.5vrDymPm`，`2bf9a61ba3a987630282bc9527f17ce51d0322b1106605c43f82914ba0d1de4f` / `fc3e4bd7cf74beaf8e20b4979e71e6d84311b69bacaf0ab7364cd900eb537cb5`。
- 96 固定闭爪斜坡对照：第 29 条闭爪指令左指首次接触，下一条两侧均有接触（约 0.95/0.73 N）。继续收紧等到第 41 条指令，峰值冲量约 0.045724 N·s，超原 0.045 N·s 保护，未进入稳定持物和试抬。报告 `cola_guarded_grasp96.w9UtNrrr`，SHA256 `0097414922db50f1ac06b73e7e813dd25a0589db9d3d62c2d5cc4ed838e02d32` / `b557e6dd58c0ad2e048cfa1592946f9c76dbb005ac6599de1ca41b705320fc49`。下一版由三组 RGB-D 指垫几何定慢速区，编码器触后细步闭合并保持命令，不用仿真物体真值或接触力决定夹距；接触力仍作为保护和验收读数。同列两瓶的 1.5 mm 保护新增物理子步检查，原全货架的控制步检查保留。
- 编码器限幅版双机独立确认可乐夹持：开爪接近 959 条，闭爪 96 条，近接触区每步最多 0.05 mm，最终命令单指开度 37.885 mm，连续保持 14 条指令，末 8 次均确认双指夹持。29 末次左右指力约 0.786 / 0.601 N，96 约 0.784 / 0.603 N；全程峰值指端冲量分别 0.01033 / 0.01042 N·s。同列第二、第三瓶物理子步峰值分别 1.186 / 1.092 mm。两机的腕部深度复核均通过。
- 原短抬路径两机都在第 21 条指令（第 104 子步）因相对夹爪滑移停止，29/96 的滑移为 3.042 / 3.016 mm，目标始终接触层板，没有离板或开始归位。下一轮将瓶身有支撑的枢转路径与原短抬分开比较：让层板持续承重，保留双指早停和原碰撞、逐关节、邻物检查，再验证松手撤臂后原货位独立站稳。不把增加夹紧力当作已证实的承重方案。
- 编码器试验报告及追踪：29 `cola_encoder_grasp29.lJUINTFf`，SHA256 `e9c40110dae2a285cbbe2f0e341bfe60aadd749e84a7bd38dd318a7a1957bd57` / `2fa7d4a525aecdb08991bbfe449f2127ce05d934370297f2cfbf1f17f75a04c9`；96 `cola_encoder_grasp96.brkexRRo`，`a78b2666661a30a1b68a186032e7327f1b8349e222393bf8da5e4f7bd3814358` / `0bbcfb053bb63ebaa78db438c6b04fb412f6cb435f265bed6129012a92f1bc0d`。本地 23 项相关单测通过；各远端独立进程和测试正常退出。
- 可乐沿层板滚起的新试验：固定支点的离线支撑只到约 4° 的旋转变化；滚动支点能生成从约 90.02° 到直立的 452 个瓶姿。两机重复确认编码器抓稳并从三路 RGB-D 跟踪闭爪后瓶姿，均约 157 个匹配、P90 残差 0.44 mm。三组姿态假设累计检查 1148 次；第 382 个路点附近、约离直立 13.8° 时，+1 mm 假设与 `mixed_shelf_0_105` 的网格重叠约 3.009 mm，超过原 3 mm 门槛。该轮没有扶正动作或松爪。
- 层板高度核对：以货架碰撞网格标定的工作层为准，`floor=0.57978189 m`；96 闭爪后视觉模型的最低点约 `0.58004759 m`，在标定面上方 0.266 mm。此前 1.7 mm 偏差来自以商品布置清单中的生成高度近似层板。所以上调路径的对照在入动作前拒绝，不能以此补偿绕过碰撞，也未改起点。两条几何候选预计直立后离名义货位约横向 +14.8 mm、深度 −15.2 mm，只是模型端点；原货位和放手后站稳尚待验收。
- 初步物理回放报告和追踪：29 `cola_supported_pivot_full29.ciqlHtsW`，SHA256 `4beed0ab220885042651c83cf57d3cea23443fdcece940c5859c65c0cfb497c3` / `7363e77a52bcd1d3ebd73130b5878090bf58b97fe9f0150af565da3d424d6ff6`；96 `cola_supported_pivot_first96.nYPwRpwe`，`e782a8b817651b2363d25b81dfa51b4115f4fc7b9cbd994ef528152011c9ae0e` / `1da8cb2c7e2fd5267bd740fa154c070abec94c91ced0a51ceb0041fccf6937da`。层板校正拒绝报告 29 `cola_supported_pivot_full29_plane.I67HCxed/work/full_shelf_visual_readback.json`，`910366bdc3f48cb7c1c7d371ce1e0bded2c7c01c1585576f3023c4dfd777ebe0`；96 `cola_supported_pivot_first96_plane.qccCrK8a/work/full_shelf_visual_readback.json`，`be0eca10b1e2b17eff42f2ac93a913be150803b0e1d73906dea45353f9913811`。
- 96 把起步段和已知不合格的后半段分开验证。第一段设计转约 0.599°，三组瓶姿在 12 次载物和 291 次手臂/接触检查中通过，逐关节货列约束也通过；没有执行未通过的后续路线。实际走 42 条指令后在子步 207 丢失左指接触并停止，瓶身一直在层板上。物理读回向直立仅约 0.0066°，三路 RGB-D 对比约 0.119°、156 个匹配、P90 残差 1.259 mm，低于 0.12° 的起步验收线。没有完成松爪或恢复。
- 起步段左指主要在距瓶底 108.25 mm 位置向下压，右指有效接触由 108.79 mm 移至约 131.80 mm，最后只剩右指。应筛选有向上承托和转动力矩的指垫/瓶肩配合，而不是继续增加原抓姿的转腕幅度。96 报告 `cola_pivot_local_prefix96.1p9v57JH`，SHA256 `1594a7ac3963837abfd30cab944067e859389280a8f504433c490dcd49e0f1c4` / `fd0e6a10837d7ebfa9eefded62fa7e2c3a4249c9c276dcc53210146e190fbd56`。
- 29/96 的阻塞接触点均在货架坐标约 `[-1.0311,-0.2205,0.5797819]`，法向几乎纯向上，和标定顶面一致，而非立柱或层板前缘。29 第一遍碰撞外形提取未解封 `CollisionObject`，已通过运行时接口确认应读取其 `get_collision_geometry()` 与原局部偏移。原报告 `cola_pivot_hull_full29.piE0KlFy/work/full_shelf_visual_readback.json` SHA256 `a094cb25c654b896b905dc9f037062f9d946caff4e3636c648dd90d0b1783c7e`；原碰撞门槛未改变。
- 29 复查了真实碰撞外形：瓶身碰撞外形最低点在起始视觉姿态下比标定面高 0.201 mm，视觉轮廓约高 0.266 mm。改由真实碰撞外形生成滚动支点，同时核查视觉轮廓、实际碰撞和三组位姿时，累计通过 1024 次；第 341 个路点附近（离直立约 22°）的 −1 mm 假设超出原支撑面范围，仍未放行全程。报告 `cola_pivot_hull_unwrapped29.a5QWGPhn` SHA256 `5c206d6ddd66989ccbaeffdf1815bf691be59aa92d0bc4bbac101c3aac503d6e` / `7363e77a52bcd1d3ebd73130b5878090bf58b97fe9f0150af565da3d424d6ff6`。本地 41 项相关测试通过，两机本轮试验均退出。
- 新的下方承托筛查：29 检查瓶底往上 68/75/82% 的瓶身，96 检查 86/90/94% 的瓶肩，均从当前 RGB-D 定位导出接触点。限定目标单指先接触、朝上分量不低于 0.50、几何扶正力臂不低于 90 mm、首触重叠不超过 0.65 mm，保留五组视觉位置与原逐关节货列检查。每台 72 个预设腕姿都未通过带碰撞逆解。复核实际到达腕姿约 −57° 俯角后，重新以保存的姿态和开爪关节种子求解，场景 FK 重建误差仅约 0.004 mm。再各筛 108 个局部腕姿，仍无可放行的逆解或首次接触，不修改冻结工位。
- 不约束腕姿、只求指定指尖位置的诊断：29/96 各 18 个位置和侧别、每个 5 个起点共 90 解。两台均为 90 个位置可达、0 个无碰撞；全部试验只是几何，没有新装载区接近、闭爪或接触动作。96 掌部在全部 90 个解中都与当前层板碰撞，67 个也碰旁边货架几何，说明这一批候选不是纯距离不够。原报告目录（各 `work/full_shelf_visual_readback.json`）：29 首轮 `cola_underbody_body29.ZESqeN7T` SHA256 `a644fa116a6f20540203f999b96f4f0b793d24e860a0d1948e05c023bb43e09a`，实测腕姿 `cola_underbody_body29_reference.UaH3R4rf` `da3e47a585695701e594935657c838b7eb273d3ca87d5102eca831d48f14f7d9`，指尖求解 `cola_underbody_body29_tiponly.bKIb4qgC` `06da2a3edec8a8887502ce1d663c8cfeec9b77d57c00a82292cae9b2d38a0805`；96 首轮 `cola_underbody_shoulder96.ppuB7Nyh` `a8aca82acde61ba2b4723e382c511cc01e62081074402bd86c3490300168d795`，实测腕姿 `cola_underbody_shoulder96_reference.YnT1cwqi` `02824f723b815e37914dfff510476c7c8e454b9c00a403338ee74cd93cc07d94`，指尖求解 `cola_underbody_shoulder96_tiponly.bVl0pZNc` `eb255a8a02b907477873a75bb9b0fea22c1d8af472b86ec6f50dd35f472110e0`。
- 用同一闭爪后 RGB-D 位姿另算过道侧预备动作：绕轴向 40% 点，在原层板面内转向过道 35°，瓶肩预计超出前沿约 13.95 mm，支撑样本到架边余量约 9.53 mm（计入 1 mm 偏差）。这是几何上的中间托举位，不替代原货位或独立站稳。已接入同一稳定闭爪之后的碰撞/关节筛查，必须再验证手臂与瓶身全段，未通过前不下发转向。
- 在真货架模型里直接转向过道的两台独立复核一致：原 35° 方案在第 19 个路点（9.5°）的 −1 mm 假设被拦下，重叠分别为 3.273/3.271 mm。碰撞点约为 `[-1.2794,-0.2230,0.6161]`，法向几乎水平，是侧面约束而非层板顶面。两机都复现了稳定闭爪，但未执行转向。报告 29 `cola_aisle_yaw_check29.ldljUaxY/work/full_shelf_visual_readback.json` SHA256 `d869619a3c7c5d0985aa94882051ef61e10b6f3ac9f2559388c092fee96281eb`；96 `cola_aisle_yaw_check96.JUwfU2Xb/work/full_shelf_visual_readback.json` `3712c6acd2d12469fd05e7d43149f3298db63d7910ade8337be3ac34c8b81bf3`。
- 层板平面内最多内移 40 mm 加转向的网格复核：两台都检查了 218 个去重位姿（12 个拒绝），未找到到过道的路线。内移 4 mm 后约 9° 时，最限制的碰撞已经转为同列第二瓶；内移 8 mm 后约 8° 时也被第二瓶拦下。物理流程仅执行原闭爪，联合转向未执行。报告 29 `cola_aisle_route_check29.uZVInD7J/work/full_shelf_visual_readback.json` SHA256 `5c971b33f80a2a52d00095dab9085956563877e5a81ba82562c2d68ed7b72a4f`；96 `cola_aisle_route_check96.tr4BIpXe/work/full_shelf_visual_readback.json` `1570f2b9824933adfc2b5a3394bbbc10bc441e155924c7ae27805e774f233c01`。过道向修正加入最多 16 mm 的水平深度变量，并区分近垂直层板载荷法向与侧板接触，不放宽原碰撞约束。
- 加入过道向 0–16 mm 的独立位移后，29/96 扫描 1333/1335 个去重位姿，均因原侧板、邻瓶及支撑约束未找到路线；两台都不是超时或达到查询预算。边界样例包括外移 8 mm、转向 5° 就触及非承重面。未下发瓶体转向、搬运或松爪。报告 29 `cola_aisle_depth_route29.hNNypYn6/work/full_shelf_visual_readback.json` SHA256 `0923aec5bb66218baf38eb14795108b0b4a58f0dac656a19264c79c8c813bba3`；96 `cola_aisle_depth_route96.A1APgoU5/work/full_shelf_visual_readback.json` `70be8b7b46e33610425174ae862daf4115ab1fb28f3912cc6b08605f932bfaec`。39 个本地相关单测通过，两机仿真均退出。下一阶段不重复同层板平面内的角度枚举；独立核查改变瓶身倾角、仍由层板承重的起步和换握位置。
- 29 改为先改变瓶身俯仰，保持原层板承重。瓶身从约 90° 向直立转的 37 个节点，三组视觉位姿共 111 次瓶身几何核对通过。约 3°、6°、9° 三个倾角分别查了 1387、1434、1509 个去重移位/转向状态，仍未找到通往过道的路径，均未触及搜索预算，未下发俯仰或转向。报告 `cola_tilted_aisle_route29.zrQxqUax/work/full_shelf_visual_readback.json` SHA256 `fae935d78a3e89e90296e138325651da13f6bfb65a009601e7540d02a0850eab`。
- 96 保持原稳定闭爪，改为沿夹距方向补偿的 0.3/0.6 mm 小抬，分别筛 3 个横向补偿量。六种都在左偏 1 mm 的视觉假设下仅剩右指：0.6 mm 方案最早在预计抬腕约 0.085 mm，0.3 mm 方案最早约 0.115 mm。未发小抬动作。报告 `cola_coupled_support_rise96.6liSHFet/work/full_shelf_visual_readback.json` SHA256 `1ca1f1c8bf07e19e40093ceaecb01f7c9cf30d1e5cecaf341ed3cec09eef39e9`。闭爪前后原三路相机无足够可见端面：96 左头视角与轴几乎垂直，右头/腕部都无法得到对应端面 12 个点；29 瓶身渐缩轮廓在腕部最多 12 点、只覆盖 1 个轴向带。因此不缩小 ±1 mm 接触姿态范围。
- 换握对照保留同一工位、扰动、速度求解与保护。沿轴向朝瓶肩移动 4 mm 的旧归档由 SHA256 验证，三个偏置姿态各有 240 个无碰撞开爪采样，进入物理环节重新验证视觉和实测指垫。新的 96 开爪回放完成 368 条指令，邻瓶控制步峰值 0.789 mm，三组指垫通过，闭爪 0 次。报告 `cola_axial_velocity_open96.OJfAq28s/work/full_shelf_visual_readback.json` SHA256 `2a5ce6bfdb3502da5eb8d398e0543b759a0c79a7ce6f1dcd6eae185642400377`，只有该报告绑定的同一路线才进入限幅闭爪和下一段几何复核。
- 96 已将 4 mm 换握复验到实际双指持稳：368 条接近，96 条限幅闭爪，指端峰值冲量 0.00785 N·s，邻瓶控制步峰值 0.789 mm。在同样的左偏 1 mm 假设下，这一抓姿反而更早失去左指几何接触：0.3/0.6 mm 方案分别约 0.015/0.019 mm 抬腕处即被拦截，未发小抬或松手。保留第二条稳定抓姿证据，但不把轴向移位当成扶正机制；下一轮筛改变夹爪受力方向的姿态，同时保留两侧视觉偏差。报告 `cola_axial_support_rise96.Q9S50ZhJ/work/full_shelf_visual_readback.json` SHA256 `4ac97c03b3df4279e58e6e867969d8c23c5d7021e7f292121156e64cecede221`，追踪 `036e2e41fd09348023d14be180b193539b4e38a90dadf439900c7091d0ea7e81`。Linux 29/96 的相关测试通过（44/52），本地无 FCL 依赖的相关测试 41 项通过，本轮仿真进程退出。
- 腕向筛查从 29 原抓姿、96 向瓶肩移 4 mm 的实测抓姿分别启动。保留当前目标 RGB-D、原货列边界和 ±1 mm 架坐标 X 偏差，设计围绕瓶轴或两指接触中心的小角度局部变化。第一轮均在已找到小抬几何后，因 `KeyError: 'payload_hypotheses_checked'` 退出；仅补统计初始化后原样复核，原日志保留在 `cola_wrist_support_search29.jiJAVpWV` 和 `cola_wrist_support_search96.rf8gkvUq`。
- 修正版两台均在不转腕、两侧**虚拟实测夹距**各收约 0.150 mm 时，首先找到 0.300 mm 小抬候选，0.600 mm 仍未通过，未执行任何新关节或夹爪指令。每条通过的 0.300 mm 候选含 723 次接触包络检查和 9 个瓶身/支撑检查。几何目标宽度分别为 29 左右 38.518/38.408 mm、96 左右 38.507/38.394 mm；不是新的真实夹爪读数。报告 29 `cola_wrist_support_countfix29.sRp4ey5x/work/full_shelf_visual_readback.json` SHA256 `2d69e59c33db4d0a897f9c1f2b7328d17b47c5510bd6afb3040a3f96106c13ab`，96 `cola_wrist_support_countfix96.NgOky8g8/work/full_shelf_visual_readback.json` `c85f28f8995ea073fe5f1bf47d0deee076ef480ee236177f366a78c895974826`。固定原腕姿微调命令一次并读回实际夹距，再重新验证小抬，不能用预期夹距替代已测宽度。
- 实测夹距复核：两机从各自开爪回放与实测稳定抓姿出发，固定手臂，仅执行一次 0.15 mm 闭爪命令微调（15 个夹爪控制步）。29 左指实测收约 0.05260 mm、右指外移约 0.04850 mm；96 分别约 0.05136/0.04728 mm。两机总夹距均只缩约 0.0041 mm，微调主要改变左右受力，不能当作几何筛查中的 0.300 mm 缩距。仍保持双指接触，未放行试抬。实测报告 29 `cola_stationary_trim_rise29.pIC3xJST/work/full_shelf_visual_readback.json`（SHA256 `b6c76512b93a55191f0bc879aa386d92bdffbb170ebe4f86a30b0385caaa4471`）、96 `cola_stationary_trim_rise96.W5R52K6o/work/full_shelf_visual_readback.json`（`03b4df0ea506f64cc68f1a4a48500a24aba8e326bb5135afd527019036ee5301`）。
- 用实测夹距分别筛完 17 种贴近瓶身的腕向，不缩小 ±1 mm 视觉偏差：原腕向所需的额外缩距约 0.300 mm，不接受；其余小角度撞到层板，更大角度未通过限定的局部逆解。报告 29 `cola_wrist_measured_support29.UIRGkiaj/work/full_shelf_visual_readback.json`（SHA256 `7a78ee6c64e5fb87aa7f3bee36e9c75e5c749ad86bde94758e919b983caa6d32`）、96 `cola_wrist_measured_support96.qHCOeJKb/work/full_shelf_visual_readback.json`（`23c74369a90bb0c66ea5b638f6fc5d967ca23fcbeb0d7eb24bccff9f36a36332`）。
- 独立架外转腕对照：从已验证开爪路径选择架外掌和夹持中心，保留至少 5 mm 的前沿余量并额外计入转腕摆幅；29 用原抓带路线，96 用靠肩 4 mm 的路线。每段进爪不超过 35 mm，保留逐关节货列检查及三组瓶姿的开爪扫掠。29 有 8 个非零角度得到完整逆解，96 有 6 个；全部在进爪扫掠被拦。29 右指碰层板的最小已报告重叠约 0.1 mm，另有左指提前碰目标；96 右指碰层板约 0.3 mm，其他候选的腕滚连杆也碰层板。两机均无通过小抬的腕向，未下发机械臂或夹爪指令。29 初次启动漏传转腕参数，只计作实测夹距重复对照。有效报告 29 `cola_wrist_staging_verified29.Yv23R3ie/work/full_shelf_visual_readback.json`（SHA256 `5bd8954c80f8949770e933aba23fd39125f9c16bbf43f244650cd263b8f14ce7`）、96 `cola_wrist_staging96.OqugFxJt/work/full_shelf_visual_readback.json`（`1bf89ff7df027e17cfc086be8de0365812c7f3729c14166aaff5eb12ac513831`）。本地 46 项测试通过，29/96 远端套件 47/54 项通过，两机仿真退出。下一轮优先改变瓶身承托和进爪空间路径，不重复放大同一腕角。
- 双机分工后，29 保持原腕姿筛沿瓶轴 ±3/6/9 mm 的抓带：向瓶肩的 3 个终点碰层板，最小已报腕滚连杆重叠约 6.075 mm；向瓶底的 3 条路线通过开爪扫掠，但与原终点相同，实测夹距只在名义瓶姿有双内垫，−1 mm 仅右指、+1 mm 仅左指。下一次不再只沿轴平移。报告 `cola_support_band29.8fojcY7q/work/full_shelf_visual_readback.json`，SHA256 `04196c8a52732eac6a6e915994d9c0539d0435a7e69db09630c06959e801cd8f`。
- 96 先区分终点与进路：±4°、+8° 俯仰与 1.5/3 mm 抬高、0/2 mm 向外偏移的 12 个组合，开爪终点均有接触；+4°、抬高 3 mm、不外移时右指和层板重叠最小约 0.0314 mm。报告 `cola_entry_clearance96.PMiIgwmQ/work/full_shelf_visual_readback.json`，SHA256 `163bf1ade209054e4bc391829230c5e34f857abd380fa2634d8dc124a0eabaa2`。
- 96 固定 +4° 后，将抬高量改为 3.5/4.5/6 mm：三个开爪终点与全过程均通过，三种视觉假设各有 212/206/206 次对应扫掠，并通过逐关节货列检查。闭爪仍全部拒绝：3.5、4.5 mm 在实测夹距时三组均只有右指，最大预测重叠约 2.318/2.920 mm；继续闭合右指先超原 3 mm 上限，6 mm 更早超限。下一步保持已通过的进爪高度，从开爪端点重估夹爪横向居中，优先减右指接触、让左指也能在实测夹距范围到达，再做小抬。不能仅放宽右指上限。报告 `cola_entry_refine96.uX3t4Ljm/work/full_shelf_visual_readback.json`，SHA256 `e3b556eac352311bde0a1a969049bfd92d6a27f262f2ca8a26da4d5db7809949`。本地 47 项、29/96 远端 47/54 项测试通过。各轮是规划筛查，开爪路径未物理执行，两台仿真均退出。
- 29 在原抓姿沿夹爪开合轴移 ±0.15/0.30/0.60 mm。±0.60 mm 终点碰撞；其余四条开爪几何通过，但 ±0.15 mm 使三组共同内垫所需额外总缩距从原约 0.300 增至 0.600 mm，±0.30 mm 增至 0.900 mm。单独移夹爪中心反而使原姿态的两端误差更难同时兼顾。报告 `cola_support_center29.VIPJy9th/work/full_shelf_visual_readback.json`，SHA256 `e013706cdbe9f0c97c9ca803b5c653b75f49fc6fa67077635ee96f40dae77009`。
- 96 在 +4°/抬高 3.5 mm 的已查路线先沿夹爪开合轴比较 ±1/2/3 mm。轴在架坐标约 `[-0.131,-0.788,-0.602]`，正向横移同时使夹爪降低，三条正偏终点均碰回层板，负偏仍由过深的右指接触拦截。报告 `cola_entry_center96.8Fpz9xth/work/full_shelf_visual_readback.json`，SHA256 `e7c4ced4dbe254dfff33b7a0124d339fcec5ae1ff9ffe50cbd26509bfef81d1c`。
- 96 用货架水平投影抵消降低量，保持沿原夹爪轴的有效移量，对 3.5/4.5 mm 高度和 +1/2/3 mm 居中六条复核。全部通过逐关节货列约束及三组位姿各 206 次开爪扫掠；3.5 mm 高、+2 mm 居中把实测夹距下右指最大预计重叠由约 2.318 降到 0.318 mm。此候选仍需约 0.600 mm 的额外总缩距才覆盖三个双内指垫假设，未放行。报告 `cola_entry_center_level96.GmKPj3NM/work/full_shelf_visual_readback.json`，SHA256 `5bc364222e9d5e94be0dc5260abf9eeb8d1257b8e6fa318e7273c8c3a8c05b72`。
- 对最接近的同一候选加原始触点坐标审计。实际夹距读数 38.606/38.592 mm 下，+1 mm 假设有左指轴向 26.011–29.000 mm 和右指约 26.320 mm 接触，但都在原有效内指垫前缘 26 mm 之外；名义及 −1 mm 假设只有右指，在约 25.15–25.38 mm 已有内垫接触。下一步需在保留层板净空的条件下改变进爪纵深，使触点移入有效区域，而非继续把夹距调窄或把指尖当内垫。报告 `cola_entry_center_pad_audit96.3rkrJoRS/work/full_shelf_visual_readback.json`，SHA256 `f89614225ae88a9b3cada1977acffcb0dc435a76e720b445d3be257c1f3cfd21`。本地 50 项测试通过，远端 47/54 项通过。本轮均为几何筛查，没有物理手臂或夹爪指令，两机试验已退出。
- 深度复核：29 的原抓姿向前进 0.4/0.8/1.2 mm，以及补高的 0.8/1.2 mm，开爪端点均触及层板；退 0.8 mm 的路线能进，但没有共同双指内垫夹距。报告 `cola_support_pad_depth29.rBcYQjM5/work/full_shelf_visual_readback.json`（SHA256 `e92791af805599df95460e0cb8645f98f2918d9d85e8c3f5e2eb4c6c12fb112c`）。
- 96 的 +4°/抬高 3.5 mm/水平居中 2 mm 路线，多伸 0.45 mm 后，开爪三组各 206 次扫掠通过；实测夹距下，+1 mm 瓶姿假设从没有有效垫变为双内指垫，名义与 −1 mm 仍只有右指。三个假设的共同夹持仍需总缩距 0.600 mm，未放行闭爪或试抬。不补高时多伸 0.8/1.3 mm 均碰层板；两组开爪通过的补高候选所需总缩距反而增至约 0.900/1.200 mm。报告 `cola_entry_pad_depth96.1w7mQr2w/work/full_shelf_visual_readback.json`（SHA256 `6fd9eb0cf57516aed21a482aa494e89b1b7a2154e987eb0c1171681484f49d3b`）。0.45 mm 候选仅准备完整开爪复验；须保留原速度/加速度和逐关节限制，再以实际新抓姿测夹距。
- 96 把 0.45 mm 候选接回示教起点后共 155 个原始关节路点。三倍慢放的接段峰值加速度 4.630 rad/s²，拒绝。保留同一路点改为六倍插值，共 930 条命令，0.1490 rad/s、2.3152 rad/s²，三组各 1860 次扫掠通过，无新碰撞，逐关节货列约束通过。完整开爪证明 `cola_entry_open_timed96.9RztjAUc/work/full_shelf_visual_readback.json`（SHA256 `425b3495a6f39d38ff595dfb18b6fcf54270aed287927c2ee50d18d64222e450`）。物理入口现在只接受同一工位/场景归档和这个完整证明，重新用运行时起点验算动力学，并要求三瓶速度迭代读回和逐子步邻瓶保护。新版开爪出口不允许同时启用闭爪或扶正路径。
- 首次物理开爪复验完成 930 条进路及 8 条末端保持，两次途中取像和末端 RGB-D 已保留；原始记录最后为第 938 条，无审计采样错误，第二/第三瓶物理子步位移峰值 1.186/1.092 mm。终点夹爪几何检查因新候选不带旧字段 `offset_m` 抛出 KeyError，未生成成功报告，未闭爪。原记录 `cola_entry_phys_open96.Dv3C5BbM/activation_trace.json` SHA256 `abc9269345ea40c86a6de075e03f5f1522d1d969924c89a89d311a3aa0e1170f`，同目录 `motion.log` SHA256 `f74fecbadaef9cb8934d9f4e91eb06212a1ed0a80972e69eab5fdca848c2aa2f`。修正版只对新路线用实际掌位与新取像计算瓶轴上的接触高度和目录半径，旧路线沿用旧报表，不改变轨迹和保护阈值。
- 修正夹点读数后 96 复现 938 条开爪指令；第 446/651 条的 RGB-D 均确认目标，终点测得夹点距瓶底约 122.497 mm、目录半径约 33.488 mm。实时邻瓶峰值仍为 1.186/1.092 mm，1095 个子步追踪无异常。终点实测姿态的闭合预演因 `fingertip penetration or uncertain target contact during dry sweep` 拒绝，实际闭爪 0 次，未试抬。报告 `cola_entry_phys_open_fix96.aHsGQUCl/work/full_shelf_visual_readback.json` SHA256 `5936ff8312f053e6bfbbe0013e1e53a2bf44cb0e7141bfa35943decb58cb9c77`；同目录实验根的 `activation_trace.json` SHA256 `2b0409ef5e2c5f661819afb0794bf6139ad70f985dcc925808cda894f7f7bc55`。下一轮从这次真实终点读回的夹爪和已存 RGB-D 重建失败预演，记录首个违规指、触点坐标和夹距，不能把由名义关节姿态得到的接触覆盖当作物理验收。两机均退出。本地 55 项、29/96 远端 47/54 项相关测试通过。
- 29/96 用 SHA256 锁定的原 RGB-D（扰动前、静置后、末端）、站位及实际 20 Hz 最后一个开爪控制步重建夹爪，不复跑机械臂。先前离线取色误用扰动前对应像素，导致腕部颜色确认失败；改为从已选像素所在的静置后图取色，并按名称对应的规划器索引写入七轴与两指，保留其他冻结关节，复现两台腕部确认。29 旧抓姿的两种偏差族（沿夹爪开合轴与架坐标 X）、0/±1 mm 各 3 种，原 19 点和 0.15 mm 细扫均通过。96 原 19 点在开合轴 +1 mm 假设的采样索引 12（单指开度约 36.611 mm）使右指预计重叠 4.429 mm，触点掌轴约 26.007 mm；0.15 mm 扫描提前于开度约 37.407 mm 找到内垫双指，其他假设也分别通过。细扫没有更改 3 mm 接触或 −24 至 +26 mm 指垫范围。个别通过只说明各姿态存在窗口，合爪前仍需检查共同开度路径。有效报告 29 `cola_endpoint_pad_audit_mapped29.pOWIPo9q/work/full_shelf_visual_readback.json`（SHA256 `5f3b2a9d1ffc94068ad4743c5ea8944efa9f836dbd5b3e57d6b4550f010ebea2`）、96 `cola_endpoint_pad_audit_mapped96.G3xSo7Pt/work/full_shelf_visual_readback.json`（`19d7fb6b8adc2ba99f88606c763d189b4492ba98ccc26aa9cbf6498581c5389c`）。
- 96 实际开爪重新验证：938 条命令、0 次实际闭爪，最终状态 `open_approach_and_pad_geometry_verified`，邻瓶峰值仍 1.186 mm。运行时沿开合轴三个姿态的 0.15 mm 扫描分别在约 38.452 / 37.407 / 37.705 mm 单指开度找到双内垫；扫到各自验收点的最大虚拟重叠分别约 0.329 / 2.374 / 1.850 mm。报告 `cola_entry_phys_open_fine96.aMaMKsfM/work/full_shelf_visual_readback.json`（SHA256 `dd964c9091e580b5bf0366e43a432ea5424baa92d67e24a90aaeece381b242df`），接触追踪 `abc9269345ea40c86a6de075e03f5f1522d1d969924c89a89d311a3aa0e1170f`。
- 共同开度交叉核对：使用同一对称路径对名义、开合轴 +1 和 −1 mm 同时验收，不混用三个各自的最早接触点。29 原抓姿在第 69 个虚拟采样、单指开度约 37.660 mm 获得共同双内垫；96 新抓姿在第 71 个虚拟采样、单指开度约 37.407 mm 获得共同双内垫，全程保留 3 mm 最大虚拟接触深度。这是几何开度，不直接当实际控制命令。报告 29 `cola_endpoint_pad_common29.GGB45cRZ/work/full_shelf_visual_readback.json`（SHA256 `81d132e34c01759866861b72a8e935079e57b565940182bf1c8077ec9cf53c06`）、96 `cola_endpoint_pad_common96.CQQSxpWs/work/full_shelf_visual_readback.json`（`a116e39221ae5aaa4f7e077d9b692799b6c279678b2651c61f9e59b7fd13ca44`）。下一步在 96 的哈希锁定开爪证明和共同窗口上做限幅编码器闭爪，运行中仍须从新 RGB-D、实际夹距确认，先停在持物，不合并试抬、扶正或释放。两机进程退出，本地 59 项、远端 47/54 项测试通过。
- 96 新抓姿真实限幅闭爪通过。入口核验同一工位的全程几何开爪、938 条实测开爪和共同夹距三份 SHA256；本次从实时 RGB-D 和实测关节重新得到三个假设共同单指开度约 37.407 mm，仅作几何判断，不直接用作控制命令。实际 98 条编码器限幅闭爪指令中，右/左首次有力接触分别是第 68/72 条，锁定保持 14 条，末 8 条均为双指夹持。末次实测左右开度 38.421/38.531 mm、力 0.673/0.713 N；物理子步第二/第三瓶位移峰值 1.186/1.092 mm，535 个追踪子步无审计异常。状态 `grasp_confirmed_without_lift`，无试抬、扶正或松爪。证据在 `cola_entry_phys_closed96.ZvwmRcfS/work/full_shelf_visual_readback.json`（SHA256 `39e3aace6b23698f60328176cf91191b9acd3620d35a3c8b5a812950767c2206`），同一实验的 `activation_trace.json`（`88e44f87b374c2db3d3e41594998249db274adf095423db4f5a6b13e61d1f7f3`），前后两组 RGB-D 都保留。29 原抓姿对照同为 14 条锁定保持，末次 0.786/0.601 N，左右首次接触顺序与新抓姿相反。下一步从 96 这个新抓姿的实际夹距与闭爪后 RGB-D 开始，独立验证承托试抬而不是沿用旧的虚拟缩距。96 进程已退出，本地 60 项、96 远端 54 项测试通过。
- 实测持物后离线小抬：只用归档末步的实测开度和闭爪后 RGB-D，虚拟缩距为零。29 原抓姿闭爪后跟踪 157 点、P90 0.436 mm；96 新抓姿 154 点、P90 0.253 mm，平移约 0.112 mm、转角约 0.167°。直抬、补偿横移或加小角度跟腕时，29 在名义瓶姿的零位就只剩右指几何触点；96 的名义和 −1 mm 通过，但 +1 mm 零位只剩左指。因此仍不允许从原抓姿下发试抬。报告 29 `cola_held_rise_audit29.VDItH2Qv/work/full_shelf_visual_readback.json`（SHA256 `1b44758536c5b65e297ae86a1cd155f99764a030e17d2b1cc791972d7553b1a3`）、96 `cola_held_rise_audit96.wO81eFb4/work/full_shelf_visual_readback.json`（`7e41c120c5ba252c5eec186c3f0619cd025fb4b964097e5d77b1390136bdff27`）。
- 闭爪后三路图像均无满足验收条件的瓶端面；两机的腕部及右头视角朝同一端，但各不足 12 个端面深度点。不能因此缩小 ±1 mm。扩展离线偏差网格（间隔 0.1 mm）后，29 原抓姿双内垫只见于 +0.8 至 +1.6 mm；96 在 −1.6 至 +0.6 mm 样本点都有，+0.7 mm 起右垫消失。候选抓取中心向货架 +X 移 0.4/0.5/0.6 mm：29 三组静态均不通过；96 三组在全 ±1 mm 网格都通过静态，但 0.3/0.6 mm 补偿小抬途中全被双指接触门槛拦下。报告 29 `cola_held_center_projection29.QOLumlI2/work/full_shelf_visual_readback.json`（SHA256 `cf56f652c841098dddbb9a0d511b3c6d77c654e38ac407dfb1a64b5d9a01686b`）、96 `cola_held_center_projection96.DjLQ5Iwi/work/full_shelf_visual_readback.json`（`ab3519b39582d696c82bd2bfd741f7d69aee827f1e55d3ef38af44157dab217e`）。这是对下一版抓取中心的计算，不是夹着瓶子实施横移。
- 96 对三个新中心额外比较 0.12/0.06/0.03 mm 补偿抬升。在各自更好的方向上仍在第 8、11 或 14 个虚拟手臂采样附近丢失一侧；缩短位移没有消除该阶段的模型失接触。未修改原三组视觉不确定性、原瓶身支撑响应包络、限速和双指接触条件，未发试抬指令。报告 `cola_held_micro_projection96.HYDNgIHa/work/full_shelf_visual_readback.json`（SHA256 `0425249b4addfad98e718d1b02f47d5ffe26d98a4a63416e6790fd9f8a12eead`）。下一轮不继续把抬升调得更小；应在新中心复核手腕随支撑转动或改用有明确承重点的接触方式，并为任何新物理抓姿重新核验开爪—闭爪。两机已退出，本地 61 项、远端 47/54 项测试通过。
- 96 把直抬改为随瓶身支撑转动，按实际闭爪读数与闭爪后 RGB-D 恢复瓶姿和夹爪相对变换。+X 0.4/0.5/0.6 mm 三个拟议抓取中心都通过约 0.6° 的首段，7 个路点、96 条规划命令，三组位置不确定性共 579 次双指及避障采样，虚拟缩距为零。三案的最大预测指垫重叠约 0.365/0.353/0.340 mm、最大路点位置误差约 0.0009 mm，均保留原速度、加速度及逐关节货列限制。报告 `cola_support_follow96.j7KsoynH/work/full_shelf_visual_readback.json`（SHA256 `259809840a3feccce3e08f0ec8e0d20a8f5d7bddf368db58c5bfc1ad34aea874`）。这些是下一版抓姿的几何结果，尚未物理抓住后执行随动。
- 29 从独立旧抓姿反向调整中心 −1.8/−2.0/−2.2 mm，三个静态候选均未覆盖完整 ±1 mm，不进入随动运动，报告 `cola_support_follow29.fHctofYv/work/full_shelf_visual_readback.json`（SHA256 `f2208692f80534ec3448a29f5425de3446eae78900cba605cf204ad9c70eb648`）。下一步先在 96 重建 +0.6 mm 的开爪路径和限幅闭爪，从新实测双指夹距核对随动；不把虚拟移动闭合夹爪视为物理换抓。
- 96 选 +X 0.6 mm 作为新终点，仅改变原已验证 0.45 mm 进深抓姿的货架 X 坐标。以随动证据哈希为入口，重新解开爪末段并检查完整路线：155 个路点、930 条命令；峰值 0.1490 rad/s、2.3152 rad/s²，三组各 1860 次扫掠通过。证明 `cola_center_open_proof96.8UoLlxVT/work/full_shelf_visual_readback.json`（SHA256 `b1ae25c56379e22e21b58cdd742648aadb013a9a0ec4aa85f3d6b472b7202dc7`）。随动 +0.6 mm 方案本身另通过 21 组瓶身假设，最小层板承托边余量约 25.89 mm，规划峰值 0.00376 rad/s、0.01429 rad/s²；不作为从旧闭合姿态直接移动到新中心的许可。
- 96 新中心实际开爪通过，938 条开爪/保持指令，0 闭爪，最大邻瓶位移 1.186 mm。报告 `cola_center_phys_open96.BLfsXYkf/work/full_shelf_visual_readback.json`（SHA256 `1c8640b8f720c91e1f9af4c6f0fe468edbe64ea0759bcb25e8a342fad524d66d`）；接触追踪 `96f143f533c12d75b4b201049cab60c5935d5ac20a0625e31eb03e452a42aa1f`。从这次已校验末端 RGB-D 与关节再算，三组位姿共享的 71 采样双内垫窗口约 37.427 mm 单指开度，报告 `cola_center_open_common96.7MBaKODd/work/full_shelf_visual_readback.json`（SHA256 `8e1ab7681539a00514dae596bc7a946bc3cd461fa5f46aa4bfa0243048aec719`）。
- 96 的 +0.6 mm 中心已在满架仿真用相同限幅编码器实测抓稳：938 条开爪、97 条闭爪，保持 14 条，末 8 条均确认双指；末次左右实测开度 38.400/38.557 mm、力 0.679/0.769 N。全过程邻瓶峰值仍为 1.186/1.092 mm，530 个追踪子步无错误。报告 `cola_center_phys_closed96.qNzw7tgw/work/full_shelf_visual_readback.json`（SHA256 `ab225b2b2839c13c571e07a4efab5ee37548c4dd5833b13a8c063084e75f6e16`）；追踪 `bc171086c3ec01f46dc3f40df9e482b56c3a5f3349764ca88b8cce3f312941fc`。物理运行只到原位持稳，未执行支撑随动。
- 按新中心真实闭爪后的夹爪及重测 RGB-D 复算，仍未放行扶正：瓶姿 154 个对应点，P90 约 0.847 mm（旧抓姿 0.253 mm），当前静态几何在 +0.2 mm 及以上假设缺一侧指垫。前后两次掌位确实沿货架 X 移了约 0.612 mm，实测左右夹距仅变 −0.021/+0.026 mm；这不能用虚拟平移旧闭合夹爪代替重新检测瓶姿。报告 `cola_held_center_follow96.ELVYkBnP/work/full_shelf_visual_readback.json`（SHA256 `06317b51eb2c64dc1f4bbabd7875fa9009f74b6f04baab4d65f2598629aa22b8`）。优先从新旧已保存 RGB-D 和实际腕姿中分别替换估计轴向、中心和实测两指开度做反事实核对，分辨是哪项使内垫退化；保持原 ±1 mm 容差，不再只加横移。两台均退出，本地 64 项、远端 47/54 项通过。
- 96 新旧闭爪实测 16 因素组合：基线双指接触区间 −1.0 至 +0.6 mm；只换新瓶中心后正端从 +0.6 到 +0.2 mm，只换新两指开度到 +0.4 mm，只换新腕姿反而扩到 +0.8 mm，只换轴向无变化。全换复现 −1.0 至 +0.1 mm。报告 `cola_held_factor_audit96.Cl7iIaXW/work/full_shelf_visual_readback.json`（SHA256 `a7eaa66628202a6ebb139c09841ddef2327f6a48ee41233a94c53a45cf8c410a`）。这将后续工作从单纯加横移转为校验闭爪后的瓶中心观测。
- 两机独立留一路校对。96 两固定头部拟合 P90 约 0.039 mm；保留腕流且各留一路头部时为约 0.819/0.826 mm，没有把某组拟合直接当实测真值。两头部作为锚点后，再在腕部上独立投影原目标与 ±6 mm 对照，名义腕深度 715 个匹配、分差 61.75，75/97 个腕流测点与头部锚点相差 ≤0.5 mm。维持所有原 ±1 mm 假设，96 21 个静态样本及 579 次随动检查均通过，没有虚拟缩距；29 同一视觉规则也通过腕部确认，但仅 6/21 个静态点有双内垫，未放行随动。留一路报告 29 `cola_held_view_audit29.CkoK7sUv` SHA256 `fffa78a414651c6a04593508a95db4aa3daa151310e9a3e040384deeb13aee1c`、96 `cola_held_view_audit96.T0YikbtA` `967c21de249e57142de12196acd6160b20bb0754fe09a76eac48cb2a9dc03199`；新锚定报告 29 `cola_head_anchor29.CgSeuToW` `084737159b0370a5097430c42752b07857e2566c9183b33083ad7caa7429518c`、96 `cola_head_anchor96.88RDpFGU` `0a86619a728988d7e4af6978beae0454030971acf314ade27712ecc40400ffc5`，均为各目录下 `work/full_shelf_visual_readback.json`。
- 96 首次执行头部锚定的物理随动：新一轮 938 条开爪、97 条闭爪保持复现，闭爪后实际瓶姿与证书一致，实时重做 579 次检查通过。完成 96 条首段命令，无松爪、无层板脱离、邻瓶峰值 1.186/1.092 mm。左右最小力约 0.662/0.631 N，全程保留双指；末步与规划关节最大误差约 0.000592 rad。实测掌部总转约 0.606°，瓶体总姿态变化约 0.301°，但瓶长轴朝直立只改善约 0.0119°、水平朝向只变约 −0.0013°，主要不是扶起长轴。末端 RGB-D 跟踪 P90 约 1.584 mm 超 1.5 mm 门槛，按原验收停在首段，未恢复。报告 `cola_head_follow_phys96.cnleqvsx/work/full_shelf_visual_readback.json`（SHA256 `62d76b0fbea8da1113d455a66d6499367dc5ba0d9eaad050aadca9aa4d09cd4c`）、追踪 `246f19d5a3f236707bb630a01637a8f6e677cdbd8cec9aa2c3fc0086c88ed28f`，1010 个子步采样无错误。下一步用真实指垫受力方向与层板支点核对扶正力矩，不把腕部到位、夹持持续或瓶体自转当成扶正。两机已退出，本地 66 项、远端 47/54 项通过。
- 29/96 对原物理归档按刚体顺序、法向、分离量分解接触冲量与关于瓶体记录原点的矩。两机都记录到瓶端约 28 mm 正分离、同时带冲量的货架侧向接触；96 在 480 个随动子步中无可信的近距向上层板读数，左/右指朝扶正方向的平均接触矩约 −0.049/+0.041 N·m。被记为货架侧向的平均向量和瓶体速度不闭合，不把这些分解值当真实净力矩或据此加力。离线审计 29 `cola_wrench29.5jm74oVR/wrench.json`（SHA256 `a98ffa4a121e0a96c968654a68556d6d6fe0b386fad914838cb394bd4bcaa624`）、96 `cola_wrench96.7wVBDVyk/wrench.json`（`181d20ec264e06d159aa2a8b77e367f42953d6e7d47f7766e0929c0feef76cd5`）。
- 独立满架静置确认：两机保持原位、0 进爪/闭爪，重力 [0,0,−9.81]、瓶体质量 0.7 kg，40 子步内瓶原点只移动约 0.00262 mm，邻物峰值 1.088 mm。理论合接触力约 [0,0,+6.867] N，而记录为 [2.935,6.003,−0.242] N，只有 1 个子步报近距向上承托，另 39 个报带力的远侧触点。29 报告 `cola_full_scene_support29.LkE8eHWX` SHA256 `e8fa3a3f9a5395c71bb282c46923a8585d42b9c649f2f1fd17fb086069ca0da6`、96 `cola_full_scene_support96.TzO51ors` `60f26e4f071f76272fbb7804fa2501afea1c4d906dbb3ee5e9ab015f83213edb`。
- 96 在同一子步回调前、后及立即重复读取，40 次均完全一致，异常并非这段采集顺序；报告 `cola_contact_repeat_query96.Cz5hG46y` SHA256 `1443c4369b76c7373461c413532e42cfcd42f3b424d6fb3d177554bb1dc83855`。29 单独关闭 PCM 后力仍不平衡，邻瓶 1.658 mm 触发第 29 子步保护；报告 `cola_contact_pcm_off29.3EYXcvJr`（`184480b71b250ab49c2d16865f9d435986b539b99e2f58020dda8a4cfa572157`）。96 单独关闭 TGS 后主要异常方向变到另一水平轴、合力仍不闭合；报告 `cola_contact_tgs_off96.Xo1Ymahy`（`6410849ab562afefef12b0939566140f8f8a8095d478e2002e15c2bbe2c21a54`）。均为独立目录，各报告在 `work/full_shelf_visual_readback.json`，不将对照配置用于恢复。
- 同版 SAPIEN 的纯 CPU 已知重量校准，两机一致：0.7 kg 方块物理静置的平均向上支撑约 6.866 N，与预期 6.867 N 一致；同一固定实体加邻近侧墙，以及将场景平移到 X=16.8 m 的复合控制也不产生横向合力。方块报告 `cola_contact_calibration29.cAqKu81l` / `cola_contact_calibration96.CUs8LJKN` 的 `calibration.json` 同 SHA256 `501a62d5fd78e1ec7befb8543cd75eb6666b5c6ab6b1454e0838a606f899ffc0`，复合远偏置 `cola_compound_contact29.aPLHEHgl` / `cola_compound_contact96.3gCmjQni` 的 `far.json` 同 SHA256 `e08355ca65c5a1a0f6e374e71b7ed1e016b13db2a544b5da9a6c2adbfb9a3945`。下一步复制原货架与目标瓶的真实碰撞几何，逐级恢复邻物，定位哪一组原碰撞形状改变报告，不能用当前混合货架实体名推断接触支点。本地 69 项测试通过，双机对应过程已退出。
- 复制原瓶凸包与原货架三角网格进入独立场景，重新装载后按 1 µm 坐标精度及原绕序核对几何，并核对质量、惯量、碰撞过滤与材料。两机只放瓶和货架即复现同一异常；96 加回同列两瓶，数值完全相同。完整网格报告平均力 `[2.935, 6.003, -0.242]` N，按动量与重力应接近 `[0, 0, 6.867]` N，差 9.759 N；39/40 个子步出现该侧向报告。报告 29 `cola_support_shape_canonical29.I1RwgGvR/work/full_shelf_visual_readback.json`（SHA256 `4a185fd78ecebdc07f79619f7be802d137a07e65028df35cd7c28b2dc2ccae36`），96 `cola_support_shape_canonical96.lHYyZKqx/work/full_shelf_visual_readback.json`（`ec05e0cf44edf3e01d8262062d008651a7152c7854aae3bbfd66eb55fb20ec7e`）。
- 29 单独保留两片承托三角面；96 在同一静态刚体上将这两片与其余 4226 片分开装载，保留全部有向几何。两组均报告 40/40 子步向上承托约 6.867 N，力残差降至 0.0041 N；每组与原完整网格对照的 40 个瓶位姿逐项完全相同（位姿序列 SHA256 `5f1f60ec3a4dce1427222d271825e3a40e02b191f9966ed1539b5a91454efd51`，总位移 0.02145 mm）。这是静置窗口的接触报告差异，不是扶正动作或轨迹改善。报告 29 `cola_split_deck29.Jxkd5eb6/work/full_shelf_visual_readback.json`（`0e007f97bce6791d38dfa58fd9783bae3d5425eb16645a03ca45faaca61cedd9`），96 `cola_split_deck96.Kbr1Nxzh/work/full_shelf_visual_readback.json`（`5aadabc7944360de8a6d952448c53da6a53e7e6a3d8b209fbecbfc651024daf8`）。49/56 项测试通过，两机对应 GPU 进程已退出。原货架、逐关节约束和邻物保护不变；下一轮用 RGB-D 实测瓶姿、双指持稳和每个侵入连杆的约束验扶正，不按单体网格报告的侧向力选支点。
- 罐体归档：96 Lit 的近内指垫姿态，三种细进深均被全局逆解拒绝；改为从同一可达姿态连续细移后证据在 `lit_local_optical96.eemsvDD3`。后续只有瓶类首版已有独立站稳证据，才继续扩物品。

### 可乐：沿夹爪切向试移

- 两机站位表中的目标工位记录一致：可乐第 2 层第 1 列第 1 排，使用同一示教底盘、升降柱与机械臂起始姿态。29 原持物姿态只在 +0.5 至 +1.0 mm 的 6/21 个横向观测假设中有双指接触，未执行滑移。报告 `cola_supported_slide29.r1wtSN4f/work/full_shelf_visual_readback.json`，SHA256 `ece6892a0126f7d61fc5699ec9ff71b2356aaa6014012cf57964528a3a8506ae`，50 项测试通过。
- 96 用双头 RGB-D 加独立腕部深度，核对实测闭爪后 21/21 个位置假设。直接朝过道退 0.3/0.6/1.2 mm 均在“瓶仍静止且偏 +1 mm”假设下失去一侧指垫，非可达性问题。无新动作。报告 `cola_supported_slide96.Lhl28JYW/work/full_shelf_visual_readback.json`，SHA256 `abce427c8738b4a8bf3e4793e42d8782d261114d6862977c97bf41ea31247fc1`，57 项测试通过。
- 改为在层板平面内沿夹爪实测开合轴的切向斜移，不抬腕、不增加夹紧、不转腕。0.3/0.6/1.2 mm 各 16 条待执行命令；按瓶不动、跟随一半、完全跟随和 ±1 mm 原不确定性，每条 297 次节点/中点检查通过。最长候选在货架坐标为 [+1.184, −0.197, 0] mm，最小承托余量约 25.70 mm。报告 `cola_supported_slide_tangent96.gqff46pA/work/full_shelf_visual_readback.json`，SHA256 `ef33071afcc605a6e055531ab9f1336be11c66418508cf160b5234383f89736b`，58 项测试通过。验收实跑须在原进爪和闭爪之后重测瓶姿，重复全段保护，试移后双头和腕部核查；允许记录的仿真真值仅用于离线核验。
- 96 实跑完成 938 步进爪、97 步闭爪及 16 步切向试移，未松爪。左右指力最低 0.707/0.600 N，后两瓶峰值 1.186/1.092 mm，底盘与升降柱维持锁定。实测腕位移 `[+0.035, −0.205, −0.033]` mm，规划 `[+1.184, −0.197, 0]` mm，终点最大关节误差仅约 0.735 mrad，却使主要横移未实现。RGB-D 两头估计目标沿计划方向只移 0.012 mm，腕部独立确认目标；离线物理瓶原点总移 0.051 mm。首段未通过，不能判定为沿该切向移动成功后瓶子仍打滑。下一步先验实测腕位置及稳态误差，保持相同夹紧和碰撞门槛，再决定是否试新接触方式。报告 `cola_supported_slide_live96.x6XvnkBq/work/full_shelf_visual_readback.json`，SHA256 `23da741afb2ba6f322cbdf959555d1bc4609093c373a44e19761f3b503f1177e`；同目录 `activation_trace.json` 1010 子步、0 取证异常，SHA256 `a034b772da72c50663a25ab9e7cd92bd4317b83cc559ec23fbc8e3a38bfa83f7`。67 项测试通过，仿真及对应 GPU 进程已退出。
- 新验收直接检查腕部笛卡尔位移，要求连续三步距目标不超过 0.15 mm，保持同一终点最多 20 步。96 原 16 步之后保持满 20 步，沿轴仅 0.083 mm、横向偏差 0.206 mm、离终点 1.136 mm；两个固定头部估计瓶沿轴约 0.012 mm，仍双指持续、未松爪，邻物峰值未变。报告 `cola_slide_endpoint_hold96.XmsBq7O8/work/full_shelf_visual_readback.json`（SHA256 `1d65e2e8e1e829fc284ee5bedbe36c421ccd215c89b280d3f1b2f1bf2ead64bd`），985 个子步追踪无异常（`a733a68a051d42131831ea9bd6b08a0bc2d07ac74abe9dae5f0278bc38cc507d`）；68 项测试通过。96 另用记录关节重新正解，整段与实际腕位最大差 0.0048 mm，规划横向 +1.174 mm、按实测关节正解 +0.047 mm、实测 +0.048 mm，终点最大关节误差 0.727 mrad。报告 `cola_wrist_station_fk96.ebpSem51/work/full_shelf_visual_readback.json`（`6a382951ccbd170e5f8de2969261896184621defe156a83708e44421d8df0758`），69 项测试通过。结果支持按实际关节误差筛位置补偿，而非改坐标或无上限等待。
- 29 在 `cola_peer_receipt29.ej68oqGV` 校验 96 转来的闭爪归档、四个 RGB-D 帧及完整站位表。同一货架资源 SHA 和可乐工位的整条记录逐项一致。用本机仿真重新拟合出 21/21 位置假设双指可用，0.3/0.6/1.2 mm 三条切向路线各 297 次几何检查与 96 完全一致，零新机械臂、零闭爪。报告 `cola_peer_slide_crosscheck29.fNEVRDrJ/work/full_shelf_visual_readback.json`（`09181b344b6319cc17b67de09d6916565615e190139a1aaa3496718fa374d913`），62 项测试通过。跨主机入口仅限读归档复算，不放行物理动作。
- 96 按稳态误差筛 0.35/0.65/1.00 三档，最终用哈希核对的保持前后 RGB-D 及终点两指实测开度重新计算。终点双头和腕深度均确认目标，在名义与 −1 mm 横向假设能保持双指，但 +1 mm 假设只剩左内垫，三档均在新补偿第 0 个采样被拒。未执行补偿、未放宽 ±1 mm；优先在已验收的初始持稳姿态重新设计整段的位置反馈，避免先积累约 0.206 mm 横向偏差，或更换承托接触。报告 `cola_compensation_actual96.djn8rRw3/work/full_shelf_visual_readback.json`（SHA256 `1cf4b5c81aa6203cb2f17b1e5d141661a2b2ff4e530f58b1ea2e529e23bf086d`）。70 项测试通过，仿真进程已退出。
- 96 将实测的 16 步跟踪误差从原持稳起点起做前馈筛查。未微调时三档分别在 0.983/0.645/0.335 mm 预测行程失去一侧指垫，都没有执行。报告 `cola_bias_prefix96.B0BQiuue/work/full_shelf_visual_readback.json`（SHA256 `7d85d44f754d50c1b12157eba70648f4fb0d62216fd61b9179fcb23b8ac3b43f`）。随后独立复现闭爪及 15 条原位夹爪微调命令，目标开度只减 0.15 mm，实际左右变化约 +0.021/−0.024 mm，双指力从 0.679/0.769 N 到 0.854/0.876 N，双头和腕深度确认目标。0.35 档在无残差假设通过，但保留 50% 实测残差时约 0.970 mm 处失去内垫；其他两档也未通过。零新增腕部试移、零松爪，邻物峰值仍为 1.186 mm。报告 `cola_preload_bias96.UXaqq7RU/work/full_shelf_visual_readback.json`（`abcfc1e088afb9ddbe5c371a09eb3d4ec32d2e03f2b4977b5d17c30782b0cadd`），追踪 1005 子步、0 取证异常（`9095595cf75fe7e39357d1072a721e002ff5b16da82cd425d3ac5cac36e2b03c`）。两次均 71 项测试通过；不继续增加夹紧力来补腕部跟踪误差。
- 29 验证两机同一货架和完整工位记录后，复放 96 提交的 +0.6 mm 新夹持中心。29 本机执行 938 条开爪/保持，三组位置假设均通过指垫预检，后瓶峰值 1.186 mm，闭爪 0 次。报告 `cola_peer_physical_open29.mwvTSaKQ/work/full_shelf_visual_readback.json`（`2865eb8ba73e153e8a617568255f8c664a32ca914a613427d9e2c155fe13b195`），追踪 `4823494e5401ce26e74798d5de69d45159b54d6d92ef8a847bef5a030e79bc8d`。从 29 自己的夹持前 RGB-D 与关节复算，71 个采样所得三组共同双内垫开度约 37.427 mm，报告 `cola_peer_open_common29.jvbPOOQU/work/full_shelf_visual_readback.json`（`c3da606ac1fe06e0675cc273708651e7135aaee77a387551ed1388bde05f577b`）。两项各 64 个测试通过。只能用本机这两份证明进入原位闭爪，跨机开爪配方不授权抬升、搬运或松手。
- 29 使用上述本机两份证明独立执行，938 条进爪、97 条闭爪；末 8 个采样全部双指夹持，最终实测左右指力 0.679/0.769 N、开度 38.400/38.557 mm，后两瓶最大位移 1.186/1.092 mm。闭爪前后的 RGB-D 帧 SHA256 分别与 96 完全一致。没有抬升、搬运或松爪。报告 `cola_peer_physical_close29.IdUvHB8c/work/full_shelf_visual_readback.json`（SHA256 `d714bf94478f81eb5a6955fde2228884b26a35598bf0253d67ff4e0ef267d4da`），980 个子步追踪无异常（`1d87a33511e0bd351c7b9ff65754901731811da8c55997757936b05886c55363`），64 项测试通过，两机本轮 GPU 任务均退出。后续可用同一稳定闭爪状态分别开发腕部位置反馈和复核实际带物响应；不将稳夹计为扶正成功。
- 29 用本机闭爪影像和编码器归档重新生成切向路线证明，三个候选各 297 次检查通过（`cola_local_held_slide29.YdXKAhaH/work/full_shelf_visual_readback.json`，SHA256 `15f9402a66b281e9c901cd557ea585558c3becb27601f325b975601e0c280740`，54 项测试）。实跑原控制器对照为 938 条进爪、97 条闭爪、16 条试移及 20 条终点保持。末端沿轴 0.083 mm、偏差 0.206 mm、距终点 1.136 mm，瓶身沿轴视觉位移 0.012 mm，所有这些数值与 96 的原控制器对照一致。双指仍持稳、邻物位移未超限。报告 `cola_slide_baseline29.4owmhjyH/work/full_shelf_visual_readback.json`（`40bb27b9c423b310d9821a19e2d4e0b1b384985ffa66179cd56d0b4430d48906`），985 子步追踪无异常（`468a5c284d23634ebdb3adc0440747a15a617a6855ec740a52b7db1188749578`）；65 项测试通过，进程已退出。
- 96 同路径只改闭爪后七个臂关节的位置刚度 `1000 -> 3000`，阻尼及驱动力上限均保持 `100`，夹爪目标、时间、逐子步接触和邻物保护不变；位置数值全部读回，退出前恢复为 `1000` 并读回。第一次因模式字段为单元素列表的兼容检查拦截，0 条试移；修正格式后完整执行 16+20 步。腕部沿轴由 0.083 增至 0.621 mm，距目标仍 0.592 mm；瓶身由视觉确认只沿轴移动 0.045 mm，审计真值约 0.087 mm，末次腕瓶相对滑移 0.515 mm（原控制约 0.119 mm），瓶长轴几乎不抬起。双指最低 0.703/0.653 N，邻物峰值 1.186/1.092 mm，未松爪。双指力在切向的和读数末 5 步平均绝对值约 0.0019 N；不将它当作瓶体净力。刚度有助于手腕跟踪，但目前的切向夹持不能有效把运动传给瓶身；下一轮换能对瓶体施加扶正力矩的承托或夹持方向，而不是再加刚度或夹紧力。报告 `cola_slide_stiffness_readback96.l7m2jj0v/work/full_shelf_visual_readback.json`（SHA256 `20a11caa18bfacf1a0ee333d4f0d438d35cd2a757ca680c4a6de6cf608e96314`）；985 子步追踪无异常（`e35f40f9f0077dd3252305a5a2579c2072f5a79ab50a26012ef9ede204b21b8f`），72 项测试通过，仿真进程退出。

### 可乐：扶正力矩与承重方式

- 用两机各自的同一实测闭爪归档拟合瓶体、从内指垫接触几何求相对候选支点的有符号力臂。右内垫约 +47 mm，左内垫约 −69 mm。29 沿右指法向筛 0.10/0.20/0.30 mm；96 筛绕左接触的 0.12/0.24° 腕部枢转，每档另有 0.10 mm 法向组合。原 ±1 mm 视觉不确定性及瓶身不动/部分跟随/完全跟随须同时通过；全部在中途失去内垫几何，未下发动作。报告 29 `cola_contact_load29.kbaXSSFa/work/full_shelf_visual_readback.json`（SHA256 `0e870448cb1a26146a806fe94933ae9985710ccbc5863961f1fe8152d6d89ca5`，58 项测试）；96 `cola_contact_rock96.517AWFDa/work/full_shelf_visual_readback.json`（`796f41f0324b74b12706d4b0c5e2513488f71f5bbd09b1c0e76c85b108261f7e`，65 项测试）。
- 两机另筛层板承重、左指卸载、右指引导的原位交接。用右指 FK 计算张开两指时的手腕补偿；每台 9 个候选均在左指卸载的 −1 mm 姿态假设下出现非内垫接触，右指引导段未放行，没有执行松爪。报告 29 `cola_contact_guide29.H5NYn5Rm/work/full_shelf_visual_readback.json`（SHA256 `c24c82500e986fbf18c742c9e6563db2bca71d0b9d7323f54eb63a7fc12cc5a2`），96 `cola_contact_guide96.eX5KZSmA/work/full_shelf_visual_readback.json`（`75c46fe4e8455104ec9ca3889279d869e31c88021ba32b4b5d41305008125c4f`）。
- 96 静力复核只使用原可乐质量、重心和凸包作离线取证。0.700 kg 瓶在候选支点右起滚时的重力阻力矩约 0.533 N·m；1.5 N 的右指法向上界约 0.070 N·m，即便在同一触点允许任意方向，上界也只有 0.137 N·m，沿法向需约 11.39 N 才能平衡。静力估计不用于线上控制，也不把力限升到理论需求值；它排除了“只卸掉左指、保留原右指位置即可慢速扶正”的解释。报告 `cola_static_moment96.0DrA7lqX/work/full_shelf_visual_readback.json`（`46e021e14ca95d3cd660793c643b85d3d8f312017d7dce149578c8ad313cc96b`，66 项测试）。
- 29 只读扫描 178 对不低于层板的同一轴向截面双指位置，允许两指独立达到 1.5 N 的乐观上界。用摩擦锥参数 0/0.5/1.0 分别计算，达到约 0.533 N·m 的组合为 0/0/0；最有利的 90% 瓶长接触带在系数 0.5/1.0 时也只有 0.314/0.468 N·m。若不限制施力方向，48 对位置理论上足够，说明需要改变接触方向或承托支点，而不是在原截面只前后换几毫米。参数为对照值，非已测材料摩擦；此扫掠不覆盖不同截面的两指或掌部额外支撑。报告 `cola_upper_band_readable29.JeLW5wi3/work/full_shelf_visual_readback.json`（SHA256 `79bd3c7cff369356465d2b5e08d67158f7e598f06fb65747e08380c935ad846c`，61 项测试）。首轮 JSON 遇到 NumPy 计数类型，修正后同协议重算，未执行动作，双机任务已退出。
- 29 用原碰撞凸包做沿瓶轴滚动的静力与离散几何检查，对无平移、半跟随、不打滑近似分别验算，正反各 5° 步进。两方向在各自 25° 前没有查出新增碰撞或不足 2 mm 的承托余量，最小最坏阻矩仍约 0.532562 N·m（起点 0.532565），没有减轻扶正负载。该扫查不作为路径执行许可。报告 `cola_pivot-clock29.FlPUtmr3/work/full_shelf_visual_readback.json`（SHA256 `b7d0bd396a25e59a30f66c3dfdde37a421e753bad3634b08d9cd068d22ab31d1`，63 项测试）。
- 96 在同一支点筛 3458 对轴向错位 10/20 mm、方位错位不超过 35° 的双指接触；摩擦锥参数 0/0.5/1.0 分别有 0/0/34 对超过阻矩，最优 0.592 N·m。使用实际碰撞几何与控制器最小指关节开度 20 mm 计算，指间最小投影间隙约 39.4 mm；34 个候选间距仅 28.71–33.29 mm，全部排除。报告 `cola_asymmetric96.bweNlJcZ/work/full_shelf_visual_readback.json`（`2cafc2c8a1c5642aea616221841a295da694f869eeaa645ab23a83de77683ba1`，70 项测试），间隙 `cola_asymmetric_pad_gap96.Zn3P7xCR/work/full_shelf_visual_readback.json`（`60656954a6e920a6f1a1157be6f6202c1be5551e277e6689fa17805d2eded4b0`，71 项测试）。未执行机器人动作。
- 96 按夹爪最小间隙先排除过窄位置，剩 2882 对。摩擦锥参数 0/0.5/1.0 的最乐观对称力上限下界为每指 2.480/1.911/1.527 N；0.5 与 1.0 的最佳宽抓点间距 45.55 mm，沿轴在约 223.75/243.75 mm。摩擦参数只是对照，力下界尚未考虑实际双指耦合、碰撞、跟踪或安全余量，不是夹爪推荐设定。下轮可优先核对这个宽抓点的开爪逆解和两指接触，再通过原材料/支点验证较长力臂或附加承托，不发超限动作。报告 `cola_asymmetric_force_frontier96.iwMY2MPW/work/full_shelf_visual_readback.json`（SHA256 `1e73c6f3d6340d543514808a4ea45e4668db8f5af66e463799140a42fb8675e1`，71 项测试），仿真已退出。
- 两机对摩擦参数 0.5 下的三个最有利宽抓点，用扰动后 RGB-D 对齐触点，从原数据集工位筛正面/斜向腕姿。全开时 29 的 36 个、96 的 48 个候选均未找到无碰撞的开爪终点；报告分别为 `cola_wide-front29.itfoVPPT/work/full_shelf_visual_readback.json`（`2f5b17b019bea57deebac7784cb518a4392ad49300addc9e35964e435fa5a04f`，66 项测试）、`cola_wide-oblique96.IossKXfF/work/full_shelf_visual_readback.json`（`b83450ea19fdf80455f9e7493d27f7f92d9fc41f9c553599cb616668e5b2b77b`，73 项测试）。实际夹爪的 20/40 mm 指关节位置分别对应 39.4/79.4 mm 投影间隙；先在架外收窄、保留瓶身 10 mm 名义间隙后，36/48 个候选仍未过开爪终点，均未进入闭合。报告 `cola_preshape-front29.tkqROTj9/work/full_shelf_visual_readback.json`（`691bbc6bcc51f85b99bcdc54bac426faabb06dc7be4c05bf57c464b4298541ec`，67 项测试）、`cola_preshape-oblique96.4GxhT7hn/work/full_shelf_visual_readback.json`（`eaad4d6ebde661b3c7ac580f2290d725bbcfe85092a4831764336d1c3f47ee52`，74 项测试）。未实际张合或移动，不能把点位候选失败直接归为机械臂长度不足。
- 96 解除固定腕姿约束做位置诊断，三个点位×五个关节种子×两个指垫深度共 30 解：30 解皆到达位置门槛（最好约 0.00019 mm），但 30 解掌部、右指和腕滚连杆都碰当前货架，未见免碰解，不是简单的臂长不足。报告 `cola_wide-reach96.qygIWAia/work/full_shelf_visual_readback.json`（`c2369225c851850681371f44d3e69ff18781f0a5ee35ad614a52479eda81f636`，74 项测试）。29 另预演瓶体向过道 5/10/15 mm；三组 ±1 mm 假设各通过 33/63/93 次承托和碰撞检查，最小承托边余量约 20.91/15.91/10.91 mm，随后各 12 个收窄正面进路仍无解。报告 `cola_aisle-preview29.NC97Yrja/work/full_shelf_visual_readback.json`（`ee7263f5e1145826c778d300e4174b09fc8167a10951179293752f31d3de8412`，67 项测试）。仅预演、0 执行动作；未将瓶子移出数据集货列或替换固定工位。
- 29 另预演仍由层板承重的瓶肩上抬 2/4/6/8/12/18°，宽抓点相应升高约 6.7/13.4/20.6/28.2/43.4/65.3 mm；三组 ±1 mm 假设的瓶体承托和碰撞检查均通过，但每级 12 个开爪终点都没有合格正面逆解，0 物理动作。说明在本次独立扫描范围，仅靠过道向平移或仅靠抬高瓶肩，不能让该抓点可用；下一轮优先改变接触顺序，不在同一强抓点反复增加位移或角度。报告 `cola_shoulder-preview29.SmSHxgXO/work/full_shelf_visual_readback.json`（`fd2cdb37777e7222acea7cc82a736f5b12c1405851f67c17f58dd9bffbb2d6bb`，67 项测试）。29/96 对应仿真及 GPU 任务均退出。

### 平面转向与瓶颈再抓对照

- 29：保持瓶体由层板承重，筛出 16 种可预演的平面转向。最佳候选先沿货架横向移动 6 mm，再绕距瓶底 10% 的轴向位置向过道转 5.5°；瓶颈向过道多露出约 20.97 mm，承托边缘余量约 24.65 mm。选三种转向终点复筛正面和斜向再抓，共 84 个候选均无合格逆解。未执行这些移动或再抓。报告 `cola_neck-staging29.2UlrT4dq/work/full_shelf_visual_readback.json`、`cola_neck-target29.2Y5n0bMI/work/full_shelf_visual_readback.json`，各 68 项测试通过。
- 96：复现原双指稳定闭合，0.12° 转腕计划通过 297 次几何/接触检查。实跑 16 条短段指令，腕部转了 0.106°，RGB-D 估计瓶身转角 -0.006°，未达到同向随动门槛；邻物最大位移 1.19 mm，没有发出松爪。报告 `runs_96/cola_planar-seed96.G1dBIQHR/work/full_shelf_visual_readback.json` 与 `runs_96/cola_planar_physical96.SWd2KpGC/work/full_shelf_visual_readback.json`；实测报告 SHA256 `822bf95888f925c8ccae8bf015956ff11af25256887c98a35e3eccee236c9312`，73 项测试通过，GPU 任务已退出。原双指稳夹不等于瓶身可随腕转动。下一轮优先筛能产生同向力矩的侧向导正触点；仍逐段复核伸入架内的连杆、邻物位移和承托，再验证两指接管。

### 瓶底侧单指导正候选

- 29：保持底盘、升降柱、待机位置和最新满架场景不变，用独立实测档案复核瓶颈侧。原接触边缘点最大约 0.33 mm，仿真几何检查确认静止张爪能使原边缘点单调退出；掌部向瓶颈横移时 8/8 条被货架碰撞阻断，不是局部逆解不足。报告 `cola_side-unload29.7T4pJVwC/work/full_shelf_visual_readback.json`。
- 瓶底侧在两台各 8 条对照中均有 5 条通过。最短方案每侧指关节原地开 4 mm，再沿瓶轴向瓶底平移 18 mm，最后沿右指朝向水平推进 5.1 mm；原 1 mm 位姿扰动范围内最小有利偏航力臂约 19.90 mm，最大试算接触深度约 0.318 mm。两机均使用头部 RGB-D 与腕部深度复核相同实例。29 独立复核 `cola_side-heel-verify29.WUjfVjJn/work/full_shelf_visual_readback.json`，SHA256 `e220ad686393ad4f365e7732a5b3f476765107193b3a0703403840aff20f72c2`，73 项测试通过。
- 96 重定时复核最短路径：164 步原地开爪、62 步无接触横移、204 步单指接近。命令及中点、三组视觉位姿共计本分支 3060 次几何/接触检查（含选取路径的初次筛查），进入架内的各连杆坐标系和连段也通过。峰值关节速度 0.02792 rad/s、加速度 0.2150 rad/s²，开爪速率 0.774 mm/s。报告 `runs_96/cola_side-heel-verify96.Vvzm514I/work/full_shelf_visual_readback.json`，SHA256 `03f59f72289f1034b0cf8675333a0f36c5b89aa56a4dd4ad06feab11018f70de`，78 项测试通过。两台 GPU 任务已退出，本轮无实际下发张爪或推动。首次物理仿真先测原地卸载：确认同一个目标由原层板独立承托、张爪后不滑动、不碰邻瓶；再考虑接续空手横移与右指试推。不能把该平面接触路线当成扶正或独立站立。

### 原地卸载物理对照

- 29 与 96 分别用本机站位、闭爪及整段几何凭据复现 938 条接近和 97 条闭爪。以当前测量臂角重设固定目标的第一组，两机都在张爪第 47 条指令停止：一指比原位回缩约 0.030 mm；瓶身最大移动 0.0065 mm，层板持续承托，峰值指力 0.752 N。报告 `cola_stationary-unload29.cf7X4rFh/work/full_shelf_visual_readback.json`、`runs_96/cola_stationary-unload96.Te8oqZav/work/full_shelf_visual_readback.json`。第一组原始逐步记录窗口从 1100 开始，停得更早，证据是复验报告内的子步保护；不声称有该窗口的逐步记录。
- 96 改为沿用闭爪时的原机械臂目标，其他阈值不变，到张爪第 80 条指令才停。原先的脱离判定被四个无有效冲量的子步触发；之后右指在约 0.017 mm 正间隙上出现 0.0000641 N·s 的单点冲量，不能当成已离开后又撞回。报告 `runs_96/cola_held-command-unload96.lyUXzB8F/work/full_shelf_visual_readback.json`，403 个原始子步无记录异常，SHA256 `f55bd80e8e377e296ba88b4844eac70e39ac9a7a58ea7d009a33691b30546c71`（`activation_trace.json`）。验证方案改为：两指实测各退出至少 2 mm，连续无指力，并在实测构型将两指向内缩 0.10 mm 后仍有三组 RGB-D 位姿下的几何净空，才认定已脱离。原力、支撑和邻物阈值不变，真实脱离后任何再次接触仍立即停止。

- 两机独立通过新版物理张爪：各 258 条张爪/保持、1290 物理子步，末段 892 子步无手指接触，末端开度比夹持时分别增加 4.078/3.921 mm，均为约 42.478 mm。瓶身一直由原层板承托，RGB-D 位移 0.0295 mm、平面转角 -0.00589°；峰值指力 0.780 N，整个回放邻瓶峰值 1.186 mm。两机各有 1020 个子步追踪（命令 1090 至 1293，覆盖张爪末端），无记录异常、无横移或推瓶指令。29 报告 `cola_geometry-cleared-unload29.OyHtcZen/work/full_shelf_visual_readback.json`（`e4cce94f22471f5c842df8218753a0454ca32a143219de0de932b70f25c40d1d`，78 项测试），96 报告 `runs_96/cola_geometry-cleared-unload96.L33eJOk9/work/full_shelf_visual_readback.json`（`04bd31d49efa0d34e38fd7ae46ddd10cc94bc185264187627d82638452dc281b`，83 项测试）。两机 GPU 任务已退出。
- 下一步从 `work/cola_cola_outer_edge/guide_after_unload.npz` 和 `activation_trace.json` 最后一条（命令 1293）提取 RGB-D 与实际关节，重新核对无接触 18 mm 瓶底侧横移。两机 trace SHA256 分别为 `9bc2b024ea964c737c9445fa0984006017d2ca78e29751bf22b55087c5cc215f`、`ec79662904725745d7a548f359ed1627971f41767a13aefebc0ecf7453f18293`。不得把张爪后的等开度直接视为原虚拟张爪节点的左右开度；保持实测姿态和净空再执行。横移确认安全之后，再单独进入右指拨转。此阶段瓶子仍横躺，不计扶正。

### 空手横移和末端 RGB-D 复核

- 29 和 96 分别重做已验收张爪，从约 42.478 mm 的实测双指开度出发，按最新 RGB-D 重算 18 mm 瓶底向空手横移。各 62 条横移、20 条保持，410 个受保护物理子步，运行时累计 1863 次几何检查。腕部末端偏差 0.00395 mm，旋转偏差约 0.00023°；无手指再触碰、原层板承托没有中断。物理记录中瓶身最大移动 0.0276 mm，全回放最大邻瓶位移仍为 1.186 mm。原序列均停在旧的终点 RGB-D 光流闸，未执行右指接近或推瓶。
- 29 报告 `cola_empty-heel-sweep29.rPBdrKt3/work/full_shelf_visual_readback.json`（SHA256 `3c7d52e53a696ecf9e7fed2ff371722ed969c2bec9988d2b1e81a154677dcc6f`，80 项测试），96 报告 `runs_96/cola_empty-heel-sweep96.h1WuFKFl/work/full_shelf_visual_readback.json`（`dc8e3e76848d2c217f522c2f90ee7237ab4204a0d9430a9c365a8f2acb803cf9`，85 项测试）。两机 `activation_trace.json` 各 505 条、截至命令 1375，无追踪异常。29 trace SHA256 `c8d87013a50bc1b8bbe36fc34ea1c1031b3a1450090bb1fed049c2631a5cb66c`，96 trace SHA256 `1677cdaf36c34499e960db47e4162660cdb47ce2af933353c8335049bc301bdb`。
- 旧光流受遮挡变化干扰；给光流加标定初值在两机同样没有解决问题。改用两台固定头相机匹配同射线深度与颜色，另用新腕视角深度排除偏移候选；保持整个原回放和停车记录不变，只复验 `guide_before_relocate.npz` 与 `guide_after_relocate.npz`。两机均得到 59/73 个固定头稳定点，跨瓶身约 207/186 mm；拟合瓶身中心变化约 0.0027 mm，腕部 630 支持点，对 ±6 mm 错位候选得分差 105.5。29 凭据 `cola_fixed-ray-verify29.3HvscVTq/stationary_rgbd_receipt.json`（`aad733ba48572a15278dfe64ea76f69ef1c1bb7eb42e711b9c4dd05f42cf37ec`），96 凭据 `runs_96/cola_fixed-ray-verify96.p5qY6HhV/stationary_rgbd_receipt.json`（`7d4ce2e7f3512a6f0f7785ee8d57ad2f2cba994c751db11d8bbf3042f9f2c4f7`）；新视觉判定在两机各通过 2 项测试，尚未在同一物理进程内执行新闸后的动作。
- 下一轮从两机本地 trace 最后关节和新视觉拟合的瓶姿复筛右指接近。实时再经过新终点视觉闸后，才允许小段低载荷触碰，并分别验证目标承托、产生的平面偏航和邻瓶保护；这一轮未改变瓶身为直立，不能计扶正。

### 首次右指试探：触到但没有拨转

- 两机都在实时横移后通过修正版两头加腕的视觉闸，重新筛 4.8 mm 指垫接近。各 7215 次虚拟几何检查、192 条接近命令、960 个物理子步，在腕部实测前进约 4.478 mm 后出现右指触点；有冲量的右指子步 33 个，峰值 0.205 N，首次触点后腕部再进约 0.229 mm。原货架实体接触监控未中断，邻瓶仍在 1.5 mm 阈值内，左指未加入、未增力、未抬起或重新夹持。
- 旧光流在接触后无合格解。归档用两路固定头逐射线加腕深度复查，两台均有 70/74 个稳定点，拟合中心变化约 0.0032 mm，偏航约 -0.00021°，没有达到 0.025° 的正向响应门槛；物理真值的偏航约 -0.000027°，与“不动”一致。原始右指 33 个受力点相对视觉瓶心的正向力臂约 35.46 mm，瞬时峰值绕竖轴力矩约 0.00728 N·m；该冲量分解只作离线诊断。几何扫查的 19.90 mm 是在姿态扰动和两候选支点下的最小值，不是采样实际力臂。新版在光流失败时仅允许用固定射线确认静止，绝不据此放行下一次推转。
- 29 物理报告 `cola_right-pad-probe29.H6jxNrTk/work/full_shelf_visual_readback.json`（`188c45f22b7dd59163ea37bb5119d0eaaa4006022cdde681ce494ddc2ae2922d`，84 项测试），视觉/力矩 `cola_pad-result-final29.vmEqiq3i/heel_contact_diagnostic.json`（`58febf78fd693c3949aef477773ddd2949dc696099739deb3a482a4d8f4c4e00`）。96 物理报告 `runs_96/cola_right-pad-probe96.lxUBcKML/work/full_shelf_visual_readback.json`（`6001e8d1f4ec7d3589fbeaa7db102ecfaede2861d3eaf92f554358c01e547082`，89 项测试），视觉/力矩 `runs_96/cola_pad-result-audit96.EQUYQcOT/heel_contact_diagnostic.json`（`6f464ff503c0bf876bd0cc9ee899b8c78e7b30f9e70b3dfcb578ee1a5d39181d`）。两台物理追踪各 990 子步无记录异常，GPU 任务退出。
- 下轮以同一已验收张爪构型比较向瓶底 30/42/54 mm 的更长力臂触点。保持 1.20 N 单指上限及同一货架、工位、邻物阈值；先做空手路径和真实视角复核，不沿已证实无效的 18 mm 位置增加力限。此前 54 mm 只是虚拟旧张爪构型候选，不是已完成的动作。

### 长力臂实测：42 和 54 mm

- 29 用张爪后的编码器和 RGB-D 复筛：30 mm 空手横移几何通过，但接近时未满足右内指垫的浅接触保护，没有执行；42 mm 通过，最小预测正向力臂 40.74 mm。96 的 54 mm 最小预测正向力臂 51.67 mm。两台第一轮均实际完成空手横移（末端误差约 0.0046/0.0033 mm），停在原视觉门槛。29 报告 `cola_long-heel-42mm-29.XWg016am/work/full_shelf_visual_readback.json`（`684b6d8aa7011facddc788d0d315cfb20663c3edba641b794f4d43c299c79d12`），96 `runs_96/cola_long-heel-54mm-96.2WdHtp6T/work/full_shelf_visual_readback.json`（`3218dea200d25a36eaf5d788182d28d00170ef6bb91276855a39445a374b41de`）。当时还未进入记录窗口，不把空 trace 当成完整物理记录。
- 单独复核发现是近景遮挡而非瓶身证据消失。54 mm 画面的两头分别有 33/27 条显著更近（约 29–162 mm）且颜色不同的射线。修订仅排除有实测深度证据的前景遮挡；仍要求两头绝对点数、完整引入前的最低覆盖、沿瓶轴的分布、拟合残差以及独立腕部深度。归档 42 mm 两头稳定点 45/62、腕部 494；54 mm 为 34/54、腕部 430。结果分别为 `cola_42mm-visible-ray29.DMBD3PCr/stationary_rgbd_receipt.json`（`f9d611adcd78d8a5213fdf32e2678a102de7d4dcc77393fc7b8da084c0fbeb76`）、`runs_96/cola_54mm-visible-ray96.1SlkbcMD/stationary_rgbd_receipt.json`（`a704f6f7a097eeb84b5f862bf58d7443bab230f0a445c63df06b22771e4d55c3`）。含无明确遮挡时拒绝的三项 CPU 测试均通过。
- 现场重放中两机均通过完整 RGB-D 横移闸并触到目标，触点后实际进给约 0.235/0.227 mm，峰值右指力 0.235/0.235 N；原始点位诊断给出的实际力臂中位约 54.32/63.77 mm，峰值偏航力矩约 0.0127/0.0150 N·m（18 mm 为 0.00728 N·m）。两台都因右侧夹爪开度分别漂移 0.105/0.101 mm 超过原 0.10 mm 限制停止。实际瓶体偏航的仿真读回约 -0.000155/+0.000476°，没有可验收转动。接触后固定头深度仍支持瓶身处于近原姿态，但腕部不能独立确认，不放行后续动作。邻瓶最大仍约 1.186 mm，未超过原阈值。
- 29 实测 `cola_42mm-visible-contact29.qVmjwPzD/work/full_shelf_visual_readback.json`（`60060534503f98ebdc6ef444ae39e064ad7e86dcf7a2ea23a6af71c955883b0e`，86 项测试），原始对照 `cola_42mm-contact-audit29.F5hxYx3F/heel_contact_diagnostic.json`（`f9597d570b624fcc3ed5f6af23a29812b217e5d0b3f1ad33157a8d39f5ab0245`）。96 实测 `runs_96/cola_54mm-visible-contact96.Aya3zFV9/work/full_shelf_visual_readback.json`（`cb65cbebe00f3184eed36a5d7afd693f84c24492af07b17ec5cdae6478f13712`，91 项测试），对照 `runs_96/cola_54mm-contact-audit96.zEmsZQJs/heel_contact_diagnostic.json`（`d0bc081fb6f62f43184b8f6fcf573e7fc7ce9f0c9ca55ff1fb220a1134d7a1b2`）。两机分别保存 837/810 个原始子步，无追踪异常，所属 GPU 进程退出。
- 已知三档同向右指试探未观察到可验证转动。优先改变接触进路或进给方向（如先退到过道侧再绕开原掌部碰撞），以及复筛能够保持实测开度的闭环控制；不扩大 0.10 mm 开度保护或 1.20 N 单指上限来复跑同一动作。

### 左侧绕行与保持开度的物理复验

- 29 从已实测并哈希绑定的张爪末态（命令 1293 的关节与三路 RGB-D）复算，不执行新动作。初始退离、沿腕轴反退、先抬及在 36/50 mm 退离后转腕的比较，要么退离时碰瓶，要么沿瓶颈侧横移时掌部碰货架碰撞体 `_105`。报告 `cola_neck-aisle-detour29.NSta7f90/work/full_shelf_visual_readback.json`、`cola_neck-measured-escape29.03nedSAI/work/full_shelf_visual_readback.json`、`cola_neck-turned-detour29.luByh67V/work/full_shelf_visual_readback.json`，分别 74/75/75 项测试通过。
- 用 `_105` 碰撞对象的完整包络和三段夹爪实际几何计算，过道侧前沿 Y 约 -277.0 mm，起点夹爪最靠架内处约 -156.35 mm；计入 8 mm 名义净空的退距约 128.65 mm。9 条几何候选都能在架外完成横移，但回插时 8 条碰货架，18 mm/+12° 那条先用左指末端碰瓶（掌系轴向约 30.85 mm，超过内垫 26 mm 界限）。以此为基础再比 ±10°/0° 俯仰和 35/42/49 mm 停靠，9/9 条仍在回插时碰左指末端或掌部。没有虚拟放宽碰撞或下发动作。报告 `cola_post-front-bypass29.dRZHqIgT/work/full_shelf_visual_readback.json`（`76dc288d14ed95476cf05b1e351168702676fa0c34d995f446df884dd36c59aa`）、`cola_neck-pad-align29.p9gGHdQP/work/full_shelf_visual_readback.json`（`bf29efb72749b8c667f8986c600d38fdc9c1c5220c46dce90d729fce923ec2cf`），各 75 项测试。
- 96：54 mm 位置的对称开度包络先被浅右内垫几何门槛拦住，没有下发接触。用实测单侧受力轨迹定义并实时检查更窄的开度范围：左指 [-0.075,+0.005] mm、右指 [-0.005,+0.100] mm，保留原双指总约 0.10 mm 漂移上限和 1.20 N 力限。13 条接触后的反馈样本，最大命令校正约 -0.0575 mm，实测左/右最大漂移约 0.0487/0.0979 mm；接触后腕部实进 0.259 mm，指力峰值 0.305 N。瓶体物理偏航约 +0.000365°，头部深度仍与近原姿态一致，腕部独立模板区分裕度只有 20.4（要求 30），未认证拨转或后续动作。报告 `runs_96/cola_54mm-asymmetric-opening96.CKwm8Xsf/work/full_shelf_visual_readback.json`（`9e2a0f9447ac4ef471c2a1a4ec1b02e070c1b077be46a48e6b5853081311a5a5`，93 项测试），820 子步原始追踪（SHA256 `caccf935411da48b332aaf54e757f505865e81414d9553228ac829836457915e`）无记录异常。两机任务已退出。
- 下一步不要在同一条水平受力方向继续重复加位移。可乐保留经过验证的张爪、空手横移和开度反馈，换接触面或支撑方式。并行可回到已有扶直记录的红酒瓶，针对撤掌后的独立站稳进行新试验；仍须使用原货位、初始关节和底盘/升降柱固定条件，不把已扶直但仍由手托住算通过。

### 红酒瓶撤手支撑与可乐斜向接触复核

- 29 用原始头部 RGB-D 对撤手前、撤手终点重新拟合，不使用 actor 位姿做视觉输入。倾角 22.22° → 22.43°，终点仍有掌部接触、连续脱离子步 0；原仿真记录的瓶体平移约 0.31 mm。终点瓶底基准比架面前沿向外约 10.35 mm。不以瓶底基准代替支撑面，按瓶体网格裁切层板后，五种轴向重心假设的最短有符号支撑余量约 -43.43 至 -81.24 mm。直接撤掌的方向不优先。该审计不执行动作。
- 在当前案例的离散几何对照中，将瓶竖直并向架内移 18/24/30 mm 可满足三种接触带下的支撑余量门槛；12 mm 及以下未满足。这个结果只用于选重新夹稳并回送的目标，不作为运动路径或实测释放结论。报告 `audits/recovery_v02/wine_departure_support29.Gcnmc6l0/support.json`（`4f9b0fdfcfa7cf70bb0ffa58c4cb0b2127a4f5afc22a1d591494eec337dc8ca6`）。
- 96 从本机已验证的原层板张爪归档重建，54 mm 空手偏移通过几何检查。对照同一腕姿、同一起点的 0°/+15°/+30°/-15°：0° 有三种位姿假设共同的内垫接触（5.0 mm，最小偏航力臂约 51.7 mm）；两组向上斜推在 4.3/4.0 mm 首次触及指垫有效区以外；向下 15° 在 5.3 mm 内未建立三假设共同接触。这里只比较接触几何；0° 不推翻此前物理拨不动的结果，不重复加大推程或放宽碰撞门槛。83 项测试通过，无臂或闭爪动作下发。报告 `runs_96/cola_oblique-heel96.ZdCfa2MJ/work/full_shelf_visual_readback.json`（`224c0b6333a6baf7c1f852f566f83e63bd3cfb988ffa71f1b5acd4171ce4a80a`）。

### 肩部冲量后的在架恢复入口

- 新驱动 `bottle_inboard_recovery.py` 用单次肩部冲量，不设置瓶子姿态、不直接搬动物体；保持冻结工位和满架碰撞。RGB-D 识别到原货列内且倾角超 8° 后，还需确认物体仍接触层板且不依赖复位姿态下的手臂承托，才进入有逐关节约束的进爪检查。末端接管只到已实现的闭爪及承重短段，不能将该阶段记为回位落稳。
- 29 红酒瓶两种向架内扰动的末次物理倾角分别 0.261°/1.204°、位移 1.41/1.65 mm；96 可乐瓶两种分别 4.289°/3.332°、位移 2.76/3.86 mm。一次可乐 RGB-D 独立拟合 4.025°，其他三次没有可用的末次扰动姿态拟合。上述四次均未触发恢复，不作为恢复成功。
- 较强横向（29）/斜向过道（96）冲量的第 5 个控制步分别约 54.2°/55.5°，终点瓶底基准已比原层板低约 1365/561 mm。两例底盘最大位移均约 0.00095 mm，固定工位关节偏差最大约 0.00000126。六例均为 0 进爪、0 闭爪；两机各次新脚本的两项测试通过，实验已退出。不要把视觉未找到离架瓶解释成架内抓取失败。后续使用既有仍在架上的倾倒案例解决接管，离架响应独立处理。
- 报告目录（按各目录下的工况名再进入 `full_shelf_visual_readback.json`）：29 `bottle_inboard29.UpGdBt1N`（SHA256 `f18c7b19b179537943db98e4c27ad5e9fe418726288341ca4df408e88eb01126` / `c0ca53b29d390d020c3d1dc78a93e3f024af1e0a736f2bf6b118103b1aa580f2`）、`bottle_side29.Q8BKyB1d`（`ee32fa775b4c29d73cc60be8e56401f3b7c65c86a0d85e844360322c57c25660`）；96 `runs_96/bottle_inboard96.ecHSO5nU`（`936fbdcec5c2025e13ec73869169357e7f7689d56d286feb11972b869713cb7e` / `08862ea9fdaadc8283cc203f9e363e17634480dd087d2ddec405333e679a6e91`）、`runs_96/bottle_side96.Jf9ltQ4T`（`7a50099473c0f5add21c30b68a1014ac6d23ca1126acaad32bb1a56922a9bbf7`）。

### 落地后卸载：两机独立子阶段

- 96 用 51 档单侧指关节位置复筛原可乐落地点。原结果在横向 −1 mm 假设下只剩右指；重筛 37.1–37.9 mm 在静态五组中均有双侧接触。最宽 37.9 mm 进一步通过 5 个位置假设 × 5 个落稳姿态的开爪和局部 25 mm 退让扫掠。只作为候选，不称实测夹持或完整退架。报告 `runs_96/cola_grounded_jaw96.z3rtuAqN/work/full_shelf_visual_readback.json`，SHA256 `00bccc9770a23577d79a3804e8a5132643da5c12f4fef7038f55d786cdad52e4`。
- 独立动态子阶段只初始化一次臂和目标姿态，物体随后保持动态，不把预置落地算完整扶正。29 初次以闭爪姿态初始化的峰值指冲量 0.10516 N·s，超过 0.045 N·s 即停止。改成全开，再由真实控制器限速闭合的回放，两机均在首爪指令前检测到同列第二瓶物理接触。冻结清单两种瓶的首二排碰撞包围深度净空均约 0。29 报告 `wine_physical_ground29.r3v3Rifc`、`wine_physical_ground29.c9faXuRh`（`c9948a6698af5660cc6d99adfea9906acef80072678747b7ef2198a6c45f291e`、`cf9ae8df19ad2648350be08ce3bd14bafac5a948ca3d5c14d8616407b4646650`），96 报告 `runs_96/cola_physical_ground96.BMJhOY18`（`911f6c561d3ba6ac53f909201f138b1d907e697d918ab2014292f1052cba8019`）。
- 29 向过道侧移 2 mm，对所有候选臂节点重求解，并重复原五组开爪和逐关节扫掠。最终动态看到了 23 个连续无夹爪接触的层板承托子步，但未进入闭爪，另一货物位移先达到 1.581 mm，超过 1.5 mm 后停止。尚未确认该位移是否与夹爪姿态、世界初始化或次级接触有关；应先分辨最大位移物体和首个异常子步，再选落点，不放宽阈值。报告 `wine_physical_aisle2_ground29.mKw2nNIE/work/full_shelf_visual_readback.json`（`c7de894feaedfbeda2ed1a8eed96244da97f57fe5107af8dd5d590b251226d05`），保留终点 RGB-D。两机任务已退出。

### 区分原场景漂移、落地净空和视觉高度误差

- 29 的未改动、仅手臂、仅红酒瓶、两者合并四个保持对照，都在第 22–23 子步由第 4 层第 11 列首排 `SportsDrinkPET:0:3:10:0` 触发 1.5 mm 门槛。未改动组的位移 1.580737 mm 与合并组相同，停机样本只有该瓶和层板的原接触，无夹爪接触。96 可乐瓶的“仅目标”与“合并”均在首个子步出现同列第二瓶接触；“仅手臂”与“未改动”的停机相同。原始逐步接触证据分别在 `ground_contact_control29.5UpT30N7`、`runs_96/ground_contact_control96.cO1NaP9c`。
- 新静稳门观察全部货物连续 24 个控制采样，以最大位移 0.25 mm 和最大转动 0.25° 判定；两机均在新增第 74 个控制步通过。仍以原 1.5 mm 保护监视实测。向过道侧移 2 mm 后，29 的红酒瓶与后瓶在子步 45 接触（约 0.009 mm 几何重叠）；96 可乐瓶首个子步接触（约 4.395 mm 重叠）。报告 `ground_after_rest29.gERulZFt`、`runs_96/ground_after_rest96.xvSmrgxr`。
- 29 在独立测试落点向过道侧移 4 mm：333 条闭爪命令，20 个连续物理子步双指接触，目标连续 1725 子步层板承托，峰值指冲量约 0.01035 N·s，邻物位移峰值约 0.622 mm。原自由 RGB-D 拟合瓶底比实际高约 10.56 mm，未开爪。动态报告 `ground_slot_clearance29.tGZptjxT/work/full_shelf_visual_readback.json`（`4385be5066e0a6970883bef649d9602714d4c0fa198464d3a4379dc3aec23ee5`）。只读同一闭爪帧、原层板平面和目录表面以重新拟合，三路投影深度无冲突，平面定位离线误差约 1.061 mm。报告 `grounded_depth_audit29.q3GFhZGB/vision.json`（`e5d35a7ff2e7c0868312033583ed33405de2fe7d9ef1244be74240e97a1069c0`）。
- 96 向过道侧移 8 mm 的候选未再触发后瓶接触，但 43 子步内可乐瓶在原层板上从近零倾角逐渐向货架 X 负侧倾到 2.14°，瓶底三轴移动不足 0.02 mm。夹爪无接触、未闭合；邻物最大约 1.184 mm。应检查瓶底独立支撑，不继续用更大前移量来追求闭爪。报告 `runs_96/ground_slot_clearance96.rvNGCkbq/work/full_shelf_visual_readback.json`（`8439d91b62047f770daa584a10a6fc779e5ed9f55653957dd4a6b816c11277ca`），逐步接触证据 SHA256 `509b6007a91557a8f04b7fa69bf922530949b4636ad41af82617432582b2a82f`。
- 29 将层板约束拟合接进同一次动态回放，复现 333 条闭爪、20 个双指接触子步，深度复核通过（平面与计划差 1.061 mm）。随后用实测关节和新视觉姿态重算开爪，虚拟首帧未建立双侧接触，故 0 开爪、0 退出；保留原保护。下一步以实测夹爪、RGB-D 误差包络和保存的两指接触记录比较首帧，而不是继续放宽视觉阈值。报告 `ground_rgbd_anchored29.KMVsVkgS/work/full_shelf_visual_readback.json`（`4d26dbaeb5a2f7bd79d67a4ddd93c6254e4b059069a6757c090fa94616a43819`）；进程已退出。以上仍是预设落地子阶段验证。

### 瓶底稳定着陆与实时开爪复核

- 29 将实测夹爪和深度复核扩展到 9 组平面误差及 3 组实测到锁存臂姿，每组必须只减压并退离、且至少一组重现物理双指接触。实测左右单指关节开度约 29.991/30.706 mm；误差 `(-1,-1) mm` 的第 2 个开爪采样，右指最大预测接触从 1.195 增至 1.690 mm，超单调减压门槛，0 开爪、0 退让。3 项回归测试通过。报告 `ground_contact_envelope29.E57gnSSJ/work/full_shelf_visual_readback.json`（`c01ebce180c335fb4950029ca7fad4b0428ea89b08c56ca4d7b9abadbe9e90fe`）。
- 96 复制完全一致的可乐碰撞体、质量和惯量做隔离试验。整层板与仅顶面时均复现约 2.14°，绕竖轴 ±90° 后倾斜方向随瓶体转动约 ±90°。重心本地横向偏心小于 0.03 mm；三个底部高度带计算的重心投影余量均为正（约 13–30 mm）。症状并不依赖邻瓶或货架侧板，静态的理论支撑余量也不能单独证明动态稳定。报告 `runs_96/cola_upright_support96.RtbJdTsO/work/full_shelf_visual_readback.json`（`650d5f44388c80401e4a8229311d76131977b92a96e62bc7bc7c5e0fac961fbd`）。
- 96 反倾着陆：隔离层板上 +0.20° / +0.25° 在 0.05/0.15/0.25 mm 底高三档均连续站稳 240 子步，+0.30° 三档均在第 50–51 子步超过 2°。完整货架的 +0.225°、8 mm 过道偏移候选，用预设置落点且机械臂留在原待机位，连续 240 子步无手支撑，末态倾角 0.432°，末 20 子步平移与转角漂移读回为 0，邻物峰值 0.103 mm。分别见 `runs_96/cola_upright_lean_margin96.nye5G87s`（`fa5876f6922407921cd47d3d4ba579d46c28e989eae0ad991d0128f16abc4896`）与 `runs_96/cola_lean_full_shelf96.0FMEo2cF`（`374994c339461b615de7c014cf31c47990e74f4efe346b799f24135c6199206b`）。它通过的是候选落点独立站稳，而不是从倒伏抓取归位。
- 29 同样闭爪后复现右指几何拒绝点并保存完整实测关节。三个开爪采样的右指单关节为 30.706 → 30.786 → 30.866 mm；最大接触深度 1.195 → 1.116 → 1.690 mm，最后一个最深碰撞点与前一个相距约 0.78 mm，法向转约 52°。这不是同一点的平滑加深；新碰撞面到底是接触特征切换还是几何贴靠需要继续核对，不能放行该路径。报告 `ground_contact_witness29.dVcB4mtk/work/full_shelf_visual_readback.json`（`c07a487a444160a5467198b3a7841f8f75f671de2d3c1db8adf800a04a044ecd`，3 项回归测试）。
- 96 对候选反倾姿态重算机械臂落地与退出并通过几何，但同时初始化开启的机械臂到末段姿态时，动态第 47 子步报告同列后瓶冲量约 0.00385 N·s（点分离约 +0.0688 mm），动作用保护停止。当时没有手臂碰货物的记录、0 闭爪、0 开爪，不能把被动独立站稳直接移植为带臂流程。下一步从原待机位连续进爪，避免预置末段臂姿改变初态；重新确认位姿和后瓶作用于哪一阶段。报告 `runs_96/cola_lean_active96.xgXvjAQH/work/full_shelf_visual_readback.json`（`1950fddce261f7fb2b725c4920a6cf2e35569232aefc119e1fdfa4097b321742`）。两机均已退出。

### 连续进爪与接触见证点复核

- 29 用已归档实测关节筛 13 条开爪开始时的小幅腕部偏置路线，侧向、轴向、耦合和原位对照均未越过右指瞬时深度跳变；最迟在首 0.08 mm 开度增加时被拒。全部离线，0 动作。报告 `wine_release_bias29.SZ8orQjT/work/full_shelf_visual_readback.json`（`dd051d0ceedfd10b5fb811efe77fce98f6ae0a49468f31e42a734457a2529b60`）。
- 用手指的原三角碰撞网格逐面裁剪到瓶体原碰撞凸体，得到嵌入表面积，不把三角手指当凸体。最不利 `(-1,-1) mm` 这一假设中，开度从 0 到 0.02 mm 时最深碰撞见证深度 1.195 → 1.768 mm，而右指嵌入面积 96.43 → 94.40 mm²，至 0.8 mm 已减到 24.53 mm²。名义位姿在 0.24 mm 已完全脱离。各自 8 个点的面积单调下降；本结果只覆盖两种位姿，未改变动态开爪门槛。5 项本地回归通过。报告 `wine_release_surface29.SsrlNexp/work/full_shelf_visual_readback.json`（`ad54f0ffc30514601146f1978dbc758ba30e61c3108bc3e43202a48d287f14ee`）。
- 96 保持机械臂在原示教待机，瓶子落点的三路深度定位与计划相差约 1.071 mm。接 25 mm 局部退离终点的 RRT 只得近似解；向过道再退 28 mm、升高 10 mm 得到精确连接，共 280 个架外连接与 293 个局部插入命令。整段误差检查在瓶位横向 +1 mm、实测单指约 47.856 mm 开度的第 637 个几何采样发现左指与瓶 0.0163 mm 重叠，0 命令执行。报告 `runs_96/cola_aisle_continuous96.kSmdj7SR/work/full_shelf_visual_readback.json`（`fabe2cf06cdc2d6fd9bc0a1998aca308c2e3b98cf7b04017ef2e1f228e10b635`）。
- 29 再复核完整 9 组平面误差的首段（保存实测臂姿，0 至 0.8 mm、每组 8 个开度），两指的所有单独碰撞面裁剪面积均未增加。覆盖范围不包括其他臂姿，也不包括余下开爪与撤臂；正式开爪仍要求验证整段和物理安全。报告 `wine_release_surface_family29.BhEsnyQO/work/full_shelf_visual_readback.json`（`c14a8b443e1514c7d91aff16e87f6dc7dde103a1b686f3cc927d9bce98f867bb`）。
- 96 在原第 637 采样处筛 6 个局部绕让：只抬高 0.45/0.75 mm 不改变拒绝点，横向正偏约 0.45–0.50 mm 将左指首触推迟到第 655 采样；反向横移提前到第 625–626。六个候选均未通过完整包络，0 命令执行。下一版保留已通过的外侧连接，在更长的局部插入段维持横向净空，末端对齐前再单独检查，不增加接触容忍度。报告 `runs_96/cola_entry_local_clear96.NLZnxpah/work/full_shelf_visual_readback.json`（`36aa6da790d1ebd3ffa0c612a67202c9a3ab9e6de0b463c6395c53816c45d659`）；两机本轮进程均已退出。

### 首次验证松爪后站稳，以及可乐连续进爪

- 29 红酒瓶的后半段通过动态仿真：原货列内过道侧偏 4 mm 的预设置落点，固定底盘和升降柱，闭爪 333 条；以原 3 mm 深度上限、不新增碰撞、不回碰、每部件交叠单调和实际指端冲量保护为前提，通过 9 个位置 × 3 个臂值范围、11,259 个开爪及中点采样，3 个虚拟起点与实际双指接触一致。随后真实仿真开爪 208 条、局部撤手 113 条，原层板连续承托。撤手后连续 40 个物理子步无指接触，最大倾角 0.417°、平移漂移约 0.0063 mm，邻物全程峰值 0.622 mm，底盘峰值位移约 0.0021 mm。报告 `ground_area_unload29.Mo0Jgbqt/work/full_shelf_visual_readback.json`（`005660d2787315c4eeb48a3900596f18a0344820a1dd2d0912f711b2c4ea72aa`），逐步记录 SHA256 `c77048b36f9f434265f967313e501b38dd1947b3cb1e8d6aadc220456785ecbe`，终态 RGB-D SHA256 `df30adeb16dda9f5d768cb5f80d6f0bd1a6ca7f0d2561b6d1914f5eddb1d76e8`。6 项远端回归通过。本次不计从碰倒后进爪、扶起和搬回原位的完整成功。
- 96 全区间预检发现左指两处真正的干涉区：路点 318–352、468–499。两处各保留正向横向 1 mm 净空再恢复末端原姿态，得到 573 条开爪进路命令，五组 RGB-D 偏差与实测/目标两个开度共 10 组扫掠均过。可乐瓶仍为单独预设置的落点，但机械臂从原示教初值连续执行，没有设置末段姿态。物理执行 21 条后，跟踪差 0.005679 rad 超过 0.005 rad 保护而停止，未闭爪，无指端冲量；货物最大位移 0.103 mm。较长的单区间首轮报告 `runs_96/cola_entry_corridor96.dTGEkzbj`（`dd0216467c4a1f8d840e77199790c797c4bb7df23c2c95bcd62c48153222ae92`）。双区间报告 `runs_96/cola_entry_two_zones96.EvtW2O06/work/full_shelf_visual_readback.json`（`4add5396f0e608180ebe1662f44364c567c8c4eb05a17a5ea2dd2a462cf9eba7`），已检查的目标路点 `work/cola_nudge/checked_continuous_entry.json`（`a434a594395d24ecdd3e6c5dae38a45c5e3e690d26be17d58c375ed4e13f6d37`）。下一步只减速/重定时进路并重新审核，不提高跟踪阈值。两机本轮已退出。

### 29 红酒瓶承重与 96 可乐进路复验

- 29 原短抬预检发现，实测关节值直接过渡到以旧指令为起点的轨迹时，第一几何采样的瓶底预测侵入由约 0.069 mm 增到 0.228 mm，未发抬升指令。报告 `wine_lift_setdown29.wpX45vAx/work/full_shelf_visual_readback.json`（`5e7b65dbc3cfca88d69282163c4402f5465ccd5bb2ac1af20d98573b07672ac7`）。
- 29 改为从当前关节读数和预紧后的三路 RGB-D 起规划；同一相对抬升同时从实测及上一条命令作两组包络，结合五个瓶位，共 960 个携瓶扫掠样本通过。仿真在第 20 条抬升指令触发原双指承载保护：左 0.334 N、右 0.578 N，左侧低于 0.35 N；瓶未离板，相对夹爪最大滑移 0.617 mm，未发放回、松爪或退臂动作。报告 `wine_lift_measured_start29.qJu8zCpX/work/full_shelf_visual_readback.json`（`9fcf4b12333f40667c8c33ff93945e227ed301c619ea17ae35239dd230d39776`）。这轮从预设置落点开始。下一轮优先找有层板承重的低位双指接管或支点扶正，不提高夹紧上限或降低载荷门槛。
- 96 保留同一已审查路径，间插采样把进路减速至一半并重查五组瓶位及两种开度。实跑推进到第 62 条，第 5 关节跟踪误差 0.005101 rad 超过原 0.005 rad 保护，未闭爪，无指端接触。报告 `runs_96/cola_entry_slow_replay96.Y3BHJoVh/work/full_shelf_visual_readback.json`（`635a6e08db7bf49ab636e7ec722a6bbfef85eba53f6ea7218704fa3d688d3e67`）。
- 96 在已审查的同一 1146 条开爪轨迹上测试误差预警停留，重新检查 22,920 个碰撞采样。推进到第 183 条路点命令，120 次原地多保持一个控制步均让误差降到 0.003 rad 以下，峰值误差 0.004840 rad，未超原 0.005 rad 门槛；达到等待预算后停止，0 闭爪，邻瓶峰位移 0.103 mm，底盘峰位移 0.0021 mm。单次停留的指令二阶差分最高约 1.84 rad/s²，超过本轮规划的 0.50 rad/s²，停留对照仅说明跟踪落后可收敛，不作候选执行方案。本地已添加停留加速度预检查。下一轮在误差累积区做连续限加速度减速，不扩大原地停留预算。报告 `runs_96/cola_entry_tracking_wait96.ZkDQD7I7/work/full_shelf_visual_readback.json`（`b440027f9a401c2bd159ad1f1c370ca17af3153dc854703ace211d2d014bc370`）。两机本轮仿真都已退出。

### 原扰动扶正前缀与连续进路

- 29 复现原 `nudge` 和独立验证过的内倾 RGB-D 起始帧。保留原两节点前缀，沿货架横向加 0.16 mm 相反方向的平滑补偿。三组位姿各 32 次检查通过，最高掌托几何深度 0.515 mm；逐关节坐标/连杆扫掠也通过。实跑第 17 条指令触发原侧倾/位移保护，瓶底视觉内移 −0.114 mm、扶直量 −0.079°，仍有掌托，邻物最大位移约 0.0062 mm，未松手。报告 `wine_inward_lateral_trim29.DTweCqWP/work/full_shelf_visual_readback.json`（`99c3c457f839d714c87dd51391ca2b796efd719649f76cc6b7c3362b6c6fb249`），远端 19 项回归通过。不能将 26 节点几何结果当作物理内移。
- 29 原场景刚体读回红酒瓶质量 0.70 kg，重量约 6.867 N。即使两指的合力全部用于竖直承载，现有短抬试验每指 1.5 N 上限也只能合计 3 N；在此载荷窗口中不能只靠两指维持这只瓶的悬空。该读回只用于仿真审计，不是视觉控制输入。不再以相同夹持位和载荷窗口重复直接短抬，先用层板承重，另找能形成扶正力矩且不引入侧倾的接触方式。报告 `bottle_contact_load_bound29.j62QYtmj/load_bound.json`（`7c3d033d30be63f3dd33d8c6d6c789d6f9f5e8f7a697eeefa9f12a2a19683cd9`）。
- 96 按每周期最大七轴增量连续重定时，无原地等待。1780 个命令规划峰速 0.02899 rad/s、峰加速度 0.33774 rad/s²。六组假设各 3560 次碰撞采样通过；过道侧 1 mm 假设、实测开度的第 2128 个样本左指出现 0.0433 mm 干涉。进路/闭爪指令皆为 0。报告 `runs_96/cola_entry_continuous_retime96.V97BCoEo/work/full_shelf_visual_readback.json`（`ca4253fa9d7b496191a598d3959556e6faffd36df88920be1b0ce4e309cfcaa8`）。保留原起终点和低速边界，局部净空版在独立目录重验，不拿稀采样记录替代连续减速的新预检。
- 96 复现上述第 1064 个指令附近的单处干涉，在局部加入 +0.65 mm 横向净空，再连续重定时。1781 个命令的十组位姿/开度、35,620 次碰撞采样全通过，规划峰速 0.028995 rad/s、峰加速度 0.317225 rad/s²。由原示教待机位连续实跑到第 839 条指令；最大关节跟踪误差 0.002227 rad，低于原 0.005 rad 门槛，底盘峰位移 0.0012 mm。第 4435 物理子步记录同列前后两瓶的原先无冲量接触：约 0.003394 N·s，点分离约 +0.0447 mm；夹爪没有接触、闭爪为 0，触发原护栏并停止。报告 `runs_96/cola_entry_continuous_clearance96.XUqg4KmP/work/full_shelf_visual_readback.json`（`8771aa803c26ab826ca9897ef2af92b4007f7bd9d78b1008b2c19dbbee562ffa`）；同轮 `work/cola_nudge/checked_continuous_entry.json`（`533bddd11f96988026441a2833b756979f8f24f814d8ea69317705c0f97e0e9c`）。瓶仍是预设落点，保留该进路作为后续诊断，不记完整恢复。
- 96 同场景、同预置瓶位、同原始机械臂待机位的静置对照完整运行 839 条保持指令，经过 4435 个连续无手支撑物理子步，无目标与后瓶的新接触触发，末 20 子步位姿漂移读回为 0。报告 `runs_96/cola_entry_matched_passive96.Q9VKB4jC/work/full_shelf_visual_readback.json`（`76b332e5e37955eabc2d8e35cd05fbb1f522a2b80fb87850a2f8315f7132d2e5`）。同样的静置时间不能复现进爪停止；下一轮在第 839 步前截取逐子步接触与距离，并对进路几何作局部对照，不关闭目标与邻物接触保护。两机本轮仿真均已退出。

### 96 可乐唤醒对照与 29 红酒瓶双接触腕姿

- 96 直接使用已校验的净空修正版前 845 条命令，重新检查五组瓶位、两个开度的全部前缀，禁止进入闭爪。再次在第 839 条进路指令、第 4435 物理子步触发同列前两瓶冲量。记录的 80 个子步无审计错误、无手腕或夹爪非零接触冲量。第 4356 子步三瓶均休眠；触发时三瓶均清醒，左指独立实体距离约 39.542 mm，其余被测腕掌连杆更远。独立碰撞形状的前两瓶间隙由约 0.583 mm 变为报告重叠，PhysX 接触点仍报告 +0.0447 mm 分离，两者不是同一几何度量。报告 `runs_96/cola_entry_trigger_witness96.cZl5oJLJ/work/full_shelf_visual_readback.json`（`ef9decdb8c3ea7c05759df0698f355d6929af3e468b431548b2f42d600979d6e`），逐子步 `work/cola_nudge/entry_trigger_audit.json`（`2100c3d143d30ba19f5821da7162fff0efe1170e245b7261f6e1d10a0c277f03`）。
- 96 匹配对照仅在第 835 条原位保持指令前唤醒原本休眠的前瓶，未设速度、位姿或臂运动；第二、第三瓶起初仍休眠。第 838 条保持指令复现前两瓶接触，夹爪仍无接触。证明本预置落点的前两瓶报告接触无需机器人撞瓶；不关闭原接触门槛。报告 `runs_96/cola_entry_wake_only96.SuoeRiZv/work/full_shelf_visual_readback.json`（`4b6669132a69d4490040c73fa377a65734b02bc736addc041cb59cac3baa5d6e`）。
- 96 保持候选中心、反倾角和满架，只绕瓶轴改变 ±10°。−10° 在候选静置期尚未唤醒已触发同列第二瓶接触；+10° 唤醒后第 7 条保持指令越出原落点保护。两者均没有通过 240 子步窗口，机械臂保持原姿，无闭爪。报告 `runs_96/cola_awake_axial_yaw96.Dqtpn8Hj/yaw_-10/full_shelf_visual_readback.json`（`0b52bdc2314564dd98cedffb76912a3edbe8f835930a03fedb3163480e797119`）与 `yaw_10/full_shelf_visual_readback.json`（`d721a964bad6b639165727774c56c8e45fa74b944cb227f9bb3038c45552eb78`）。下一步先找在明确原货位允许包络内、能够以清醒状态落稳的候选，不重复扩大轴向转角，也不拿纯静置结束代替放手。
- 29 对原实际碰歪 22.218° 和已实测的 6.397° 内倾帧做层板托重、单浅压法向力矩计算，使用仿真载荷审计的 0.70 kg、五个瓶位和五个重心假设，保留保护余量。修订筛选分别有 18/145 个低位候选；只说明力矩可行性，需求还包括层板摩擦与机械臂净空。筛选 `wine_low_tool_endpoints29.VVE5YGpv/screen.json`（`a46d8f5fc8154610ce254e64b045ee4db0f5fc5de4f59a9a1e85693e57d481e4`）。
- 29 实测原扰动上掌托点与低位候选相距约 99.5–115.8 mm，工具保守外形尺寸没有排除双点接触。固定当前掌托接触材料点，抽查 3 个低位点的 20 个腕姿尝试：8 个没有长度匹配的几何种子，3 个逆解失败，9 个得解但指尖对瓶身穿透约 9.95–23.77 mm，远超 0.4 mm 浅触门槛。没有恢复臂动作或闭爪。报告 `wine_low_tool_endpoints29.VVE5YGpv/work/full_shelf_visual_readback.json`（`43cb2949c1308066e12c731fa743f9ca05637b567c0cf4c864fdd71f1a1c0118`）；详细逆解 `work/GenericRedWineBottle_nudge/low_guide_terminal_ik.json`（`213a7497249efdd7f7972615a546d4d2ad8333ff99e9e9aa9e385f5354dae4c2`）。应从低位表面法向和实体外侧约束反求腕姿，再复查原掌托及路径，不沿同一朝向增加穿透。两台本轮结束。

### 29 双切面与支点余量、96 可乐清醒落点

- 29 从瓶身外侧切平面重排初始 22.218° 候选。20 项中 8 项缺长度匹配、4 项无逆解、8 项命中原干涉门槛。已有几组压低了指尖的预测侵入，但实体掌部仍可压入约 15–25 mm，没放行。详细回执 `wine_low_tool_tangent29.dtKNzgzV/work/GenericRedWineBottle_nudge/low_guide_terminal_ik.json`（`844e8e7a7156de2c14a13f3cfa038496c32924ffe029a906d0d2342a049ae353`）。
- 29 从原扰动和原工位重放 814 条已审查的浅掌托动作，逐连杆限制开启，复现约 6.397° 内倾和同一瓶位。兼顾掌部、指尖两个外侧切平面后，36 个末端候选全无合格逆解，未发任何新接管、闭爪或撤掌。报告 `wine_inward_dual_tangent29.hbTH9So2/work/full_shelf_visual_readback.json`（`dd46439040d7c4bdb0656d67ac416f4afa76595fd3ca3326c86f1e73ca5a6162`），末端回执 SHA256 `35071c52b18f4d07467919c3b778b427ed396ab0e851e4bd7c6b39a703e21212`。
- 29 用原物理碰撞凸包及实测的仿真刚体重心复算 9 帧内倾状态，重心高约 128.75 mm。第一帧支承余量约 −13.95 mm，最后一帧约 −2.98 mm；五组视觉偏差下均没有达到 +2 mm 的预检余量。仿真重心只用于离线审计。不能直接从最后一帧撤掌；优先验证带支撑的小段向内送，而不是只把轴角做小。报告 `wine_archived_actual_com29.BZYDAVFZ/work/full_shelf_visual_readback.json`（`47eed14e644d3fe65dc629fd768cbec1f2306ab0163b9dc285a37eeaa7eae26b`）。
- 96 过道偏移 10/12 mm 的两个探索落点，五组位姿的凸包重心投影支承余量均约 12.62 mm，但唤醒后第 5/6 条保持指令触发同列前后瓶保护。静置前无机器人接触；两处仍未核实训练容差，不作可用归位点。报告 `runs_96/cola_awake_depth96.q5PygwPf/y_10/full_shelf_visual_readback.json`（`863bf74e0f2d235f61457bea28a003526b9b5ddef046447644f1457b56d95f36`）与 `y_12/full_shelf_visual_readback.json`（`f8db152d738222741c9257b9ae55664f82bd903aa6c5411d14cf1d3c941b411e`）。读取保存的刚体位姿，用原碰撞形状在货架局部复算，初始分离轴余量约 2.46/4.35 mm，触发时均缩至零附近；同期前瓶原点只移动约 0.020/0.034 mm。这不是单纯瓶底滑移，也不能把正分离的单个 PhysX 触点读数当作整瓶仍有毫米级净空。几何报告 `runs_96/cola_awake_gap_audit96.JB1Fbnkc/work/full_shelf_visual_readback.json`（`3b1a3a87355b5bc28da18bc88ea9f8ede6dddbc64f49e66edc0abdcc24484fbc`）。
- 96 在同一 10 mm 探索位置、原横向反倾角上，额外向过道预倾 0.75°/1.25° 均在唤醒前被原落点稳定保护拦住，无恢复动作。报告 `runs_96/cola_awake_forelean96.VrZGzrun/y_0.75/full_shelf_visual_readback.json`（`977bd729fa54d9e3f75f04e75156efd09ad38f42bda3889e89286e64b75f4071`）和 `y_1.25/full_shelf_visual_readback.json`（`f544a574df365cf362529e2549b14a5edf2df8178a3da6c80cb4fab89f59a8af`）。别再把更大预倾直接当成缓解。
- 96 不重摆的名义货位，已静置前瓶的绝对倾角读回为 2.971°，第一子步无平移/倾角变化却超过恢复的 2° 直立门槛，未唤醒。报告 `runs_96/cola_original_slot_awake96.9ssY4Ogm/work/full_shelf_visual_readback.json`（`cd76983d683cdbe78b85fcbcae79a9ae76bdbf6d93e388dc32739752aa6d9653`）。参考态相对稳定与扶正直立需分开记录。
- 96 将原地对照与正式直立标准分开。瓶位未重新设置、机械臂留在原示教待机，只在第一条保持指令前唤醒前瓶。原货位同样在第一条保持指令就触发前后瓶接触，未达独立清醒窗口。报告 `runs_96/cola_original_relative_wake96.6Yy2WKag/work/full_shelf_visual_readback.json`（`deff5c162b5c3e2709ab3f22a464538fc692301fc8169a2cc2e5ff7f1623cc34`）。名义货位不能直接当放手目标，且不可用放宽接触标准消除失败。两台相关仿真均已退出。

### 双机复现酸奶瓶侧倒，保留红酒瓶前送门槛

- 29 重放原红酒侧碰和浅掌托，实测约 6.4°。固定腕部姿态的 0.30/0.45/0.60 mm 向内送方案均在第 3 条预检触及原接触深度上限，没有执行。报告 `wine_constant_pitch_push29.Y6QHqr0q/work/full_shelf_visual_readback.json`（`f88455c011252c192a108c7332ca963d47a59ed71c08208b90007f33b581d938`）。另一次先执行 3 条小幅减压命令再拍摄，实测倾角约 6.460°→6.442°、累计邻物位移 0.00391 mm；沿用最初接触上限后，向内送仍全部拦截，没撤掌。报告 `wine_preclear_inward_push29.dQDtEU20/work/full_shelf_visual_readback.json`（`2dada9a9193c4b4a70e037d59c55668061b75ecc1cfe902c5d5f23c49831740c`）。
- 96 在最新满架的第 4 层第 12 列首件，从原示教工位对酸奶饮料瓶施加两档可复现的侧向冲量。两档都自然倒至约 90°，留在层板上，后段静止；没设置瓶子位姿。日志 `runs_96/yogurt_original_shoulder96.XgRqcKeK/l_1.0/full_shelf_visual_readback.json`（`89d8e66453da095224af2331b879094fcc8580a9d92eaa6eab1df6118ed4b44f`）和 `l_1.19/full_shelf_visual_readback.json`（`770c005aeb700fcacf71f666d49af7901a37e546b61105a54ca99de890d0c88c`）。
- 只在检测触到原裁剪外边界时向架外扩框，保留邻列侧边界。两档 RGB-D 离线重拟合分别取得 205/199 个连通深度点、约 0.61/0.58 mm 拟合残差。29 和 96 对较轻档独立重放并重新取像，都读到 89.908°、模型与层板高度差 −0.031 mm；离线像素审计 205/215、选点纯度 100%。目标位姿由 RGB-D、已标定货位和商品几何估计，模拟器接触只用于确认支撑和拦截动作。29 `yogurt_independent_rgbd29.e0gKA6Pb/work/full_shelf_visual_readback.json`（`d427519abe91ae0544b87cda6fdf92f399a481355c5740d989ef2bd3a00692a9`）；96 `runs_96/yogurt_live_outward96.VMo7SFEG/l_1.0/full_shelf_visual_readback.json`（`4136384592fbad253f807aed76b953ea21540eab35432f86278847cae025a96f`）。
- 96 的 109 个抓姿候选中，2 个通过进爪碰撞和双侧虚拟接触检查，并通过抬升预检，随后在水平退架段的逆解失败。沿同一扰动验证斜向上抬，两个候选均在退架第 3 个路点报告瓶身与货架碰撞体 `mixed_shelf_0_105` 干涉。用同一端点做分段净空搜索也因端点冲突拦截，当前报告未区分是起点还是终点。三轮均没执行进爪或闭爪。斜退报告 `runs_96/yogurt_diagonal_withdraw96.JYKvek3Y/l_1.0/full_shelf_visual_readback.json`（`57e033539c79e75ededadab407be6963b390ca105d30bccbc16b0a24e545cf08`）；分段报告 `runs_96/yogurt_segmented_withdraw96.JsbhekFq/l_1.0/full_shelf_visual_readback.json`（`811861ac683c0e1a9cf3652d01f86e094ff7a6d37ed50415b151ad88392eb331`）。优先拆查抬升端与架外端的净空，再选出口，不通过缩小瓶身模型或放宽逐连杆、邻物保护解决。两机本轮仿真已退出。

### 酸奶瓶：绕开侧边干涉，从侧倒状态规划到货位上方

- 29/96 重放相同扰动，两台原网格碰撞检查一致：抬升端无撞，水平瓶原架外端被 `mixed_shelf_0_105` 挡住；仅上抬更多无效。架外端向架中心横移 50 mm 后瓶身可转直。原位置垂直下降与同列后瓶干涉；朝过道偏 2 mm 时，在深度 −1/0/+1 mm 三组假设均未碰后瓶，仅是落点候选，未核实训练分布或物理站稳。
- 端点核对：29 `yogurt_clearance_audit29.Uu2Wig6V/work/full_shelf_visual_readback.json`（`137e6e3f631069b6fbbf85239cb3d759229b932a8d72cf09a9faffd7d74125ce`）、`yogurt_return_clearance29.UKEShVle/work/full_shelf_visual_readback.json`（`8d5017b43e4e4e567fa3e4263da5a41f3fb788d6652f3201b6d613b9dbf878f7`）；96 `runs_96/yogurt_clearance_audit96.v6aOCtaT/l_1.0/full_shelf_visual_readback.json`（`ad4373cf97632364aff968ae46ef7bca13f200a1a8447a5a2dd59a8990c7c0ec`）。
- 固定瓶姿的单调路径 328 次几何检查未连通。开放有界的反向网格边后，96 较轻档 1819 次碰撞检查找到 8 个瓶身净空路点，最大横移 62.5 mm，末段回收到 50 mm；29 较强档 1677 次检查得到 7 个净空路点，独立确认 2 mm 归位候选。96 报告 `runs_96/yogurt_detour_audit96.jywPACEk/l_1.0/full_shelf_visual_readback.json`（`26657a29c4f30052c44163cd2c8d2bfa980b72312aee054748def32441576893`）；29 `yogurt_detour_audit29.UAzkfLbH/work/full_shelf_visual_readback.json`（`a691cbeedb6f8bbef945258cb080af20aa4726e826eee81e8e0e4ff4be95b256`）。
- 96 连同附着瓶身、夹爪和七轴逐连杆检查，两条候选都通过了抬升、退架和架外转正，但原归位点 8 个轴向转角均无合格逆解。报告 `runs_96/yogurt_full_arm_detour96.KmiBcx4W/l_1.0/full_shelf_visual_readback.json`（`f97dda9be1fda5210e7e3b63938b492160e5065dab3b1a90cffa512f43cc582e`）。
- 采用已测的 2 mm 候选和架外转正关节种子后，96 首次获得 `grasp_and_hover_geometry_checked`：侧倒接近和虚拟夹持、抬升、退架、架外转正、返回归位点上方整条路径通过。报告 `runs_96/yogurt_near_slot_return96.AobuJj3J/l_1.0/full_shelf_visual_readback.json`（`3c68bfd50bf41fff8719e5fdc21ad808fc57172ef7b09b8e7e25816e0a14a3d0`）。仍须检查落地、松爪及空手退出，然后重放物理回合。实际进爪、闭爪命令为 0。
- 96 使用该 SHA 绑定的路径重新复现并取像，货位上方 FK 误差约 0.004 mm、0.00053°，以真实瓶底网格验证约 3.85/4.00/4.15 mm 三档下降，各通过 16/17/17 段及支承检查。开爪第 0 样本在名义瓶位只有右指触瓶，报告约 1.607 mm 网格接触深度；三个落点均未通过原双侧接触门槛，两条带 −8° 腕转退手路线另在约 19.2 mm 处无连续逆解。未执行闭爪、下放、松爪。报告 `runs_96/yogurt_landing_screen96.6UDhHHeN/l_1.0/full_shelf_visual_readback.json`（`e56a42212a9c865a4f9b385644dccf6f3073a66a8a489ac7e0af36dbeb853109`）。先用同一指垫接触查询分别观测抓稳、到达架外、归位上方与下降末态，分清抓姿对中不足和碰撞查询差异，再决定是否需要带承托的对中动作；不要放宽支撑或开爪门槛。31 项本地测试通过，两机本轮实验均已退出。

### 酸奶瓶：两个主机实际夹住，短抬未能离开层板

- 29 用独立原工位录得到货位上方的整臂合格路径：`yogurt_near_slot_return29.Hx6IIPtA/work/full_shelf_visual_readback.json`（`7b61f98ba6eed1ae75132b388402d05373ab6b44e6253083dac72fe98a041a64`）。
- 96 对初抓、抬升、架外转正、悬停、落地用相同未附着碰撞查询复算，16/32 接触样本上限下结论一致：名义轨迹五阶段都仍是双侧，落地姿态的五组偏差仅 3/5 有双侧。每侧收窄 0.25 mm 后，落地 5/5 双侧且峰值穿透仍在原门槛内。报告 `runs_96/yogurt_pad_contact_audit96.fUP0yjlT/l_1.0/full_shelf_visual_readback.json`（`b99dd21127509b3316517d4b9b71af0f87e370e6f36f8eaeb12cea079d791166`）。
- 两机用该开度重验携瓶扫掠、下放承托、开爪及空手退出，均通过纯几何检查，未放宽门槛。96 `runs_96/yogurt_narrow_landing96.YVHOwA4s/l_1.0/full_shelf_visual_readback.json`（`253f56d4d5d022b89d8580a86545bdaaacf4af011c5674c9886bc96190fb98ae`）；29 `yogurt_narrow_landing29.bpySiAn9/work/full_shelf_visual_readback.json`（`1311dfd21a8de8fefd19d08113a4703c02446772cb2a21fb78e50fe519d4b2a0`）。
- 两台用各自独立复核、SHA 绑定的回执启动短抬。均实跑 356 条进爪、114 条编码器限幅闭爪，连续 8 条实测持物为真，末端左右夹持力约 0.667/0.690 N。首段短抬在第 21 条命令、第 102 物理子步按 3 mm 相对滑移保护拦截，实测滑移 3.015 mm、目标竖向位移 −0.178 mm、始终接触层板、非目标最大位移约 0.820 mm；未执行退架、转正或放手。29 报告 `yogurt_guarded_lift29.5bX9mDcX/work/full_shelf_visual_readback.json`（`78b1c257558621ca653433bf1f822c37c60d9f80a0e8733edb98c24c09b6da6a`）；96 报告 `runs_96/yogurt_guarded_lift96.q6oAbJbc/l_1.0/full_shelf_visual_readback.json`（`7f6f8fb3ca03e5f80c4fab15cf61c0080c726c84945c64e9202c5273847d233c`）。
- 由实际记录的冲量和冻结速度复算，瓶约 315.24 g（重力 3.0925 N），短抬期间双指垂直合力幅值峰值约 0.263 N；每指 1.5 N 上限下双指合力即使方向全向上也仅 3 N。保留安全力限，不能把原双指悬空路径作为可用动作；优先用层板持续托重，以瓶底为支点分段滚正，再在同列内小幅移动与放手。仿真质量和力只用于故障审计，不作为视觉定位输入。本轮 31 项本地测试通过，两台仿真均已退出。

### 酸奶瓶：实时深度融合通过，首次托重转动未带动瓶身

- 29 原托重滚正的斜法向在 7.6–11.4° 拦住三条路线。对 SHA 校验过的原层板三角面做独立近邻核对，证实浅触点确实落在内部平面；不放行超过 0.4 mm、近边缘、台阶或非层板接触。报告 `yogurt_supported_geometry29.nCvQZ6n6/work/full_shelf_visual_readback.json`（`da07ae69de9b24ff428478fe2e1410349a950fdcf1df156664f959d8d2af68ee`）及 `yogurt_deck_witness29.dV6xU11x/work/full_shelf_visual_readback.json`（`a92324bca6a8304fefdc07466677088a6f02c4f84ff27ec42ef66913dacbf910`）。
- 29 把层板持续承重时的定位误差限制在层板平面，而不是把 X 误差随瓶姿旋转进层板；X、Y 两方向均加 ±1 mm，整臂仍保留旧不确定性。瓶身检查推进到约 55–69°，背向过道 1 mm 时碰同列后瓶。报告 `yogurt_floor_uncertainty29.am4g4qr7/work/full_shelf_visual_readback.json`（`de2d042734945a2bf1805e233cc903dc58244231350906e793e8b8ea39724aab`）。
- 29 提前朝过道留 2 mm 后，三条路径均通过 2160 次瓶身假设检查，约 86.4° 转角处，支承余量约 1.890 mm 低于 2 mm 门槛。该步未横向居中的路线在向内约 2 mm 时有一个安全切片；完全直立点在三种横向位置、向内 0–8 mm 检查中未有同时满足支承余量和后瓶避碰的候选：0/1 mm 对应约 0.188/1.188 mm 层板边距，2 mm 起触发后瓶。报告 `yogurt_support_depth_window29.CbvAj0sU/work/full_shelf_visual_readback.json`（`156de70f4c09260426df956ab74b160d00439c8312370ffda810557d4f659f1e`）。继续联合筛选不同末端轴转和横纵落点，或独立核对真实支撑多边形及重心；不要只推深或放宽接触。
- 96 初次物理闭爪后两头仅 1/5 个光流深度匹配，腕部 18；未启动滚转。然后在相同夹持下只转头补拍 2 组，目标最大位移 0.00263 mm、手臂最大漂移约 0.0000203 rad。离线分相机融合并去重点后，头/右头/腕分别有 38/26/199 个深度点、三路无自由空间冲突，拟合偏移约 0.402 mm。原首次报告 `runs_96/yogurt_supported_turn96.C48c459N/l_1.0/full_shelf_visual_readback.json`（`aad62e28073398db6a9cf946586a08a071afc67495c8f22e8ad2b3a3a55b9a0b`）；补拍 `runs_96/yogurt_held_head_views96.zirQ1UT4/l_1.0/full_shelf_visual_readback.json`（`7d3f638eb55fac611b37648e5c8b8e65c9ef443cac910632e83765437dd587d1`）；融合 `runs_96/yogurt_held_fusion96.XEA6kuat/held_fusion.json`（`80c08b2420ea13717d2995cf4674b08043d1f7b80372b440ec7c1f9fb7e00707`）。
- 96 使用实时采集、实时融合的位姿重新规划并真实执行 48 条首段托重指令，层板接触全程未断、末端相对滑移约 0.544 mm，累积非目标最大位移约 0.820 mm。目标计划转 0.600°，独立物理审计实际仅 0.00277°，末帧腕相对轴线变化约 0.607°，没有随腕翻起；RGB-D 未验收预期变化，不执行下一段或放手。报告 `runs_96/yogurt_fused_first_turn96.C5wYn03P/l_1.0/full_shelf_visual_readback.json`（`6c0021e745f7bf1e18531ae5a4978016fb755524446c7984c9c2cfe47de10f40`）。改从提供足够转矩的瓶肩或实测托底点施力，不重复在原夹持带转腕。35 项本地、52 项 29 Linux 测试通过，两台本轮进程均已退出。

### 酸奶瓶：短段内移真实跟随，直立候选进入独立物理对照

- 96 原姿态的 24 个肩部抓姿（瓶长位置 72/76/80%）均无逆解，没下发新闭爪。保守转矩审计中，原抓姿即使取摩擦系数 1.0，在三种重心假设下仍差约 0.032/0.077/0.122 N·m。报告 `runs_96/yogurt_shoulder_leverage96.wD5mh0Vg/l_1.0/full_shelf_visual_readback.json`（`75dc753ddfb8f564e0c8744a150966cc1597b15e28a1118f91e3bd0f5c286e0a`）；力矩及内移 `runs_96/yogurt_inboard_slide96.xVJOWSXJ/l_1.0/full_shelf_visual_readback.json`（`a4b483d9c8be65212a037130cdc68d1e7358f3d83dd5b14be6c36ea7991a87d3`）。
- 96 的 36 mm 内移到第 31 个检查点触及后瓶；24 mm 内移通过 125 次瓶身假设及 219 次整臂采样。实跑 2 mm 首段执行 64 条指令，目标实际向架中心移 0.625 mm，层板全程承托、夹爪内相对滑移约 0.062 mm。同回放闭环深度配对 41 点，但只有一支头相机的 5 点和腕部的 36 点，仍未过两个独立视点门槛，不接续。报告 `runs_96/yogurt_inboard_nudge96.buOeuAWh/l_1.0/full_shelf_visual_readback.json`（`dbe0cfda7c92e36f337d6329927cc230305a2d86ccfa156d4c6f7c0a38ba0697`）。在 24 mm 虚拟终点重查相同肩姿，仍 0/24 有逆解：`runs_96/yogurt_shoulder_after_slide96.3Ju8rJIK/l_1.0/full_shelf_visual_readback.json`（`c7a61147f638318a8dd20b772378b455f591eeee3720eea87ff659a9174128b8`）；不要只增加内移以重复同方向抓姿。
- 29 对 294 个联合直立候选，原全底面 2 mm 边缘门槛下 239 条先因层板边缘拦截、55 条先因碰撞拦截。独立裁剪承托多边形后，130 条在九个平面误差假设下可保留至少 98% 的有效承托面积、至少 8 mm 的重心余量且无库存碰撞；最接近的为横向 0、朝过道 1.5 mm、原轴转方向，最差面积 99.773%、重心余量 24.395 mm，仍属预检。报告 `yogurt_upright_positions29.gS18sgyE/work/full_shelf_visual_readback.json`（`3825351dc185c94dc91919d1a65832bae3ebf8b2c0534efad067edde21bbd893`）；裁剪承托 `yogurt_clipped_support29.JWqShRBT/work/full_shelf_visual_readback.json`（`03c903ab5ae3533cdd77b50d77c1f7a3d528c5aeb0dc83df9f20b0fa602f4c28`）。
- 29 原满架中独立预置 1.5 mm 候选，第一物理子步接触后瓶，拒绝；3 mm 预置候选前 22 子步只有层板接触，目标峰末读回约 0.93°、1.9 μm 位移，但其他库存触及 1.5 mm 位移保护。原位不动对照也在第 23 子步触发，邻列运动饮料约 1.581 mm，目标位移为 0；说明静置退让试验存在背景库存漂移，未证明 3 mm 能独立站满窗口。报告 `yogurt_fixture_standing29.SRcOVCms/work/full_shelf_visual_readback.json`（`485e1ff170de8084a5577301694133e713a537b8012eee069819f48b305d7ce6`）、`yogurt_fixture_3mm29.3dhpTdP1/work/full_shelf_visual_readback.json`（`a3576ac9090b28445788ce1cd3a88ef113bf9329cc8f34ca97a4ed2302f79589`）、`yogurt_fixture_passive29.Y69T6jhi/work/full_shelf_visual_readback.json`（`40f8b5e221579aff02896f0a66a94b8520bdbfd4c4122c2224e14d8dbaa29098`）。后续匹配稳定起点再复测，不能移除邻列或改原接触保护；预置不等于恢复。36 项本地测试通过，两机运行均已退出。

### 双机对照：起步承载、待机库存漂移和立柱定位

- 29 启用原满架自然静置预条件，未摆动任何物品或机械臂时，邻列运动饮料已发生至少 1.724 mm 的漂移、全库存最大转角达到 3.519°，早于第一稳定窗口；未重摆 3 mm 候选。报告 `yogurt_quiet_fixture29.7eyjsdk7/work/full_shelf_visual_readback.json`（`f6863d5b81e8b068363ad6dbaace1e645d9b49af43ced34382dc5b269df1e7fe`）。背景场景没有达到放手站稳验收的启动条件，不移除该商品或抹去漂移。
- 96 以单指从瓶肩下方接近，经四个姿态预检均无合格停靠逆解；撞对为另一指对目标、或驱动指对立柱，未执行。估算单指法向最大力矩仅 0.026–0.032 N·m，对比三种重心假设需约 0.167–0.257 N·m，不能靠相同接触方向把瓶扶起。报告 `runs_96/yogurt_onefinger_shoulder96.9BpUeLu4/l_1.0/full_shelf_visual_readback.json`（`b18a10524173c66e6d93da85c9721f86fcfa26bc2b8a2c8`）。
- 从同一层另一货位独立对照：29 第 4 层第 3 列琥珀拉格瓶经真实冲量后侧倒、层板承托，视觉 307/432 可见目标像素且选点纯度 100%、倾角约 89.833°。四个单指方案均因指尖提前碰瓶而未找到停靠逆解；该瓶约 0.5322 kg，三种重心假设的阻力矩约 0.442–0.684 N·m，当前单指法向上限约 0.044–0.053 N·m。报告 `amber_stock_observe29.LohPjvJJ/work/full_shelf_visual_readback.json`（`33abe10bec387ea0cd60bc441a2d544742784a080668235a76d20656131293dc`）和 `amber_body_contact29.TM65fU2H/work/full_shelf_visual_readback.json`（`e2e33d0a989b46398f83911eeaef820e0c01a7b30839293a2a41011119f07f27`）。负载参数为离线审计，不作为定位输入。
- 96 1.2 mm 托重内移同时执行了腕部原位等待和动作后补拍。执行 84 条（含 20 条同终点保持），腕部沿预期方向最大末值约 0.158 mm、瓶身独立物理读回 0.130 mm、三路融合视觉读回 0.223 mm；融合本身过了独立深度门槛，三相机无自由空间冲突。腕未到位、瓶身位移低于 0.4 mm 最小门槛，未接下一段。报告 `runs_96/yogurt_tcp_feedback96.HClZwlxO/l_1.0/full_shelf_visual_readback.json`（`c00739fd5df63cca44961ee7f8dcac3463e084ef19d66ec205bd343f4e7dd51e`）。
- 96 原始六组选定横移量与外移量下水平转向，安全角度仅 4.5–9.5°，肩未越过货架；24 mm 内移无外移时先触及后瓶，多数路线瓶肩触及 `mixed_shelf_0_105`。对原已校验网格在接触点复核，最近面误差约 0.00005 mm，确证是 `x=1.2134..1.2335 m, y=-0.2624 m, z=0..2 m` 的竖直立柱，非层板斜法向误报，不能靠原工位上抬直接跨过。报告 `runs_96/yogurt_aisle_neck96.OooAdsNq/l_1.0/full_shelf_visual_readback.json`（`190508560d1376b46e5fb66f6236ca18a380874b75a8239b891872016da5bb91`）。
- 96 在同一支承轴假设下联合搜索横移 0–40 mm、朝过道水平转 0–35°、外移 0–12 mm。检查 649 个状态（89 个拦截），队列耗尽而非达到 1800 上限，未连通至肩部越过前沿 12 mm，未执行。报告 `runs_96/yogurt_post_bypass96.Pdgz4Sr1/l_1.0/full_shelf_visual_readback.json`（`efcdf96d8600405cdc192ca2adc01b4cbc9b9e558a7d32135f879304cf3c995b`）。下一轮优先换支承和施力方式或先验证有净空的较轻瓶位，不在同一轴下盲扩角度。44 项本地测试通过，29/96 本轮运行均已退出。

### 双机对照：酸奶瓶站立落点和轻罐底端识别

- 29 原满架 108 件在 16 个自然静置窗口中，邻列库存移动集中在前 5 个窗口，后 11 个窗口无新增移动。酸奶瓶约 315.2 g，是架上最轻的瓶体，原每指 1.5 N 力限下即使合力全向上也不足以悬空承重。报告 `original_passive_inventory29.UcfSS8MW/work/full_shelf_visual_readback.json`（`7dd619837333825bfb007ff9654b35a15ff817422bcbc407aec716a900c1bdce`）。延续层板承重，不靠换瓶突破原力限。
- 29 在对齐原满架静置基线后验证预置落点：同列朝过道偏 3 mm，轴转 0°，独立支撑 240 个物理子步，仅接触层板；最大倾角 1.993°、末帧 1.978°，目标和其他库存最大漂移分别约 0.012 mm 和 0.016 mm。同位置轴转 −45° 在静置后候选复核被拦截，未预置。报告 `yogurt_matched_quiet29.mPNpjpdX/work/full_shelf_visual_readback.json`（`ba444c447b400f2e4635e16c758aba63fbf020b31f9eedd92b857bed13b9057b`）、`yogurt_quiet_clock29.qqx25fU5/work/full_shelf_visual_readback.json`（`6d5677fa08a613338b893f3d3852f4dc12f5b36faa2d2bab183549f8c5573636`）。此实验仅验证无手支撑的终点；仍需验证机器人从侧倒姿态托重扶转到该点并松爪。
- 96 用原架 [3,7,1] 约 232.8 g 黑咖啡罐做承载对照。真实冲量侧倒后，固定 RGB-D 选中 146/247 个可见目标像素、离线核验选点纯度 100%。整臂货列约束放行一条腕部补拍路线，执行 95 条观测指令，无新增接触；返回关节误差约 0.000028 rad，闭爪指令为零。另一侧观察路线腕段越出目标货列约 195.92 mm，未执行。追加画面后罐顶与罐底仍无法可靠区分，不用仿真姿态替代观测。报告 `runs_96/coffee_light_payload96.4QT7SbCc/l_1.0/full_shelf_visual_readback.json`（`e765eedc071a090751f2a87df21f48414fbc644ce8a9e1258057ecbb0311a7b5`）、`runs_96/coffee_active_end96.unG9jThW/l_1.0/full_shelf_visual_readback.json`（`10f26cfa0e99d84605f92ed04f1d78ad3eb259edd8e5bac068f07a07a28ee30c`）。两台本轮运行均已正常退出。

### 酸奶瓶：接回站立落点的扫掠和指力对照

- 29 新的 `verified-endpoint` 只做几何预检，绑定原 RGB-D 抓持回执和成功独立站立回执的 SHA，不导入预置物理姿态作控制。直立终点同过道侧偏 3 mm，九组平面误差下最小承托面积 98.558%、重心余量 23.172 mm。六条原托转变体都未连通：典型路线在离直立 3.600° 时，独立裁剪承托未过面积/重心联合门槛；另两条早在 5.199° 因前缘安全余量被拦。报告 `yogurt_verified_endpoint29.8Fmcj947/work/full_shelf_visual_readback.json`（`450887909521ef6a1272d7763c2762b11644080831b0ddd3b1392c57b013f03f`）。保持真层板接触位置复核和原夹爪、逐连杆执行规则。
- 29 将 1.5/2.5/3.5 mm 内收仅加在最后 8° 内、到直立归零，三条分别在 6.399/6.599/6.799° 被同列后瓶拦下（含 +1 mm 深度误差），还未抵达前缘承托问题。报告 `yogurt_endpoint_inset29.zdvy5j9o/work/full_shelf_visual_readback.json`（`be29d2820e1b5be7aeda09fbcda07b888d7c03bfbeb7c9b2c961baabfa8eb029`）。未进入整臂求解或实跑，不继续加深这组内收。
- 96 校验旧实跑 SHA 后重算：48 条托转指令，两指各 0.634–1.099 N，方向夹角 179.703–179.730°，合力/两指力幅值之和中位数 5.23%，合力垂直量峰值 0.164 N。对照 84 条内移指令，合力垂直量峰值 0.038 N。用相同抓姿的名义接触点估计，两指关于夹持中点的扶正力偶约 −0.000082 至 −0.000056 N·m；这是离线几何估计，不是支点处的实测净力矩。原托转目标 0.600°，实测瓶体只转 0.00277°。下一轮不要重复同一居中夹姿加转腕；优先改变可达接触点/支点，重新核对有方向的转矩、后瓶与层板净空。源报告 `runs_96/yogurt_fused_first_turn96.C5wYn03P/l_1.0/full_shelf_visual_readback.json`、`runs_96/yogurt_tcp_feedback96.HClZwlxO/l_1.0/full_shelf_visual_readback.json` 及上文相同抓姿指垫几何。45 项本地、两次各 19 项 29 Linux 测试通过，本轮运行均已退出。

### 酸奶瓶：轻碰复观测和侧倒肩部可见性

- 29 在原满架、原始工位做 2 个方向 × 3 档（相对原侧倒冲量的 25/50/75%）轻碰，只读观测；六条均自行停在 2.005–2.611°，目标中心相对初始平移约 0.02–1.28 mm。75% 的两条在第 5 控制步曾达 16.697° 与 14.318°，约 0.5 s 后已回落。记录 `yogurt_minor_bumps29.DHlf1rqo/{side,aisle}_{.25,.50,.75}/full_shelf_visual_readback.json`。这批不计为机器人扶正；它验证了短暂倾斜后应先复观测，不抢救尚未停稳的目标。
- 29 从原始 RGB-D 和标定货位做静态瓶身拟合，不依赖前后景差分触发；六条均至少两路相机独立拟合一致，像素数据不读仿真实例 mask。两个已记录的约 90° 侧倒样本均拒绝近直立判定。结果 `yogurt_minor_rgbd29.2eYUceAL/upright.jsonl`（`10c649502810276b7455585b3177e6c4d1e4596ced2b318188c330e1c2089f76`）、`yogurt_down_rgbd_negative29.HDWMave2/upright.jsonl`（`3164edbeb8d247733468a0d684dca4c28100bac4ee1b302ee88b9b4d337bf413`）。近直立一致只表示观测充分，不自动宣称装配公差、目标身份或其他工位均已通过。
- 96 旧 `round_approaches` 的通用瓶端 35 mm 规则会事先排除 145 mm 酸奶瓶的 76/80% 候选。新增仅短瓶干预预检的 18 mm 轴向边界，要求抓带前后各 4 个局部实测点，保留后续双指、支撑、扫掠和力矩检查。固定视点只支持 76% 部位；24 个斜向候选全无有效逆解，部分末端/腕与外侧立柱的碰撞已记录，未执行进爪或闭爪。报告 `runs_96/yogurt_oblique_shoulder96.f86EWO3u/l_1.0/full_shelf_visual_readback.json`（`dbe948711c654e1d027c574e60a0d5bd9579642e594b85f9c1657b2c300d1c38`）。
- 96 腕部补拍前做已记录的静置预条件，三个 12 步窗口完全静止，仍在第 30 条位姿指令触发邻物位移，故不是单靠多等一会能消除；无机器人接触对证据。原尝试 `runs_96/yogurt_shoulder_wrist96.Sh3sSAFZ/l_1.0/full_shelf_visual_readback.json`（`bb5deae70e7044878712dff8dae14c30c96db0f9ba2de3ee9ac2280f5a2afb0b`），静置对照 `runs_96/yogurt_quiet_shoulder_view96.Z3mWiTFI/l_1.0/full_shelf_visual_readback.json`（`14540afc5d3f1622ab37880d74a30c3cb1d0a6431875900508af3debca84ada6`）。
- 96 改为固定手臂只转头，经过头部路径扫掠检查，206 条指令完成两组 RGB-D 补拍，目标平移/转角为 0，机械臂最大漂移 0.00000608 rad，未闭爪。原 81/86% 部位夹点两侧原始点数均为 6/3；补拍在 81% 的不足侧仅多量到 1 个原始点，86% 没有。需用标定坐标去重并做遮挡和邻瓶复核，不能直接把点数相加判可抓。两组 NPZ 在 `runs_96/yogurt_head_shoulder96.OHLudMbU/l_1.0/YogurtDrinkBottle_yogurt_side_impulse_1.00/recipe_head_open_shoulder_{1,2}.npz`；报告同次 `l_1.0/full_shelf_visual_readback.json`（`350ef13204de181f5d6e63ae8f657378ab7dd58b0f4bbfeab25fc42fd233a0e0`）。51 项本地定向测试通过；另一个旧网格依赖测试因 Windows 无 trimesh 未运行成功。两台本轮运行均已退出，仍需验证侧倒连续扶正、撤手站稳，再扩展其他物体。

### 酸奶瓶：可重复低位横移和新夹带的独立深度

- 29 保持原满架和示教初值，将同档侧向冲量施加于瓶长 22% 处，三档真实物理回合分别停在约 0.55/1.49/3.47 mm 偏移，最终倾角约 1.99/2.42/2.00°。最强档右头和腕部 RGB-D 从原始画面独立拟合横向 3.50 / 3.57 mm，真值仅用于离线对照。报告 `yogurt_low_bumps29.RhQZs4rX/side_.75/full_shelf_visual_readback.json`（`68ce7ed9cb1958c660eb654616a2b8ce75e0db0aa0d09c5c32840e54b2a14025`）及 `yogurt_low_rgbd29.pBtZ6epY/upright.jsonl`（`0fb463284080969e20b8c6fcd15d3e84ec634a34c79c0f5275fcd5668a8fa6e6`）。
- 29 新增近直立回推预检：只从连续多视点 RGB-D 的位移生成回推向量，须同时核验瓶身承托与库存碰撞，再解低位开爪侧触。原横移回合相隔 12 步读数一致为横移 3.536 mm；起点在 +1 mm 深度误差假设下与后瓶重叠约 0.079 mm，未进整臂求解。斜向加过道分量的扰动后，最多 4 个 12 步窗口仍只有单路或未决位姿，未生成校正指令。报告 `yogurt_upright_settling29.UJz3TEGA/side_.75/full_shelf_visual_readback.json`（`47bf8949e8ccf4be1365d6585bc8a11edcea03b060a700d9c741a2aaeb9e2172`）以及 `side-outward_.75/full_shelf_visual_readback.json`（`e6239bcf58810c609bfaa6711bc476b3b7f184c0bc36bc34bc1f55dac55b4b9a`）。不把预检或短暂轻碰当恢复；下一步需要观测后瓶与首件的真实间隙，或检查先朝过道安全分离的接触方式。
- 96 对上轮两次头部观测做标定配准：只纳入与原连通目标颜色匹配、距其 10 mm 内、距目录曲面 3 mm 内且全视图无明显自由空间冲突的点，1 mm 距离去重后原 173 点增至 325 点。81% 夹带不足侧 3→4 个独立点，通过局部深度门槛；86% 仍 3 个。报告 `runs_96/yogurt_distinct_head96.SX37UByF/fusion.json`（`4f2a6bc722f54bd5dcb08ff444342a4dfd2426e9fdee7ff050cb558d13a89814`）。
- 96 另跑完整新回合，实拍头部并现场融合，76/81% 各 24 个斜向候选均未通过固定工位逆解，未闭爪。反向侧倒在同架达到约 89.74°，原固定视点的三个夹带都缺独立深度点，未进候选求解。报告 `runs_96/yogurt_fused_oblique96.zHdvjE8h/l_1.0/full_shelf_visual_readback.json`（`0910dd78e9082d48f76c0edddf70fd5482902a1e1b419c5694f87a8e81d5c3a2`）及 `runs_96/yogurt_opposite_shoulder96.uNgOEcJb/l_1.0/full_shelf_visual_readback.json`（`f8024e76ee351be8207bc167e612944076d1ce27051e78f33b7c8b5cacde6b5d`）。现有可见夹带同一路径不要盲扩角度；下次用指尖位置先求解的支承诊断或反向侧倒的新头部表面重新寻找接触。51 项本地定向测试通过，两台本轮运行均已退出。

### 原可乐抓持读数校准和酸奶瓶支点可达性

- 只读核对 32 上 `/work/storage/depth/front_train_5x50_7qg2xvay/all36.json`（`8833cc7e2531a22a03b2bfec9808351e0b241df612adfd08a8ea9fd7969a8ca2`），可乐、红酒瓶、酸奶瓶的第 1 条 `result.json` 与 `trace.json` 均能用原清单验证。都有实测关节/夹爪、持物及退架记录；旧轨迹的接触字段不是连续指力记录，32 未运行程序。
- 29 在归档原前挡场景复验可乐的传统视觉抓取，保持原始工位、冻结原控制，不属于错位恢复回合。两次均真实持物并完整退架（270 控制步、末段净空约 38.62 mm、原工位平移最大约 0.0027 mm）。第二次 100 Hz 子步的 364 条无其他加载接触记录里，两指力幅中位数约 45.87 与 46.20 N；接口与接触原始冲量除步长相差最大约 0.0000044 N。原控制为刚度 1000、阻尼 100、驱动力上限 100，目标质量 0.700 kg。报告 `cola_force_units29.kqXdTGJh/work/original_vision_handoff.json`（`62e3a4d0112d48fb679ca98859418d6b71f7f2c39ee31a94f80caec98701fd73`）和 `original_pick_finger_forces.json`（`612a3141bb71a8f2de8f6dc6a141bddbb1be45c4e79425c7b15ce170e70a384f`）。
- 最后连续 160 个无其他加载接触子步，双指竖向读数约 1.341 N；按原质量、重力和位置差估计为 6.865 N，差约 5.524 N。这是接触观测与动量闭合的缺口，接口与冲量一致不能消除。新增审计把该窗口标 `force_balance_unresolved`；保留低力恢复门槛。以后以已通过的几何路线和物体实际随动作为承载证据，先在独立同材质场景标定读数，不把约 46 N 直接作为回推或闭爪设定。
- 96 对酸奶瓶肩下方五个支点、左右两指、每侧五组初值只求指尖位置。原侧倒位置共 50 个位置解均可达，最差误差约 0.030 mm，全部有碰撞（50/50 的掌部碰原货架碰撞体）。再按本机 SHA 锁定的 24 mm 内移虚拟终点独立求解，50 个位置解仍可达，最差误差约 0.0052 mm，掌部仍 50/50 碰该货架，没有执行内移、闭爪或托起。改姿势时应换手掌进入侧，而不是只松开腕姿或重复延长内移。报告 `runs_96/yogurt_tip_underbody96.sgZtbaOU/l_1.0/full_shelf_visual_readback.json`（`dbe0cfab1e79d6461063c018c576fa011bf158ae3d7f4c823d9e49a09e3dd258`）、`runs_96/yogurt_tip_after_inboard96.riMpedvI/l_1.0/full_shelf_visual_readback.json`（`112e4b9db40c4ec4d6003995fb7b748429525965c5b02becad0f0adc22d8049b`）。56 项本地定向测试通过，双机仿真实验已退出。

### 酸奶瓶：实测承重内移与从新位姿重规划

- 29 首次部署 `yogurt_live_2mm_feedback29.t3MIfTfz/audit.log` 在闭爪后的融合阶段缺少 `held_depth_agreement.py`，未开始内移。原错误保留，补入恒定依赖、将导入改为启动前检查后只重试一次，未更换配方或放宽条件。
- 29 同一原满架侧倒（第 4 层第 12 列首件），复现 356 条开爪进路、114 条闭爪，实际执行 64 条 2 mm 托重内移和 20 条原终点保持。腕部实际向内 0.811 mm、横向误差 0.060 mm，未到命令终点；实时双头与腕部融合瓶身向内 0.819 mm，独立物理读回 0.778 mm，夹爪内滑移约 0.056 mm。420 子步持续接触层板、单指峰值约 0.718 N、非目标最大位移约 0.820 mm，底盘最大位移约 0.00153 mm。通过状态 `inboard_measured_advance_confirmed`。
- 29 用动作后融合位姿和实际关节重做下一段 2 mm 的碰撞预检，25 次瓶身位置假设、387 次整臂采样及逐连杆货列约束均通过，实跑命令 0。不要用原虚拟终点续接。回执 `yogurt_live_2mm_retry29.OZe4mjnE/work/full_shelf_visual_readback.json`（`5b7c7d68807982c479c08d44947f562c7444aedefc4c19e3ddf3b23c6bd5330b`）。下一步将同一动作后新位姿核验作为第二小段执行前门槛，每段保存独立 RGB-D，达不到最小实测跟随或保护拦截则停止，不直接走完 24 mm。
- 96 在已有 24 mm 虚拟内移终点测试抬高掌部的两组站姿：对瓶肩正下方与过道侧 10 mm 斜入，各有 150 个站姿进逆解，均未通过；其中分别 80、95 个报告掌部碰原货架。另重新预检组合内移和朝过道转向，瓶身转到 6° 时肩部前移约 7.57 mm，再到 6.5° 时 +1 mm 深度误差假设与同列后瓶发生约 0.058 mm 重叠。用 6° 虚拟末态重算 150 个高掌托举姿态仍无合格解。均未实际拨动物体，下一步换不同支点或手掌进入侧，不能继续把同一肩部托点当可用。报告 `runs_96/yogurt_tip_raised96.kdIdwErJ/l_1.0/full_shelf_visual_readback.json`（`c928a4439921fb1ee1d2a384e4e951fe612736ede918dea6365665009e582494`）、`runs_96/yogurt_tip_aisle_raised96.PGpzY4C5/l_1.0/full_shelf_visual_readback.json`（`6d04d6dcb8620634abacf0627b3a5d7aef54cb29582be0891801b44408556cb5`）和 `runs_96/yogurt_tip_yawed_aisle96.IvNUAWHb/l_1.0/full_shelf_visual_readback.json`（`b9171bb1684a1a2fe3f2493a27a043a1efa6674479ea4627b13d30668f9981cf`）。58 项本地、17 项 29 定向测试通过，两台本轮仿真已退出。

### 酸奶瓶：两段闭环承重内移和可达夹带的转矩上限

- 29 用上一条成功首段/第二段干预检回执 `5b7c7d68807982c479c08d44947f562c7444aedefc4c19e3ddf3b23c6bd5330b` 开启单次第二段资格。首段实测与回执差不超过 0.25 mm、当前 RGB-D 新位姿及整臂重新通过后，才执行第二段；两段原始深度分别保存（第二段在回合下 `inboard_followup/`）。
- 两段各执行 84 条腕部指令（含 20 条终点保持）；腕部实际各前进约 0.811 mm。RGB-D 瓶身分别内移 0.819/0.686 mm、累计 1.505 mm；离线物理分别内移 0.778/0.775 mm、累计 1.553 mm。两个各 420 子步的连续段均未离板，夹指实测 0.635–0.721 N，非目标峰值位移约 0.820 mm，底盘峰值约 0.00153 mm，第二段实放手 0 次。第二段开始前有 25 个瓶身假设和 387 次整臂扫掠通过。回执 `yogurt_live_two_segments29.BD3mrrCM/work/full_shelf_visual_readback.json`（`90553a985a9fc2275b97d31ae9288c7e5b01dc361c452e746c0745527641b49c`）；状态 `two_inboard_advances_confirmed`，不是扶正完成。后续如增加段数，仍需逐段重拍、测量滑移并重算，从已实测到达处规划，不把计划位移叠加成瓶身位移。
- 96 对中段错位双指的 64 个绝对候选全无合格固定站位逆解。改在之前已可达的夹姿邻域做 35 个局部候选，11 个在开爪端点记录碰撞，14 个通过三组位置假设的双内垫检查；这 14 个均未达到现有力限下的乐观重力矩上界。最佳组合对最轻/中间/最重三种重心位置仍分别少约 0.032/0.077/0.122 N·m，不复用同一夹带加腕转。报告 `runs_96/yogurt_staggered_mid96.PJG7s8CB/l_1.0/full_shelf_visual_readback.json`（`4382ded9a9014372cb0a804ab4c9e351b7f3aa181f2107a653d6b379a116a47c`）、`runs_96/yogurt_local_torque96.SlNo79Hw/l_1.0/full_shelf_visual_readback.json`（`fbaab3b99e89925fc0cf44661f6b25a96c6cd382abc98b9e1ef4590491022857`）。这两项未下发进爪、闭爪、抬升或松手。下一步利用内移获得的净空选择不同的承重支点，而不只在原夹持附近改变角度。59 项本地、17 项 29 局部测试通过，双机本轮仿真均已退出。

### 酸奶瓶：第三段实测内移与最终回位基准

- 29 在原满架第 4 层第 12 列首件复现两段闭环内移，再根据两段动作后的 RGB-D、实测关节和新一轮扫掠检查执行单独批准的第三段。第三段规划 3 mm，实际 116 条腕部指令（含终点保持）；腕部向内 1.813 mm，横向误差 0.057 mm。RGB-D 测得瓶身向内 1.904 mm，独立物理读回 1.776 mm；三段累计分别向内 3.409/3.329 mm。第三段 580 个物理子步全程层板承重，夹爪内滑移约 0.051 mm。状态为 `three_inboard_advances_confirmed`，瓶身仍侧倒，未松爪。回执 `yogurt_live_third_segment29.TmpgjL54/work/full_shelf_visual_readback.json`（`8ae1eeb1cdb3ad5996a3dc48dc0c7c27f9f8f4753fc44ee8dd0c04c19147fe58`），第三段图像与深度另存在该回合的 `inboard_third/`。
- 96 独立几何预检：从原 24 mm 内移虚拟工位可朝过道平移 8 mm，最小承托离层板边约 10.024 mm；之后只可再转 2.5°，新增肩部朝过道位移约 3.161 mm。转到 3° 时，负向 1 mm 深度误差下瓶身与外侧立柱碰撞约 0.214 mm。平移、转向后的 150 个高掌托举姿态仍无合格解，未发送机器人动作。后续换支点或手掌进入侧，不再延伸这一条路线。回执 `runs_96/yogurt_tip_pull_yaw96.1VCghxTx/l_1.0/full_shelf_visual_readback.json`（`ac1fdcd33f56fc4d8c7743629f7bf75d28b872619a3e4f74c3bc0d4936116ef9`）。
- 最终回位依据：审查原 `/work/storage/depth/front_train_5x50_7qg2xvay/all36.json`（`8833cc7e2531a22a03b2bfec9808351e0b241df612adfd08a8ea9fd7969a8ca2`）中酸奶瓶、可乐、酒瓶各 50 条验收轨迹，逐文件验 SHA，并用对应底盘朝向、升降柱高度转回原工位坐标。三组横向样本约为各自参考点 ±2 mm，前后和竖直没有主动扩展，观测变化最大约 0.20 mm。此处不将样本极差直接用作机器人验收阈值。已证实可独立站稳的朝过道偏 3 mm 落点仅为中间候选；最终要与碰倒前最后一帧可靠 RGB-D 比对，并复测原视觉抓取和退架。
- 59 项本地定向测试和该次 29 的 18 项 Linux 定向测试通过，双机本轮仿真均已退出。源数据和原工位配置保持不变。

### 酸奶瓶：扶转方向与另一侧托点

- 29 从固定工位和原满架碰倒条件复现三次内移：RGB-D 累计 3.409 mm，第三段独立物理内移 1.776 mm。最后的新 RGB-D 用于扶转预检，纯俯仰、俯仰加正负 2° 偏航三个方向都通过约 2.993° 的瓶身扫掠；每条 13 姿态、5 个观测假设，最小层板支撑边余量约 17.630 mm。第一次调用整臂时，原测量接触近似只许可总旋转 1.25° 和位移 9 mm，依法拒绝约 3° 的调用，未执行扶转。首轮报告 `yogurt_post_three_righting29.FSNjLrzg/work/full_shelf_visual_readback.json`（`26bf00e8fdd338a3dca4732c0882407f0cb68d243e132aa8ecd2876ee194dd97`）。修正检查调用：全幅用严格实际碰撞面检查，原近似只用于 1.25° 和 9 mm 内的短段。
- 96 将支点换到侧倒瓶身背过道侧，测试 5 个支点×双指。固定腕姿回归 180 组，其中 30 个掌部不够高，余下 150 组无可用的固定关节逆解。再只约束指尖位置和掌部最低抬高、释放腕角，180 组都能让指尖够到且掌部达到最低高度，实际碰撞几何检查却全数拦截：180 组手掌碰原货架，另有两指与目标瓶碰撞。台架零进爪、闭爪、托起。报告 `runs_96/yogurt_opposite_flank96.JanMHKzf/l_1.0/full_shelf_visual_readback.json`（`ab0a12ff648d324ee4eec69f8a029ab831b38d045ff2e78a2605419c1019570e`）、`runs_96/yogurt_flank_wrist_clearance96.UL4RJHzx/l_1.0/full_shelf_visual_readback.json`（`7e8b41692a4cd59f29417bfd2362ea7d7033af1bc0651e2ec0df6439f857c48b`）。在这个支点，增加逆解初值不能替代实际净空。下一轮优先调整仍由层板承重时的接触点，而非重复搜索同一侧的手腕角。

- 29 严格复核：重新复现三段实际内移与新 RGB-D 拟合后，纯俯仰、俯仰加正偏航、俯仰加负偏航三条约 2.993° 的路线均达到 `dry_local_righting_paths_checked`。每条 4 个逆解路点、291 个携瓶与双指碰撞检查和逐连杆货列约束通过；接触近似采样数均为 0。验证仍是 0 条扶转和松爪指令。正式物理验证应先从三段实测新位姿复算纯俯仰前缀，用实时 RGB-D 确认瓶轴而非仅腕部转动，验证持续层板承重、双指力和邻物保护，随后才考虑动作连续化。回执 `yogurt_exact_righting29.TMIPTjIa/work/full_shelf_visual_readback.json`（`4e41ef7c103ea69d9aea649c878c40f90d1382fd7e8f28101f355cd6d7ef7f64`）。本地 65 项、29 远端 18 项定向测试通过；双机本轮仿真均已正常退出。

### 酸奶瓶：首次从实测内移位扶转的仿真执行

29 首段 16 条指令的双指合力幅值中位数约为两指幅值之和的 5.21%，合力竖向峰值 0.066 N。该组读数不含接触点力臂，不能用合力直接算净扶正力矩；它与瓶轴几乎不转、夹爪内滑移的实测一致。全程非目标物体最大位移约 0.820 mm。

- 29 绑定前一次严格扶转几何回执、第二段实测回执及原闭爪来源 SHA。三段内移复现后，从新 RGB-D 重新校验首个纯俯仰段：25 个携瓶位置假设、99 个双指及整臂扫掠样本全通过，未使用接触几何近似。执行 16 条指令，规划扶正 0.998°、手腕实转 0.986°，瓶轴 RGB-D 扶正 0.072°，独立物理读回仅约 0.009°。80 个物理子步由层板连续承重，末次瓶相对手掌滑移 0.860 mm。左指约 0.628–0.759 N，右指 0.596–0.727 N；没有松爪，不达原 0.12° 最低视觉随动门槛，未继续。回执 `yogurt_pure_pitch_pulse29.v1p3Jxfs/work/full_shelf_visual_readback.json`（`bc7fb907acb675a4ae800799bf7745700bf041340c89e9dff286b406f47eb891`），首段前后原始数据在回合的 `first_righting/`。退出状态正常，既有平移前缀可保留，此连续夹姿下加腕转不是新的解法。
- 96 从固定工位复现侧倒，独立从 RGB-D 拟合瓶位，离线使用同一碰撞凸包、0.31524 kg 质量、质心及其轴向 ±1 mm 复算。首转最坏重力矩约 0.19614 N·m。扫描 1,575 个离层板至少 2 mm 的下侧表面点，以每指 1.5 N 计，22 个点的法向力上界可抗衡重力矩；纯法向余量最大的点约在瓶体轴向 97%、瓶盖下方，余量约 0.00875 N·m。理论筛选无机器人指令：回执 `runs_96/yogurt_one_pad_moment96.NslfOiWg/l_1.0/full_shelf_visual_readback.json`（`38c824d4b129fefdc716482f45714b71b114107d49dbc98c65dcce2c552dc31a`）。
- 96 对这五个实算正余量托点作 SHA 锁定的净空预检：双指、180 组自由腕姿都能达到指尖位置与最小掌部抬高，但每组仍有手掌与当前原货架碰撞，未下发任何接近、闭爪或托举。回执 `runs_96/yogurt_cap_frontier96.z91OrDFB/l_1.0/full_shelf_visual_readback.json`（`bd879a74c92cab2449749a5d6a52a087aa0f14b6d7b54786ebe73dc35785dcc2`）。后续应先在层板承重状态下改变瓶位或重新接触，从可达部位形成有效扶正力矩；不重复原夹持加旋转，也不把法向力上界当真实动力学。两台相关仿真均已退出。本地 68 项、29 本次远端 18 项定向测试通过。

### 酸奶瓶：朝过道移位与外侧立柱对照

- 29 验证后续移位只能使用同一工位、同一闭爪来源和失败扶转回执。前三段实际内移复现后，2 mm 朝外直线通过 25 个瓶位假设、387 个整臂及双指采样，接触近似使用 0 次；最小层板承托余量约 15.630 mm。实跑第 10 条命令，左指由 0.668 N 降到 0.489 N，低于原握持判据 0.5 N；右指同期由 0.687 N 上升到 0.874 N，双指力幅值之和基本不变。这是当前握姿朝外移时的压力重新分配，不是整臂几何失败或总夹力不足的直接证明。最后一次合格 TCP 读回朝外约 0.155 mm，独立物理读回瓶身朝外约 0.047 mm，末子步夹爪内相对位移约 0.135 mm，连续 50 子步未离板；没有完成 RGB-D 移位验收、没有继续斜向或松爪。日志 `yogurt_first_aisle_relocation29.1txWZLLN/work/full_shelf_visual_readback.json`（`ba30dde827a5177bec12a7e9a04fd5d32846e71b46a36ecd58b717eec9d676d3`）；原始前后图像在回合下 `aisle_relocation/`。下一步先核对移动方向与夹指闭合轴的关系、夹爪是否可在原力限下重新取中，不直接延长同方向路径。
- 96 在 16 个直线或斜向瓶位上扫掠，按 0.5 mm 步进和既有平面误差族，保留层板碰撞见证。朝外 4/8 mm 的 8 个瓶位通过瓶身承托及碰撞；864 个腕姿全部可达指尖，但手掌均与原货架碰撞。朝外 12/16 mm 的 8 个方案先被瓶身碰撞拦住，拒绝前的法向和位置都指向外侧立柱面（货架 y 约 -0.26240 m，浅交叠约 0.085–0.467 mm）。回执 `runs_96/yogurt_cap_relocation_grid96.r5rjKvjD/l_1.0/full_shelf_visual_readback.json`（`8ad841d15c205f0b02c910ad4362585d43161489f6d12c2fd321e035830a1750`）。
- 96 再查先横移 16/20/24 mm、后朝外 8/12/16 mm 的折线路线。3 条朝外 8 mm 能通过瓶身检查，但 324 个腕姿仍全部发生手掌与货架碰撞；另 6 条在继续朝外时先被瓶身碰撞拦截。回执 `runs_96/yogurt_cap_post_bypass96.q5U9gZhm/l_1.0/full_shelf_visual_readback.json`（`6136c6e4da0afbe9251657969d59298b4d34626a98d7f2c6db39c22641ef985e`）。两轮 96 均未下发机器人动作。现有瓶盖下方支点不适合继续只调平移量，应先换接触或腕部进入方向。两台本轮仿真已退出，本地 71 项、29 远端 20 项定向测试通过。

### 酸奶瓶：降低夹爪轴向负载的 15° 斜移

- 96 用两份原始仿真回执 SHA 复核双指受力，不改原轨迹。比较腕部约 0.155 mm 的读数：29 直线朝外左指减少 0.165 N、右指增加 0.173 N；同一 29 回合上一段纯横移分别 -0.020/+0.018 N，96 独立横移对照 -0.012/+0.017 N。各自双指力幅值之和只变化约 -0.002/+0.005/+0.008 N。直线朝外停机帧先触发握持门槛、无同条腕位置，单独保留不混入位置配对。报告 `runs_96/yogurt_force_same_trial96.sq2l2Rf4/matched_force_direction.json`（`7ed79866c343eae3b560bc4d5d678c9d09f6a470bcaf07957ca6cee03266408e`）。
- 29 同原工位复现前三段，读取实时双指力定义夹爪闭合轴，再启用与原横移方向夹角 15° 的 3 mm 波形。新方向沿夹爪闭合轴的投影从 0.899 降到 0.248（约降低 72%），不提高夹力；35 个瓶位假设、579 个严格双指及整臂采样均通过。实跑 39 条，左指在 0.539–0.665 N、右指 0.688–0.822 N，均满足原握持保护。停机由实际手腕走偏：货架平面实测 x/y 为 -0.105/-0.288 mm，实际方向与纯横移约夹 70°，偏离计划线 0.2517 mm，达到原 0.25 mm 保护。瓶身独立物理 x/y 为 -0.062/-0.181 mm，全 195 子步贴板、夹爪内相对位移约 0.073 mm；未到稳定补拍验收、无松爪。报告 `yogurt_tangent_aisle29.xlQqgHZh/work/full_shelf_visual_readback.json`（`2a40615e64c1e542cdfbed97d80f2ee46049a07336443f4eeb4868e4d18b7d33`）。下一轮优先先建立实测横向跟随，再按实测横向位移逐步引入朝外分量；须按实际路径重扫，不通过扩大腕部横偏门槛放行。
- 本地 73 项、29 远端 21 项定向测试通过。两机本轮过程均已退出；这轮确认了较低的夹指偏载，但未完成可用移位、扶正或回位。

### 酸奶瓶：先实测横向跟随，再引入朝过道分量

- 新路径在回读闭合轴后预检 7 个路径节点：前 2 mm 指令仅沿货架横向，后两个路段把朝过道分量渐增至 0.400 mm。整条折线保持原逐连杆与刚体碰撞检查；第一条朝外命令前，要求腕部横向实测至少 0.400 mm，最多在原纯横移末命令保持 20 个控制步。腕部到折线距离仍不得超过 0.250 mm，双指、层板、邻物保护和速度/加速度门槛不变。
- 96 复用同一新控制判据离线重放，未下发动作。29 旧斜移在第 35 条记录距新折线约 0.252 mm，横向仅 0.090 mm，被挡在朝外阶段之前；同回合上一段 2 mm 纯横移在第 58 条记录腕部横向 0.423 mm、侧偏约 0.069 mm，允许转段；96 旧 1.2 mm 横移的 84 条记录末值仅 0.158 mm，未放行。两份原回执和新筛查源码均验 SHA。报告 `runs_96/yogurt_lead_replay96.9F5UwqsG/lead_gate_replay.json`（`12ea383fd83db19f5ef62b0214461cbec3f93f1a466500a68a88441829f14940`）。

- 29 从原三个物理横移段结束点实跑新折线。35 个瓶身假设和 579 个严格整臂与双指扫掠通过，接触代理使用 0 次。引入朝外分量以前，腕部实际横移 0.666 mm、朝外 0.067 mm，无额外等待。共执行 86 条命令，随后腕部实际 x/y 为 -1.288/-0.258 mm，距折线 0.2581 mm，触发原 0.25 mm 保护：此时腕部还没到预定义的 2 mm 折点，朝外分量先走。左指 0.626–0.680 N、右指 0.679–0.726 N，全程握持保护符合；430 个物理子步层板连续承重，夹爪内相对位移约 0.061 mm。瓶身独立物理 x/y 为 -1.250/-0.195 mm，未完成稳定 RGB-D 终点确认、没有松爪。回执 `yogurt_lead_then_aisle29.MOygJIBA/work/full_shelf_visual_readback.json`（`76dc763858818374c1fc5ac1451fd1da3e37629e14181a8927d954f8fe65cd74`）。建议将后续横移和外移拆成按实测位置重建的局部段，不只在预定义折线上等最低横移打点，也不放宽偏差门槛。
- 两机本轮相关过程均已正常退出。本地 74 项与 29 远端 21 项定向测试通过。已有层板承重和维持握持证据，完整扶正、松爪、回位复抓仍待验收。

### 酸奶瓶：实测位置续接与顶侧接触对

- 29 把上一轮折线拆成两次独立的严格检查、执行和补拍。复现三段确认内移后，第一段 2 mm 指令只做横移，执行 84 条、420 个承重物理子步，RGB-D 实际横移 0.786 mm，独立物理为 0.783 mm。用新 RGB-D 瓶位和当前实际腕位重算第二段 12° 路线，通过 25 个瓶位假设与 387 次严格双指及整臂采样，接触近似为 0。第二段第 42 条因腕部偏差 0.2559 mm 触发旧门槛；实际腕部 x/y 约 -0.111/-0.284 mm，瓶身独立物理 x/y 约 -0.071/-0.181 mm。第二段左指 0.557–0.666 N、右指 0.686–0.805 N，210 子步未离层板，未松爪或完成二段视觉验收。重新拍摄和更新目标足以确认第一段，但单独重启斜移仍复现横向跟随滞后。回执 `yogurt_rebased_aisle29.PrgYhQMF/work/full_shelf_visual_readback.json`（`e087abb16917ecef826bc58338f986c9ae93d5ef86fce8e3458a29ae20ebadf1`）。下次区分横向关节命令重置与实际腕轨迹延迟，改变前先核对前一段末命令、实际关节与驱动响应，不把再次补拍当跟踪修复。
- 96 用独立 RGB-D 拟合、碰撞凸包和仿真质心，筛 546 个层板上方表面点与 20,669 对概念夹持点。在每指 1.5 N 上限下，摩擦系数 0/0.5/1.0 对应 0/43/1,823 对的乐观扶正力矩不低于重力矩。0.5 档最佳为瓶长约 92%/98% 的瓶颈两侧，间距约 29.0 mm，乐观余量 0.0221 N·m；不作为已达到的力矩。回执 `runs_96/yogurt_overhead_torque96.YK8TTOme/l_1.0/full_shelf_visual_readback.json`（`74da8a98ad07351979778630c8d15a914904dece3218e2c815ac288aba0da646`）。
- 96 用 SHA 固定最佳中等摩擦接触对，从现有货位重测 20 个完整顶侧腕姿，均未取得有效固定工位逆解；再释放进爪倾角、保留夹爪中心和闭合轴的 72 组验证，仍未取得满足三项条件的姿态，位置最近约 0.059 mm 时闭合轴还差约 17.2°。没有放宽闭合轴 7° 或下发进爪、闭爪。回执 `runs_96/yogurt_overhead_geometry96.mCPa22pw/l_1.0/full_shelf_visual_readback.json`（`388c6bb808638abbb7ac11cdf044d83e5a917aa9e8c4e4b8d6d4bababc4a9067`）、`runs_96/yogurt_overhead_partial_ik96.lPaqjdbv/l_1.0/full_shelf_visual_readback.json`（`332c4c8b971f0525334c46cb32f94524d3fbdb5274f70d871ceb22b046af6342`）。此结果只排除最佳一对在现有位姿下的方案，不能外推全部 43 对。两机本轮仿真均已退出，本地 76 项、29 远端 21 项定向测试通过。

### 酸奶瓶：续段驱动参考与 43 对顶侧候选

- 29 根据原工位、新鲜 RGB-D 和固定机器人模型复算旧关节记录。第一段末横向驱动目标仍比实际腕位多 1.173 mm；重新从实际关节规划后，下一段第一条命令把横向目标回撤 1.172 mm（最大关节单步目标差 0.854 mrad）。第二段第 42 条停机时，从发出的关节目标正解得 x/y 位移约 -1.324/-0.281 mm，实际 x/y 约 -0.111/-0.284 mm：横向差 1.212 mm，朝外差约 0.003 mm。没有坐标轴互换证据，补拍本身不解决驱动参考的不连续。本轮重建只作预检、不重新下发旧命令。回执 `yogurt_rebase_command_audit29.jta9pqXt/work/full_shelf_visual_readback.json`（`8356e92458322a1a7c82c7764e715d2ca4c538512a2d666ee511e5a04799cfca`）。
- 29 静态扫描 4 档旧参考保留量、3 档沿夹爪轴 ±0.15 mm 对中、3 档最多 0.15 mm 的虚拟单指位移，共 36 个端点。各端点都在深度 -1 mm 假设只剩左指，深度 +1 mm 只剩右指；未得到覆盖五组假设的双指闭合，不执行对中或夹紧。回执 `yogurt_rebase_trim_endpoints29.9EibthSu/work/full_shelf_visual_readback.json`（`c71a40bdcb7e3a01bc04cc28a4a6314c730b4307ca09e0e065eb025a588d5597`）。这说明单靠保留旧目标/微量平移或缩距不足；先标定前后深度误差与接触余量，再选有共同双指窗口的新夹姿，不直接删掉 ±1 mm 检查。
- 96 用 0.5 摩擦假设下全部 43 对正余量接触点完成筛查，共 3,096 个起姿求解。2,016 个没同时满足夹爪中心、闭合轴和进爪方向；1,080 个满足这些条件，最小闭合轴残差约 0.225°，但手掌全部与原货架碰撞（其中 841 个手掌同时与目标瓶碰撞），没有进入后续闭爪或扶正。回执 `runs_96/yogurt_overhead_portfolio96.4oyK8Lry/l_1.0/full_shelf_visual_readback.json`（`98a6e27faec84ebe22805274fe1896bae388d8128807a94c3251aca064ff0c68`）。现倒位的顶侧方案主要问题是手掌净空，而不是所有接触点轴向不可达；改变瓶身接触位置或手掌进入方式后另算。
- 两台本轮仿真预检均已退出。76 项本地、29 远端 21 项定向测试通过。没有下发新扶正、移位或松爪命令。

### 酸奶瓶：视角一致性与双指可容许深度

- 29 用实测横移停稳后的两次补拍和同组原始三相机深度复算，复现原拟合中心。留一相机重拟合时，前后中心总跨度约 0.050 mm，留出相机表面残差 P90 约 0.370–0.513 mm。96 用自己的已归档独立首段同样复算，前后跨度约 0.043 mm、留出相机 P90 约 0.394–0.428 mm。两机固定前后偏移 ±1 mm 时，重新拟合其余自由度后总损失仍从各约 9.3e-8 升到 5.35–6.00e-7（约 5.7–6.4 倍）。这只是已存视角的一致性与敏感性，不鉴定绝对偏差。回执 29 `yogurt_depth_sensitivity29.3zg0MKqP/depth_sensitivity.json`（`83f2fa07904397c6b5a2b6a6e0eb2c1a25fb29116b0cf4d3bd3d7d82ec0492d3`）、96 `runs_96/yogurt_depth_sensitivity96.79uzh1aA/depth_sensitivity.json`（`aff0acdfabe1f14bf7a51c278473c34641bbac4b39f4d8909040634abdb4efe2`）。96 首次脚本误读旧记录层级，按真实 schema 修复后复核，不改旧记录。
- 29 把 36 个固定保持端点逐个扫描前后每 0.1 mm（-1 至 +1 mm）与横向 0、±1 mm 的笛卡尔组合，共 2,268 项严格位置检查，接触代理为 0。最优 4 个端点保留旧驱动 0/25/50/100% 皆可在**静态几何**的前后 ±0.60 mm 区间找齐双指，姿态共同项为沿夹爪轴对中 -0.15 mm、每指虚拟收 0.15 mm。原 ±1 mm 守卫仍未通过，未执行对中、夹紧或保持旧驱动。报告 `yogurt_rebase_depth_window29.a3yqlpvC/work/full_shelf_visual_readback.json`（`82951cffb034482e5764560b71e22050648f53a5bd6e661ff2cd06f904e969ef`）。
- 尝试用立柱碰撞内侧平面 y=-0.262400 m 做绝对深度验证：所选留存视角没有匹配该面的有效点，网格还包含 面向过道 y=-0.264400 m 的外面；不把碰撞面与相机实际可见环节混用，也没有得出传感器绝对偏差。原报告里有物理位移，没有停稳补拍时同一快照的物理轴绝对位姿。下一次应在原工位复现，保存同步 RGB-D 与独立只读物理位姿（仅用于验收，不作为控制输入），并用已知前后位置变化标定误差；绝对误差含余量小于 0.60 mm 且重新通过所有碰撞之后，才考虑测试保留驱动和新夹距。立柱对照回执 29 `yogurt_depth_post29.meNkejpe/depth_sensitivity.json`（`6f5ff84d3f79f43a2acdf055440e36728bdb4ae59030897b81e5bb058864bcc3`）、96 `runs_96/yogurt_depth_post96.R0T01N01/depth_sensitivity.json`（`a6dae684fbfab8c73a8e52c9acea982d9ba7bb9fab136f3b7069eb808056acaa`）。
- 本地 77 项、29 远端 21 项定向测试通过，相关过程均已退出，没有下发新扶正动作。

### 酸奶瓶：同步真值与整数毫米深度偏差

- 29 在原满架、原工位复现三段确认内移和短横移，在续段前主动停止（`calibration_stopped_after_lateral_lead`），没有执行新外移或松爪。第二、三段内移后和横移终点三组各三帧，前后方向最大绝对误差分别为 0.431、0.429、0.384 mm。报告 `yogurt_absolute_depth29.bdi0pOhJ/work/full_shelf_visual_readback.json`（`8df59c90f1f2385117de2d46790bebb92b6168809520092afbef4407cfebd1f8`）。首轮因历史回执层级不符在动作前退出，`yogurt_absolute_depth29.FaM2T7pI` 保留原错误。
- 96 独立复现原短横移，执行 84 条命令后停在原位移门槛，未继续扶转或松爪。三帧 RGB-D 融合的最大绝对前后误差为 0.400 mm。两台的目录网格与渲染网格边界对照差为 0；物理位姿与图像同步保存，仅用于离线量化误差。报告 `runs_96/yogurt_absolute_depth96.2VMpmUGe/l_1.0/full_shelf_visual_readback.json`（`66be5623ab7f2e1c589a82c46848ff2f4f79993d47cc5c9017129caf3cb72f94`）。
- 96 核对本机 SAPIEN `vulkan_shader/minimal/gbuffer.frag:328`，原始位置乘 1000 后转换成整数，ManiSkill 由整数 z 生成正深度。只对归档的整数毫米有效像素加 0.5 mm，再拟合同一批原图。29 横移终点最大绝对前后误差 0.384→0.011 mm；96 短横移停机位 0.400→0.038 mm。29 报告 `yogurt_depth_midpoint29.IOZ6TBrq/depth_sensitivity.json`（`b87c57eb2b08bdf801fa73639a3c4120eacff716c116af7492e701728a0826b5`）；96 报告 `runs_96/yogurt_depth_midpoint96.eXnzG1lq/depth_sensitivity.json`（`c4e634ec4ace8a92ce86a8da1a18f84b20ec8243d30030d930d4fe5926d7df37`）。修正未进入控制，只用于该仿真渲染器，不套用到真实相机。
- 本地 81 项、29 远端 21 项定向测试通过，双机本轮回放和复算已退出。下一步补不同已知前后偏移的试验，按最大误差加余量复核双指覆盖，再验收逐连杆、携物碰撞和整段驱动连续性。原 ±1 mm 检查不变，释放与回位复抓仍待同回合验收。

### 酸奶瓶：相机偏移对照与逐连杆夹持筛查

- 96 保留原满架、原工位和短内移的原停止条件（84 条机械臂指令、0 次开爪）。在三组已验证的停稳观测位，分别沿货架前后方向临时偏移三台仿真相机 −1.5/−0.5/+0.5/+1.5 mm，重新渲染 12 组 RGB-D；外参逐台回读并恢复，拍摄期间未发物理步进或移动目标。四档均通过原视觉拟合门槛，前后最大绝对误差依次由 0.318/0.409/0.376/0.355 mm 降到 0.100/0.081/0.052/0.136 mm。使用同一停稳位的同步真值评分，不用真值生成控制。报告 `runs_96/yogurt_camera_offset96.ZJ8h0hj4/l_1.0/full_shelf_visual_readback.json`（`4c299a5afbe5d7515bc21b1c81d7466ebbbc427d9d2090f4599b7cba54e66313`）。这是相机距离变化对整数深度截断的对照，未覆盖另一瓶姿、动态跟踪或真实相机。
- 29 在既有实测横移末态，从 0%/100% 两档残余驱动参考各复核 9 个小角度端点：名义腕姿，以及相对层板竖轴和瓶身轴各 ±0.125°/±0.25°。14 个未通过限幅笛卡尔求解；两个名义端点和两个 +0.125° 层板竖轴端点通过逐连杆货列约束，共进入 252 项双指及碰撞检查。最佳旋转候选前后覆盖为 −0.70/+0.60 mm，对称范围仍为 ±0.60 mm，未覆盖原 ±1 mm。报告 `yogurt_pad_angle29.EeqYJriR/work/full_shelf_visual_readback.json`（`26b14e1bf5bd6ee346bce914ec1bca81a721c9e0bb19d5267b60d45f4bc18ef2`）。动作执行数为 0。
- 两台本轮进程已退出，本地 81 项、29 远端 21 项定向测试通过。下一轮不扩大同一腕部扭角；优先换扶转的支点或抓带，并在新几何下重复原 ±1 mm、逐连杆及整段接触检查。需要把修正移到控制前，另补目标偏移/姿态变化试验和持物动态误差。

### 酸奶瓶：轻碰回推与架外单指承托

- 29 从同一满架、原示教初始关节及固定底盘/升降柱启动，比较两档带过道方向的低位冲量。首次来回触发原 CLI 只观测限制，在动作前停止；补传 `--outward-observe-only` 后执行两档。较弱前后分量未取得连续双视角一致位姿；另一档实测相对原位横移 +3.131 mm、朝过道 1.303 mm，绝对倾角 1.839–2.022°。旧全外形检查在起点报告承托边缘 −0.055 mm，未下发回推。报告 `yogurt_aisle_upright29.QuLo75Vd/{side-away,side-away-more}/full_shelf_visual_readback.json`（`844a3896493e85ae6cd8867ca5f7cbe509848ef79eea57eb5de738ec11905abc`、`5658ee16d560afb998594e3bf81cd99e3b81ee06f82860f9a79c50eb8fb9a907`）。
- 29 保留旧执行门槛，另外用目标实际渲染网格、碰撞凸包及五个重心假设复核横向回推：27 个节点及中点，每处 9 个横纵误差假设，在原层板上最少保留 99.486% 支承面积、15.983 mm 重心投影余量。该路线只纠正横向，仍需处理朝过道的 1.303 mm 偏移及原货位复抓。回执 `yogurt_upright_footprint29.y2fy2VwW/side-away-more/full_shelf_visual_readback.json`（`1ed3155d8166373eb0b122d60269b492e891666e3820ad907d18b7cddd182e36`）。在此基础上新增干跑接触预检：54 个候选中 36 个无固定工位逆解，其余分支的 35 次首触未通过高度带、1 次接触不可读。407 个可读接触点均满足指垫局部位置及最大深度，403 个满足法向，但均超出各自指定轴向高度带。回执 `yogurt_upright_contact29.7jNguGQH/side-away-more/full_shelf_visual_readback.json`（`a74e033a14682fe40261221ed6e0fbfd34e36b7ad1435231402f63af7feddf71`）。
- 96 的侧倒瓶架外承托：按实际掌部网格约束手掌退出层板前缘，180 个姿势中 7 个在指尖可达且掌部位于前沿外时仍撞当前/相邻货架和目标。将两处碰撞货架的精确包围盒加入筛查后，180 个姿势中 76 个达到指尖与手掌条件，手掌不再碰货架，剩余碰撞均来自双指。闲置指分别朝上与朝过道各尝试 180 个，朝上 74 个到达标准但仍碰双指，朝过道 0 个达到姿态约束。三次没有进爪或接触命令。报告 `runs_96/yogurt_exterior_palm96.GYjZ0idj`（`721a882a0fb428de44a6a6ae7bcca7aa76a2cdc420e212e7ab903938887cd79f`）、`runs_96/yogurt_fixture_aware96.ilojYvk4`（`e07913352477198172df044b7574eb1ec0f86c87a3ad71bd3295c33a90996232`）、`runs_96/yogurt_idle_finger96.ulKWSjSt`（`05b612456d8ff182c6b66f521af261f14f994aba6ec0449a60f7fbe00ac2388a`）的 `l_1.0/full_shelf_visual_readback.json`。

- 29 最后对照 ±8°、±16° 指垫转角的 24 个低位候选。21 个无合格逆解，剩余 3 个的 6 条首触分支无一通过原门槛。回执 `yogurt_upright_roll29.xQS378vD/side-away-more/full_shelf_visual_readback.json`（`5fa20971b4050c65e75550c8e60d5537fdfb8097e5f46d13b8f295c36233bec3`）。后续优先用实际指垫网格反求首触高度，而不是继续绕同一指垫中心盲扫腕角。96 下一分支应按双指实体净空联合选取开度、工作指和接触位置，不再只避让手掌。两机预检均已退出；82 项本地与 29 远端 21 项回归通过。

### 酸奶瓶：指垫网格反算首触与夹爪开度对照

- 29 从 FCL 实际指垫网格提取进爪方向最先到达瓶身的顶点，再把其轴向范围中心对齐低位侧推带，不扩大接触高度/深度阈值。原轻碰复现后，首个通过候选为右指、接近方位 12°，瓶底上方约 31.46–32.24 mm 浅触。名义及横向/前后各 ±1 mm 共五个假设分别获得有效首触；四个偏置的首次接触落在第 42–55 个采样，最大碰撞深度约 0.120 mm。原 0.650 mm 深度、指定指垫及逐连杆门槛未改。验证的仅是干跑进路和各假设的首触位置，不能将第 55 个样本统一发给所有情形。报告 `yogurt_upright_meshpad29.HmBcyvvp/side-away-more/full_shelf_visual_readback.json`（`ffa5dd9a7849ea380f6be16740f74c72682a521c3ee69238332ac9190566d576`）。
- 96 在实际手掌、货架包围盒和双指碰撞条件不变时，三档每指关节开度约 36.15/40.15/48.15 mm 通过从原工位空手调整的几何检查；52.15 mm 超机械限位，未试。有效档共 1,080 个姿势尝试，179 个达到指尖位置和手掌条件但碰双指，未找到架外承托路径。报告 `runs_96/yogurt_tip_aperture96.bQmMNFtQ/l_1.0/full_shelf_visual_readback.json`（`f83949811584d61d77ee88f1f43d3d4f6bf17df1dca82141cf8d402dd47d61c2`）。

- 29 保留首轮预检报错 `yogurt_guarded_empty29.uLixUJ1j/side-away-more.log`（预检拒绝后状态缺失，0 条动作）。独立重试复现同一视觉位姿，右指 -4° 转角及 12° 方位在前后/横向 ±1 mm 的全部 9 个组合通过静态首触，其中最早为第 41 个采样，最晚 57，预接触终点停在第 36 个。连续重定时未找到合格解；保留进路转角后改用分段五次多项式并重新扫掠。790 条空爪进路以不高于 0.08990 rad/s、0.15380 rad/s² 通过逐连杆及 14,229 次原货架几何检查。动态仿真在第 160 条指令超过 5 mrad 跟踪门槛而止，没有到达预接触位、接触或退回。报告 `yogurt_guarded_empty_retry29.mx42rUXr/side-away-more/full_shelf_visual_readback.json`（`68fe6ad4bd789211f5f0b6cdfa7d510de70cb18a7d4a821d1dd7293bf04b46d5`）。
- 已给后续跟踪试验补上失败时逐关节目标和实测读数；下一步在原门槛下按实测跟踪误差重新定时，不把通过静态预检当作动态回位。两台本轮进程已退出，85 项本地测试、29 远端 21 项回归通过。

### 酸奶瓶：同时回到原货位的两轴路线

- 96 独立复现原 29 轻碰，视觉确认横向 +3.131 mm、向过道约 1.303 mm。以原站位、原 RGB-D 参考的平面位置为共同终点，按原九种 ±1 mm 组合复核几何与瓶底支撑。斜直回 29/29 节点及中点、先横后纵 39/39 均通过，最低承托面积约 99.486%，最低重心投影余量约 15.983 mm；先纵后横在第 12 个零基采样点触及原同列后瓶（约 0.0392 mm 网格重叠），拒绝。0 条恢复动作。报告 `runs_96/yogurt_return_xy96.qW7tx7Rw/l_1.0/full_shelf_visual_readback.json`（`a51858e9da80517cdde60a5f8336da5bd8d243113c8fa42b7cdfa19d7e60379e`）。

- 96 从凑齐两轴的斜向几何路线反求右指首触，腕偏航 0°、滚转 −4°，单位方向约 `[-0.92329, 0.38410, 0]`。原指垫和高度门槛下，名义与八个横纵偏移各自的首次接触在第 40–57 个搜索样本，空手连接逐连杆通过。并从各自首触点与名义、50%、100% 随动情况对照两个试推距离：0.25 mm 做了 189 次检查、最大指垫深度 0.381 mm；0.50 mm 做了 351 次、峰值 0.631 mm，均无意外碰撞或失去名义指垫。两者均只通过几何；优先实测有更大余量的 0.25 mm，不直接执行整段，不将 0.650 mm 门槛下仅剩约 0.019 mm 的 0.50 mm 方案当作首试。回执 `runs_96/yogurt_return_touch96.QOwi1F6g/l_1.0/full_shelf_visual_readback.json`（`6740d6ea1f584dda12e1ad0cc08f147568d46afd08b15c78a46846cfc1b9d2f3`）、`runs_96/yogurt_return_follow96.jxejmPJ9/l_1.0/full_shelf_visual_readback.json`（`80e4cbdf36b8ba8bc66baecdbe37d637564f24ab0220fe824831279b59030f2a`）。
- 29 从同一真实仿真扰动以半速复放第一阶段空爪进路。备选分段轨迹峰值 0.0450 rad/s、0.0529 rad/s²，1,572 条指令，逐连杆及 28,305 个九组几何检查通过。实测前 449 条的最大跟踪误差约 3.36 mrad（第 6 关节）低于不变的 5 mrad，发第 450 条后因同列前瓶与后瓶的新接触保护停止，未到预接触位，未发推瓶命令。回执 `yogurt_guarded_empty_slow29.JY2O3xYG/side-away-more/full_shelf_visual_readback.json`（`42d54676985c962386f2f95d629413c3854587faa49ea4c24541ea9a1ccce4f9`）。

- 29 同一扰动、原站位、相同视觉位移和相同 450 条时长，仅保持机械臂初始姿态的对照未触发接触保护。末子步两前瓶见约 1.872 mm 点分离、零相互冲量；后瓶位移读数为 0，底盘最大约 0.00135 mm。报告 `yogurt_matched_idle29.uSLtTN9u/side-away-more/full_shelf_visual_readback.json`（`7f9caa2e24ae39d924e0e731a3a122ceb71dd265fa22a321b92234948bda856c`）。因此已排除同一时长的静置自然触发，尚未确定是机械臂直接触碰还是近场运动唤醒了接触求解。下一轮只回放前 450 条并采集逐物理子步的双瓶、双指、手掌与货架分离量、冲量及睡眠状态，保持前后瓶保护启用。先解决无接触进路，再试 96 已复核的 0.25 mm 首段。86 项本地及 29 远端 21 项定向测试通过，双机本轮均已退出。

### 酸奶瓶：开爪进路的接触触发来源

- 29 读取半速拒绝回执的实际关节节点，以冻结起始工位重复前 450 条。九组 8,109 个采样和中点、逐连杆检查通过，重新在第 450 条因同列两瓶新接触停止；没有执行推瓶。逐子步审计 185 行、0 取证错误。第 439 条、第 2193 子步，右指与前瓶第一次出现约 +39.97 mm 分离、零冲量的预测接触，同时三瓶从休眠变为活动。第 450 条、第 2250 子步，前后瓶第一次出现约 0.004301 N·s 冲量；动态凸包复核两瓶由初始分离约 1.910 mm 变成重叠（PhysX 单个接触点仍报约 +0.320 mm 分离）。此时右指与前瓶仍有约 36.21 mm 实体净空。被审计的阶段未读到机械臂与库存或原货架的非零冲量。报告 `yogurt_neighbor_trace29.68iYELOI/side-away-more/full_shelf_visual_readback.json`（`9d9c2748234ff284078614e50f28eec1a7bc7f4bf41001ebcc66321da3eb88d6`），原始记录 `side-away-more/YogurtDrinkBottle_yogurt_side_impulse_1.00/upright_neighbor_trigger_trace.json`（`aa39a2a807882e91fd29e8da17e4f382f18e09414d90f22e5e744d0cbcfd9bea`）。
- 96 原位保持的两次独立对照，第 420 条分别只显式唤醒前瓶或后瓶，立即读回只有选中瓶离开休眠，未设位姿、速度或机械臂轨迹。两次均完成 450 条保持，邻物最大位移约 0.807 mm，结束前后瓶点分离约 1.305 mm、相互冲量为 0，没有复现 29 停机。报告 `runs_96/yogurt_wake_control96.EZ8CZr4T/{front,second}/full_shelf_visual_readback.json`（`a8a99c25239f8337e2328891da600896e1234bc0dfba52ee8002fb8a9da7b202`、`be35059a73b3fe19e0760e9d9818a9bd2f037b82bed32f9d54181427a8e485c9`）。结论是同一时长自然静置或只唤醒单瓶均不能复现，机械臂没有直接撞瓶；下一对照分别验证三瓶同步唤醒及在接近之前先安全停稳，再评估原运动是否仍触发。不得通过修改原接触保护、物体瞬移或强制休眠来通关。
- 两台本轮进程已退出。本地 86 项、29 远端 21 项定向测试通过。待空爪动态进退验证后，才试已经通过九种位姿几何的 0.25 mm 低位斜推，现阶段未达到瓶类回位成功。

### 酸奶瓶：复现同步唤醒与停稳后的真实邻瓶间隙

- 96 臂保持原位，第 439 条同时唤醒三只休眠瓶，第 449 条出现原前后瓶保护触发，相互冲量约 0.004316 N·s。29 从相同 RGB-D 状态提前同步唤醒，第 11 条原位保持也触发；两次均未发进爪或推瓶。可在机械臂不动时复现。不会用提前同时唤醒当作恢复前置条件。报告 `runs_96/yogurt_group_wake96.xyAz5bHq/all/full_shelf_visual_readback.json`（`8775f8f8c688e10e56c5b0ce1981bd0f9e72c678ab845011f43e76faa5987028`）、`yogurt_prequiet_entry29.kCE1YC6y/side-away-more/full_shelf_visual_readback.json`（`8f686710faef79ecf0aea3ed3a5dd361d22d4c7fad024a6ab74f3f7d0f66a29f`）。
- 96 先单独唤醒前瓶，在第 439 条回读三瓶已重新休眠；第二阶段实际又唤醒全部，之后第 442 条停机。这不是保持前瓶持续活跃的分阶段对照。29 只唤醒前瓶再等 48 条，通过原保护和连续四次 RGB-D，邻物最大位移约 0.807 mm，但起始位姿的 +1 mm 深度假设已与后瓶相交，所以 0 条进爪。报告 `runs_96/yogurt_staged_wake96.9toHKRZD/staged/full_shelf_visual_readback.json`（`4dd72eb1bc4525abfdf623741c1de5c535a5c224bb2b14b3dda143489f3f8fa6`）、`yogurt_front_quiet29.q7B6Kpzz/side-away-more/full_shelf_visual_readback.json`（`b6c9e7d2597143c1ac45d16df1178f07f81fc1df37739951bc5fea7f511264c9`）。
- 双机独立同帧审计一致：实际凸包间隙单瓶唤醒后 1.910→0.776 mm，前瓶 RGB-D 前后系统偏差保持约 −0.366 mm，后瓶轴线变化约 1.30°。先前 9 个不确定性假设全分离，之后 +1 mm 深度三行都重叠；用审计真值姿态替换前瓶姿态，仍是同三行失败。20 mm 接触生成偏移、0 mm 静态偏移均未改变。三路固定 RGB-D 对后瓶都缺足量深度，不能把真值填进视觉计划，也不能靠改前瓶拟合误差让原 ±1 mm 检查通过。报告 `yogurt_lane_gap29.9MrzBMho/side-away-more/full_shelf_visual_readback.json`（`e58d13a544399942c0299a97f4a36040d1faf3cfe803f9cf9e34748ab3e565e1`）、`runs_96/yogurt_lane_gap96.PVU2mieC/l_1.0/full_shelf_visual_readback.json`（`e5f4f3cfec71c2467848e7a09514b670c387877d76603f35328dc58273b04709`）。两次都没有下发臂动作。

- 96 保持示教初始臂，按未附着目标的头部扫掠约束完成 ±0.34 rad 两个相机方位及返程，共 248 条云台控制指令，机械臂最大漂移约 5.25 µrad，前瓶位移和转角读数均为 0，未下发臂或推瓶命令。单路后瓶裁剪只有 13–42 点，均不能独立拟合。两次补拍三相机按 1 mm 空间单元去重后合计 133 点，传统几何拟合残差 0.664 mm、轴向覆盖约 125.5 mm；两组分别拟合的前后原点相差约 0.091 mm，但合并估计相对同帧仿真后瓶真值仍偏向过道约 0.890 mm，大于已测 0.776 mm 真间隙。拟合仅用于诊断，尚不能据此放行。报告 `runs_96/yogurt_rear_head96.0ZDmYLfF/l_1.0/full_shelf_visual_readback.json`（`3b073806ff26d6a44cc8316f61a044666e74f568d380d0fc0fc5a3172503c309`）、`runs_96/yogurt_rear_fused96.9skczwZW/fusion.json`（`3d0e0db8c72416e11f56a7291ea12ab2652810d6141e631236fe534aeacfd95b`）。下一步用标定层板高度约束后瓶底部，在不同已知倾角和偏移下审计多视角的绝对误差，再决定改观测还是改路径；不以组间一致性代替绝对净空。两机本轮都已退出；本地 86 项、29 远端 21 项回归通过。

### 酸奶瓶：双机复核后瓶纵向定位

- 29 在相同满架工位对单瓶唤醒前后各做一次双方位头部扫拍，前瓶均无位移或转动读数，机械臂最大漂移 5.73 µrad，未下发臂动作。两次扫拍内后瓶同步读回原点不变。原物理净空仍为 1.910 mm 和 0.776 mm。采集报告 `yogurt_deck_rear_views29.Ni4KWVNU/side-away-more/full_shelf_visual_readback.json`（`b3b69873b5be794288ecad0a458f5b8c12b3503f46abd6d0951149d9044f2e1e`）。
- 后瓶定位仅用 RGB-D、目录轴对称外形和经过哈希验证的层板高度；用外形最低点约束支撑但允许瓶身倾斜，保留原深度可见覆盖和自由空间拒绝条件。实测真值仅离线对照。29 启用层板但不修深度时，前后两组纵向误差约 −0.595/−0.734 mm。对已确认的仿真整数毫米截断做半格修正后，误差为 +0.121/+0.031 mm，轴误差 0.162°/0.139°。96 独立重算停稳后的旧归档，相对扫拍前记录为 +0.032 mm 和 0.138°；29 的对照是同步帧。修正仅进入离线工具，不进入控制或真实相机。
- 29 离线把目标模型的每个高度截面投影到货列深度轴，修正后的最大纵向轮廓误差在停稳前后分别为 0.121/0.031 mm；这是后瓶轴对称目录轮廓的审计，不是前后瓶碰撞网格净空。后续要用双方实测姿态和保守误差重新检查进爪、低位试推，以及每个侵入货架的连杆；不得用两帧输出收紧原 ±1 mm 运行门槛。通过后先实跑 0.25 mm 首段，再验收回位、撤手后站稳及重新抓取；瓶类首版未完成，暂不扩展到其他物体。
- 报告：29 `yogurt_rear_deckfit29.kVsoo070/fusion_{before,after}.json`（`d812d4978742d2e6e456e2ce7034c75217776006ceb6fa90943957112ee8c56d`、`448cb9faab89169bc148e22428d8a5c8f7f129732d448d50de29efd89f7fba9e`），`yogurt_rear_depth_midpoint29.9EukK57x/fusion_{before,after}.json`（`c48036249b4cae16797a7a008d6bf9dc4e751f656c67b8bea8956d06a8fe64be`、`fe151376d746985903caced0eb0164b6c23a30d3b833df34e81c40c60f945ba9`），`yogurt_rear_support_error29.jlGImVpr/envelope.json`（`2691e94dc678d95c6ef87a9c551a19ec1777db32ff96745436e107592ab94dc1`）；96 `runs_96/yogurt_rear_deckfit96.q6pgLQKc/fusion.json`（`ea682d909e94882b32b8e084acf189e1c268b851d8f2e1b2ac434856a995b6c5`），`runs_96/yogurt_rear_depth_midpoint96.Ca7M9wiv/fusion.json`（`1573218cb8f702ab83b81ea63ca63ac2ee3ec465ba6fb9d9dd601ff7efe58537`）。本地 90 项，29 采集 21 项、修正 15 项定向测试通过，双机本轮任务均已退出。

### 酸奶瓶：前后瓶同帧碰撞余量与备选扰动

- 两台都从同一满架、同一示教工位重做观测。分别以同帧 RGB-D（仿真半格修正）、层板与已发布货列朝向定位两只瓶，再用各自原碰撞网格计算净空。仅读取局部网格和偏置，不将真值位姿用于拟合；同帧真值碰撞结果另存审计。前瓶名义扶正起点及两个 0.25 mm 位移端点各做 1、9、81 个组合，分别对应无偏移、前瓶 ±1 mm、双瓶独立横纵 ±1 mm。该实验固定名义偏航、没有扫掠整个机械臂，不是执行放行凭证。
- 29 停稳前：名义净空 1.988 mm、前瓶单独扰动 0/9 重叠、双瓶独立扰动 3/81 重叠。继续向内小斜推的端点为 7/81；朝过道 0.25 mm 的端点为 0/81、最小净空约 0.242 mm，但起点和真实接近仍未通过，不能直接执行。停稳后：两主机名义净空约 0.948 mm，同帧碰撞体测值约 0.776 mm。两主机原位和向内试推端点均有 3/9 和 27/81 重叠。朝过道试推端点在 29 为 27/81、96 为 25/81，均不安全。没有修改夹爪、碰撞保护和 ±1 mm 位置余量，没有下发进爪或推瓶动作。
- 29 另对照同工位、同货架的 `side-outward` 0.75 倍低位轻碰：五次观察只有腕相机足够，两个头相机没有独立可信深度，停在目标确认；96 的 0.50 倍同方向对照有三视角一致，横向 +1.575 mm、朝过道 0.942 mm，未达到现有 2.5 mm 横移门槛。两例均不算恢复成功。优先在 29 从已校验的原货位找头部可见面，联合腕部补拍并独立核对位置，而不是把近邻拥挤原案例的允许误差缩小。仅当新候选同时通过双瓶净空、每个入架连杆与整段碰撞检查，才能进入新物理动作。
- 回执：29 `yogurt_paired_collision29.eCYBNnwH/side-away-more/full_shelf_visual_readback.json`（`0ec20a6ee64b410cbf05d10cb1ada4fb53c1114db06d112c09a307683a8a00b9`）与 `yogurt_outward_lane29.Esmq1D1R/side-outward/full_shelf_visual_readback.json`（`f221509369b0b3dbec9809de05aeb0abc9bcd74608cd7eb2d21b2823369953ac`）；96 `runs_96/yogurt_paired_collision96.93Hi4S0W/l_1.0/full_shelf_visual_readback.json`（`b674d48a3550ae067227a11f3672f71f3ba1e512f3815f12965eb9b6b36ab20a`）与 `runs_96/yogurt_outward_lane96.akmdiMn4/l_1.0/full_shelf_visual_readback.json`（`2bcc82a2bbae7b0f76f2b5337b9d76067e404707b7938c54a2312933de94bcb2`）。本地 92 项、29 远端 21 项定向测试通过；四个实验都退出。

### 酸奶瓶：主动补拍通过，分离横向与进深纠偏

- 对此前固定相机拒绝的 `side-outward` 0.75 倍扰动，29 用腕部候选做头部路径预检，按 ±0.34 rad、俯仰 0.24 rad 的两组视角补拍；96 独立用 ±0.38 rad、俯仰 0.10 rad。两台头部各走 248/258 条控制且回到起点，臂命令为 0，目标读数没有移动。纯头部去重深度点 252/279，独立的固定腕部有 74 点。头腕位姿差约 0.773/0.721 mm，轴差 0.411/0.384°，相对原位横向 +2.717/+2.689 mm、朝过道 1.683/1.689 mm。使用货列、RGB-D 和层板几何，不用目标真值输入估计。
- 两台起点双瓶独立 ±1 mm 均为 0/81 重叠，实测碰撞体之间间隙 2.326 mm。缩到原 1.5 mm 可测试深度行程后，完整直线回推两台均在第 22 个零基检查点碰同列第二瓶；先横后纵均通过 33/35 个检查点，后两个纵向检查点未获通过。通过的检查点最小重心投影余量仍约 11.5 mm，失效原因是邻瓶，不是承托。后续只筛横向首段，不下发被拒的纵向回推。
- 29 报告 `yogurt_front_head29.O3asiMWi/side-outward/full_shelf_visual_readback.json`（`7ec908ff6506073c501169f3683c1ac6c978b79143177a1818dca115f5ec1e4b`）与 `yogurt_front_first_touch29.dx0CuxNI/side-outward/full_shelf_visual_readback.json`（`f503632dd36e797bb797113fd1b7964a072573bd183f47dc3797cacdfb356d42`）；96 `runs_96/yogurt_front_head96.b4h3aVxZ/l_1.0/full_shelf_visual_readback.json`（`c4b692b598f2f921a676c652e6ce75b6ce8b2c83b63ca96effd4ee6502322e3b`）与 `runs_96/yogurt_front_first_touch96.n1s00iVm/l_1.0/full_shelf_visual_readback.json`（`0a838aa34eba1d83245134ab82324d210b2fa8f2850afc9d69bd633f51dc1880`）。
- 横向纠偏分支在两台独立观测下都找到右指、偏航 12° / 滚转 8° 的接近与浅触；前瓶九组位置假设的首触为第 41–56 个采样，逐连杆货列约束通过。首个 0.25 mm 横推仍拒绝：完成 69 个随动检查后，偏移 `[-1,+1]` mm、目标不动的一个接触法向与允许方向的夹角余弦仅约 0.53，低于原 0.70 门槛；0.5 mm 方案也拒绝。后瓶不重叠不等于指垫可推。无臂指令。29 `yogurt_front_lateral_touch29.3qo1JYSA/side-outward/full_shelf_visual_readback.json`（`5d576f5d5d5c1406da8ae4ed346b5e82bc68b766751f705dd7da00747a41a310`）；96 `runs_96/yogurt_front_lateral_touch96.54Xg8p3L/l_1.0/full_shelf_visual_readback.json`（`c3200369647ffc9913a0968f83e2b568cc293709c188753372debe0ebd1ca4db`）。
- 96 改为保留首触但继续筛首段，第四个首触合格组合通过：右指、距底部 22% 高、腕偏航 +12°、滚转 +4°、接近方位从纯横方向偏 +12°、第二个逆解分支（编号 1）。接近/首触的入架连杆检查 747 帧；名义与八个 ±1 mm 偏移首触在第 41–57 步。纯横向 0.25 mm 首段覆盖静止、半随动和全随动共 189 个检查点，峰值指垫穿透 0.364 mm，低于原 0.650 mm 几何上限，无丢失指定指垫。首段不是斜向进深动作。报告 `runs_96/yogurt_front_checked_stroke96.SNagb49y/l_1.0/full_shelf_visual_readback.json`（`7ae61d0e86897ea72c8a42760b4d827cca0ee8aa0af5523333a476e4d48bffd3`）。本轮两边均退出，95 项本地及 29 的 21 项远端回归通过。后续只把该候选和冻结入口带回 29，用当地 RGB-D 与原逐连杆/碰撞门槛重建，先实测停在首触前再撤回；然后才做带接触保护的 0.25 mm 首段。没有实际推瓶、未完成回位或站稳。

### 酸奶瓶：29 分支移植与 96 静止唤醒对照

- 96 回执原文件通过 SFTP 保存到 `review_inputs/yogurt_stroke96_7ae61d0e.json`，读取前核对原 SHA256。29 不复用 96 动作，只复用右指候选和已检查的逆解末端作为局部初值。首次通用逆解虽有 5 个解，但距原分支最近仍差 0.197 rad，超过不变的 0.020 rad 局部限值，未发臂命令；此时 29 与 96 的前/后瓶位姿平移差仅为 0.078/0.162 mm。回执 `yogurt_guarded_lateral_entry29.Gj98SqMw/side-outward/full_shelf_visual_readback.json`（`649a3817d6d725ed02c6ed7dacb30b783e7c4367f68ff3e0f4eb530326d043f9`）。
- 96 对相同新扰动，在机械臂固定时分别唤醒三瓶和只唤醒前瓶。439/420 次保持时触发唤醒，两次均在下一条保持因目标位姿变化停止，邻瓶最大位移均约 0.790 mm；两次末态离线碰撞体都报告几何重叠。没有接触或推瓶命令。不是仅由三瓶被同时显式唤醒才发生，也不等于看到实际瓶对冲量。回执 `runs_96/yogurt_lateral_static_wake96.N0jOIk1A/l_1.0/full_shelf_visual_readback.json`（`c726c8ad5ff75e6f9fef030a5289e473450012277e60df8d1af9bff73f10fac8`）、`runs_96/yogurt_lateral_front_wake_retry96.iCvrqzqg/l_1.0/full_shelf_visual_readback.json`（`72669415d59a871b26fbbd0597fc90ddeae710962f13923e8d9cb41a64411f60`）。仅前瓶的首次启动没有传入选择参数，原日志保存在 `runs_96/yogurt_lateral_front_wake96.krC31XbK/l_1.0.log`，未进入仿真。
- 29 改为由源分支做有界局部笛卡尔微调：最大关节调整 0.106 mrad，重新筛出九组首触和 189 个首段检查，峰值几何指垫穿透 0.362 mm。半速空爪路线经过 9 × 3,225 个点及中点碰撞核查，并按入架连杆约束验证。仿真到第 416 条空爪指令时，目标位姿超出原观察窗口而停；尚未到预接触位，无推瓶、接触许可或撤回动作。停前关节最大跟踪误差 3.29 mrad（限值 5 mrad）、邻物峰值位移 0.688 mm、底盘峰值位移 0.00153 mm。报告 `yogurt_seeded_lateral_entry29.4S7SducE/side-outward/full_shelf_visual_readback.json`（`13fab6c80478f393da0d02be47d08a184face8b031131cef6d024c5db19880b9`）。两机本轮已退出；96 项本地和 29 的 22 项远端回归通过。下一轮只读出/留存保护停止时的 RGB-D 和物理子步证据，评估是否能停车后重新定位且仍满足双瓶净空；旧轨迹不得在位姿保护触发后继续。另用当前满架的第二个瓶类工位验证能否完成首个闭环，避免仅围绕贴邻的同一场景调参。

### 酸奶瓶停车取证与矿泉水第二工位

- 29 再次在第 416 条半速空爪指令触发目标位姿保护，随即冻结并保存头部、腕部、编码器和接触见证，停车后臂指令 0。离线同帧检查：最近测得左、右指到目标分别约 45.28/59.29 mm，前后瓶几何净空从初始约 2.326 mm 缩到 0.740 mm。目标原点只平移 0.028 mm，却转动 3.303°；第二瓶平移 0.014 mm、转动 2.677°，末 8 个已记录子步没有前后瓶成对冲量条目。这个回合是转角触发，不是末端碰瓶或位置漂移推瓶。停止帧 RGB-D 能重新定位前后瓶（258/113 去重深度点，原点同帧审计误差 0.064/0.250 mm），但双瓶独立 ±1 mm 的位置组合在原地已有 27/81 重叠，原横推、向过道推 0.25 mm 也没有通过，不能恢复旧轨迹。报告 `yogurt_frozen_stop29.WuIEVlW0/side-outward/full_shelf_visual_readback.json`（`96555ced0f6ece9f18bb3459fad9369cecc01f63eb7ba7888e599a33ddfb8aff`）；停车帧 `side-outward/YogurtDrinkBottle_yogurt_side_impulse_1.00/upright_empty_stop.npz`（`c545d5d8bc4416fff8bcc1fcf92cc49709e267f14a94eadd354adeb34b67e1e6`）。
- 96 保留同一满架，使用第 2 层第 6 列矿泉水的原示教工位。原肩部侧扰动使瓶侧倒约 89.81°，RGB-D 选定 269 个点，离线标注纯度 100%，但触及邻列汤力水罐而拒绝。原报告 `runs_96/water_shelf_observation96.VhAOuDhj/l_1.0/full_shelf_visual_readback.json`（`c4ab1e81e5b3f665d2515fa87c43beec5fa1edbed74e68e191b9c4053ef098c9`）。三个非动作对照保存在 `runs_96/water_direction_retry96.XuJEB2vJ`：朝过道肩部轻碰导致落架，侧向 0.5 倍只造成约 1.10 mm 横移、3.31–3.34° 倾斜，另一档侧外向肩碰侧倒但不能唯一定位。第一轮相反方向参数因原 CLI 只允许匹配的干跑对照被拒，记录保留在 `runs_96/water_direction_controls96.IplQTxe1/opposite.log`，未进仿真。
- 矿泉水改用 0.75 倍低位侧碰，停稳后传统 RGB-D 横移约 +3.693 mm、朝过道约 2.340 mm。最大可用视角倾角 3.006°，保留旧 3° 平推开始门槛而不执行。独立小角度滚动分支用该姿态生成了 16 个扶转位姿和横向回位，在 61 个检查点中的第 0 个即在一个 ±1 mm 假设下不满足 98% 底部承托或 8 mm 重心投影余量的联合门槛。没有实际扶转；需要优先筛双指抓稳再扶，而不是用原地单指平推跨过这个保护。报告 `runs_96/water_postsettle_geometry96.HdlQ0dM5/side_out/full_shelf_visual_readback.json`（`9053a4a2d05bc74563fc4d5bdf5186daf08f39a554611af15fdb10c7b0dcbe42`）、`runs_96/water_shallow_righting96.NvPn5xH4/side_out/full_shelf_visual_readback.json`（`9acdf8de50ad65ad384f5f583c85d83c3545c5d651287a2df6f5bf19a2c0d1f5`）。两机试验已退出；本地 98 项、29 远端 22 项回归通过。瓶类初版和其他物体扩展仍未验收。

### 矿泉水：双指进爪与低抬升扶正筛查

- 第 2 层第 6 列保留原满架和示教工位。仍用低位侧碰后停稳的 3.69 mm 横向偏移案例，传统三路 RGB-D 读取位姿，在前排裁剪内保留与瓶形吻合的 218 个深度点；不使用真实物体位姿为抓取输入。定位误差评估使用名义、沿夹爪轴 ±1 mm、货架平面其余八种 ±1 mm 偏移，共 11 组；同一空爪进路以及双指几何闭合都必须检查全部组合。虚拟带物阶段尚是以名义夹持起点计算。
- 96 的大斜角/深插 36 个候选均未通过固定工位 IK，保持该结果，不通过调整工位来过关。`runs_96/water_bilateral_oblique96.zk7N1vQx/side_out/full_shelf_visual_readback.json`（`1abeb7a99560b8ca17a6c875501f9d5ecd7a1607d02eaea1ce94f81551f2eb53`）。小偏航、多插入深度的 36 个候选里，4 个完整通过 11 组空爪和闭合；名义抬升 28 mm 通过，均在下一段扶正/归位首次未解 IK 而停，没有执行。`runs_96/water_bilateral_front_depth96.uPOtYYrP/side_out/full_shelf_visual_readback.json`（`271e5577f5700af1dc719b821bb717eb443c7dc4b3c9e227f3dda6158659a468`）。
- 29 正面瓶身策略在 36 个候选里有 8 个通过双指闭合，其中 6 个也通过全部 11 组空爪进路，2 个因腕到手掌段越出货列被拒。无候选通过完整旧带物轨迹，不把夹持几何当实际抓稳。报告 `water_bilateral_body29.181yas75/side-outward/full_shelf_visual_readback.json`（`0c7199c67bf67d0aca0f6704eb42bcda238a061805f83c54bbab3d1d5de74690`）。按扰动回执反算矿泉水仿真质量约 0.547 kg、重力约 5.36 N；若每指法向仅按 1.5 N 预算且无托底/形状承重，要完全离板所需最低有效摩擦系数约 1.79，未用几何检查假定能承重。实际握力及是否打滑仍要独立验证。
- 双机的 9 mm 抬升原地扶正对照复现了后瓶碰撞，而非单纯数值逆解不收敛。96 的四个候选和 29 的五个已规划抬升候选均在 `reposition_and_right` 报出同列第二瓶碰撞，不调用局部逆解绕过该碰撞。回执 `runs_96/water_local_hover96.adww3y4u/side_out/full_shelf_visual_readback.json`（`624e2355aaa0a9f81d838ce36c7ac9ffa1309bfe20846dba81d572e3952304a2`）、`water_body_local_hover29.oM2RBinY/side-outward/full_shelf_visual_readback.json`（`ab88f478ec49e82c417ddbba9865a19bfdafd38649ed56e13a36c1828117b847`）。
- 96 将路径改为抬 9 mm、向过道退 8 mm、定点扶直、横向回列、保持直立向里、到放置预备位。最后位置比原货位中心朝过道约 5.340 mm，较深的两档（额外朝过道 0 / 1.5 mm）在直立返回途中仍碰第二瓶，保留失败；额外 3 mm 的方案通过 30 个载荷点与中点。候选瓶身轴向偏移 +20 mm、正向进爪、插入半径比例 0.74；131 条空爪路径通过 11 组位置估计，六段名义带物各 3 个关节路点、各 7 次入架连杆检查通过，不用局部逆解放行。报告 `runs_96/water_retreat_righting96.bZoDI8cQ/side_out/full_shelf_visual_readback.json`（`2e83ca8c2eb2e1aaa974a8bd453be08d48f8b79dd944a508c6866140bbcf74ea`）。尚未测实际夹稳、落位、松爪、撤手或站稳。
- 29 独立复现同一路线与夹持候选，通过到放置预备位；把原候选静态下放约 4 mm 后，首个失败的偏移假设对后瓶报约 0.668 mm 重叠，不能执行松爪。报告 `water_retreat_righting29.ZYHQmhjj/side-outward/full_shelf_visual_readback.json`（`f5a0c69880ac03c75ad7b3ecd0c85e2b4dccf7cd68593ed6385fb4749f3b8760`）。
- 96 在对应工位原场景中检查落点时，原货位中心 **横向 +1.5 mm、朝过道 6.0 mm** 的候选通过：0.25–4.0 mm 离板高度的 16 档 × 九种 ±1 mm 位置误差共 144 个载荷几何检查均未碰撞；在层板上九组检查最低承托面积 99.049%、最小重心投影余量 23.17 mm。前五个点均拒绝，保留失败。报告 `runs_96/water_landing_grid96.9jzNnSaM/side_out/full_shelf_visual_readback.json`（`3126eda63becc0da71a05f94befe6f99a264de45ad16d28e1730f3c9477f0f0d`）。这是新的几何落点，不是已验证可用的松爪结果。下一步将该落点用于同一只瓶的有臂下放、开爪、撤离路径，再在 29 依次验证空爪、受力夹持与实测站稳，不把旧预备位的轨迹接到新落点。两台本轮都结束；本地 112 项、29 远端 22 项通过。

## MineralWater：双机连续接近与原地闭爪

- 满架 108 件，工位 [2,6,1]，side-outward、.75、低位碰撞。初始扰动后实测三视角倾角 2.88–3.01 度，底部位移约 4.4 mm，只适用于轻微倾斜。接近时维持前瓶物理唤醒，不覆写位姿速度。逐步检查各关节连杆指令和实测。
- 首轮 29 water_joint29.TI7VQzAn (b3d6b68efe01c0e2aaedaff283528b6b17a6b9b597017230b09c03a0750de506)，96 water_joint96.jFjfLbxp (9ea1fd4aac34ae5a2dcdf4458d4bfccbbcf1cdfce3820ed22c6ce1d3afa0ae6e)。两台都在末端高度判别停止。同一帧对照：原相机顺序产生 61 个右头匹配点，存档顺序 64 个；单独切换深度精度未复现。统一 head/right_head/wrist 排序，保留 64 点及 30 分差门槛。
- 29 water_order29.p8xOv3G1/side-outward/full_shelf_visual_readback.json SHA256 4c7e1ca450fe84e1b4c9e52dcfb718ec1a5e8b40bb98f91ccb02204faed3e8be；96 water_order96.kU2J27JN/side_out/full_shelf_visual_readback.json SHA256 887274bd324f61973cb8ecb7351b22f57cfcc1fd62873b9a17d0121bd244aa61。两机各 532 步张爪接近，251/366 检查通过，末端复核通过。右头高度对照分差 55.6。0、+1、-1 mm 三组虚拟双指接触均通过。闭爪另需 --water-clamp-proof 指向对应本机记录，并在新回合复核指垫差不超过 0.15 mm。最初互斥参数错误已修正。

- 原地试夹：29 water_grip29.jpQjtKuF/side-outward/full_shelf_visual_readback.json SHA256 c5d47084ae5d1c8f6f2bacc205324f4280c11922c57096d1f3f160a454038f63；96 water_grip96.po1hBrzG/side_out/full_shelf_visual_readback.json SHA256 bf7aaf374dd175d6b569264fe5c02ea7970182869dcc6035e9955e2a601910bb。532+111 步，锁定保持 14 步，末 8 步 held 均真；末帧左右 0.660/0.644 N，邻品最大位移 0.0106 mm。仅原地，未抬升。闭爪后右头 63/63；两机存档用静止参考投影表面，实测深度差 <=1.5 mm 且颜色距离 <=25，320→322 条参考射线，右头 64/64、分差 55.6。新增 water_hold_audit 待在线核实，不授权运动。下步按真实夹持关节重验离板扫掠及负载，先做短抬离，再验回正落座、松爪和退出。

### MineralWater：原位试抬和分级加载

- 仅仿真，低位侧向碰撞后约 3 度，检验载荷，非大于 8 度的完整扶正任务。原夹持试抬 29 water_lift29.O8wyZCdP 在第 27 步左指读数降到 0.339 N，相对滑动 2.956 mm，未离板。29 water_cap5_29.CWR5STLX 第 53 步滑移 3.024 mm，升高仅 0.178 mm。96 water_cap15_96.XzNXdY8G 第 27 步预紧触发旧单点冲量限值，未试抬。
- 已验证的水瓶试抬入口 --water-lift-proof 默认每指上限 50 N，--water-target-n 可选 12 或 38 N，默认 38。仅双指连续确认后允许增量预紧。50 N 档按同一目标与指垫接触对区分持续载荷和冲量增量，首次和重新接触仍从 0 计算，增量上限 0.045 N·s，同时检查单点冲量乘仿真频率和每指合力。旧对照分支保留。记录按实际接触力、相对滑移和离架位移判定，禁止把预紧目标当成实测力。
- 96 water_tilt96.netLiSin 两例高位撞击后倾倒约 90 度，邻列首罐在扰动期间已移位 606/692 mm。water_mid96.ZU26bhM6 另三例静态三视角重拟合 5.015/5.039/3.833 度，均未进入完整倒瓶验收。

- 29 water_cap50_29.IIMA4gpy/side-outward/full_shelf_visual_readback.json SHA256 0e1dd459f245f4d0d8f943c38472bc0767a22b2ade88a1363ca0429d4d0412f9，单指上限 50 N，目标 12 N，预紧末左右 12.274/12.104 N，实抬 73 指令，连续 209 子步离板，末 8 步持物均真。末帧升高 4.415 mm，掌内滑动 0.193 mm，未达 6 mm 验收。下步查指令和实际 FK 差，保留 12 N 档及验收门槛。
- 96 water_cap50_96.qE7GjQGw/side_out/full_shelf_visual_readback.json SHA256 12367a22d5979870b02dee1691a97873af1c28dc7543da6c3a460dddd8e1162c，单指上限 50 N，目标 38 N，预紧第 214 步实测 31.070/30.451 N，左指偏移 1.504 mm 触发 1.5 mm 保护，未试抬。两机结束，137 项本地测试通过。

### MineralWater：带载补偿后试抬通过

- 均为 50 N 单指上限，12 N 预紧，保持低位侧扰动原案例。先执行 73 步，按实测 7 关节距目标残差做一次补偿，32 步插值 + 12 步保持。检查实测与驱动路径的关节、货列和携物扫掠。两台均 trial_lift_verified，末 8 步双指持物，连续 429 物理子步离板，最大邻物位移约 0.0106 mm。
- 29 water_trim_29.h2TjaMp9/side-outward/full_shelf_visual_readback.json SHA256 3430e94f94763b5cdc4ebe7f1733c380d7b13738d7c4dadae2111f180cde9c8e，--water-trim-gain .9，升高 8.521 mm，滑移 0.195 mm，最大关节残差 0.000376 rad。96 water_trim_96.727KqB98/side_out/full_shelf_visual_readback.json SHA256 c318212efa9214f698bf237d6f187467a406ebc2c9001373dbac3014d9682765，增益 .6，升高 7.152 mm，滑移 0.194 mm，残差 0.001505 rad。均已退出。
- loaded_withdrawal_preview 在两份末帧计算 60 步首段后撤，最大首步 0.000466 rad、速度 0.009312 rad/s、加速度 0.184684 rad/s²。仅离线速率检查。下一步按本机 SHA 复现试抬，通过带物全段及中点碰撞、关节空间、视觉复查后才执行。此轮没有实施退架、扶正、放回和松爪，约 3 度案例仅用于承载检查，不计入大于 8 度的正式验收。

## 倒瓶承重：单指上限 50 N

- 本轮仿真双指夹稳后，单指接触力保护上限 50 N，预紧目标 12 N。保留首次接触冲量、夹爪位移、滑移和全臂碰撞保护。141 项测试通过。
- 96 酸奶瓶倾角 89.908°，预紧左/右 12.465/12.045 N。短抬 7.807 mm，报告 runs_96/yogurt_load96.8mAxTGul/side/full_shelf_visual_readback.json，SHA256 e2393baf3af5ac2e0c56fc82eea3adf4a23512c83caf025d521d8ee311f101ff。
- 96 六路点抬升 26.464 mm，连续 565 个物理子步离板，掌内滑移 1.428 mm，角度变化 1.620°，邻物最大移动 0.820 mm。腕部 RGB-D 抬后复核 409 个匹配点，分差 47.85。报告 runs_96/yogurt_full96.iSIYSnVM/side/full_shelf_visual_readback.json，SHA256 ad455b01f309493a8e7cbe3c09735c7bd33e57cac66282c7a5a585a0328047fb。下一步先验证携瓶后撤，再转正、回位和释放。

- 29 矿泉水瓶承重对照：72 条指令后撤 7.977 mm，water_withdraw_verified。报告 water_withdraw_29.4hmOqSqV/side-outward/full_shelf_visual_readback.json，SHA256 6c013c5a1582f84deb196daba6cfb4d82959d2170473849c9290a9acde0a6a90。该对照不计倒瓶扶正。

## 酸奶瓶退架复验

- 29 短抬和六路点抬升分别实测 7.807、26.464 mm。报告位于 audits/recovery_v02 下 yogurt_load29.lVWmMP9b 和 yogurt_full29.zknzgfwz 的 side-outward/full_shelf_visual_readback.json。SHA256 分别为 d3edfcd307f24fbf9c69c089aaed89a2377b33c9f9fe996a67198d74fdba5b54 和 448da7b5697f92a4eb19ae532547e36b31d5d0c7b9e6f703487f154d49fb83a2。29 退架需绑定本机两份记录。
- 96 runs_96/yogurt_exit96.ducFlpX4/side/full_shelf_visual_readback.json（62ee4ae39564dd35e02f45374e496f882a8e57015b21073f9fca14071f6e6c0f）通过全部八段退架，696 条控制命令。腕部推算相对抬升末点位移 [-49.80,-63.49,+44.84] mm，各段腕部复核分差至少 51.85，估计终点中心误差 2.29 mm。退架指力峰值 12.928 N，掌内最大滑动 1.440 mm，最终累计抬高 71.33 mm，连续离板 4045 子步。143 项回归通过。下一步在连续仿真中检查 right_in_aisle 31 个路点，转正后再验证回位、释放、稳定与退出。未达到扶正验收。

## 酸奶瓶过道转正

- 29 yogurt_exit29.erNtKx8o/side-outward/full_shelf_visual_readback.json（5dbf0cb4fbcdf4dbcebc367f8ca34a36685b62b259046e09e7288d5345a9b2a7）八段实物仿真退架复验通过。96 runs_96/yogurt_turn96.iKLKrS7b/side/full_shelf_visual_readback.json（d373615fcbeb6f6feca1c002bf97fc866367fce433d241bd263f65e2596e46d4）连续转正 31 路点、632 条命令，yogurt_held_upright；腕部验证分差 40.4，视觉估计倾角 0.229°、仿真末态独立核验 1.501°，转正峰值 12.923 N，最大掌内滑移 1.407 mm，邻物最大位移 0.820 mm。
- 29 已绑定退架凭据，下一次 --yogurt-righting-proof 用上面 29 的退架报告。新加 return_preview 仅推算当前视觉姿态经 169 路点的回位倾角、悬停误差及碰撞，不会执行回位；96 本次运行在添加预检之前。145 项测试通过。尚需验证 29 转正、实际回架、支撑转移、松爪后站稳和安全抽手。转正后的 rise_m 引用物体原点，不能用作中心高度。

## 回架接触与净空修正

- 29 yogurt_turn29.UFqcUob2/side-outward/full_shelf_visual_readback.json（ccf19c02807a63d014afcc670d7176cdaa5da1df141c8eb2a7b6c9e25b48c171）：连续转正实测 1.501°。169 路点回位预检终点倾角 0.235°，过道中间峰值却有 83.566°，后续应用姿态约束优化 140 点关节桥接，不能声称始终保持竖直。
- 96 runs_96/yogurt_return96.cGy2vRse/side/full_shelf_visual_readback.json（6881add91d53dbd7b8aa32b6d334ed5cd93e00c62417204c6c355a4a302e6871）：原始路径过道末端检查通过；回位 980 条命令后下一步触发同列后瓶 0:3:11:1 接触保护，未松爪。邻物最大已记录位移 0.942 mm，末条完整指令滑移 1.139 mm。
- 待测：96 用新的独立目录和原 --yogurt-return-proof，return_to_slot 默认末段向外 8 mm（总计相对名义位 10 mm），保持朝向、重新检验驱动与实测两条扫掠，未实跑。release_envelope 只实现联动驱动卸载与开度包络计算，未接入物理控制。149 测试通过。须按新落点复核支撑、开爪与退手。29 的 return-proof 还需绑定上面的本机 SHA。

## 回架外移 8 mm 与竖直桥接

- 96 runs_96/yogurt_shift96.uCCrBKmM/side/full_shelf_visual_readback.json（665c3e9ac46dac92de46b00807d1ce826a34c81e54d5e248bae2919444aae252）：旧桥接+外移 8 mm，1038 条回位指令完成，后瓶接触保护未再触发。腕部终点 391 匹配，和低 6 mm 假设分差仅 10.8（要求 30），头部两视角仅 8/7 匹配。握持滑移 1.112 mm，末态物理审计倾角约 1.57°。不下放、不松爪。离线轴向 ±4 mm 扫描没有同时满足三个视角时刻的修正，优先改善近架遮挡下观测。新位置 CAD 支撑投影 0° 余量 17.17 mm，24 个方位 3° 最差 8.52 mm，5° 最差 -2.56 mm。未放松落地检查。
- 29 yogurt_bridge29.oYm53v8W/side-outward/full_shelf_visual_readback.json（7b2ae9dff2563013af867b3a773b0bc8c407591c576ffbb52ae2aa47d2b404c3）：140 点竖直过道桥接几何倾角峰值 0.226°、瓶身前沿最小余量 3.47 mm，但 measured 扫掠 250 左指与 mixed_shelf 重叠约 0.4 mm，未执行回位。已在 F 盘加入双指框架 Y 代价，尚须用 --yogurt-return-proof 绑定本机转正记录并重跑独立几何检查。真实碰撞扫掠仍为硬门槛。新增 live_landing 仅在悬停验证通过后进行几何预检。163 项本地测试通过；96 独立 CPU 测试 yogurt_tests96.URiNVsa0 29 项通过（修改指框架代价之前）。

## 指尖网格、层板前沿与悬停深度

- 29 yogurt_pad29.TB1Hr07X（1280f802de3afe5bfa5e2feee7fa3f0b297bef157b70dce7fe1e4d848eebf160）仍在扫掠 257 左指碰架。新增 --bridge-snapshot-only，绑定 29 转正实测关节、预紧开度和腕部轴线，在当前场景仅计算，不执行。用 FCL 双指最靠架顶点而非指坐标原点后，yogurt_point29.en3jIxef 采样 266 瓶体触前沿 [1.0601,-.26447,1.36390]。低于安全高度时增加朝过道净空后 yogurt_lip29.H5orRi7a/side-outward/full_shelf_visual_readback.json（5b36662e222642797a72d482c466903766091d9703fab32bbe21bccbaf7d9ce6）通过快照规划、双路径扫掠与速率检查，过道最大预计倾角 .2353°。仅快照验证；下一步去掉 --bridge-snapshot-only，先按 29 真实持物重新执行几何预检，再绑定成功记录允许运动。
- 96 runs_96/yogurt_exact96.wbwnCcvR/side/full_shelf_visual_readback.json（4efc8461a528e6bf1417e61becf736de034cc13c5c11eade46f17ae8f46a4b64）：旧转向路线，1038 条回架指令，逐像素圆台射线深度与 ±6 mm 候选比对通过，悬停匹配 439/440、分差 38.5。三个时刻 18 个错位负例全部拒绝。下放几何预检起始高度小于 2 mm，未下放、未松爪。原腕部投影倾角 .324°，实际夹爪开度 .02740638/.02797977 m。离线 refine_held_profile 对同路径先前存帧做交错像素拟合，悬停估计 1.556°，两组位置差 .053 mm、角度差 .046°，尚未接入控制；有深度量化偏差，不可直接按估计贴层板。下一步提前停止末段下降约 3–4 mm，并在悬停时结合视觉偏角校平、重算下放与退出。165 项本地测试通过。

## 双机持瓶回架与悬停校平

- 仿真承重期每指独立上限 50 N，本例预紧目标 12 N，两机预紧末帧左 12.465 N、右 12.045 N。均完成 1032 条回架指令，邻物峰值位移 0.9731 mm。新增 100/200/500 Hz 稳态边界测试，50 N 允许、50.01 N 拒绝。本地 167 项通过（不含需 trimesh 的 test_wine_landing29）。
- 29 yogurt_live29.h7XhO0VF/side-outward/full_shelf_visual_readback.json SHA256 8637812c1c5aedf4c924ffb9388299d01690314c09fa6c1cc5154bafdd8b74a5。使用 --bridge-proof 绑定 yogurt_lip29.H5orRi7a 的几何回执，重新检查实测和驱动扫掠。回架规划最大倾角 0.234°，腕深度轮廓细化后悬停倾角 1.539°，三个候选均未通过瓶底支撑面积检查。
- 96 yogurt_level96.Y0TRPXPI/side/full_shelf_visual_readback.json SHA256 a5d5305fbace32b627459ad9dbedf9a6fb4a3aa0024227a4a97793b7962509be。旧过道路线，悬停后 78 条校平指令，腕深度拟合倾角 1.538° 降至 0.056°。三个下降方案仅几何预检，分别验证 16/16/17 段，均在 grounded release does not begin from checked bilateral contact 停止。下一步逐个核对开度、指垫网格及偏移假设，不跳过双指检查。两机都未松爪，尚无独立站立结果。

## 校平后释放的三组几何对照（96，无物理放置指令）

- --pad-snapshot 限定到上述 96 校平回执及站位摘要。yogurt_pads96.PpvGbOmc（07a87da433c6ac8f6e2c8404bb4265defb1f332aa14de17f6a6300c5c9a91605）中间落点用实测开度，中心左右重叠 0.3404/0.7911 mm。固定手指并独立扰动瓶体，-X、+X、-Y 各 1 mm 时有一指脱离。五位置各 31 档共同满足双指门槛的每指内移量 0.6 至 1.3 mm。
- yogurt_padpath96.DNU7ro1Y（b65d9443aa1a1b0cf7a7b6a8d8d8fab27b95d4514ccf223a2320b3b15fa864b2）虚拟每指内移 0.9 mm 后下降、开爪与 13 点撤手通过。预紧实测总指距只缩约 0.29 mm，不将虚拟开度作为物理结果。
- yogurt_follow96.hXqFd4xj（cfef94450c0eb464882e47b1fb79aca4de0d7207380996b777760fa3f9b971fe）用 FK 推算两指平移轴 ±(0.90632,0.42259,0.000044)，将同一位置偏移投影至两指，保持总开度，五位置各五个落稳姿态全部通过开爪及撤手几何检查。仅是条件性诊断，原固定指位检查仍生效。后续须用实际接触力、实测关节和视觉残差验证是否随动，并区分独立视觉误差和真实物体移动。尚未物理释放或通过独立站立。

## 持瓶随动实测与瓶底高度复核

- 29 yogurt_padaudit29.NOQKDak7/side-outward/full_shelf_visual_readback.json SHA256 9539c296bbd96855fa642f14e55098b5e63aeee8e21e9e2328a2d612675deddd。完成九段退架转正、1032 回架指令、78 校平指令，未释放。yogurt_cross29.NwN9SGC2 离线统计 12855 个物理子步全部双指接触，力范围左 12.081–12.939 N、右 11.552–12.632 N。由 FK 测左指运动轴，比较 (qL-qR)/2 与距瓶底 53.505 mm 的轴心投影，双指中点跨度 0.6394 mm、瓶轴跨度 0.6861 mm、相对初值最大漂移 0.0579 mm，总开度跨度 0.0282 mm。真值仅审计，未覆盖 ±1 mm 独立误差。
- 96 顶点截面 9 个，瓶底 0.87 mm 处急转，旧 65 点等距剖面拟合高度偏低约 1.10 mm。新增 refine_sim_landing 限完整圆环 CAD 和仿真毫米分箱的阶段性二次确认。29 的独立图像在过道、悬停和校平后高度误差 0.020/0.038/0.050 mm，末帧轴向角误差 0.056°。29 现场轨迹仍为旧拟合，精化只在回读验证。
- 96 yogurt_cad96.ueB5R4jI SHA256 a479b5b56b1a63fa50e4a0d7326e1280a859ec35efbe43e3e4570e27956c01ad，校平图像 SHA256 3dfa85e52c9220e0c13cba4b38770528aae0dff40bea1f002bd40cce2ddd2df4，重算名义下降 5.123 mm。三个落点均在固定指位 -X 1 mm 假设下失去左指，未执行动作。下一步将实际随动和独立视觉误差分开建模；须保留全偏移扫掠、双指接触和支撑确认。169 项本地测试通过（不含 test_wine_landing29）。

## 接触条件化扫掠及首次真实下降

- 29 yogurt_cond29.20QtKsQB（3626fca49fbd571d2947dc3edcb40fc5be6e038e82574d39f602eaa9eba29dcc）和 96 yogurt_cond96.TeS9ndIY（2b1902764d69a0ce142ff576c988c50a0eaf0485606934d48a524e425330d1b3）各通过 25 个随动接触姿态和 20 个固定指位独立误差碰撞检查。固定误差支路不认证双指抓稳，只查不新增、不重新接触、不加深、完全打开及撤手无碰撞。--lower-proof 限定本机快照和真实重算，整臂及驱动/实测五位置下降扫掠，首次触板即停。
- 两台都连续完成到校平、再下降 132 条指令，0 触板、0 松爪，终态 descent_guarded_stop。29 yogurt_lower29.F4BGL8c1（0381d1ab6fc45efd598641f87e7656a07abab76307beb6b772a3d8ee7413d0aa），96 yogurt_lower96.yfPqESVw（3781c5d00e7b19a34d7e15aeb069b59e89442d01e4633478b7e02f26a68dcb8b）。末帧视觉间隙 0.133/0.145 mm，仿真审计 0.099/0.102 mm。原先先选悬空 0.15 mm 的几何候选。已改 seek_support 先验证名义行程 +0.15 mm 再名义行程，最多 6 mm，实时触板即停止。96 yogurt_seek96.kWvjtsOJ（37da9f23936cbc4e43a850c4e2dc05b26a1de2fa2d8f4662789fc50808b014a5）5.273 mm 路径 45 个姿态几何通过，未物理执行。下一轮可用 ylower29 和 ylower96 对应命令新目录重跑，含新增逐子步 release_substeps.jsonl.gz 和触板后视觉检查，仍不自动松爪。171 本地测试与 4 远端落放测试通过。
- 29 recovery_v01/shelf_calibration.json 给出的酸奶瓶横向范围 ±2 mm，深度须回到原始观测。原三视角正立中心 y=-225.145/-224.905/-224.882 mm，当前约 -235.066 mm，向外约 10.16 mm。优先解决原深度回位与后瓶避碰，不能将新落点直接当作原货位验收。当前没有独立站立成功。

## 首次触板和原深度路径

- 29 yogurt_support29.c9Iyxuav/side-outward/full_shelf_visual_readback.json SHA256 e14028efb9453b4a6f43196d74a1c6deadf19955d4c3b61515341a61281575e4，release_substeps.jsonl.gz 校验摘要 90658675e5fd86bddfc87d17b153dacdf026c014a7aa8229068a99fe1a6c3649。16375 个连续子步，无非目标臂碰或新增商品接触，邻物最大位移 0.9731 mm。下降 130 指令，16311 首次触板，16350 无有效冲量，16351 恢复，39+间断+24 子步不合并，仍夹持，未开爪。末帧 RGB-D 倾角 0.0153°，底部间隙 0.0448 mm，审计 0.0012 mm。后续守护固定原指令等待 12 至 40 控制步，仍需连续 40 物理子步；172 本地测试通过，尚未实跑新版等待。
- 96 yogurt_home96.e3oXYvft：按三视角中位深度直推，在 +1 mm 假设下碰后瓶。按观测带前沿 y=-0.2251451465 m、横向中位 x=1.081521115 m，先绕瓶轴 +8° 后内移约 9.93 mm，yogurt_edge96.MmM30U8f 通过几何，yogurt_drive96.RoviKpiz/side/full_shelf_visual_readback.json SHA256 6981ab97a145151e55b62bbb500ea03ffbf1f6a13c6838a53560e13e79f6bd96 通过驱动及实测扫掠、下降和放手撤手预检。38 远端 CPU 测试通过。仅离线；尚未执行原位内移。已加 --home-proof 绑定 96 回执，保留 --lower-proof 和接触后停止，未实现物理松爪。下一步 96 用 ylivehome96 实测，29 用 ydrive29 验证其独立 --home-probe --pad-snapshot 回执。若回位终点不符，保留停止记录。两机仍无独立站立验收。

## 酸奶瓶：单指 50 N 上限与原深度回放

- 96 yogurt_drive96.RoviKpiz (6981ab97a145151e55b62bbb500ea03ffbf1f6a13c6838a53560e13e79f6bd96) 和 29 yogurt_drive29.JENwdbji (8761af9e4d17fccd182823d8bf6fe1784eba82ed7cdb57d982de2597c5841085) 分别预检了 8° 路径。预检不代替执行前按当时货架和夹持状态复查。
- 96 yogurt_livehome96.jjmfMxop/side/full_shelf_visual_readback.json (eac832b337bf920b2b61baa972634b9777997d750ee97ceb39f1c03afcac36a0)：承重上限 50 N/指，预紧目标 12 N/指，预紧末帧左 12.465 N、右 12.045 N。回到悬停扶直后，原深度路径第 76 个采样点（推进 7.149 mm）预测与同列第二瓶重叠 0.0968 mm。home_guarded_stop，未下发该段、未松爪。子步压缩包哈希匹配，15665 个连续子步无新增商品接触、无非目标手臂接触，邻物最大位移 0.9731 mm。

- 29 yogurt_release29.u0nqnKd3/side-outward/full_shelf_visual_readback.json (cb7750ea868398970eed639e750ddc20486d6ddfa82a29fa91122957958fd551)：29 项测试通过，50 N 上限和预紧实测与 96 一致。第 76 点推进 7.147 mm 预测与第二瓶重叠 0.0975 mm，原深度段 0 条执行，仍握持，未放下。15665 个连续子步核验无新增接触。下一步对比静态预检与动态现场的后瓶位姿和碰撞几何，在允许位置内重新检查落点，不增大夹持力。

### 回位阻塞：后瓶角度与平移分离

- 29 yogurt_geo29.ZwscyHy5（28ba74b3e86e676cd9e2380811f6467379ed80cf288d3ffad1fa1066b24fb988）静态第90点、96 yogurt_geomlive96.1yqgpp45（24632c101d1b9618e314e93646e3ee0769a0d4038d384629675aefa5def78df6）连续回放第76点，附着代理与 FK 位置差均小于 1e-12 m。独立 FCL 重现 96 第76点重叠 0.0968 mm；原位悬停终点重叠 2.875 mm，未执行。后瓶原点前移约 0.551 mm，瓶轴 y 分量 -0.00739 变为 -0.03687。
- 29 yogurt_rear29.53ZSbwkG/side-outward/full_shelf_visual_readback.json（720dec2c2eedfee92dd9fe21232dd425e85552587650ffeff7dadc78d0d3ff57）仅离线 --home-probe --rear-audit，rear_snapshot_audit.py 复制碰撞几何，仿真场景和控制器不接收归档后瓶姿态。原深度观测带过道侧、悬停高度，横移 ±2 mm 每 0.5 mm，偏航 ±30° 每 1°，每组 549 个前后瓶组合。静态全无重叠；仅后瓶平移 481 个无重叠；仅后瓶角度、完整动态均 0 个无重叠，最小重叠分别 2.209、2.756 mm。结果限于瓶对和该高度。
- wine_landing29.require_home_endpoint 追加实时五点碰撞否决，原扫掠不变。96 yogurt_gate96.PlR2VkoG 41 项测试通过。下一步在扰动前、扰动后和回架前追踪后瓶倾角，确认何时倾入、是否稳定，验证传统视觉判空与处理顺序；不通过放宽原深度或允许碰撞解决。未完成独立站立。

### 后排休眠与视觉诊断

- 29 yogurt_idle29.X2hJC306 原扰动，96 yogurt_idle96.kNTNknZy 不施加扰动，均只保持站位，含预热各 741 样本。后瓶在扰动后第 16 步休眠，直到 680 步不变；无扰动对照始终保持预热后的姿态。
- 96 yogurt_row96.kiAf50zF/side/full_shelf_visual_readback.json SHA256 1865fc8d2aca2a067a9f2c05b2e6adb85079df6678a62bb8009c74e5ad9d64d6。row_history_audit_only 记录第 156 条接近指令后排唤醒，第 1263 条休眠，第 2957 条回架时再次唤醒。子步 14811 至 15050 之间有 60 个后两瓶接触子步，峰值约 0.01653 N·s，无对前瓶、夹爪的接触记录。旧 release_tick 中的 new_product_contacts 只覆盖目标瓶相关接触，不能解读为全货架无接触。末段第二瓶向外倾，端点检查拒绝，未开爪。
- 29 yogurt_slice29.NBW8mjkF/visual_rear.json：对 yogurt_release29.u0nqnKd3 的 26 帧做毫米深度半格修正、层板高度敏感性和径向分段包络复算。recipe_level 估算间隙 -3.816 mm，disturbed_080 为 -0.008 mm，所有帧均未达到 1 mm。外包络无法区分静态可行例，visual_rear_audit_only 仅作诊断；不可替代实时五点及全路径检查。96 yogurt_slice96.e8ryljPU 42 项测试通过。后续应以具体 CAD 截面核查，评估先处理后排姿态的可行性，不把短时摆动当稳定净空。

### 原深度倾斜入位与前缘观察

- 96 yogurt_hd96.DyS9ZdJT 原方案侧视高清复现，报告 ff9cbf2097dd1955abe1d796f6ca97b73b377c9391adc5b5ad4f225e3044caf0，本地 Yogurt-HD-DyS9ZdJT 下已核对原速、标注两版。独立相机不接控制。
- 29 yogurt_pitch29.xn5MwYW6 离线采样 1647 组，66 组通过五种偏移下与第二瓶的下降避碰，26 组在 0.6 mm 带内支撑估计为正，均不构成落地验证。96 yogurt_faces96.ajiIWkAm 16 个底部碰撞凸包面共 2928 组，421 标称避碰，0 组通过五点扰动。不放松 0.25° 落地条件。29 yogurt_omit29.aDyQn5Hq 的末段两帧去掉任意一个视角均丢失可靠拟合。
- 96 yogurt_lipview96.BjMEaNZg/side/full_shelf_visual_readback.json SHA256 a452f2067fe0b88afc2ea5a019b33bcbb3a1cb47abd25aaf712af1e2f732954a，RECOVERY_LIP_CHECK=1。前缘等候 105 步，22 次融合深度读数，后瓶趋于静止后继续悬停，原深度预测重叠 2.794 mm，未进入原位，未松爪。新增 lip_decision 区分静止与持续占位，96 yogurt_lipreplay96.INVZmQK2 43 测试及归档观测重放通过，40–100 步 observe，105 步 occupied（仅离线判定，尚未闭环复验）。下一步需要解决后瓶本身前倾，单靠等待与改前瓶朝向不够。

### 酸奶瓶底圈：物理资产与独立平底对照

- 29 yogurt_bottom29.5e7YZVB8（8259a3ce5048900b0622cdf114af2d91b9c60ba4e8cd7657a85d808db3368115），96 yogurt_bottom96.SGRCfjRj（f242ce73f1102baa5885949c1f5b9b9c76db61b210a74989f48724bcc118c56b）。--home-probe --rear-audit --pitch-probe base 仅做被动物理对照。29 实测 108 件碰撞体，19 种共 57 件凸包最平底面仍斜 >1°，不是 57 件实际倾倒。原酸奶瓶最低点可见宽 0.56 mm，物理凸包底部单点，最近底部面倾角 1.988°。独立水平面每组 400 步，7 种初始角。原体竖放末角 1.9962°；单凸包底圈齐平后 0.0021°，7 组末角均低于 0.005°。早期 yogurt_floor29.l52aI6HW 的辅助盘半径取到中央点，不使用那次辅助盘结论。
- --flat-passive --rear-passive impact / baseline 仅在私有场景副本中修改三只酸奶瓶，49 个底圈顶点下移 0.87 mm，外径、高度不变。原 GLB 8120f578e228cc78e9d30209d4385db5d42644e2bb2e89d0bc6ecbeaa964bfbc，试验 20c93365ee061d6cc0503c6a00f024d96cf29a2d8edd78ca3512c43c857d2af0。29 yogurt_flat29.tEk8nFYv（f70e243a860df8bf6126d9b667577e9156705eccb4e6b358bcdd696fd8ada17b）同扰动后前瓶 89.872°，后排两瓶轴向读数竖直至 680 步；96 yogurt_flat96.hMN13PNg 无扰动三瓶直立。原 29 yogurt_idle29.X2hJC306 第80步前瓶 y=-223.154 mm，对照 -232.486 mm，不复用动作或旧夹持证明，需新观测、同版规划及新独立验证。未执行平底版机械臂抓取，不能与原场景成绩混算。

## MineralWater：运动和休眠对照

- 29 `water_continuous29.0ClonWii/side-outward/full_shelf_visual_readback.json` SHA256 `1907dbeb1eb4f0cb38f6806a66f9ec1aa52e1ff024d3114c94e185640e9ceaf1`：持续动力学使接近指令532/532完成，闭爪0，251、366步双头确认。末端腕视图名义795.4，上下6毫米得787.6/787.5，差7.8不足30；横向和深度明确。离线联合检查 `water_height29.yySvGyqI/witness.json` SHA256 `de730e17b4b7c9f3a8acc27545d7b84c50f95d597e66817375dd06e7c500fd4a`：固定右头首排实测点云匹配64/64，轴向跨度224.89毫米，±6毫米投影对照最低分差55.6。新增代码仅允许连续动力学开爪试验中使用该联合定位，尚需重跑验证实际末端双指接触预检；之后才可单独验收闭爪。

- 29 `water_sleep29.TReADwTP/side-outward/full_shelf_visual_readback.json` SHA256 `c1c84055845a002490584ffe83576cc5831b4be2f6bd72aaa73c592a6909e8d6`：第1指令子步5双瓶休眠，第260指令子步1299同时唤醒，第262步旋转保护。96最初在72步检查尚未休眠，改成事件触发。96 `water_sleep96.CoIl9Jo7` SHA256 `f49528063dfd44ddcce125297e8354a83087dbd32e4ca8fdd556d800efc456c6`，74、146步唤醒，首轮后约2.32度，第二轮后约2.96度。96 `water_prewake96.ED1qVaTP` SHA256 `d7356bec1f20d559076c2fb3003dd9a3093716f9df556da5fc86516ea2372337`：提前唤醒一次再定位，静止对照252步再唤醒后出现邻瓶接触门槛拒绝。预唤醒一次不够。
- 96 `runs_96/water_continuous96.P8b8CPUY/side_out/full_shelf_visual_readback.json` SHA256 `64c1b4892c8e775b1eeb3368085f4b4e9845b263e4f4250f2e2d198fb06a87df`：定位后仅在目标仍清醒时逐控制步调用wake_up，若已睡眠则拒绝；无力、速度或位姿覆写。静止532步通过；251/262/532三帧离线复算RGB-D最大平移0.02034毫米、角度0.00865度。117个本地测试通过。

- 29 `water_pair29.ohlDroqJ/side-outward/full_shelf_visual_readback.json` SHA256 `e394f209169539eba3c263171ec224cb8320b38e9ffa310a781930239f9331ab`。251步整体旋转0.0048度；260/261/262步轴偏0.3181/2.1048/3.0947度，目标-邻瓶冲量峰值均0。262步平移0.0140毫米、整体旋转3.09477度，触发旋转门槛。匹配静止唤醒现象，尚无29逐子步休眠状态证明因果。下一步在96先检验休眠后静止唤醒、等待重新稳定的视觉姿态，并在29记录接近阶段唤醒时刻与空爪净空。不要复用失效的夹持姿态或放宽3度门槛。

- 96 `runs_96/water_pair96.QFEd5SvL/side_out/full_shelf_visual_readback.json` SHA256 `81cb02a5c86a4a9bc9efe40734f6766d307611dfc33bee9f494d3ab948d73501`：静止532步，262步平移0.0014毫米，整体旋转0.0048度。
- 96 `runs_96/water_wake96.3FQuBF2a/side_out/full_shelf_visual_readback.json` SHA256 `a89bf87229bd6b31b47cf8615a6755f6763d2279bb2b5a94a3bf35832b1ab178`：第252步仅唤醒已休眠的前瓶，机械臂保持不动，253步瓶轴偏转3.5207度、平移0.0157毫米，旋转保护触发，无目标与邻品接触冲量。
- 96 `runs_96/water_settle_log96.ptPrVmie/side_out/full_shelf_visual_readback.json` SHA256 `8ec76a3d627bbf312c5a7a8ac5537226044061f1dad76b4ef579895212103109`：扰动80步后连续240步每步唤醒目标，12步间隔的视觉采样从72步开始保持一致。此前 `water_settle96.ZaPhw81e` 20份NPZ完整，汇总因numpy.bool_序列化失败，已修复。最早两机water_motion尝试因后瓶实体名尾缀错误未准入，已改为唯一货位匹配。

## MineralWater：首排多视角复核

- 29 `water_front_open29.hpZBHk94/side-outward/full_shelf_visual_readback.json` SHA256 `5294c276612f6791e8f88809c584c01ca7637cfefa7ac99178a6e59a4065d47e`。首次通过视觉复核，2倍插值第55条指令关节2误差0.025647 rad超0.025，未闭爪。4倍插值 `water_quarter29.ng5OH9lc/side-outward/full_shelf_visual_readback.json` SHA256 `bb28f1875b7dbe50ed79ca8a81734f012b14dacfe111ec95322ec81de6863ad5`。251步两头部相机88/88、41/41可见匹配，右头遮挡68点；262步目标位姿保护触发，未闭爪，指尖峰值冲量0，邻品最大位移0.921毫米。旧记录不能区分3毫米平移和3度旋转；新增target_motion_stop审计，只读物理保护触发值，未改变门槛。下次在29复现，96同时间轴保持初始姿态做被动对照，查清是否自行摇摆或邻品传力。
- 后增三相机瓶轴向量夹角上限0.75度，复核29最后一对0.0085/0.0282/0.0092度，96 `runs_96/water_axis96.pJNSbt4c` 重算6组只有最后一组通过。115项本地回归通过。

- 96 `runs_96/water_refit96.5KdT19Q9/side_out/full_shelf_visual_readback.json` SHA256 `684e32983d2a0efb003a593128960693f9fa2928cbd25f0eb968802a76dfdf73`。最终静置帧 water_stationary.npz 同帧对照：差分分量46/37点，颜色相似度0.9708/0.9181，差0.0528小于0.10，no_unique_color_component。裁剪首排朝外半瓶可见区得到单分量245点，相似度0.9969，轮廓拟合误差0.632毫米，三个相机深度冲突率均为0。离线重读扰动后5、10、20、40、60、80及停稳7帧各自都可定位。未使用实例真值或仿真瓶位。新入口只做开爪接近，要求三台固定相机、独立位姿一致、层板修正不超1.5毫米和复核位置/姿态差不超1毫米/1.5度。本地114项测试通过。

## MineralWater：双机重算落点并串联关节路径

- 29 开爪接近试验 `water_open29.Kkr6GWd1/side-outward/full_shelf_visual_readback.json`（SHA256 `55abb3dd9f3732d82cdf1767f638502ee80a6d4dac7a3b248c32541dc9dc851d`）：重新筛选到同一路径，进入 run_close 后 initial RGB-D refit did not verify the target，接近0、闭爪0。原扰动第10、60帧可信深度不足，第20帧无足够连通前景；80帧观察到候选，但不是静置后的最终复核帧。下一步保留最终帧和完整 detect_grasp_target 拒绝字段，比较原前景差分与首排三视角局部拟合，维持身份、姿态及视觉跟踪门槛。两机均退出。

- 29：`water_fixed_29.1RGtG3Q2/side-outward/full_shelf_visual_readback.json`，SHA256 `f633d779e2bd635cc9d0b15b669bac3d5e57ac09fa543efbd7ebc8a4420801c2`。96：`runs_96/water_fixed_96.1Z06re6D/side_out/full_shelf_visual_readback.json`，SHA256 `c22311977850e8e01c99c4adc75d16cf7d15c899e304ab624cd70b02aa622a9b`。
- 两机均从冻结货位重新计算落点，禁止额外向过道偏移。第14候选通过11组进爪和双指检查。末段4毫米分16段，FK复算最终载荷，反向检查32个采样点，终点仅瓶底接触层板，深度约4e-8米。96额外通过9个位置假设、各3个同一标称腕姿插值、33个开度共891次检查，向过道撤手80毫米。标称腕姿与锁存值相同，因此不是27个不同姿态。均为几何检查，0条运动命令。关节及连杆约束保持。本地113项测试通过。

96 上的交接包是 `/media/operator/OPERATOR/DexGraspVLA-recovery29-96/recovery29-96.tar.gz`，已解包的实验目录是 `/work/robot/robobenchmart-dexgraspvla/recovery96_handoff.mERjjfOq/recovery29-96`。后续运行使用本机磁盘，不直接写入 OPERATOR。需要重新解包时，先在交接包目录执行 `sha256sum -c SHA256SUMS`，再执行 `tar -xzf recovery29-96.tar.gz -C /path/to/new/workspace`。进入解包后的 `recovery29-96`，运行：

```bash
sha256sum --quiet -c CONTENTS.sha256
bash run_on_96.sh preflight
bash run_on_96.sh align
bash run_on_96.sh baseline
```

`preflight` 会检查 Ubuntu Python 3.10 运行依赖和实际 Vulkan 图像；`align` 只测工位；`baseline` 是 29 同一版本原回放，末段仅做虚拟夹持筛查。先确认 96 的日志，然后才独立执行其他物体。内附 29 的虚拟环境供同 ABI 主机复用；仅通过包内启动脚本直调 Python，不 source 旧激活脚本。任何依赖、场景哈希或对齐失败都先停止，不修改原包。
## 满架碰撞底面修正和扶正复验（2026-12-13）

### 29 恢复连接后的酸奶瓶对照（2026-12-14）

**29 真实仿真左指轻触、撤回；瓶未倒**。原始记录在 audits/recovery_v02/{目录}/recovery/full_shelf_visual_readback.json。armEmpty29.fTvIghs7 第 221 指令第 6 轴 5.016 mrad 停止；armSlow29.ONxURRxE SHA256 3e34c9120ec2b7764e7242996221dfa7e74b4c05a6823ac42267ac7cac9718f0 以半速 1479 接近指令、9×2959 几何探针，接近至第 39 样本，来回 2982 条指令、最大跟踪误差 3.476 mrad。armTouch29.2aMpxEF3 SHA256 9060af89355550f047c7919fce74e98a9207c1718c90b0fe7b0fa789bdf5f439 在相同站位与接近基础上，1539 指令首次左指接触，峰值 0.07697 N，右指 0，随即反向，无外部冲量；共 3090 指令，最大底盘位移 0.00153 mm，最大邻件位移 0.07556 mm，末端撤回关节误差 9.06 微弧度。注意旧归档 impulse 目录名 arm_bump_geometry_only 是预览入口名，实际 disturbance_source=arm_touch_probe。后续使用独立 arm_touch_probe 名。

轻触复验在原 29 命令 --shelf-bases recovery --row-gap3 后追加 --live-outward-refit --raised-withdrawal --search-retreat-corridor --recovery-band yogurt_gap --aisle-lateral-offset-m -0.05 --return-forward-mm 2 --grasp-screen-only --arm-bump-preview --arm-empty-proof "$a/armEnvelope29.bi5PcRNQ/recovery/full_shelf_visual_readback.json" --arm-touch-proof "$a/armSlow29.ONxURRxE/recovery/full_shelf_visual_readback.json" 。rateCheck29.sbN9lPn0 以三相机 RGB-D 重算：空往返与轻触撤回均 upright_no_visible_displacement；padVectorsLive 的 80/100 帧倾角均 89.68794°，是外部冲量的同一倒瓶案例。新视觉分流尚未在动态碰倒后闭环。后续独立对照需要先核验侧向运动中每个关节和邻件净空、速度与停止距离，禁止将已验收的轻触路径直接外推成持续推瓶，禁止更换载荷上限。

**机械臂接触前几何，不是动态碰倒**。29 目录 armShoulder29.Kxpu6B1A 的 84% 高度初次接触法向或穿入深度未通过；armUpper29.W5X4HjHf 的 68% 高度左指名义接触通过。armEnvelope29.bi5PcRNQ/recovery/full_shelf_visual_readback.json SHA256 9ecdc6039548fded76c46e9fb50ba3f57f60f09b947660002884c98d38387747。short_bottle_trial96.py 使用 --shelf-bases recovery --row-gap3 --live-outward-refit --raised-withdrawal --search-retreat-corridor --recovery-band yogurt_gap --aisle-lateral-offset-m -0.05 --return-forward-mm 2 --grasp-screen-only --arm-bump-preview。站位 [4,12,1]，无施加冲量、零臂动作，左右头及腕的可见前半部深度拟合，固定底盘与升降柱。yaw 0/roll -8°，左指，三乘三 ±1 mm 离散平移，先验路径及中点碰撞检查，最早/最晚侧接触 44/58，法向点积最小 0.9998788，穿入最大 0.143871 mm，逐关节检查通过。active_view.empty_entry_rad 为 330 点几何参考，不是可直接下发的定时指令；下一步仍须复验视觉与路径、动力学定时、逐子步防提前触碰和无接触返回，再验证仿真侧碰与复位。不可把 stationary_preview 与 external_impulse 或真实接触混算。

**接触向量回放**。padVectorsLive29.1jrBB5Ev SHA256 3f36a91b6021ce9857769d28df0e2e89461ac319f7962bd663d49d123af36a53，rateCheck29.HNWDfLtL。与 padReturnLive 22585 步原字段完全一致；19713 单点峰值 0.02931316 N s，货架系法向 [0.105898,0.820989,0.561037]，该步仅一处非零，原始报告切向约 1.48e-9 N s；双指向下净力仅 0.0042 N，194 步中最大向下 0.02726 N。不支持大力下压解释。无手接触 2250 步峰值 0.01434235 N s。单体层板的接触报告仍需和同条件分组网格区分，不能当作已证实的真实反力方向。111 项本地、53 项远端子集通过。

**接触报告与运动分开核对**。rateCheck29.CPeuq0JM 用 audit_seated_release 读取 padReturnLive29.PleLtzBu 原 SHA 和 gzip 证据。194 个原门槛超限全在 release，双指 181、单指 13；首次 19602，最大 19713（0.02931316 N s），最后 19808，双指分离后为零。松爪期所报平均竖直合力 1.67331 N，与动量平衡相差 1.41917 N。对照的外层状态单列 deck_comparison_finished，内层保留原始位姿与撤手评分。该案例为 external_impulse。

deckSplit29.QbL9QjV0/recovery/deck_idle.json SHA256 05404f23812d9e6c7e6640b2cc4dbccc61f56b4f82b61222ffa47b1b0766b345。YOGURT_STATIC_DECK_AUDIT=1 YOGURT_COMPARE_SUPPORT=1；108 件静置 100 控制步后，复制原瓶及货架到独立场景，保留全部几何。40/40 位姿完全相同，平均竖直读数 whole 2.01942783 N，split（2+4226 三角面）3.09234461 N，理论 3.09234477 N。单点峰值均约 0.01587426 N s，各超限一次。证据仅涉及静置；不可用竖直读数修复替代单点冲量保护或抵消夹持期峰值。下一步在带载窗口独立检查指垫与层板之间的切向挤压，保持原门槛。

**满架静载对照：酸奶瓶 [4,12,1] 完整撤手后站稳，非原冲击门槛验收**。29 的 /work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/padReturnLive29.PleLtzBu/recovery/full_shelf_visual_readback.json SHA256 68c537ab70960716d0095d613a9acc4c78d26ff327a521f915d82f11f864d0e8。模拟侧向冲量 1.0，修正底面与后排 +3/+6 mm，YOGURT_PAYLOAD_SPRING=1、YOGURT_STATIC_COMPARISON=1；旧绝对门槛 194 子步超限。几何预检 padReturn29.Bi05jc9g a8a68db3aa7de8d20670fa8652ecd04730dd8a349c255f3d666150607f9b8299，rateCheck29.Z2RMDiWo。前 21835 子步同 padHalfLive；513 条松爪指令，最后 48 步回正最大误差 64.35 微弧度，90 条撤手。22585 子步连续，19825 起无手支撑、层板持续支撑；目标与邻件接触 0，非目标机械臂及新增商品碰撞 0。撤手后全部 60 子步在原范围内，最大倾角 0.00291°，漂移 0.00290 mm，最小落点余量 0.01325 mm。下一步优先独立验证静载与冲击、落点鲁棒性，再做实际手臂扰动和跨商品验证。

padHalfLive29.SBRqMCyg f7e25265d7b4730b2d39c01f96af4a3dc817e0cb38dfce1580a1a178a272043e：最大开度变化 40.1065 微米，双指脱离 2040 子步，原 12 步腕部回正第 6 步第 4 关节 201.27 微弧度超限。仅延迟卸载改为 48 步，旧路径保留 12 步。

**双指脱离已复现，先前开度保护停止**。padCrossing29.8MloOQMY 预检 a7d17918d1368bf4cd3d65af9f2ade14e1b5c5ec376e1b56e52d23878260cf98，rateCheck29.WB5TUMer 291 指令。保持原路点，跨过双指均值上方 90 微米的区间改为 16% / 84% 分段。padCrossingLive29.5zVDW9NZ 报告 27a9b3390bd57270f68eb6a4dbf01af852bb858732114b5d89a40ae466edc4b7，20360 子步，前 19785 步原字段与 padNeutralLive 相同。左右指分别于 19794、19825 完全脱离，之后 535 子步无回碰，松爪期层板持续支撑、未新增邻件或非目标碰撞。第 170 条指令实测 80.0304 微米超过 80 微米，未撤手。静载对照旧门槛超限 194 子步，不能计入原验收。离线 audit_seated_release.pad_transitions 按保护器实际接触集合复核，旧记录缺字段时返回 None。

**脱离后半步对照**。padHalf29.ENJLSviw 预检 2c636a15be318207b930c9edb7a256fe4d7c3473fd96ff2385fe349aef2587d5，rateCheck29.AjbyJHwQ 477 指令，首次改变为路径下标 201，目标开度超出均值 1.592 mm。速度、加速度、原轨迹编码器下界核对通过。107 项本地、49 项远端子集通过。

**低载平衡与腕部末轴对照，仍未完整脱离**。padFree29.g9FawyvY 预检、rateCheck29.Vga6gT3g；55%~80% 预紧释放后采用两侧编码器确认的 60 微米余量，再平滑增加至 90 微米。padFreeLive29.XfJboKn5 报告 SHA256 1d2f8001f0c803fbb0d150ab3ed0359df566d36e0fc40c9b06593a85ebd38378。序号 163 第 7 关节 +209 微弧度停止。padNeutral29.1tydDjEV 预检 SHA256 489c2d0b95650d23b05ab666d16760e589b42de72cd2034e328d5fe3d83b8e57，rateCheck29.lRSn0oLX 291 指令，额外约束空载末轴偏置为零。

padNeutralLive29.F8pWGKCQ/recovery/full_shelf_visual_readback.json SHA256 2959cf3f4da9d85f1ce869f183ee66a1d823681738ed18248dbacbce2241c503。19792 条连续证据，松爪前 19510 与 padFree 一致。序号 163 最大误差 116.70 微弧度，双指 0.057/0.125 N。控制 57 第 2 子步触发 finger regained contact after separation，19790 左指竖直分量为零、19791 非零，右指均非零；双指未完全脱离，层板支撑持续，无新增邻件碰撞，静载诊断下旧规则超限 179 子步。后续记录新增每指原始峰值、实际接触集合、逐子步关节，未改变判据。下一轮应验证在自由张开临界点减少腕部横移或优化开爪速率，避免二次接触。106 项本地、48 项远端子集通过。

**末段差动回弹与编码器双侧约束**。padDelay29.BHcAjzdv 预检，末段 1.5 mm 插入 20 个中间点，291 指令。padDelayLive29.owkFMavh 报告 SHA256 93c4770d8173a8efb8c61f39c7468719a6417298bff72b9e1d9167d3c84c9076，控制 41 / 序号 148，1.044/1.198 N，第 4 关节 -205 微弧度。rateCheck29.VVt5v7Ts：卸力超过 55% 后，前一读数相对下一步保守指位最小双侧余量 72.7 微米。padEncoder29.iQGamKkC 预检 SHA256 8200e83401622a9db1c33570c33ba794c3e306ce8e86610520cd80d7a1aa9d1d，最多采用 60 微米，发指令前及每子步实测确认；rateCheck29.j7p6UMZr 复核。

padEncoderLive29.obAabDAT/recovery/full_shelf_visual_readback.json SHA256 a0574d7034d8b19aac738fe4c160386d65a86b1bde20a73af1316661345ed649。19755 条连续证据，前 19510 与前轮相同。控制 49 / 序号 156，左/右 0.478/0.543 N，最后 5 子步 held=False 但 arm_supporting=True，free_ticks=0，层板持续支撑，新增碰撞 0；静载诊断下原单点规则超限 152 子步。序号 148 至 156 第 5 关节误差 +188→-210 微弧度，驱动偏置仍 -467→-482 微弧度，末步第 4 关节 -189 微弧度。部分卸力，未完成脱离。建议接近低接触力时提早渐撤切向补偿，同时单独处理第 4 关节剩余偏差，保持 200 微弧度限制。105 本地、47 远端子集测试通过。

**回弹与腕部冗余对照，仍夹持**。在 padClear 序号 118，双指中点差动 309 微米、共同张开 116 微米，而原预测 383/0。compliant_pad_profile 将共同张开只用于速率预检，碰撞筛查不计该净空。padCompliant29.PQI2dAvy 在 bias_3 序号 143 加深 0.10009 mm 被拒；缩小提前撤补比例后 padReserve29.u297ECHZ 和 rateCheck29.qdXXcJcM 通过。padReserveLive29.C2O2V7Eb 报告 SHA256 7387c1d60798d25f9774f58ccdf9ea9187f1122625c9d1e3f30e2dbc99c347fb，19675 条连续证据，控制 33 / 序号 125 第 5 关节 203.92 微弧度停止，双指 2.791/2.915 N。

在中点平移雅可比零空间按上述末步实测残差重新分配转动，padWrist29.k7GR2qr0 SHA256 6459d9d910713ba8c44f9ed40227a819f3ad1668a802fc0c6fe35b58a614aabb，rateCheck29.LyL8VOUz 检查 271 指令。padWristLive29.9Br37y1d/recovery/full_shelf_visual_readback.json SHA256 c786f3a35e7286e0961138399ed522779bafe8c0f0c0ec636a8ab995921d55e5，19705 条连续证据，两轮前 19510 子步一致。序号 124 最大误差 191.74→124.43 微弧度，控制 39 / 序号 140 残差 [38,-21,37,-202,137,-91,91] 微弧度触发停止。双指仍 1.648/1.787 N，层板持续支撑，新增碰撞 0。静载诊断原规则超限 102 子步，单点峰值 0.027897 N s。两组均不计独立释放。下一步重点检查 76%~98% 预紧行程的差动回弹过渡是否早于编码器实测、层板承重时的接触点分布。103 项本地、45 项远端子集通过。

**后段净空撤补对照，仍未完全松爪**：padClear29.AANVkGrf 五路径预检 SHA256 7dbd243adab5394ca2c20e9c0bfb997f22cd4eaf8055bd53e69cf9d9e2154754，rateCheck29.EJvLA9Lr 核对 271 指令。卸力 40% 至 63.2% 平滑转入受约束补偿，以预计开度净空 1 至 4 mm 渐撤。padClearLive29.7SPvavzv/recovery/full_shelf_visual_readback.json SHA256 02296bde363cc40d60bda8af8be2b0cbde6347ebe00cf675a7f7585346b60ef2。19685 条连续子步，松爪前 19510 与 deckCompare 一致；序号 97 峰值误差由 202.4 降至约 130 微弧度。控制 35 / 序号 119，残差 [20,-28,19,-203,197,-64,78] 微弧度，末步 3.247/3.371 N，仍夹持且支撑；非目标碰撞与新增商品接触 0。静载诊断中原判据超限 83 子步，单点峰值 0.023857 N s。以单位响应线性化，保持切向约束、399 微弧度预算时末步最小最大残差仍约 196.7 微弧度；此为离线估计，不是物理下界。下一轮应调整受载指间中点与腕部补偿配合，不通过修改误差阈值解决。102 项本地、44 项远端子集通过。

**层板静载独立诊断，未松脱**：仅 YOGURT_STATIC_COMPARISON=1 且同一带载酸奶瓶条件生效，落板仍按原判据；松爪及后续以过去 5 个子步最小单点峰值与静置基准的较小值计静载，同时检查冲量增量、竖直总冲量、速度和连续支撑。只作仿真比较，不合并原评分。deckCompare29.dDYwgQBe/recovery/full_shelf_visual_readback.json SHA256 f5c20859bde1fb6d6e86002ee1cbbbec9962449b665079eae94b5fc876c63f83。19650 条连续证据，前 19601 条与 padPhasedLive 原字段一致。原单点规则超限 48 个子步，最大原始 0.0198272、扣除静载最大 0.00482594、最大竖直净冲量 0.0142367 N s，最大竖直速率 1.06043 mm/s。无新增商品或非目标手臂接触。控制 28、序号 97，双指 4.923/5.023 N，跟踪误差 [29,-39,13,-202,162,-53,104] 微弧度触发保护。预紧释放比例 .477→.632 时第 4 关节补偿从 +268 降至 +259 微弧度，残差从 -110 扩至 -202 微弧度；后续应重点检查补偿过早衰减和关节耦合。未通过独立站立。102 项本地测试与 44 项远端子集通过。

**分段补偿与无扰动静载对照**：padPhased29.hx2jnwlM 预检 SHA256 1f9984bacf5f642b415464bd541c14de781dfe3073928f795335a8e8b02c528c，rateCheck29.NRD0i0zV 271 指令。padPhasedLive29.sOVzhd7r/recovery/full_shelf_visual_readback.json SHA256 e8b98b1d1fcb7c1fec734efb2c2541ec271359d4a9d78b8c548652b063b559cd，19601 连续子步，前 19510 与 padTangentLive 一致。驱动序号 69 最大误差从 198.92 降至 99.86 微弧度；序号 73 第一个子步，最大接触点冲量 0.0150074800 N s 超限，竖直净冲量 0.0084197512 N s，仍被夹持。无新增商品或非目标手臂接触。

deckIdle29.Xgjn6eSk/recovery/deck_idle.json SHA256 6184ec5e7a635235560f9b758d465314493384eaa5dc5d670f8be3da576586b4。YOGURT_STATIC_DECK_AUDIT=1 在同站位、108 件、gap3、原始直立酸奶瓶、无扰动条件下只保持 100 控制步。100 Hz 子步索引 40 单点最大值 0.01500125974 N s，vz 为 8.04e-6 m/s；索引 50:500 高度不变、直立余弦 1、vz 0、读数相同，可能为休眠缓存。现有 0.015 N s 门槛会拒绝这个自然静置读数。该测试不是扶正通过。后续需独立验证区分静载和碰撞的判据，保留原始阈值对照、邻件与单指保护。

**切向卸力补偿，仍未独立站稳**：padTangent29.2EM62ivt 预检 SHA256 e887e1cd301c64a3c859ba660f8431defcd0ebf6ab86bf2dce1683f9c9656f46。将 padBrakeLive 控制 14 的编码器误差投影到夹爪轴与竖直方向平移雅可比的零空间，用 -4w(1-w) 作带载前馈，两端为零。跟踪参考独立于补偿；五条几何路线、修正后的驱动偏置变化率均检查。rateCheck29.tURphycG 按躯干坐标复算 271 指令，峰值 0.0032302 rad/s、0.020021 rad/s²。本地测试 100 项，29 子集 42 项通过。

padTangentLive29.1kpCPMm9/recovery/full_shelf_visual_readback.json SHA256 6733dc813f3f2da39852f8f7aa69813a77610f484602f3fcfb57fb0b6e6a739f，19635 条证据顺序和哈希通过；与 padBrakeLive 前 19510 子步相同。相同驱动序号 41 时最大跟踪误差由 205 降至 127 微弧度（两轮步序不同）。控制 25 / 序号 70 时误差约 [63,-42,17,-203,158,-56,94] 微弧度，触发停止；末步双指 6.98/7.052 N，仍夹持、层板支撑，新增商品接触和非目标手臂接触均为零。下一步按卸力进程分段拟合实测残差，不将部分卸力算作松爪成功。

**双指中点补偿对照**：上一轮 payloadStart 第 6 步编码器中点回弹 48.27 微米。改为双指中点雅可比最小关节运动，padAxis29.LJz0y6K1 预检偏转 1.178 mrad 被拒。加入平移零空间姿态制动，padBrake29.yhkAabZ0 平移误差 0.457 微米，偏转 0.900 mrad，五路径通过。预检 SHA256 02e28106cf47b0ff92af3f8f2976375de734b0649758132f742060688c2baefe。本地 99 项、29 子集 41 项通过。

padBrakeLive29.C76Le8R2/recovery/full_shelf_visual_readback.json SHA256 c9a46a8a73febc32c715a8068164428f221c7c6581bd4adee54878782c379154。19580 条证据连续且哈希复核，前 19510 与 payloadStart 完全一致。第 6 控制步误差 127.04 微弧度（步序已自适应，非等开度）。第 14 步第 4/5 关节误差约 -201/+205 微弧度，停止时仍有支撑和 9.184/9.240 N 双指接触。无新增商品或非目标机械臂接触。下一步联合分析两关节加载响应，不能仅压缩第 4 关节行程。

**最新结论：转正后已落板，仍未独立松爪。** 以下为 29 上 audits/recovery_v02 下的独立仿真目录。单指上限 50 N、关节跟踪上限 200 微弧度及层板连续支撑约束均保持。使用侧向扰动，尚需实际机械臂触碰、松爪离开、稳定站立及多品类复验。

- padTimeline29.J2pVBdF5/record.json：springServo 第 30 个卸力指令累计下压 219.6 微米，实际掌心上升 0.81 微米。按关节偏差做 FK 估计，若卸载后保持原偏置，腕部可能上升 2.73 mm（估算）。springTaper29.P9ir4xVn 限制下压至 0.16 mm 后，第 111 个卸力子步支撑冲量为零，双指仍为 1.95/2.048 N。
- payloadDry29.BGVU15bC：仅离线筛查，整体等比衰减偏置在 bias_1 第 151 点加深接触超限。payloadAxis29.24iyjS7Y 改为保留指间轴向分量（0.43643 mm），净空 1 至 4 mm 逐渐撤除，其余随预紧衰减。实测至驱动端五条路径各 380 点通过几何筛查。payloadAxisLive29.AveUbJgd 实际卸力第 13 子步支撑中断。
- payloadServo29.pqKc8NfZ：弹簧压缩步序在执行前被速率检查拒绝。修正起点为实际带载指令，rateCheck29.zH8JEmmX 复算 271 条指令，峰值 0.006788 rad/s、0.033935 rad/s²。本地 96 项测试通过。
- payloadStart29.GOkZgccC/recovery/full_shelf_visual_readback.json，SHA256 7bc6076cf9397750f47047135ddbd3483b13c1135baa2033ca12a5eb5cb58970。证据哈希及 19540 连续子步已核对，前 19510 步与 springServo29.LrEt0mw3 相同。卸力 6 个控制步共 30 子步，末步仍支撑、仍夹持，双指 11.181/11.187 N，无非目标机械臂接触或新增商品接触，邻件峰值位移 0.0061 mm。第 4 关节相对起点实测约 +16 微弧度，指令扣预估偏置后期望约 +219 微弧度，误差 203.26 微弧度触发 opening_guarded_stop。下一轮先离线比较双指中点实测回弹、掌心 FK 与预估补偿的时序，不放宽保护。


弹簧预紧释放：在 trimTransfer 的参数上增加 YOGURT_SPRING_RELEASE=1，不启用 home_trim。沿原密集筛查路径，只在驱动尚未达到较小指读数减 0.8 mm 时缩短预紧指令，核对每步实测开度变化 <=0.08 mm。spring29.5FBahiAv（f5879acf6b4bcf62b3f3091e707c7824b23ad12804a57db23d1fb44e4318a9d8）连续承重 45 子步，第 9 条指令关节 2 残差 -210 μrad 超限，末双指 5.58/5.56 N。

springServo29.LrEt0mw3（bcf647e864dc562f2ffc17fbe5c344d53fc1f134b8e22fdc4f37b7c3c1a3ac14）跟踪残差达 150/180 μrad 后最多推进 4/1 个密集点，前 19535 子步一致。松爪 30 条、150 个物理子步层板持续非零，平均 0.2791 N，最后 10 子步均值 0.3462 N。第 30 条关节 3 正残差 200.5 μrad，超过 200 μrad，双指仍有 2.015/2.001 N。零新增碰撞，未脱手。关节 3 残差在只走单步时仍缓慢增长。第 5/10/15/20/25/30 条实测中点变化 -86/-206/-302/-365/-409/-424 μm，对应补偿 -135/-238/-328/-390/-425/-441 μm。下步从编码器实际变化和卸载后的臂挠度复核补偿，不放大跟踪门槛。

trimTransfer29.qzwmvidO（2357f5df19d97561cb407fd81b3fe08bc2011c25fe45e9494a07f5f609ce42c8）启用 YOGURT_GROUNDED_TRANSFER=1，腕部对中和最多 0.25 mm 下移，前 19510 子步与 trimLoad 完全一致，松爪前 11 子步的层板平均力从 0.09454 增至 0.12757 N，第 15 子步中断，实际并未走完全程补偿。零新增碰撞，未脱手。

--home-trim-preview 以 trimTransfer 为源；homeTrimDry29.QJ1vmal6 中 5 N 候选在 drive 第 54 点只剩右指接触，拒绝；homeTrimShort29.nodTAKdP（347605197450366123ef6304cce034f8ae1d1fd256c3e2130c635dd801d0b6a7）短段通过五组几何检查。--home-trim-proof 指向短段回执，homeGrip29.ieBwpfGb（9de5dc4235e8cf84c95b67555eebb6d6c82f7099a918912065808b665e100f17）完成回送后 34 步和 12 步保持，末端 9.834/9.836 N，预测最大误差 0.0393 mm，三视角倾角 0.075°。padTimeline29.wJJvDORJ/record.json 显示触板后 207 子步中 14 次支撑归零，均值 0.10678 N，未开爪。末帧 0.08456°，19835 步无新增商品或机械臂非目标接触。短段仅是悬空减力验证；不能解决持续支撑，不能用零冲量替代支撑。

trimLoad29.zyl8HtLG（3ba416d2896767f7ac3d24c07331899db798e4332ca7c9598e12dccba625e9de），padTimeline29.NAU6Rc6y/record.json。原求解设置，新增质心竖直速度和逐点有符号冲量，仅离线。逐字段比较 trimSoft 原有记录，19521/19521 相同。质量 0.315239 kg，重力 -9.81 m/s²，100 Hz。按 m*(Δvz/Δt-gz)，悬空下降 633 子步需 3.09247 N，双指接口和逐点冲量折算同为 -0.04997 N，缺失的分量不能当作已测摩擦。首次接触后 112 子步需 3.09167 N，层板平均 0.10439 N（3.38%），开爪 11 子步需 3.09834 N，层板平均 0.09454 N（3.05%）。第 11 子步归零时质心 vz 从 +0.547 升至 +2.581 mm/s。仍夹持，切勿用接触点个数替代稳定承重。下一步应在已有碰撞筛查范围内建立可控的重量转移，复查双指松开时的切向粘滞，保留逐步支撑和最终独立站立验收。

独立诊断 trimSolver29.tj1uCayJ（8db6da3216c85c6de5cd56192bcbf0a00fe0601d698fe42ed804f1c3cd8b8a6c），仅 YOGURT_DESCENT_PRECISION_DIAGNOSTIC=1，悬空下降前位置/速度迭代由 15/1 到 32/8，读回一致，144 条下降和保持后距板约 0.222 mm，未触板，不作为默认设置。

trimSeat29.kCwwHG9m（ed10e2dfe41a76761b6b1ffbd59532e25e1a141fc2607b9b66f1caa8b258612f）将触板后半速步从 1 增至 2，前 128 条下降记录与 trimSoft 一致。额外半步后未开爪，末 200 子步 11 次无层板承重，仍有 12 个接触点。冲量为零与非零时瓶体中心平均高度差仅约 0.093 μm。trimSoft 开爪 11 子步内中心最高仅较开爪前高 0.715 μm，末点低 0.119 μm。优先审查接触求解、载荷分配，不认为是明显带起。额外半步仅 YOGURT_EXTRA_HALF_STEP_DIAGNOSTIC=1 启用，默认恢复原半速步；下次审计增加 target_z_ns_audit_only 原始有符号冲量。

trimHeight29.wfonMas3（a7ea5f93b1390008fdd10ba8b66d32f8c6f08fc467aa2459799b808c5bdf2128）已在线通过双帧三视角高度检查，下降第 125 条首次触板峰值 0.001953 Ns，保持 40 条指令仍断续，未开爪。trimSoft29.2XVyXg1X（1c026a322734e2a1d04b14408ca473ade504cc2318dea727ec9cd48d60759b41）只对卸力后已验证的校准回送末段插入中点，前 120 条下降 trace 完全一致，原终点不变，重新筛查。首次接触峰值 0.0006004 Ns，连续支撑 56 子步后进入开爪，第 11 子步层板冲量归零，仍夹持。末帧倾角 0.08033°，y=-224.210 mm，审计间隙 3.11 μm。19521 子步无新增商品接触或非目标机械臂碰撞。未完成独立站立。下一步分解开爪期间指垫中心运动、竖直切向力与层板承重，不能用视觉直立替代脱手验收。

悬停卸力：trimDry29.lbm3nFka 仅筛查，trimLift29.8isFkicV（c2d18823edbeeac870acfcb2b3e75a37dffd200fdff20de644a646df8ad03318）完成 107 步卸力和 12 步保持。padTimeline29.ftbRBgBo/record.json 记录 36/72/107 步倾角 0.050/0.050/0.058°，末端双指 12.497/12.495 N，最大滑移 2.544 mm。回送后腕部在 3 mm 容差下与低 6 mm 假设同分，未下降。

heightCheck29.akgemvhf/fit.json 离线复核：仅限校准回送和已核验卸力，对同一批可见像素比较三个高度，腕部粗分不允许反向，另需 1 mm 和半毫米均严格胜出，双头和前帧仍需支持。腕部及联合拟合对低 6 mm 的 1 mm 综合分差为 48.75/50，原观测通过，±6 mm、失去接触和重复头部相机均拒绝。

末点对照：gapSeatEnd29.PceL3Iup（ca889dafb7ba876304efb0978d948e18771670221c154d71b22858cd668ce8e5）与 gapSeat29 的前 18795 子步、125 条下降指令相同。在已筛查的最后一段内，连续支撑至少 6 子步且峰值冲量不超过 0.002 Ns 时走完原下降终点，不向下外推。连续支撑 71 子步后进入松爪，22 条完成，第 23 条第 3 子步（释放第 113 子步）触发层板支撑中断。最后两指约 18.84、18.83 N。末帧仍持瓶，倾角 0.0735°，y=-224.238 mm，碰撞体最低间隙 1.357 μm，12 个接触点冲量均为零。无新商品或非目标机械臂碰撞。未完成脱手。

仅诊断：YOGURT_RELEASE_PRECISION_DIAGNOSTIC=1 在 gapPrecision29.7XfMJuIt（eb793d3386a6da74ea12affb1412bd6dbf4d33de85e64a47f014ed19eb3d8307）中用于第一条松爪前把目标刚体求解次数从 15/1 提至 32/8，实际读回一致。前 18860 子步与 gapSeatEnd29 相同，松爪第 1 子步即失去支撑。切换瞬态不能代表全程高精度，正常实验不要设此变量。

离线：audit_seated_release.py <运行目录>/recovery <报告SHA256>；依赖 check_can_release_pair.py、recovery_acceptance.py。padTimeline29.ztSkPvus/record.json 用实测 URDF、7 关节和指位做 FK，指参考点非接触中心。第 22 步右左指相对锁定躯干变化 -0.40/-0.58 μm。用本次 149 条闭合曲线反向插值、以触板稳定读数校正零点，22 条实际打开记录最大单指误差 24.25 μm、0.042 N。约 12 N 处预计夹持中心沿张开轴移动 0.321 mm，超出已验证卸力范围，不能直接输入控制。下一步在原位调整前的直立悬停段评估分段卸力、以指位增量补偿夹持中心并重测腕视和握持；整段保持原碰撞和滑移保护。当前两指不对称约 1.72 mm，不可直接套用 1.2 mm 上限的咖啡罐控制器。

最新对照，均用下述 gapCenterDry29 预检与 gapHome429 相同的回送目标，仍未完成松爪撤手：

- 仅对已校准回送的酸奶瓶，在回位与触板视觉拟合按 48 个平面每圈的平均径向距离修正顶点半径。半角 a=π/48，比例 cos(a)·atanh(sin(a))/a。碰撞、支撑网格和评分不变。heightCheck29.AhHdSZCe/fit.json 在 gapHome429 原帧验证，正常通过、偏高偏低 6 mm 与夹持中断拒绝；联合拟合精匹配最低差 45.9。另用 gapHome329 接触帧复核，深度误差 0.101→0.054 mm。
- gapFacet29.HqZWbeOE（43871c834977f0a64ae3e357e3db1025ba1292c63227a35dbe2df3bba64aa7e0）：实测下降 124 条，层板支撑 61 子步、视觉 y=-224.232 mm，开爪第 1 条指令第 4 子步失去支撑。该版只记录筛选后接触。
- gapSeat29.ElT4irmk（70a238aeed151c906ab00bbd6522fa230a86bf8d3b1fef4ebe06ffba3a58cc0f）：相同命令入口。SHA 与压缩逐步记录已核验。首次触板 tick 18789 及此前完全一致；初触冲量不超过 0.0015 Ns 时在最后一个已验下降段内多走一个点（41.13 μm，索引 124），不外推。支撑连续 53 子步后实测视觉 y=-224.210 mm，最大下降冲量 0.0028945 Ns。开爪 12 条完成，第 13 条第 1 个子步（释放第 61 子步）停止，12 个原始接触点最大冲量为 0，碰撞体最低高度审计 +2.85 μm，双指仍夹持、未撤手；18941 子步 0 新商品接触、0 非目标手臂接触。末帧物理倾角 0.0703°，邻物最大位移 0.0061 mm。不要以点数替代承重。后续比较松爪时指垫沿竖直方向的实测位移与接触载荷波动，保留持续承重、货位和撤手门槛。当前仅为仿真侧向扰动，尚需实际机械臂碰撞触发及其他物品验证。

最新 gapHome429.RABwvcBE/recovery/full_shelf_visual_readback.json（SHA256 9757b7fe553d63158e44c9d48f9a6286859ff630d3a7a972e7bc140a350931ee）：使用 gapCenterDry29 凭据，540 步回送。联合拟合 y=-224.225 mm，物理审计 y=-224.331 mm，审计倾角 0.0644°。原位前沿 -224.32947 mm。18170 个连续物理子步无非目标手臂接触或新增商品接触，邻件峰值位移 0.0061 mm。腕部拟合的回位三视角精匹配最低分差 45.9，联合拟合 44.65 未达到 45；停在悬空，未下降。后续应在进入原位前采集额外独立视角核对深度、分析约 0.1 mm 视觉偏差；不要调低门槛或把不同回合的支撑与原位证据合并。当前尚无酸奶瓶完整松爪撤手通过。

原位下降与接触阶段，以下凭据均在 29 的 audits/recovery_v02/<目录>/recovery/full_shelf_visual_readback.json：

- gapHome229.qfOmlaSE（66907a4352fbe723c3cc4d3a2dd6f725a69526bbafe6a916dfaf7e3b82c15b59）通过双帧悬停，下降 126 步，持续支撑 42 个物理子步，未开爪。腕视深度对轴向正负 6 mm 同分，瓶底估计低于层板约 1.75 mm；两路头部测得层板高度 1.379806、1.379845 m。三路联合估计 1.379805 m。新增连续 12 次采样支撑增长门槛与腕部/双头部联合拟合、两路层板和足迹检查。
- gapHome329.rW2yRTwW（0fcc98bb97372b51a738eb022277c6c2a02d5d98c23d41d608622cd71e97ecc1）54 个连续支撑子步，视觉倾角 0.076°，瓶底高度差 -0.015 mm。视觉 y=-224.659 mm，在原位 [-224.329,-224.144] mm 外侧，未开爪。18905 个连续物理子步无非目标手臂接触或新增商品接触。未用模拟器真值校准控制。
- gapCenterDry29.qXnXaq4n（c027e8e2c9a96a856928e07130d2da6f896f1bc7904886e7e3a28ed12184e722）：下述 gapLanding 预检命令增加 --gap-depth-reference 指向 gapHome229 报告。以视觉滞后 0.363102 mm 加半个原位区间宽度 0.092881 mm 生成回送前馈，动作增量限 0.5 mm，不改原位验收区间。预检通过，0 条控制命令。执行时只将 --gap-landing-proof 指向 gapCenterDry29 报告，旧凭据保持原行为。

gapHome29.TFiEY91R/recovery/full_shelf_visual_readback.json（SHA256 2ae3cf5005cdc854a86b3bd50c28d2b22ea1fa7151d6d0bca6701ba7542e1ee1）：42 步调平后 528 步回位，18110 个连续物理子步未发现非目标手臂接触或新增商品接触。悬停审计倾角 0.0647°、水平误差 0.692 mm。腕部对低 6 mm 假设仅领先 1.25，未下降。只对 gapLanding29.Dxf9gLrn 的 SHA 增加双帧悬停证据：连续双指夹持、腕部运动基线至少 15 mm、调平帧三视角高度通过、回位帧三路均须排除正负 6 mm，1 mm 精匹配总分差至少 45；两帧固定相机合计分差至少 30/45。腕部独立拟合与三路联合拟合都需通过，不重复累计腕部像素。接触、开爪另验。

CPU 复核 short_bottle_observation_audit.py --paired-hover --report <上述报告> --sha256 <上述摘要> --out <新目录>/fit.json。heightCheck29.sOWj0Jkx/fit.json 记录三帧 SHA、视觉位置距计划点 0.721 mm，起始高度正负 6 mm 和中途左指失去接触的反例均被拒。此检查仅判悬停观测，不执行下降。

校正后回架：gapFit29.u093NdXl 过道中段校正第 72 点 IK 失败。改在过道路径 62%–97% 以五次曲线消除腕深度重投影测出的附着偏差。gapLate29.Tu5C7B1N 通过预检，SHA256 00a55521f48332555109f66e6b000d36a2d8b555f8c1302ef6cfb231ecca1480，替代旧 --oblique-bridge-proof。gapFitHover29.a3uo8ypC 实时重测，SHA256 bcf1dca6119265fe55a6acbc35136213eccbe3de5d6a4ac1d5131fe4a7aa21ce，1086 步，邻件最大位移 0.006 mm。wristCheck29.tbF7RYeT/fit.json：悬停实测 0.290°、视觉 0.302°，瓶底估计位置相差 1.33 mm。归档比较见下文旧架及未补偿结果。

gapLanding29.Dxf9gLrn（bd596569d6b941472961e585047a98d0a22d4489c887599fa3f0218f93849a70）由 --gap-landing-check --landing-recipe 指向上述校正悬停并锁定 SHA，0 仿真指令。原位视觉 XY [1.0814860914,-0.2243294680] m，转 8° 后回深度，五点终点和 9 组松爪几何通过。全流程在转正命令基础上加 --oblique-return-proof gapTurn29.uurzWbZZ、--oblique-bridge-proof gapLate29.Tu5C7B1N、--oblique-hover-proof gapFitHover29.a3uo8ypC、--gap-landing-proof gapLanding29.Dxf9gLrn，路径均为各目录下 recovery/full_shelf_visual_readback.json。须重验现场几何、支撑和撤手，不以预检为完成。

回架悬停通过，未松爪：gapHover29.noEeqZMq/recovery/full_shelf_visual_readback.json SHA256 6f6b3747c0d74e2dbce07622c3d8af9ba56112628cf19bde489bc3fb6152e2fd。1086 条回架指令，过道/悬停传播位置误差 3.073/3.120 mm，邻件最大位移 0.0061 mm。wristCheck29.syOkwylp/fit.json 离线重投影复核：转正/过道入口/悬停视觉倾角 3.215/3.255/3.275°，对应物理审计 3.217/3.265/3.261°，回架入口/悬停瓶底位置估计误差 1.165/1.275 mm。悬停倾角超过 level_targets 的 3° 局部调整上限。下一步用转正后腕深度拟合的实际夹持偏置，在过道规划里提前补偿，保留 3° 局部门槛；重验整条携物及双指扫掠，落位前再用腕部和 CAD 复核。不能沿用旧架落位、开爪凭据。

转正通过：gapTurn29.uurzWbZZ/recovery/full_shelf_visual_readback.json SHA256 1e82e9689cffb00508f8449488546ad36c0e3abade97a8bd61153d54bc5c9e8e。第 8 段 632 指令；退架及转正共 1256 指令双指连续夹持，中心误差 1.543 mm，腕相机刚性传播倾角 0.280°，物理子步 7005 离线瓶轴倾角 3.217°。使用 short_bottle_observation_audit.py --wrist-reprojection --report ... --sha256 ... --out ... 复核；wristCheck29.OHoUohco/fit.json，单次轮廓拟合触旋转分量边界，第二次重投影拟合倾角 3.215°，瓶轴向量夹角误差 0.031°，累计偏移 2.647 mm / 2.966°。只用于诊断，不能将刚性传播估计用于最终落稳判定。

gapBridge29.HqLYY2B5 原先只接受过道 140/194 点，拒绝新路径。按源转正哈希绑定 148+31 点后，gapBridge14829.QZHfQr1y/recovery/full_shelf_visual_readback.json SHA256 abb5021aa8bf2655ebb25a561eae9e9f706711dd229cb0c2169ff1f3c042e9d1 通过回架预检（0 动作），规划最小过道余量 15.978 mm，悬停点预测误差约 1.33 mm。--oblique-return-proof 绑定 gapTurn29.uurzWbZZ，--oblique-bridge-proof 绑定 gapBridge14829.QZHfQr1y。

完整退架通过：gapCross29.nTrgbLhB/recovery/full_shelf_visual_readback.json SHA256 018e78f23dfe54207780b3da9f39dff10d2071445468a15874efdd57bc303d01。原第三段在 gapRetreat29.jyLlAyaK 的 192 号扫掠点被拒；仅做负载残差修正的 gapRejoin29.UtPv3IF2 在 180 号点被拒，前缘碰撞预测位置 [1.21007,-0.26440,1.48061] m。两次均未发第三段指令。改为第三段先横移 12.5 mm，第四段再斜向退出并保持第四段原终点；第三段同步渐消相对名义关节的偏差。7 段指令 112/112/72/112/72/72/72，624 条双指通过，7 次腕部终点复核通过，中心误差依次 2.720/2.588/0.707/0.349/0.403/0.447/0.492 mm，峰值单指 20.945 N，邻物最大移动 0.004 mm。--oblique-retreat-proof 指向 gapFull29.haOgFixN，--oblique-turn-proof 绑定 gapCross29.nTrgbLhB 及 --oblique-turn-sha256。

完整抬升通过：gapFull29.haOgFixN/recovery/full_shelf_visual_readback.json SHA256 073d25b479821d469ebae60c3d0e2b879c5409540df220e3fa422a2a621a4c2b。新架 -10 mm、20 N，先复现 53 条试抬与停留，再续升并平滑消除 3 mm 外移补偿。145/145 均夹持，末高差 27.879 mm，连续离板 606 个物理步，指令采样峰值单指 20.944 N，峰值相对转动 2.99490°，末滑移 2.590 mm，邻件最大位移 0.0039 mm。后续退架需独立绑定本次 SHA、原试抬与闭爪 SHA、站位和 row_gap3，不能套用旧架 133 步凭据。保留 3° / 3 mm / 50 N 保护。未验证退架、直立和松爪落稳。

最新记录：29 的 audits/recovery_v02 下各目录内 recovery/full_shelf_visual_readback.json。gapTorque29.XQ8W4sqW 复现下文 gapStep：126 个物理步只有两指与层板接触目标，指垫主要接触位于重心向瓶底 24–26 mm，末端层板支点位于重心向瓶口 43.75 mm。lift_contact_audit_only 仅离线分析，不反馈控制。

gapCenter29.FoCEhsux 以 RGB-D 估计中点为参考，换为 -10 mm/-68°/.81/-8°，保持原站位。gapCenterGrip29.ATzz7LYz 末 8/8 夹稳，SHA256 ff2e98513676b2a2f01b3c114c36bdef314a7726d300ad4e0cb0bcab229099f4。gapCenterLift29.a6c2XjvC 在 12 N 第 124 子步仍接触板，转动 3.019° 停止。gapCenterLoad29.XAkfWQls 目标 38 N 未达，约 30.66/30.09 N 时触发夹指位移保护。gapCenter2029.j5tQxdvS 改为 20 N，预紧末 20.63/20.05 N，53/53 保持夹持，连续离板 146 子步，升高 9.245 mm，滑移 2.59 mm，转动 2.942°，试抬 SHA256 8d20f8c86c994a28b06cc7e5ce98f926da4ab7c7d4dff6fd4a1f1bad32bbb5a3。下文斜向试抬命令的 hold-proof 改用 gapCenterGrip29.ATzz7LYz；完整抬升另加 --oblique-lift-proof 指向 gapCenter2029.j5tQxdvS 的同名报告。仅仿真。

29 读写挂载恢复，stageLive29.ythvFDqV 仅存到退架 04，最终报告及子步归档均缺失。原架保留。新架用 --shelf-bases recovery --row-gap3，原站位 4bef99886be2139fe8dbe443a95de5589760b7403783f66fe59ce13ad9e46df9，酸奶瓶首排不变、后两排 +3/+6 mm。gapSlot29.kkACcayG 原视图匹配偏移 19.46 mm/4.69° 被拒。独立审计扰动后旧/新深度 -236.39/-217.46 mm。gapFresh29.ywwvjthF 原 144 抓姿 142 无逆解，2 个指尖拒绝。gapPads29.DtAm6txj 超出 8° 候选限制，未执行。gapBound29.nWhFGiFg 和 gapGrip29.KAvE9uxm 通过 -32 mm/-68°/.75/-4° 抓持；gapLift29.sjnmSE07 第 143 子步转动 3.022° 停止。gapMid29.cOLSNnin 和 gapMidGrip29.BKHXCe8n 改 -19 mm/-68°/.81/-8°，末 8 步夹持通过。gapMidLift29.tytZzr4L 竖直抬第 128 子步转动 3.025° 停止，仍触板。两轮均单指 50 N 上限，12 N 预紧。

斜向试抬参数：--host 29 --level 1.0 --side-bottle YogurtDrinkBottle --shelf-bases recovery --row-gap3 --live-outward-refit --raised-withdrawal --search-retreat-corridor --recovery-band yogurt_gap --aisle-lateral-offset-m -0.05 --return-forward-mm 2 --oblique-close-mode encoder --oblique-hold-proof "$a/gapMidGrip29.BKHXCe8n/recovery/full_shelf_visual_readback.json"。2 mm 仅为预演悬停点偏置，非原位验收。

gapOut29.TdJIJtKa 单次求解 0.6 mm 过不了笛卡尔校验，未抬。改为逐节点 FK 误差修正后，gapStep29.bAOPy8n0/recovery/full_shelf_visual_readback.json SHA256 8eea323d5da9237597dd6c0d078c657777589df5d31f52259a23f8ce1b64d120，夹爪轴 [-0.11558,0.92042,0.37346]，整段计划外退 3 mm，26 条指令内第 126 子步停，仍触板，抬高 5.651 mm、相对夹爪滑移 2.201 mm、转动 3.042°，邻件最大位移 0.0045 mm；不优于竖直抬。尚无新架酸奶瓶抬离证据。应在现有 guard 的物理接触审计中记录瓶-层板接触点沿瓶轴的分布及指垫力矩，仅审计不喂控制器，区分支点与夹持偏心。29 远端 29 项、本地 70 项测试通过。

### 96 黑咖啡罐离板验证记录

verticalRelease96.2MrZfROA 报告 d827336671d46b00e589bb0d160062d0d7115b8e315c7b132451a2aec5da8ea2，前 14225 子步一致。第 480 松爪子步失去支撑，仍持物，0 新碰撞、0 越界；已完成 95 条开爪命令，最后左/右 1.399/1.298 N，补偿量 -60.4 微米，未撤手。96 本轮已退出并暂停下一轮扶正。29 SSH sim-node-a 连接中断，未发新任务。

独立无槽传统视觉原深度连续两排实抓：96 runs_96/nofeed_BlackCoffeeCan96.4fofDLLE 和 nofeed_YogurtDrinkBottle96.I3FYriS2。每种一次，原架底部碰撞修正，未启用 row_gap3。目录 work/<SKU>_nudge/sequence.json；nudge 仅沿用场景入口目录名，无扰动。首件实际夹持退架后沿用 evaluate_depth_grasp_sequence 已取件移出工作区协议，后件不复位，原位张爪后重新观测。双视角录像分开，20fps。首排/第二排退架净空黑咖啡罐 35.99/36.31 mm、酸奶瓶 36.28/36.79 mm。非扶正结果，不包括放篮。头腕深度定位，仿真对象几何用于规划碰撞及退出净空反馈。

padMotion96.rEFB9mPl（52d4a565c9db1db2a00e0353660e84d25621b4c303c80291afbf524e7ad9f91e）：实测关节 FK，按距罐底 77% 高度选择两侧指垫参考点，非接触传感器。松爪第 88、89、90 步参考点平均高度相对初值为 -2.18、19.70、85.28 微米，同期关节指令增量近似不变。padVertical96.kOGm9PF0（ca6a28b84d01345c9f27a7ec3459ef6a3fc8d0f3df46cb27820cd0b9bfaa6499）在预紧行程解除 58% 至 78% 时平滑下移 90 微米，完全打开后恢复，五路几何通过；69 项本地测试通过。check_can_release_pair.py 用 centerRelease 和新 recovery 目录对比前缀及触板、碰撞和货位边界。

centerRelease96.VwG1L9Jj/recovery/full_shelf_visual_readback.json SHA256 8c79ebf3e8e90f9494b450a9a2b958d34f26414b4368aa3edbe85bc7070b2379。归档逐步校验：前 14225 个物理子步与 centerFusion 完全一致。实际开爪完成 90 条，末次左右指 1.675/1.542 N。松爪第 451 子步（tick 14675）层板冲量变零，罐底间隙 0.01023 mm，中心相对松爪起始升高 0.03678 mm。451 步均仍夹持，无撤手、无新增商品或非目标手臂接触，邻物最大位移 0.00672 mm。保留层板连续支撑要求。下一步按关节实测 FK 分离末端升高和罐体相对滑移；真值间隙仅审计。

补充：centerBias96.xIMruu4y 从实测到指令的 21 点扫描，右指几何交叠 0.0894 mm 到零，左指 0.2594 到 0.4029 mm。触板后以实测起点确认双指，另扫 25/50/75/100% 指令偏差，仅作碰撞检查；仍禁止接触增加或重触，开爪跟踪残差收紧至 0.2 mrad。68 项本地测试通过。centerEnvelope96.kofgXiyO 离线五路均清空，报告 SHA256 849453d55d9ab555e66934a3d5105e4265c8b797c1cd4810a0c51522df1bc2b1。对应物理仿真目录 centerRelease96.VwG1L9Jj。

centerFusion96.dInPHXSQ/recovery/full_shelf_visual_readback.json SHA256 426b2155fa0397a64221b3480f0359947938cf3d4272cce151a82105d12ddc6d。前12460子步同centerSlow，空中卸力1205子步全程握持、无邻物或层板接触、最大位移0.04346 mm。centerAir96.Y3K0QsEU 单帧腕部0.368°不通过；现减力后、触板后采用双固定头+腕部联合轮廓拟合，历史腕姿按夹爪中点变化补偿，倾角分别0.10058/0.08096°。check_can_air_archive.py 归档及6反例通过；本地67项测试通过。连续下放并支撑59子步，双指实测4.500/4.469 N，grounded_release_geometry_checked。centered_unload_path 的 measured 路径通过；drive 路径第0点只报左指0.40115 mm，右指无虚拟交叠，被 grounded release does not begin from checked bilateral contact 阻止，0条开爪指令，未退手。下一次需用这一份新触板归档离线核对下放末指令角与编码器差值对双指几何影响；保留真实双指、全程接触分离、无新碰撞/重触和原位门槛。旧 --can-unload-screen 仅接受 centerContact，不可当成本轮触板状态。

centerSlow96.eLkna1me/recovery/full_shelf_visual_readback.json SHA256 67405d17f703fff4800a52b0ed3be6329ba54e1a8e069e5aa373dac2e30fe69c，release_substeps.jsonl.gz SHA256 e84eabd9484f1de0d1b1f725599d5adaa39e039efc0041737d75cd2ddafba1ea。release_envelope(slow_unload=True) 仅将预压行程40%至较大指读数+1mm的原指令四等分；保持补偿。65项测试通过。compare_can_release.py 对比 centerBalance，13015个子步前缀、12个相机文件、93个共同指令点一致。旧93/新180指令对应21.40603 mm，新双指5.405/5.412 N；新181指令21.42598 mm，子步13918层板冲量0.009558 N·s，13919归零、罐底间隙0.01655 mm，904个松爪子步均未出界，未松开退手。四分之一速度未解决离板。

下轮建议：保持同一触板保护，改为离板悬停阶段先分段卸载，实时确认持物、滑移、视觉和平衡再重新做下放几何检查。当前 level 后估计离板3.932 mm，双指12.42 N。按180条触板卸力记录 force_n/(jaw_m-drive_m) 的中位数左1000.19、右920.27 N/m，双指驱动有效刚度不对称。以 hover 编码器为输入、假定开度终点42 mm 做离线计算，到 drive 22.365 mm 对中补偿约-0.354 mm，预计两侧约4.4 N；这是外推，不是空中负载验证。需以实际力反馈和实际关节为准，空中不可直接复用地面开爪到分离的路径。

centerBalance96.z6JEOwJs/recovery/full_shelf_visual_readback.json SHA256 ccfeb69bd3349e592c0c461ed13e9364118062e74842b3fbb962c31c29cf1e27，release_substeps.jsonl.gz SHA256 41e45ecc4dd492d72976f59318c1d2f08835ccfa00a1139fd569bde44aee0724。COFFEE_SUPPORT_SHA 路径新增 unload_center_profile 与 centered_unload_path，按触板后左右指编码器半差和公共驱动预压消退比例沿实测左指 FK 轴同步补偿手腕。先审查关节、货架、双指接触分离路径，再执行，完全分离方可复归。单指限值与支撑门槛不变。64 项本地测试通过。

compare_can_release.py 对照 centerContact 与 centerBalance 的 recovery：松爪前13015物理子步全部一致，松爪前465步横向峰值0.27876→0.03914 mm、前后峰值0.18004→0.02915 mm，越界253→0步。新回合第465步层板冲量从0.000479升至0.009705 N·s，第466步原始冲量为零，凸包间隙0.015834 mm，保护停止。93条开爪命令返回，最后双指5.428/5.269 N，尚未松开或退手。两轮失去支撑时接近同一夹持力。下一步保持手腕对中，独立比较低速卸力（重点6 N至分离），检查是否仍有支撑冲击，不能放宽零支撑保护。--can-unload-screen 指向 centerContact，需联合 --can-level-screen 和 --can-home-screen centerLive 的原参数，离线检查入口已写未实跑。

centerContact96.igI2pjmk/recovery/full_shelf_visual_readback.json SHA256 dc927a9c698140e8f86b54d6cc1175a9c72353e9f582f8ac0e9414252d38fc91。与 centerUnload 12 个闭爪至下放 NPZ 相同。audit_can_unload.py 读取 recovery 目录，校验 release_substeps.jsonl.gz SHA256 4a05d93e8ab791f3b6288587fdfbf96d7982aa19b65847475c86aae7124ba91c、13480 连续子步及原始接触。前排碰撞实体后缀 BlackCoffeeCan:0:2:6:0，:1 是第二排。全回合子步13478/13479/13480层板原始冲量0.00100221/0.00939647/0 N·s，同步末态碰撞凸包最低点间隙0.626/1.108/16.695微米，接触点缓存距离0.715/0.656/1.132微米。保护有真实微离板依据，不能忽略零冲量。

更早的偏移：松爪465物理子步内，两指编码器半差0.550→0.241 mm，实际罐体位移[+0.279,-0.178,+0.015] mm，倾角0.201→0.198°。仿真事后审计原位Y带[-225.010864,-224.853675] mm，初始-224.932787，松爪子步213首次越界，末态-225.111276。下一步优先检查夹持对中、耦合夹爪卸力时中心移动；控制只用标定与视觉/编码器，禁止用审计位姿纠偏；保留碰撞、持续支撑及原位验收。

centerUnload96.Dh5YTijd/recovery/full_shelf_visual_readback.json SHA256 373c6f68f4d3308958f82c525c93c441f97ba140806aeeb82b4dca0ee1815a45。至触板的12份 recipe NPZ 与 centerDeck 原样一致。check_can_grounded_archive.py 复核归档及9个反例，均通过。实际触板后62子步支撑，过道、校正后两次传播结果分别经双固定视角验证、腕部范围核对及碰撞支撑投影核对，开爪几何检查通过。92条开爪指令返回，最后两指5.475/5.501 N。子步13478/13479层板冲量0.0010022/0.0093965 N·s，13480没有有效支撑，停止，未完全松爪或退手。原始点日志只跟踪邻物，无法判定是否弹离。下一次启用 can_land_sha 全子步日志与目标-层板原始接触距离，保持连续支撑门槛。

centerDeck96.X5lUWIeY/recovery/full_shelf_visual_readback.json SHA256 2f461b9522f5c0754d6c0ed6c15c29a992c6eba550ab44892ba99028bdb3a976。96 连续回合降到原位层板，descent.trace 99 条，support_ticks 62，release_commands 0。held_at_deck_contact，腕部 286/288 命中，当前与向下 6 mm 得分均 282.7，单帧未通过。腕部拟合倾角 0.131°，仿真审计约 0.201°，邻罐峰值位移 0.00672 mm。

recipe_lower.npz 离线对照：直接采用触板腕部拟合，固定视角 28/30、37/39；由 recipe_return_aisle 与 recipe_level 两个已核验视角各自通过腕部刚体变换前推至触板，得到 [153.220,-224.931,979.937] 和 [153.276,-224.892,979.872] mm，两个估计各自通过固定相机 30/30、39/39，Z 偏移 ±1 和 ±6 mm 均不能全过。后续须单独验证接触后的双参考深度判别、支撑投影和反例，保留原位区、持续接触、稳定松爪和退手验收。尚未完成独立站稳。

独立间距对照，首排不变，二/三排分别后移 3/6 mm。下列目录均在 runs_96 下，证据为各自的 recovery/full_shelf_visual_readback.json。

* centerLanding96.1skFErGP（f59ffabdb5fe7a6f5587a52a3229d799e20c1e460d58927f2396d3f083a2893f）：回架悬停后规划校正 72 步，下放 4.15 mm，几何检查通过。
* centerLive96.X6PtM3gW（0a3fbe4dc9974539ee82ffe375427a21e147fffce7dd5ed7ac463bcbf4c92762）：连续仿真执行完校正，1.394° 到 0.092°，腕部单帧高度歧义，保持夹持停止。邻罐峰值位移 0.00672 mm。
* centerSupport96.5YgUuJH6（13923ff09151d088044b81680867f5d6214f25913a98562ff07f7a14d0b611d7）：--can-home-screen 指向 centerLive 的归档，搭配 --can-level-screen。过道腕姿推算误差 0.0944 mm/0.125°，两个固定视角深度分别命中 30、41 点。按校正后实测关节角做离线下放 4.082 mm、17 段及开爪退出检查通过。--can-support-proof 与 --can-land-proof 联用只扩展空中校正后的多视角复核，接触后仍须独立检查。

3 mm 中心抓点回架实测：centerReturn96.LmQVideb/recovery/full_shelf_visual_readback.json SHA256 252e7cf33b2fbf069df398339be87bba89578dd40d7faedcb8e38f9da01949d9。回架732指令，腕部323/325匹配，向下6 mm假设比分差8.75，can return wrist unresolved，在悬停处拒绝；未下放。recipe_return_aisle/hover.npz 后验复核：过道已核验腕姿推算与当前拟合相差0.119 mm、0.208°；头部、右头1mm深度命中数分别29/29、41/41，±6 mm假设各15/21、27/24。两帧配合固定视角的几何复核在±1、±6 mm、缺头部、重复视角、头部深度+6 mm共七个反例均拒绝。paired_hover_witness 只用于静态几何验证，不作放手授权。

3 mm 间距中心抓点：centerExit96.p0roXQhh/recovery/full_shelf_visual_readback.json SHA256 4e3dff650ac2a759224eee4038b342111309a07ada9af3ccb2a19cfe2aeca494。实升26.067 mm，312条水平退架、112条过道抬升、612条转正，腕部角度1.423°、离线仿真角度1.493°，最大滑移0.300 mm，邻物最大位移0.0052 mm。原回程扫掠无碰撞但最大倾角12.81°超过8°。centerBridge96.NdXiyeHb SHA256 d415af6b054a92c96514ddec543db2b2b0005e821d32be2173aa8ff78f13356c 按83点直立回程和转正末帧指宽复算，取消原8 mm向外偏移，最大倾角1.390°，预测底心相对原位偏移[0.284,-0.485]mm。仅规划，三路原深度带[-225.011,-224.854]mm。

3 mm 对照版新进展（仅96）：gapClose96.WibNzTfs 闭爪8/8，gapLoad96.DAYnEROE 偏罐底16 mm、12 N试提22条指令时仍触板，夹内转3.014°拒绝；gapPair96.tq9VTUMZ 38 N目标未达，实测28.76/28.13 N左指位移达到1.50 mm保护。改为距中心4 mm，保留-69°、.77插入比例，gapCenter96.TVBakOOT SHA256 7cb4d68d61b641597f6892b40e460b5016f97a6f408b9d9e857575df71c66f36，centerClose96.ehaD9PoU 8/8，centerLoad96.rnS1FjES/recovery/full_shelf_visual_readback.json SHA256 4845e9f9a64bc96e00381f5b4792b134f12a1dd92996483a362638ddbb7c9267，--row-gap3 --can-quiet --gap-center --can-axis-close 指向 gapCenter --can-load-proof 指向 centerClose。12 N试提53指令，上移7.409 mm、连续217子步离板、滑移0.131 mm、相对转角0°，邻物峰值0.004 mm。下一步按 gapCenter 的真实 prefix_arm_paths_rad 及 aisle_waypoints 验证带载退架与转正；该版不使用旧五段路径。后续仍须走直立回架、原位下放、松爪退臂和稳定验证。

原版放回：coffeeHome96.9GqJrf2p SHA256 0016244fff5b0bdf08614d5b6125648a52e2bc9ae0e472e4c1c09687d507f3a5，原位及横向偏差通过，向内1 mm与第二罐重叠0.878 mm，1205个加1 mm候选全被拒。edgeBounds96.dnu8ZcYq/clearance/base_readback.json SHA256 12444c68c9940f4d536e86a1949ad8593a2955992eee3fa1cb44bd3deae9f972，静置后原深度向内1 mm、首件完全直立、相对现位置横向±2 mm，以首件截面内切圆与后件凸包边点或同高内切圆证明30/36列任意偏航均有相交；其余不保证可行。采集标定禁止外推深度。

独立 --row-gap3（用户已批准）：内存场景快照前移动后两排 +3/+6 mm，第一排、场景资产、初始关节和站位不改。gapSupport96.b5E9jh11/clearance/base_readback.json SHA256 5b9b320609ce9414965726eef0f06efb96a492be5b7d23e7c28e7cc143197a35，静置12秒108件末态最大倾角0.836°，36列最小向内净空2.730 mm，后两排支撑完整。原首排有部分底面越过前缘，gapPlan96.8mfDWigt 检查全部底心距边缘至少8.228 mm。gapHome96.oLjElZjr 5步已经倒84°，gapPlan 第2步表面不足。第4步建立连续轴，第5步加三路远端可见复核，10至20步移动3.10 mm，故延长至100步并保留最后四个稳定区间。gapStable96.1kdRYFMh SHA256 5344248519ecc2889ff7c196c9c49ed245f70c342c7da388af317a529661077a 通过几何筛查，新分支 lift/withdraw_while_horizontal/raise_in_aisle/right_in_aisle，节点数6/15/5/30，bridge_samples=75；不复用原版路径。

实测回悬停：coffeeReturn96.V4x6K7d9/recovery/full_shelf_visual_readback.json SHA256 cfe05d172b8598f7c526014bfdcb8af7ec4bf62c319e5f02b683802922a2bc48。--can-snapshot 传 coffeeExit96.dvBaMY9k 且 --can-return-proof 传 coffeeHover96.AlzRtPWr，连续重放。转正末帧实测指宽 26.291/27.484 mm。coffee_held_hover，回程 1314 条控制，单指采样峰值 12.540 N，最大滑移 0.338 mm，邻物峰值 0.00973 mm。腕部 CAD 倾角 0.167°，底心 [152.568,-233.252,982.959] mm。当前保持，未下放或开爪。时序终止，无后台进程需接续。

原位测量独立离线：通用 home_from_views 三路可信点不足。can_axis_sequence.upright_can_reference 仅用于标定层板已知、原罐直立的仿真，基于 coffeeExit96.dvBaMY9k/upright 观测三路 58/55/114 点，深度观测带 [-225.011,-224.854] mm。腕部投影边缘有 1/2 个冲突像素（拟合前/后），半像素采样跨到轮廓外。五个反例拒绝：缺腕部、重复头相机、腕部全图+6 mm、空深度、腕部轮廓内部单点+71 mm。未用于控制，下一步在 coffeeReturn96 原始观测复核，并检查悬停后向内约 8.24 mm 的携物扫掠、后罐净空、层板支撑和开爪路径，不能在临时悬停点松爪。

后续实测：coffeeExit96.dvBaMY9k/recovery/full_shelf_visual_readback.json SHA256 b10f7497e5950274aea8a6cd83d1f53aae3affa615025232fa93200cfa18e0dd。coffee_held_upright，实升 26.174 mm，退架五段 92/112/92/72/112 指令，过道转正 632 指令。转正后腕部估计 0.500°，仿真审计 0.183°，末段峰值滑移 0.324 mm，邻物最大位移 0.00677 mm。未放回。原回程预测 81.60° 倾角且关节裕量 -0.000353 rad，货架臂段净空通过。

离线 --can-snapshot 使用转正末帧臂角及预紧末帧指宽，未执行回程。coffeeBridge96.sWa3N4Ec 保持直立但前臂旋转越限；coffeeRelief96.Zn1beL8h 在第 189 点前后平滑让位 0.002353 rad 后关节通过，但第 415 扫掠样本与第二罐重叠 0.2 mm。coffeeHover96.AlzRtPWr SHA256 b2ca6e61bb7986ec100eb2512626ee517de02d809299c67ccdf7c65e70c556fa 加 front_offset_m=.008 后 snapshot_geometry_only，最大倾角 0.807°，测量/指令限位裕量 0.000771/0.001460 rad。下一步用实际夹指宽复查、带载回悬停、核对允许落点、松手和退爪后稳定；不得在临时偏置处直接释放。

- 修正底面模式 recovery，BlackCoffeeCan [3,7,1]，侧向扰动 1.0。连续 RGB-D 跟踪罐轴，低位斜向接近 canShelf96.tNqScKq4，轴向 -16 mm、-69°，canQuiet96.tmRcioa4 复核同一路径。未放宽机械臂货架约束。
- coffeeClose96.V9LHGpmW 与静止对照 coffeeStill96.Dk6VDQPR 均在第 8 步检出远处 2L 芬达位移 1.726 mm，仅接触层板。改用扰动前 300 步静置，最后 40 步全架平移和转角变化各不超过 0.1 mm 和 0.1°，保留邻物 1.5 mm 门槛。coffeeReady96.mxbVbHfB 粗腕部校验拒绝，coffeeExact96.Cl2oFmxs 用仿真 CAD 环面复核后夹持 8/8，通过闭爪。
- coffeeLoad96.eb2n7wHL 在接近前因局部变量 water_clamp 未赋值中断，改为检查输入 continuous_water。coffeeLoadFix96.z88qUh8c/recovery/full_shelf_visual_readback.json SHA256 d6e76c21d4543b04f6c213d11200ccbbe3d39b6080198b82b4947ffc11611e53，trial_lift_verified。93 步预紧、腕部复核、53 步试提，动作记录左右指峰值 12.812/12.280 N，单指上限 50 N。上移 7.512 mm，连续 217 子步离板，末端滑移 0.118 mm，邻物最大位移 0.00675 mm。仅通过短试提，仍需带载退架、转正、回放和松手稳定验证。29 SSH 仍关闭。

2026-12-14 黑咖啡罐：96 coffeeFixed96.LXtvM1IK/recovery/full_shelf_visual_readback.json SHA256 8df87f259399fa07f5c32a88e4274b14c58e66e3ab54575c39ed317cf09a4a92，修正满架、第三层第七列。单帧 no_verified_grasp_pose，未执行抓取。F盘 can_axis_sequence.py 在96该回合归档上独立验证：以 upright 和 disturbed_{005,010,020,040,060,080} 相机深度、原始搜索区、CAD RadialProfile 和 ring_profile 分辨罐底。静止后罐底与事后真值差1.453mm；远端3视角可见点12+14+27全部匹配，遮挡25点排除。罐底x=185.49，罐顶x=290.29，搜索区上界243.00mm；未扩大机械臂活动范围。旧 coffee_light_payload 和 coffee_active_end 首个拟合近水平，缺中间运动证据，拒绝。当前仅独立离线诊断，未集成动作。下一步做靠近罐底的货列内抓取几何、轴向力矩与带载上提预检。29 SSH仍断开。

96 芬达2L（第三层第三列）使用原货架 RoboBenchMart/assets/preprocessed/fanta_naranja_2l_rotated.glb，SHA256 6fe7cdc705cf485ead64cab84d0428be0c158f5a2d00b2239fcaab8da5d42812。仅模拟肩部侧冲击观测或几何筛查，非实际臂碰撞。fantaPilot96.WSEVKhNv 首瓶坠地，后瓶被误选，0/186像素来自首瓶，原倾角门禁未执行动作；fantaTrack96.v42FTifq 同扰动复验，4次缺少拟合且后瓶越过首排后界，在动作前拒绝。fantaThreeQuarter96.cEa8cTfG 同样掉架；fantaHalf96.xAQF5TE4 首瓶自行回正，三路前半货位估计位置偏差中位向量长度0.175mm、倾角0.047至0.123度。新增 front_rest_check 已离线回放三组，只有半强度进入 front_upright_no_action，不计主动恢复。三组均无接近或闭爪。55项单测通过。酸奶瓶临时放手确认仍待回复，29 SSH仍无法连接。

96 withdrawGrid96.9y3wgccF/recovery/full_shelf_visual_readback.json SHA256 cea09b3bbeec066b36646d09453fb1b964eb7de5a26af35ee2da5e25d173e031，临时点25mm撤手预检，实测和驱动各90步×25姿态。外层 withdrawal_rejected 是离线汇总状态比较错误（audit_pad_envelope=True 时应匹配 pad_envelope_audit_passed），原件保留，本地已修正。该检查不能下发虚拟指垫位置，也不授权临时点实际松爪。

2026-12-14 原位复核：96 slotGrid96.LnKv1XGH/recovery/full_shelf_visual_readback.json SHA256 f6f7cbfc5eb24cabc43b39e104dfac360b4c3f776ecc9f214c9106831a478479。实测悬停姿态下，在原深度带靠过道一侧，横向相对货位中心[-2,-1,0,1,2]mm × yaw -30至30度步长0.25，1205个均无碰撞，加1mm向内误差则1205个均碰第二瓶。独立静置 clearance96.ELNWUv0w/clearance/base_readback.json：初始酸奶瓶向内0.2408mm即接触，全架36列中仅2L芬达初始向内净空>=1mm。两种测量的初始姿态不同。未改动货架、验收带或误差标准；临时点实际松爪实验待确认。

2026-12-14 接触复核：96 groundedDeck96.HFZCb2O1/recovery/full_shelf_visual_readback.json SHA256 581d6d11b2754ae0e60cbe9096dffbbbb74c23ce59a4cbeec46ffb9004c4791d，基于 triHeight96.kujzUNLq 的 --landing-recipe 及其 SHA 和 recipe_lower、recipe_home 哈希，独立离线几何，不是新动作。双头相机近场层板152/94个点，拟合高度1.379808355、1.379854876m；瓶身拟合与腕传播×标定和两个拟合平面共6次检查，修正瓶底高度偏差-0.0314至-0.1234mm，实际允许±0.4mm。张爪四组几何各367样本通过，实际张爪指令0。stage_contact_check 仅在临时点有持续支撑时允许用两路独立层板和碰撞底形消除轴向歧义，现场尚未重跑；存档深度+替代圆柱体反例±1/6毫米、缺相机、重复相机、短支撑均拒绝。临时点仍不授权放手。下一步核查原位第二瓶净空和实测深度带；不得直接用临时位置冒充原货位。29 SSH仍未恢复。

2026-12-14 最新实测：96 runs_96/triHeight96.kujzUNLq/recovery/full_shelf_visual_readback.json SHA256 4e963c1acfbfadd93a52eed37cc4f834dd6de6f28bb92950a936bf2adcd72483。原 --live-stage96 命令，新版 full_shelf_recipe_close96.supported_stage_height 与 full_shelf_temporal_track.height_witness 仅临时点下放前增加同步三视角复核，原腕部判据不改；24个NPZ和上轮哈希一致。拟合与传播两组均确认，3/1mm容差对向下6mm假设三路总分差36/63.5、37.65/66.4。存档±1、1.5、2、3、6mm错位均拒绝；54项单测通过。

下放132步，支撑61子步，双指未放开，held_at_deck_contact；核验18520子步无额外臂接触和新增物体接触，邻物峰值0.00728mm，物理倾角0.11535°，y=-226.374mm（临时点，未入原带）。recipe_lower.npz 腕部241/241匹配，但向下6mm同分；双头分别51/48匹配，向下6mm分差11.5/13。三视角现有判据也拒绝。接触后视觉拟合与腕传播位置差0.0214mm，角差0.0571°。下一步独立核验视觉估计层板平面、瓶底几何和持续支撑能否排除穿透假设；保留临时点禁开爪，勿用物理真值控制。未验证撤手站稳。29 SSH仍断开。

最新：96 已执行 --live-stage96，勿重复启动旧回架试验。liveStage96.jcavbRAz/recovery/full_shelf_visual_readback.json SHA256 f276730407a02befe072273eb3cca15fd6f81fcb2e681a4270fb288cee0ec9cf。YogurtDrinkBottle 回架调平后在原深度范围外侧2mm的临时点悬停，物理倾角0.103°，17800子步无非目标臂接触和新增商品接触，邻物峰值0.00726mm。276步双指通过，12.36–12.40N。未下放、未开爪，不能记作恢复成功。腕部向下6mm备择差7.1分，要求30，原门槛保持。后续先改善下放前的高度观测，临时点不得直接放手。离线张爪包络检查只作预检。

离线对照 recipe_level.npz / recipe_home.npz：用后帧腕部外参乘以前帧外参逆，传播调平拟合，后帧拟合差0.0284mm、轴差0.0641°。用原始腕深度加0.5mm量化中点，与CAD径向渲染对比；仅取两假设均有投影、预测深度差>1mm、至少一方误差<3mm的有效点。对向下6mm假设，调平70/70、送回18/18支持无下滑；送回两假设中位残差0.201/2.842mm。对向上6mm，116/116及53/53支持原高度。局部证据，不能替代单帧门禁。29 SSH仍报 Connection closed by UNKNOWN port 65535，存储I/O故障待核实。

96 独立继续：exitEncoder96.3z87SuEv SHA256 a53ee04ae4bd7bb819d91457b1020b2753dd6dc67658856110ff38ac84a11a74，七段624步全部双指通过。turnEncoder96.D6G7UTJd SHA256 dd48965de69837149379eea5db2a654045fcfca97171ea1260fdfd4fb58a3e22，632步转正，视觉0.215°、物理审计0.464°，掌内滑移0.230mm，邻物峰值0.00492mm。旧路线65.24°未执行。bridgeEncoder96.OBMJ7WyI 缺 wine_release_bias29.py，补齐依赖后 bridgeDep96.gZwn3PME SHA256 3e59ad968958410d4861ae609b7ca6d8933d3c041e39c9cedfffe4f97dc1b6c7 只做几何预检，峰值0.2334°，最小关节余量0.00971rad。下一步96实际带载回架，先检查锁、GPU及是否已有执行结果，部署含 wine_release_bias29.py 的新版，基于下面96退架参数增补  --oblique-turn-proof "$a/exitEncoder96.3z87SuEv/recovery/full_shelf_visual_readback.json" --oblique-turn-sha256 a53ee04ae4bd7bb819d91457b1020b2753dd6dc67658856110ff38ac84a11a74 --oblique-return-proof "$a/turnEncoder96.D6G7UTJd/recovery/full_shelf_visual_readback.json" --oblique-bridge-proof "$a/bridgeDep96.gZwn3PME/recovery/full_shelf_visual_readback.json"。仍待落架释放和站稳。

96 独立复验：29 的 SSH 仍在密钥交换阶段中断。96 使用 runs_96/align.qVBNScVH/work/aligned_stations.json SHA256 f8e392903d2ea995978654adc3da530a4b82c5607e8bb21d2b578ed245f44878。以下均相对于 runs_96，各记录为 recovery/full_shelf_visual_readback.json。encoderCheck96.lpVDScjj SHA256 12385ad7940f2344def8e7a917832e980c10431012492f738b3bb7449a1436d8 末8帧双指夹稳；trialEncoder96.gaqiAZNn SHA256 8dc92b655767aa0b05bf6633ac9ddb52d58f1db387dc1f8382b330c276661362 53步试提6.616mm；fullEncoder96.ZmxVp4Yd SHA256 c98e4988d69559d473fb09ccd145101bd05231d36056ef2457231bd60a932b51 连续133步完整抬升25.274mm，滑移0.351mm，离板连续595子步。仅作为96的夹持与退架前置凭证。

96 编码器退架参数：--host 96 --level 1.0 --side-bottle YogurtDrinkBottle --shelf-bases recovery --live-outward-refit --raised-withdrawal --search-retreat-corridor --aisle-lateral-offset-m -0.05 --return-forward-mm 2 --recovery-band base_oblique --oblique-close-mode encoder --oblique-hold-proof "$a/encoderCheck96.lpVDScjj/recovery/full_shelf_visual_readback.json" --oblique-lift-proof "$a/trialEncoder96.gaqiAZNn/recovery/full_shelf_visual_readback.json" --oblique-retreat-proof "$a/fullEncoder96.ZmxVp4Yd/recovery/full_shelf_visual_readback.json"

29 stageLive29.ythvFDqV 在下述悬停命令加 --oblique-hover-proof "$a/hoverHD29.vPV2VyKJ/recovery/full_shelf_visual_readback.json" --oblique-stage-proof "$a/stageBound29.xcqPM38c/recovery/full_shelf_visual_readback.json"。实际试验仅允许暂存点持物下放，不准松爪。PID693362（历史参考）最后核对05:33见 recipe_retreat_07.npz。随后 SSH 返回码1，bash: line 22: /usr/bin/tail: Input/output error，/usr/bin/cut: Input/output error。跳板 server32 ping 192.0.2.77 2/2，SSH kex_exchange_identification: Connection closed by remote host。结果未知。先核对29系统存储与挂载、内核I/O日志、进程/锁、recovery.log、recovery/full_shelf_visual_readback.json、release_substeps.jsonl.gz 的读回及哈希，再判断是否需要重做，不直接重启实验。

29 与 96 的 recovery_v01/shelf_calibration.json SHA256 均为 2d798aa609a21668c2d468d859be68ecc6621f3a0fbd58f8dc73fe0784d10971，passive/base_readback.json 均为 19be69c9e99a623dda00e637c4d0db3267a8a74f9f13fa40a6a99bf0e0e43f0a。96 runs_96/clearance96.ELNWUv0w/clearance/base_readback.json（98644722112e339a82178aa7f5d302bb78645e2dd9921514ead2ca61dee6355e）：静置12秒后各首件保持姿态，两个实载凸包的平面不等式联合求解首件沿货架+Y首次接触次件的距离。35/36列不超过1mm，酸奶瓶0.2408mm，可乐0.0005mm，芬达2.465mm。小于0.001mm的微小负值视为近贴合，不作真实穿透证据。仅离线审计。

29 原位 slotOb29.Bx0aIZr7/recovery/full_shelf_visual_readback.json SHA256 edbe8592528036b491a395627b49192ebf7d521df757a45e05a9d7d93038adff：双视角原始y范围[-224.32947,-224.14371]mm，x=1081.432±2mm。原始深度入口在+1mm假设下与次瓶干涉。向过道2mm是暂存点，不属于原货位验收带。stageOb29.JoLXkF0X 8°转腕驱动扫掠拒绝，其余四条送入通过，开爪前单指拒绝。stageBound29.xcqPM38c/recovery/full_shelf_visual_readback.json SHA256 58926b531409dc44a7b233cbb18d8668cd45afd0a29600b1a89fa411d09fa8eb，--oblique-stage-check --stage-pad-boundary 代替下述 --oblique-pad-audit。0°直送，下降5.4346mm，5个偏移各验证指垫边界和原指距净空、每种5个落稳姿态。仅允许持物下放，禁止用虚拟指令松爪。50项回归通过。

29 padSweep29.BJLMsIfs/recovery/full_shelf_visual_readback.json SHA256 d457b82b4d1edcb9bc3ed3f483d0084ba890cb4a527b61cd3d230008ff6d820f。用下述 levelOb29 快照、--shelf-bases recovery --oblique-pad-audit --landing-recipe "$a/levelOb29.1v4yZbOu/recovery/full_shelf_visual_readback.json" --landing-recipe-sha256 5ba664bbf7e07e3455c6cfc7afc02017c0891ad337eaa662b0e56cf1c06c29e7，不传 live-outward-refit 或 raised-withdrawal 等现场参数。无机械臂指令。腕部径向拟合没有绕瓶轴的角度自由度，外观48等分，仿真真实姿态仅作离线对照。悬停固定视觉中心和瓶轴，0.5°步长整圈720点，实测指距12点未识别双指；虚拟双指各内移0.25mm后均识别，深度0.122至0.805mm。原指距 paired 拒绝，虚拟指距仅在视觉朝向下做完整落架检查，下降5.4345mm、5种随动和4种固定误差检查、13节点撤手通过。仍未下放。下步应保持真实夹持指令，以实际双指力及独立固定误差净空检查约束接触包络，不能把虚拟指距直接作为物理指令或真值回填。

最新 29 levelOb29.1v4yZbOu/recovery/full_shelf_visual_readback.json SHA256 5ba664bbf7e07e3455c6cfc7afc02017c0891ad337eaa662b0e56cf1c06c29e7。下述悬停复验及调平已执行。retreat、return_trace、return_preview 与高清轮完全一致。36步调平 level_verified，视觉0.1114°、CAD拟合0.0986°、审计0.12195°。实测左12.368N右12.392N均通过。修正碰撞凸包已用于支撑检查。预计下降5.2845mm，三种几何预检均在开爪第0样本仅识别左指0.284mm，grounded release does not begin from checked bilateral contact，未执行下降或松爪。下一步核对同一时刻指垫几何、夹持形变和腕部估计误差，保持双指接触门槛。

29 hoverHD29.vPV2VyKJ/recovery/full_shelf_visual_readback.json SHA256 bfa22f6283bef2cf6043b9aec0126802bbf43df8216df5708269980a30d010a6。108件实载底面倾角均为0，102件修正。yogurt_held_hover 回架1362步双指连续通过，12.29至12.40N，腕部精拟合0.594°，物理审计0.537°，邻物峰值0.00723mm，未落架松爪。侧面录像3329帧，中间绕行时瓶子部分出画。下一步沿用下列回架参数，额外加 --oblique-hover-proof "$a/hoverHD29.vPV2VyKJ/recovery/full_shelf_visual_readback.json"；使用本地新版 short_bottle_trial96.py、shelf_base_repair.py、full_shelf_recipe_close96.py。视觉拟合保留原始CAD，调平及支撑检查使用物体局部修正碰撞凸包。新入口只增加调平与几何预检，尚未实测。

29 turnOblique29.lLBJJt0p/recovery/full_shelf_visual_readback.json SHA256 7ec9386864a1120c623792a5dff36798923e4f7662464c65be72e6947c5537a5。七段退架后632条转正控制，yogurt_held_upright，视觉0.215°，独立物理审计0.464°，末端滑移0.230mm，邻物峰值0.00492mm。原回架路径峰值65.24°未执行。96 pairLand96.FnTqNGaD 的指垫随动+固定误差检查通过，仅为独立几何检查，不作29释放凭据。29 obBridge29.SqdebO6S 因腕屈伸越限拒绝；194路点连接段内节点加0.012rad余量后，obMargin29.YSj8iNrA/recovery/full_shelf_visual_readback.json SHA256 35d0c025f4b041572103742a676faf2725d9de146c2e0077d536a983f97c0c5d，预测最大0.233°，最小关节余量0.00971rad，连接段最小净空21.95mm。未实际回架和松爪。

下一步29：用全套新版，额外部署 rear_hd_record.py、probe_disturbance.py，设置 RECOVERY_CONTINUOUS_HD=1，注意检查空间和录像（recovery_hd，从扰动前开始，20Hz）。沿用 --shelf-bases recovery --live-outward-refit --raised-withdrawal --search-retreat-corridor --recovery-band base_oblique --aisle-lateral-offset-m -0.05 --return-forward-mm 2 --oblique-close-mode encoder --oblique-hold-proof "$a/encoderCheck29.fIbBLy8v/recovery/full_shelf_visual_readback.json" --oblique-lift-proof "$a/liftOblique29.Xe6NvRGG/recovery/full_shelf_visual_readback.json" --oblique-retreat-proof "$a/upOblique29.rhiN7YJ1/recovery/full_shelf_visual_readback.json" --oblique-turn-proof "$a/exitOblique29.3dBPdpWS/recovery/full_shelf_visual_readback.json" --oblique-turn-sha256 8f4120ef9e59d19c31a780cb0fd98602377cf2fd78656133f4660684a298fde7 --oblique-return-proof "$a/turnOblique29.lLBJJt0p/recovery/full_shelf_visual_readback.json" --oblique-bridge-proof "$a/obMargin29.YSj8iNrA/recovery/full_shelf_visual_readback.json"。新入口将重新检查现场腕部观测和整条轨迹，只执行到悬停。48项回归通过。

最新：29 已在修正满架上通过静态夹持、抬升及七段退架。96 balanceCheck96.myQ4w8wC 对中夹稳，但 liftOblique96.0dva67cL 无预紧第17步停止。29 encoderCheck29.fIbBLy8v 编码器夹持后 liftOblique29.Xe6NvRGG 12N预紧短提通过，upOblique29.rhiN7YJ1 全提25.27mm，exitOblique29.3dBPdpWS/recovery/full_shelf_visual_readback.json (SHA256 8f4120ef9e59d19c31a780cb0fd98602377cf2fd78656133f4660684a298fde7) 624步双指通过，末段滑移0.295mm、邻物最大位移0.00492mm。所有路径位于29 audits/recovery_v02 下。未验收转正、放回、撤手。

下一步转正：用29最新版 short_bottle_trial96.py、full_shelf_recipe_close96.py、full_shelf_supported_transfer.py、shelf_base_repair.py、visual_closure.py 等独立部署。沿用下述侧退参数，增加 --oblique-close-mode encoder --oblique-hold-proof "$a/encoderCheck29.fIbBLy8v/recovery/full_shelf_visual_readback.json" --oblique-lift-proof "$a/liftOblique29.Xe6NvRGG/recovery/full_shelf_visual_readback.json" --oblique-retreat-proof "$a/upOblique29.rhiN7YJ1/recovery/full_shelf_visual_readback.json" --oblique-turn-proof "$a/exitOblique29.3dBPdpWS/recovery/full_shelf_visual_readback.json" --oblique-turn-sha256 8f4120ef9e59d19c31a780cb0fd98602377cf2fd78656133f4660684a298fde7。用实际 waypoints 7 段退架 + 第 8 段转正；旧8段路线仍支持。48项单测通过。

后续实测：29 shallow29.7g7xJKlv（144 IK 失败）、top29.eJU4vfKQ（144 IK 失败）、96 tilt96.AqxeH5E0（96 IK 失败）。96 oblique96.tLXYCVwD/recovery 首次通过斜向几何，SHA256 6e6811e277134ab510c6a3fc2e14e20e5e6ffde2c47f4d3fb1307e84135e85b9，candidate 51：-19 mm、-68°、jaw_side 1、0.67 半径、-8°。29 obliqueClose29.FzMvOk7M 直退终点不通。参数 --shelf-bases recovery --live-outward-refit --raised-withdrawal --search-retreat-corridor --recovery-band base_oblique --aisle-lateral-offset-m -0.05 --return-forward-mm 2，仅预览侧退，执行到闭爪。29 sideClose29.1ubrboLG 实际接近293、闭爪63，末帧0.495/0.641 N，最后8帧均未夹稳。trimClose29.5M67xKqS 和 boundClose29.qeVzPCNl 在微调前分别因 +1/-1 mm 假设不满足双指接触停止，未执行微调。不要把几何预览说成已试提。

96 sideLand96.1qDir9Su、refineLand96.QTLHVm3J 用上述同版候选检查放回。后者每指收窄0.25 mm通过搬运几何；3种下降高度×9条撤手路线，18条开爪前双指接触不足，9条IK不连续。下一步核对视觉中心、指垫与碰撞体的接触区间和实际编码器，勿降低保护或沿用旧瓶底的提起回执。

后续新扶正试验使用 short_bottle_trial96.py --shelf-bases recovery，部署时同时带上 shelf_base_repair.py、bottle_base_probe.py。旧单瓶 flat-screen / flat-passive 不叠加。原资产不改；未传参数的旧实验仍使用原版。新碰撞体须重新审核抓姿与后续路径，不复用旧放回结论。

在创建 PhysX 动态商品时将倾角超过 0.01° 的底面附近 1.7 mm 内凸包顶点降至原最低面，复查底宽、倾角、边界；保留渲染、质量、质心和惯量。36 类中 34 类共 102 件修改，GenericRedWineBottle、DuffBeerCan 保留。--shelf-bases reference / passive 仅静置，100 Hz × 1200 步，读 base_readback.json。

29 audits/recovery_v02/bases29.eLNTbyMY/{reference,passive}；96 runs_96/bases96.kc9x63YM/passive。末帧超过 1° 从 58 降至 0，期间超过 1° 从 67 降至 7。修正后芬达峰值 4.889°，非全程静止。29 bases29.9pKYBU0o/recovery 和 96 bases96.7JXZF0MD/recovery 均为 no_admitted_grasp，详见 full_shelf_visual_readback.json；29 新抓姿 108 次 IK 失败，54 次记录 mixed_shelf。保留原保护，下一步从新倒姿检查夹爪与腕部净空。

### 29、96 满架侧倒跨商品预检

两台主机使用 shared_wall_batch.py 分组，在已修碰撞体、后两排 +3/+6 mm 的满架上逐站复位，外力向右侧倒；不是机械臂主动碰倒。fallen_transfer.py 用初始和早期深度帧判断倒向，拟合倒伏轮廓，重投影排错。外部评分在规划后读取真值。30 种规则旋转体各一次，非完整 36 种。5 瓶 1 罐脱离层板不出动作，剩余 24 种轴向最大误差小于 0.78 度，原点最大误差约 2.53 mm。

首轮 wideShard29.cePD1jLG / wideShard96.voUQi9d0 仅 3 罐通过接近。新一轮 retreatShard29.KVecjDJI / retreatShard96.GmhYOIld 将抓取带移至中点偏底 10/20/30 mm，先横向持物退架再翻正。查看 vision/*_tip/dry_grasp.json，不能只看顶层 readback 哈希。两轮均为纯几何预检，实际抓取命令 0。29 苹果汁、康普茶通过接近但退架端点或路径被拒。96 有 10 罐通过接近，其中 3 种邻物接触、1 种抬升 IK、2 种退架通道失败，ColaZeroCan、BlackCoffeeCan、MilkCoffeeCan、WheatBeerCan 规划完成架外翻正，未接通放回。未放宽原位、力、邻物与全臂约束。

29 定向独立复核 yawShard29.wJoM9o0p/vision/ColaZeroCan_tip/dry_grasp.json SHA256 105e7d8bf29e7254e92c39794260225c5f9ddeba9926526fd09a15ef605be38f，开爪路径通过，偏底 20 mm、-68 度、jaw_side +1、0.81 半径、倾斜 -8 度，架外翻正后定中心 +30 度，80+65 个关节采样点、290 个扫描样本通过。仅到悬停，下一步验证实际闭爪承重、运动跟随、落放松爪与撤离。BlackCoffeeCan 原方向回程 IK 失败，其余方向转腕跳变或 IK 失败。仅定向复测，不合并为原批次成绩。

另案 pivotWallPad29.PbbCfiVX：直立酸奶瓶仅 FK 指垫回推，回位误差 0.648 mm，100 步稳定，非整臂倒瓶扶正。旧 home_from_views 跨视角纵深极差不等同数据集位置泛化域。

### 29 无糖可乐罐动态承重对照

shared_wall_batch.py 站位 [2,11,1]，满架侧倒，--cases ColaZeroCan，--open-proof 指向上述 yawShard29 的 dry_grasp.json。后续 --entry-proof、--grip-proof 分别取 openCan29.44NA34H9、closeCan29.FVScW1Cr 下 vision/full_shelf_visual_readback.json。开爪 352 步，165/240 步视觉通过，近场腕部确认，闭爪 106 步，末 8 步持续夹持。邻物峰值 0.00385 mm。

--preload 12 的 loadCan29.7ueVtX1X 和 --preload 20 的 load20Can29.TYEZgS6u 均在腕部复测通过后触发相对旋转大于 3 度保护；分别第 31/30 个试抬指令、升高 6.570/6.556 mm、相对平移 2.203/2.192 mm，均仍接触层板。未退架、未扶正。下一步先验证更接近罐身中部的抓取带及其全程净空，重新核对新轨迹的接近与闭爪；不可复用旧轨迹的放行记录。125 项本地回归通过。

### 偏底 3 mm 双机对照：实际接触带与名义抓点偏离

29 centerShard29.rgppjpB1 的 ColaZeroCan，96 centerShard96.CbVoTw6Y 的 WheatBeerCan。两者 -68 度、偏底 3 mm、0.81 半径、-8 度。29 openCenter29.Ws9fwksy 采样腕部 29.7 分差拒绝，独立 rayCenter29.kppaPRDU 同帧逐像素径向投影分差 154.7，通过原 30 分门槛。96 openCenter96.UuYIcbWt 通过。分别使用 closeCenter29.TH6vaomk、closeCenter96.yLObj8l5，均闭爪 105 步、末八步夹持。另 96 黑咖啡 openCenter96.gB4QeZZH 160 步目标转动 3.17 度停，牛奶咖啡未通过干跑。

liftCenter29.X5y84Nin 和 liftCenter96.v5bNZhAQ 单指预紧 12 N。分别第 29、34 步目标原点抬升 6.543、6.340 mm，仍触板、相对滑移 3.003、3.022 mm 触发保护。momentCenter29.ja7MJnfL 和 momentCenter96.xuTVynqB 复现，vision/full_shelf_visual_readback.json 的 trials[0].active_view.lift_contact_audit_only 仅作离线诊断。末 30 子步两指接触均在质心偏底 13–17 mm 处，罐顶侧距质心约 61 mm 仍接触层板，层板竖直力均值分别 0.657、0.815 N。

padShift29.O6IPg1MR、padShift96.pMHX4hzW 尝试统一轴向偏顶 10/12 mm，手腕至夹爪连杆至少越过列右界 8.87、11.02 mm，未执行。后续应以视觉和指垫几何联合规划，考虑有支撑的先回中，禁止拿仿真真值驱动、放宽货列或挪动底盘。偏移预检和先前 3 mm 轨迹不同，必须重新验收。

### 支撑横移双机实测：留在层板上向货列中心回移

shared_wall_batch.py 复用偏底 3 mm 组各自的 --open-proof、--entry-proof、--grip-proof，加 --center-probe。全程保持原始站位、12 N 预紧目标与 50 N 上限。两例均为外力侧倒、真实仿真整臂接近和双指横移，仍在夹持，未松爪或扶正。未用仿真真值定位。

原 2 mm 横移 slideCenter29.E5keiNk5 / slideCenter96.y672u006 分别移动 0.653/0.150 mm，叠加向上卸载指令 0.8 mm 后 unloadCenter29.HPsvUMmx / unloadCenter96.Y2zVQkpK 移动 1.103/0.607 mm。segCenter29.0TbRJK77 / segCenter96.agZlnP0U 采用 9 段各 2 mm，40 指令 + 12 保持，每次共 468 指令、2340 物理子步。vision/full_shelf_visual_readback.json SHA256 分别 ad2d25248913c2355dc24d3f428d74cf1235ce8230aed7e7b0f750173c1f2df1、d40255457a932cd232820736a2e79da15aba5ddba62883705770ba62292c8e15。

29 ColaZeroCan / 96 WheatBeerCan 实际向左 17.095/16.524 mm，末态掌内滑移 0.169/0.153 mm，邻物位移峰值 0.00386/0.00595 mm。用 before_center.npz 与 after_center.npz，初值由原视觉姿态及腕相机变换传播，refine_held_profile 联合 wrist + head + right_head、闭爪前参考颜色，四次均 held_profile_consistent，测得 17.123/16.558 mm。下一步先在同回合视觉复核、卸力、开爪、复查滚动与货列净空，再以接触带补偿重新规划；原持点相对质心未变，不能直接原抓姿上提。126 项本地回归通过。

### 支撑回中后松爪与不松爪对照

两台均用 shared_wall_batch.py --center-probe，同一回合横移后联合三路深度复核 held_profile_consistent，201 个开度样本通过，实际张爪仍触发旧的单点层板冲量保护 0.015 N s。29 relCenter29.T2EFQFxV 完成 107 个松爪命令后触发 0.0152588，96 relCenter96.j0q6E8Y5 首命令未完成触发 0.0179303；均 free_ticks=0。after_center.npz 至 release_end.npz 三相机复测中心变化约 0.37/0.013 mm，未验收松爪、重抓或扶正。

--stationary-deck-probe 对照保持原夹持和臂指令，未进入 release，40 个控制步末采样 scene_contacts 的最大单点冲量。29 idleCenter29.xWjupijO 为 0.011900–0.012478，0/40 超限，目标原点漂移 0.153 mm；96 idleCenter96.lZ3JAGIA 为 0.017442–0.019004，40/40 超限，漂移 0.386 mm。详见各目录 vision/full_shelf_visual_readback.json 的 trials[0].active_view.release_probe。96 既有支撑本身超限，29 应查卸力时载荷转移。下一步先测无手指接触的自然侧卧支撑和逐子步总竖直冲量、速度、接触点数，再离线判别新增冲击，保留原门槛与原始结果，不照搬酸奶瓶静载参数。

### 满架侧卧罐体：无手接触的独立支撑对照

shared_wall_batch.py --natural-support 在扰动后原位保持机械臂，逐子步唤醒目标，不施加额外推力。早期 naturalCan 两次均休眠 200/200，不用作动态基线。下列 vision/full_shelf_visual_readback.json 的 trials[0].active_view 可由 audit_side_support.summarize 离线复核：

- 29 awakeCan29.KjtFuuX3 无糖可乐 SHA256 b10cc19b4433b329215c316916708d6922c8d49066b0897447f95b3d4743b713。峰值 0.019315–0.019501 N·s，最大相邻变化 0.0001812 N·s，最大绝对竖速 0.759 mm/s。
- 96 awakeCan96.CrycmY6f 小麦啤酒 SHA256 309cbb214403d4765a5ef21fbe842ad601039b7784371152c7cfc8741a31c00a。峰值 0.025838–0.026428 N·s，最大相邻变化 0.0005895 N·s，最大绝对竖速 0.801 mm/s。

每种 200/200 子步清醒、均超过旧单点 0.015 N·s。按质量×(重力/频率+竖速差)减记录的层板竖直冲量，平均差额分别 0.01261、0.01033 N·s。尚需逐接触向量和求解器读数核查，不能直接扣除重力作为保护豁免。仅为侧卧支撑对照，非松爪、退臂或扶正通过。

逐点向量复核：audit_side_support.check_readback 读取同结构 active_view，首帧只作速度基线，拒绝非层板有效冲量。29 vectorCan29.dg1JFZsv（SHA256 d93840182a6f5a4ecd08a232b2f126eb407823a206dff3ef7be175ebced6093c）和 96 vectorCan96.Ld6ULTtH（f6465d68e1c211f642bb5480a1875a955a9aa72d89824955c53e2bb7a687af67）各200步。首帧受力点法向 z=1，随后199步分别为0.660898、0.792968；报告间隙10.41–18.52、12.94–27.73mm，但首末平移仅0.0281、0.0079mm。单纯竖直投影不可靠。逐点冲量模长之和与 m(gΔt+Δvz) 的最大绝对差分别6.92e-9、6.41e-9 N·s。仅无手侧卧对照，不能把模长直接用于带指力、侧壁接触的保护或控制。下一步对照松爪前后层板与双指逐点读数、物体速度和原始超限时刻。129项本地测试通过。

### 两罐实测退架、转正及原位悬停，均未松爪

沿用侧卧层板支撑独立对照、后排 +3/+6 mm 满架，外力扰动。每个任务 12 段，步间隔均为 5 个物理子步，两指受力与夹持合格，带载退架到悬停未接触层板。相机读数以原货位中心和层板为参考。回执均为各目录下 vision/full_shelf_visual_readback.json。

- 29 loadedPath29.WLMDVlH2，SHA256 27cf45a119ee474d3856beee47b4099c67d09139c30ed43d32694ab4f60794bb。无糖可乐 3964 步，侧卧约 89.8°，架外 0.259°，悬停 0.099°，相对落点 (-0.327,+0.172,+4.629) mm。带载最大滑移 0.349 mm，指力 11.73–13.14 N，邻品峰值位移 0.0081 mm。
- 96 loadedPath96.AZ2TrVLx，SHA256 0c1063003d83ff81f3cd594438cff9b45d7d1def84431c294dec043140c5e430。小麦啤酒 4044 步，侧卧约 89.9°，架外 0.302°，悬停 0.078°，相对落点 (-0.566,+0.311,+4.905) mm。带载最大滑移 0.668 mm，指力 11.30–13.21 N，邻品峰值位移 0.0175 mm。

旧 hover_error_m 存放的是相对落点的三维偏差。seatCheck 版本分别保存 from_landing_m 和相对 4 mm 预留高度的 hover_error_m。仅返回段改为 10 步插值，保留全部路点和原守卫。--hover-proof 要求主机对应 SHA、实际悬停视觉复现、全套落放和开爪几何验收后才能下放。开始第二次闭合时单独记录物理子步，侧卧换抓松手不计最终释放。两组路径 seatCheck29.imc4M5x3 和 seatCheck96.22bMKrSw，初版只到持物接触层板；未获得独立站立验收。

### 双罐二次夹持后反馈补升，实测止于离板

原货位中心横向 ±20 mm、纵向 ±10 mm、倾角 ≤5°，松爪撤臂后连续独立站立至少 1 秒，检查轮廓不越列、邻品安全和撤臂。138 项测试通过。以下为侧卧层板支撑对照，外力扰动，非完整验收。路径仅预检到悬停。

- 29 corrLift29.h8X1w8QR/vision/full_shelf_visual_readback.json SHA256 273d9e4a4a5e6aba861386d1d5a3dbe77a65c9112ed8a0e15e261a017190015b。ColaZeroCan 补升指令 3.136 mm，最终上升 8.886 mm，连续离板 588 子步，末端相对滑移 0.280 mm。
- 96 corrLift96.vaGN68xf/vision/full_shelf_visual_readback.json SHA256 30a8040437f362f40709fec547dde0559745e8e831add978475a59b1ce436a14。WheatBeerCan 补升指令 4.337 mm，最终上升 8.680 mm，连续离板 568 子步，末端相对滑移 0.660 mm。

两者 dry_transfer_to_hover_verified，尚需带载实际退架、转正、放回、松爪、撤臂及稳定验证。

### 双罐二次抓稳，啤酒首次离板

29 padDepth29.oJS2yH0E/vision/full_shelf_visual_readback.json SHA256 6284badcebc53c906dbd73de0467e87cc7e2a90915acc8656c2b9e8f99cf8c60。沿正轴10mm并沿光轴前伸0.6mm，±1mm组合预检最大穿入2.366mm。移位92指令、实测三视图复核、115闭爪指令末8次全held，邻物最大0.0048mm。可锁定该证明用于29二次预紧/抬升，尚未实测抬升。

96 secondLift96.AKyr7Ycu/vision/full_shelf_visual_readback.json SHA256 7533ba9d76e378e0cd76f9e106e842bb4da82a27067e70f9c8e55e6edf3e328f。--second-proof 指向 alignedGrip96.OYYLJsM2。12N预紧92条，末12.525/12.082N。加载视觉、双路径通过。9mm指令，72控制步全部held，360物理子步末208步连续无层板，实际升4.344mm未达6mm。最大相对滑移0.6621mm。second_loaded/second_end 腕相机世界Z差4.9174mm。下一步按测量腕位姿和关节补升，重新核验携物净空，不能用审计真值反馈。两机已退出。两者仍为侧卧支撑独立比较，未完整扶正。

### 侧卧二次夹持：小麦啤酒通过，零度可乐指垫边缘受阻

96 shiftScreen96.UxDuaz4T（525ee887724ccba6e7a3a1ccfff96f421123a56eb58844060a4363c3f23fff79）首次平滑脱手270子步。未对中时两条候选最坏穿入3.079mm；按视觉罐轴与手掌工作点计算沿夹爪轴最多0.6mm对中，padCenter96.mxzxYzeB（9baab6ae6a41399181d57de81cc17923f374d6b9b30db1afcca0e4a4748f5871）降至2.867mm，10/12mm均通过。alignedGrip96.OYYLJsM2/vision/full_shelf_visual_readback.json SHA256 06ecd9fb9caa8f5a6fd6315dfcf9436e2668e52bd41a8461507d0543ea70e698，原96凭据加 --center-probe --side-comparison --ramp-separation --regrasp，选10mm，执行92条含保持，三视角复核及实测闭爪扫掠通过。105条低力闭爪，末8连续held，末左右0.664/0.767N，邻物最大0.00595mm。仅侧卧支撑下抓稳，尚未抬升。

29 secondGrip29.PxHlDPg6（e5839cd1e25f83a931ceac99b45e14daf013aa7ce46a4f6968a4271e35797f84）及 alignedGrip29.OfNbMMSq（1a21603d436cd4d74c95300142e44cb465bcdf87ef2d1b9e568ed9168de01955）均连续脱手280子步。对中后名义最大穿入降至0.298mm，沿夹爪-1mm假设仍在第107采样左指前缘 z=26.36mm，穿入3.159/3.066mm，未执行移位或闭爪。下一步根据接触深度沿手掌光轴微调指垫有效区，保留±1mm假设及3mm上限。两机进程均已退出。新增 supported_center.vertical_probe_route 为9mm抬升双路径预检，尚未接入实际执行；需96以二次夹持SHA和实测新视觉定位为前提重验几何、夹持预紧及承重，不能复用第一次旧路径。137项CPU测试通过。

### 侧卧脱手完成，待重新抓取

29 sideRamp29.3dgu7nBv/vision/full_shelf_visual_readback.json SHA256 0476add9adb4cc14228408504f43a9dec46540f7bf52624b0a9fc31bd9058c72。原 centerShard29.rgppjpB1 + rayCenter29.kppaPRDU + closeCenter29.TH6vaomk，无糖可乐 --center-probe --side-comparison --ramp-separation。独立仿真支撑对照，原门槛超限303次。167条开爪指令，835子步，末280步双指无接触且持续支撑，期间最大平移0.441mm，邻物峰值0.0048mm。末姿态倾角89.7935°仍侧卧；重新拟合腕/头/右头629/51/53点，位置估计分差0.0597mm。10/12mm沿正轴仅开爪路径通过，各80点+中点、轴向±1mm，不是闭合、抬升或完整扶正。此运行后本地增加 verify_preclose_pads 精检，尚需在相同场景验证。下次先筛闭合，再对开爪移位实测终点做RGB-D复核，不能直接复用旧夹持凭据。

96 sideRamp96.35NlK7UQ/vision/full_shelf_visual_readback.json SHA256 c47dc598c3dec6154920ec93389791acfa51cfcd196f5665dd5320a335eb9fce。小麦啤酒 --center-probe --side-comparison（未用平滑加速），128条开爪、末2子步无负载后左指再接触约0.01178N，报告穿入8.96微米，保护停。后续可跨物体验证相同 --ramp-separation。两台均已退出。

### 原位验收与侧卧回中后的分离对照

用户更新：原位横向±20mm、纵向±10mm、倾角≤5°，无邻列侵占或碰倒，松爪后独立稳定≥1秒，臂安全退架。新版 supported_open_exit 以多视角中位数和 placement_bounds 判定，记录轮廓横向范围、lane_x、physics_hz，退出后至少 ceil(hz)+1 个连续样本；历史无协议记录不冒充新版。29 slotAcceptance29.oVmoVoF8 借 loadTrace29.s2ugt5cr 模块路径通过88项CPU测试。

原始保护：29 loadTrace29.s2ugt5cr 第536松爪子步0.0152588Ns；96 loadTrace96.twheGWJG 第1子步0.0179303Ns，比前5步最低值还低0.0003204Ns，仍双指夹持。以下为29无糖可乐独立侧卧支撑比较，不可当正式技能通过。--side-comparison 仅指定回合，保留旧超限计数，另限五步增量、总量和竖速。sideCompare29.8iiwuzbn（befaa2c4441ac2c3ea554402d0d1c984b081bed40c29f9b7b9a0a0afda4ae428）完成118开爪指令，594子步；另加 --quick-separation，quickSeparate29.KoYfAX6I（3010b3940f6aef68da77c209fd77313b8f89c328140dae99441c69261d1cf577）编码器双侧>29.18mm后第114指令完成切换为双步长，完成115指令，578子步。vision/ColaZeroCan_tip/center_load.jsonl 松爪前570子步完全相同。两次均仅1子步无指接触，随后左指报告0.05868/0.00459N、正间距5.93/11.50微米，按原再接触规则停止。需独立核对指垫几何、相对法向运动和接触缓存，不能仅凭正间距豁免。后续本地 supported_center.regrasp_screen 尚未在分离后真实运行，仅预检不驱动。135项本地测试通过。

### 29 满架酸奶瓶：直立移位的反向指垫预检

最新：pivotSlot29.3mMKlseE/recovery/full_shelf_visual_readback.json，SHA256 7832cf8d2bc0e60ecf6948552ce69cbfc96fcee3312299207603326dd835b64f。右指按三视角位移方向绕视觉轴转9.698°，对中后回推，独立指垫仿真距碰前0.1354mm，反推峰值1.417N，撤回后100步指力0、倾角0、位置变化不超过0.002mm。原深度范围[-224.329468,-224.143707]mm，最终-224.078369mm，0/100步在区内。碰前原始位置约-224.00011mm本身也在范围外。三视角视觉复核的绝对深度跨度约0.236mm大于区间宽0.186mm。不得用真值修正控制或将直立推回计为倒瓶扶正。整臂LiveGuard原接近/闭合保护3mm，不能照搬12mm指垫扰动绕过保护。

对照：pivotCenter29.P1PmQNn9仅平移无法对中；pivotYaw29.7FBkySK9正确对中但限加速度未过；pivotEase29.vdcKohVm保持原路径增加五次时间插值，末态偏差0.585mm。pivotBias29.5IW1e10X应用pivotEase成对视觉残差，末态偏差0.288mm。pivotSlot保持视觉残差但按目录中心与参考深度区间中点差修正。该标定仅限同一站位、同一酸奶瓶极窄偏移，非跨商品控制。118本地测试及60远端子集通过。下一步应独立审计原位深度估计偏差与物理接触法向，不放宽验收。

29 的 audits/recovery_v02/pivotDepth29.kBfElPCd/recovery/full_shelf_visual_readback.json，SHA256 ceeb038e08e47dffea5568c96cdaa5a86b4fc649f9adea5efd85a6f1ba3277ee。该次独立仿真保留原生货架和108件商品，FK驱动两指碰撞体，整臂仅查碰撞。非实际整臂执行，非倒瓶扶正通过。pivot_views.npz 和 return_views.npz 保留同回合前、碰后、复位后RGB-D与相机标定。

compare_upright 原裁剪只留横向4mm余量，横推后两头部64/55点低于65点。碰后在货列界内横向各扩15mm得到65/66点。反向推回后加5mm纵深观测余量，头/右头/腕66/72/79点。前置参考、放置判据不变。视觉纵深中位数 -0.2221178m 超出 home_from_views 原区间 [-0.2243295,-0.2241437]m 约2.03mm。

pivotBand29.XSPFoik0 右指下降28mm首次通过接触门槛，横向偏差降至1.40mm，纵深偏差增至2.36mm。下一步区分空行程与接触段：在接触前调整指垫相对瓶中心的前后位置，按实测法向筛选朝通道方向的分量，再执行受限短推和独立视觉复测。不可把碰撞真值作为控制输入。
