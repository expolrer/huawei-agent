# 36 种商品扶正：按形状迁移的仿真分工

## 直立接近与横倒试验进展

12 月 21 日 22:21 清酒已记录 recipe_return_aisle。96 aisleBands 240 个候选中仅小麦 50°、0.95 半径的 4 个 IK 通过，均缺内指垫接触。另四件各 44 个涉及货架，剩余 4 个涉及第二排。--jaw-probe 在无动作预检把虚拟单指开度设为局部半径加 5 mm（不超过原值），检查 48–54° 以及闭合接触，未验证从实测开度到虚拟开度的路径，禁止作为执行凭据。jawProbeWheatBeerCan96.hlzY9WSk、jawProbeCherrySodaCan96.jiehwQJj、jawProbeGingerAleCan96.J121qYOM、jawProbeGrapeSodaCan96.Wz1acQZZ、jawProbeDryAppleCiderCan96.34CzrQt0；看 dry_grasp.json 内 matched_pads、reject_reason、ik_collision_pairs。

12 月 21 日 22:15：96 visibleBands 五件均未获准。240 个候选中 232 个报告与第二排的碰撞对，另 8 个未列碰撞对；樱桃 48 个均涉及同列第二件，部分另有前臂或腕部与层板干涉。均为 IK 候选，未执行。--aisle-ends 仅无动作预检，用较平的接近减少手指向后排的投影，保持站位和原库存。aisleBandsCherrySodaCan96.0baCjRyQ、aisleBandsWheatBeerCan96.LMHNiLx6、aisleBandsGrapeSodaCan96.F2zz5ypm、aisleBandsDryAppleCiderCan96.1L7nliNm、aisleBandsGingerAleCan96.hX5o62HW。29 清酒至第七段，进程仍在计算。

12 月 21 日 22:10：清酒已到 retreat_06。96 fanBands 姜汁、樱桃、葡萄没有生成 IK 候选，不是 IK 失败；小麦、苹果酒分别 32、16 个含碰撞对。round_approaches 需要局部 22 mm 内至少 12 个实测点；按 padDepth 实测支持的两端位置保留 36 mm 端部余量，--visible-ends 记录申请和实际可见轴带。独立预检 visibleBandsCherrySodaCan96.NFP68eZl、visibleBandsGingerAleCan96.9WWzB8GV、visibleBandsGrapeSodaCan96.0CsuuvM7、visibleBandsWheatBeerCan96.rF2WICdQ、visibleBandsDryAppleCiderCan96.6ibIGW5i。核验 vision_supported_axial_sites_m 和碰撞双方。清酒回架后单独审查视觉与负载，registered_hover_mesh 目前只接收矿泉水参考。

12 月 21 日 22:07 复核：29 琥珀拉格 registeredTurnTrim29.5yjN4wCI 的 7 段腕部与 rest_turn_reference 通过，视觉 0.130°、中心误差 0.774 mm、邻品峰值位移 0。绑定回执 ac0de14c2261697a2f7f93cd153ea9fc374297e3cbd18a0a575351a936b52efd，回架悬停 registeredHover29.1JLJAWV8 排在清酒与梨酒后。未落座。

96 三档深度各 5 件合计 240 个 IK 均未过，210 个未列碰撞对，候选上限截断了 69/72°。独立 --fan 预检覆盖 55/61/69/72°，fanBandsWheatBeerCan96.jD4C29DU 实际仅 32 个（中点被筛），无通过。后续 fanBandsGingerAleCan96.APqo7CQA、fanBandsCherrySodaCan96.smNkOdJr、fanBandsGrapeSodaCan96.kRs2oxR8、fanBandsDryAppleCiderCan96.Zi2BYBnM。下一步核查目标点坐标系、两侧指垫与关节工作空间，勿重复角度扫描。

12 月 21 日并行接续：29 registeredTurnTrim29.5yjN4wCI 琥珀拉格瓶，registeredHover29.pqr8q41l 清酒瓶，registeredTurnTrim29.ETEv5yA1 梨酒瓶，按 full_shelf_probe.lock 等待。清酒瓶前序 registeredTurnTrim29.B2r3ehVX 已通过 rest_turn_reference，梨酒瓶参考 registeredCarry29.yXG2oZJ2 的补偿预测残差 1.71 mrad。96 矿泉水瓶 waterSeat96.vzwHyo31 已完成预置横倒放回和撤手，见 recovery_evidence_20261221.csv。外扰 7 种加预置 1 种完整撤手，黑咖啡未撤手。

96 insetBands96.XxcfHWDI 内移候选 5 件均未获准。三档半径比例的无动作预检 --pad-depth：padDepthWheatBeerCan96.AirFoI78、padDepthGingerAleCan96.rKgWe5UY 均为 48 个 IK 失败；后续 padDepthCherrySodaCan96.jdrfIfOm、padDepthGrapeSodaCan96.vSuoeXW4、padDepthDryAppleCiderCan96.Xb9ntUed。下一步按 dry_grasp.json 各深度与 ik_collision_pairs 区分碰撞和可达性，禁止重复相同配置。

12 月 21 日恢复独立仿真。29 梨酒瓶 registeredCarry29.yXG2oZJ2 与暂停前 registeredCarry29.RlsHNmR7 的 11 份 recipe NPZ（至 retreat_06）逐文件 SHA256 相同。96 矿泉水瓶 waterSeat96.vzwHyo31 复验规则环下降接口。后续队列：29 清酒瓶 registeredTurnTrim29.B2r3ehVX；96 西柚汽水罐 padPreviewGrapefruitSodaCan-late96.jdLAzItk，仅指垫代理对照。

29 registeredCarry29.K5QNNQmx 预置横倒琥珀拉格瓶，实测 0.321°，中心误差 2.077 mm，邻品峰值位移 0。7 段腕部通过，第三关节静态负载偏差 5.564 mrad，执行终点未通过，未放回。复用清酒瓶补偿方法，独立绑定本次回执。

12 月 16 日：[36 种两向固定支点筛选](pivot_screen_36.json)。同层 35 件邻品以外接圆柱保守估计，每 0.5° 检查一次并扣除采样间弧长余量。侧边来自 GLB 层板，前缘只检查末端重心。两个方向至少一个通过 1 mm 几何筛选的有 10 种；苹果汁向外超出层板侧边约 49 mm，Lit 两侧有邻列干涉风险。结果不用于放行机械臂。

29 registeredCarry29.b4tikBlB 清酒瓶预置横倒，转正实测 0.330°，视觉 0.371°，中心误差 2.106 mm，邻品峰值位移 0；负载预测误差拒绝，补偿复验 registeredTurnTrim29.G2giB6ly。

96 waterSeat96.WMQ2vQFq 矿泉水瓶调平后在下降前发生 Trimesh 缺 native_visual_profile 错误。该商品为规则 48 边圆环，按 prepare_landing_depth 分流，规则环用原解析算法，其余走单面视觉网格。原三路深度图与上次调平姿态在 5 mm 范围内匹配 56、35、490 个像素，仅作接口复现。独立复验 waterSeat96.Lmr3T7xe。

12 月 16 日，100 Hz 指垫代理离线核对（非机械臂恢复验收）：padPreviewlit-curve29.53ms7Ckz 于 0.37 s 首次受力，0.53 s 超过 5°，0.70 s 最后受力，碰到邻列芬达前最后完整样本 52.69°。padPreviewMilkCoffeeCan29.9RZKLZn8、padPreviewYogurtDrinkBottle29.mRcJnjTS、padPreviewGrapefruitSodaCan96.P0bCFIPE 的最大平面位移分别为 42.38、37.91、43.53 mm，最大倾角均不足 0.34°。滑移与倾倒分开处理；中止样本不推断最终姿态。

29 registeredRise29.GBGHwuMt 梨酒瓶预置横倒完整抬升 26.580 mm，145 步双指持续夹持，滑移 1.443 mm，21312 次表面检查无命中。

29 registeredRise29.ya6k2KTN 琥珀拉格瓶预置横倒试验：145 步抬升 26.725 mm，双指持续夹持，滑移 1.283 mm，21313 次表面检查无命中。

29 registeredRise29.eBreKk0t 清酒瓶横倒完整抬升 26.718 mm，145 条指令双指持续夹持，夹内滑移 1.310 mm，22460 次表面检查无命中。96 padPreviewGrapefruitSodaCan96.P0bCFIPE 西柚汽水罐指垫代理仅滑移：联合双头部深度估计横移 42.336 mm，仿真记录 43.399 mm。

96 emptyAppleJuicePET96.ygICjOp7：第 3 层第 12 列苹果汁瓶，9 个假设各 2891 点，2914 步空载往返，40146 次表面检查无命中。29 continuousTouchMilkCoffeeCan29.sF5XYGgg：实际仿真指垫接触 0.406 N 峰值，撤臂后 0°，40830 次表面检查无命中，未碰倒。

Lit 与相邻芬达：按底部径向支点、各自分件凸包、0.5° 采样，4.57° 方向首次检测到相交为 52.5°；向过道偏 20° 时虽未检测到相交，横倒重心却越过前沿 29.56 mm。此计算仅用于筛选托住时机。

96 waterLevel96.MQLmKXjB：预置横倒矿泉水瓶，754 步回架、18 步姿态校正，末端视觉误差 0.0113 mm，仿真倾角 0°，邻品位移峰值 0，50719 次表面检查无命中。计划下放 4.137 mm、114 步；独立执行队列 waterSeat96.WMQ2vQFq。此处只确认持物校正和下放预检。

29 auditedTurns29.sOzm0v9N：按 dry_grasp 和 tip_sweep 两份原始 SHA256 核实，清酒、琥珀拉格、梨酒退架分别为 7/6/7 段，转正 41/38/40 个路点。完整试抬回执单独验证。

29 指垫代理仿真，仅用于诊断，不计机械臂扶正。padPreviewYogurtDrinkBottle29.mRcJnjTS：酸奶瓶滑移，最大倾角 0.077°。头部及腕部独立拟合横移 37.765/37.822 mm，颜色重合 90.8%/98.4%，右头部深度不足。中值 37.793 mm，仿真记录 37.816 mm。padPreviewlit-curve29.53ms7Ckz：弧线撤离时 Lit 罐碰到邻列 2L 芬达，保护中止，最后通过检查的倾角 52.69°。

29 预置横倒，按各自负载记录补偿，同一套 53 步试抬、265 个物理子步。三条均双指持续夹持，无邻品碰撞或表面相交。仅确认试抬，完整抬升和放回另验。

| 商品 | 试抬回执 | 抬升 mm | 夹内滑移 mm | 单指峰值 N | 表面检测次数 |
|---|---|---:|---:|---:|---:|
| 清酒瓶 | registeredTrim29.pKudxTzC | 8.066 | 1.310 | 13.55 | 18780 |
| 琥珀拉格瓶 | registeredTrim29.IdK7cbZ1 | 8.066 | 1.283 | 13.49 | 17633 |
| 梨酒瓶 | registeredTrim29.W4Uf0aZb | 7.932 | 1.442 | 13.72 | 17632 |

96 pairedLevel96.hwvuFMBc：矿泉水瓶横倒起点，回程 754 条指令，最终悬停倾角 0.079°，50269 次表面检查无命中。18 步空中校正仅通过几何预检，后续 waterLevel96.MQLmKXjB 独立重放并检查下放路径，不松爪。

96 singleGeometryAppleJuicePET96.vvcFXVSQ：36 个首件支撑网格和质心已采集。侧倒空间初筛见 ROLL_SCREEN_36.csv。固定底边、邻品外接圆柱、1° 步长加半步扫掠余量，层板前沿只核对终点质心，不替代仿真。正角度朝架内，零度沿货架 +X。优先检查在 4.57° 有正余量且按 68% 高度水平施力更可能先倾倒的苹果汁瓶、酸奶瓶、西柚罐。

29 横倒起点试抬：清酒瓶 registeredLift29.NcXJ7ZhK、拉格瓶 registeredLift29.n7O4b5NX、梨酒瓶 registeredLift29.n3OpxQSb 分别抬升 3.928、4.057、3.289 mm。均保持 53 条指令、离板 142/144/128 子步，无邻品位移或表面命中，低于 6 mm 门槛。各自使用本次回执中编码器与驱动的误差做独立仿真复核，不复用别的瓶子的数值。

29 padPreviewlit29.JhERARUT 离线固定底边翻转预测：按直立罐中点估算，沿货架 +X 偏向架内 4.57° 翻倒时，2L 芬达的外接圆柱与扫掠包络不能分离；向过道偏 30°，罐中点越过层板前沿约 47 mm。此项仅用于筛选方向，不是物理碰撞实测。

29 emptyYogurtDrinkBottle29.bJeyLVE4：酸奶瓶空载往返 2980 条指令，9 个位置假设各 2957 点，40224 次表面检查无命中。

两台机器各用本地 GLB 复核 shared_geometry_band，以 300 mm 瓶距底 145 mm 的比例迁移到大瓶。21 个截面、每截面 360 个方向，结果一致。以下为离线几何候选，不授予执行权限：

| 商品 | 距底 mm | 夹持带最大宽度 mm | GLB SHA256 前缀 |
|---|---:|---:|---|
| 可口可乐 |132.92|69.792|95997bad9626|
| 百事 |129.53|75.000|9a2a8429cac9|
| 2L 芬达 |145.00|85.088|6fe7cdc705cf|

96 emptyBerryEnergyCan96.XHS5eHpM：莓果能量罐空载往返 2962 条指令，9 个位置假设各 2939 点，40483 次表面检查无命中。后续若轻触被保护中断，stopped_probe_review 仅复核停机帧与接触记录，不恢复运动。

29 padPreviewlit29.JhERARUT：Lit 在满架独立指垫预演中，接触高度约 137.66 mm，单指峰值 10.015 N。原路返回时右指与目标发生几何干涉，停止前第 56 个采样倾角 19.587°，邻品位移峰值 0。整臂命令 0。padPreviewlit-aisle29.EtERyWtU 对照保持相同的侧向段，改为沿货架负 Y 方向撤出 100 mm，复核拼接速度、加速度、关节限位、货列与碰撞。仅为指垫仿真，不能计入机械臂扶正成功。

96 registeredStereo96.axxx5oPN：矿泉水三视角悬停估计倾角 0.07463°，误差 0.992 mm。离线 review_registered_stereo.py 从上一视角与腕部外参重建初值，基础和高分辨率估计相差约 0.18 mm。原起点第三关节偏差 5.65 mrad 超出单次校准上限，未下放。两次 754 步重复回程的最大编码器、指令、接触力差均为 0；pairedLevel96.hwvuFMBc 使用独立悬停记录校验同姿态负载。

29 emptyMilkCoffeeCan29.k8RpoZGe 和 96 emptyGrapefruitSodaCan96.NBAztQo0：牛奶咖啡罐与西柚汽水罐空载往返完成。分别为 2832、3292 条指令，接触指令为 0，40230、50280 次表面检查无命中。只作为下一次独立轻触试验的接近依据。

support_tip_screen.py：静态水平力下按支撑多边形和质心投影估算倾倒力与滑动力之比。用中心轴和摩擦系数 0.3 初筛，Lit 约 0.65、酸奶瓶 0.84、牛奶咖啡罐 1.06、西柚罐 0.98、莓果罐 0.80、苹果汁瓶 0.80。仅用于选择对照样本；未用该估算控制机械臂或判定实测倾倒。

### 瓶肩迁移与分段转正

29 梨酒 registeredClose29.umlSI64S：闭爪 85 步，双指末 8 步最小 0.690 N，单指峰值 0.813 N，11832 次表面检测无相交。回执 8a6544d65a97aa612ff54c287dcea85900f55120bd63c14fbd262fe82f4c6136 仅供独立试提。

29 预置横倒夹持：清酒 registeredClose29.rcMsU64X、琥珀拉格 registeredClose29.CRSODtGd，闭爪分别 83、84 步。复核相同货位、两份路径摘要和接近记录，末 8 步双指最小接触力分别 0.655、0.667 N。两条均未提起。独立试提需重新验证接近、闭爪、预载和承重。

29 直立轻触预检：批量和单件初始化的视觉微差使牛奶咖啡罐、酸奶瓶在动作前停止。单件 singleGeometryMilkCoffeeCan29.uBINzMlB、singleGeometryYogurtDrinkBottle29.K5uXcjAO 与先前独立加载时的 upright.npz 数值逐项相同，重新生成九组偏移预检，保留 1e-6 复现容差。

29 清酒、琥珀拉格、梨酒均已通过预置横倒后的张爪接近，分别在 registeredEntry29.FY6rM2GT、registeredEntry29.Rqu9aLIB、registeredEntry29.kliJtlMo。三条全部腕部检查点、指垫预闭合几何通过，邻品位移峰值 0，表面检查分别 8577、8473、8432 次无相交。闭爪验证使用上述独立记录。

96 registeredHover96.STkxRs83：矿泉水完成 754 步持物回程，邻品位移峰值 0，50269 次表面检测无相交。腕部观测不能区分当前高度与低 6 mm 的假设，停止在悬停，未松爪。回执 32ee13c139056a157da341e4a2c3cd76075e2c9b2f84a4fc3c628ffaacd95328 用于核对重复回程的指令、编码器与力，再以两路头部和腕部深度联合定位。

96 registeredTurnTrim96.XYoq8w1r：矿泉水原位预置横倒，七段持物复核通过。转正后最大关节偏差 1.628 mrad，视觉倾角 0.1265°，瓶心误差 0.772 mm，邻品位移峰值 0，41344 次表面检测无相交。回程预检 drive/measured 各三种横向偏差各 238 次，无支撑接触。回执 c17d4e2261679559012ac3adad4aba39c2cbd91fe67f5ee08e5722392f5e56cd 只用于复现转正并验证持物回程，未松爪。

29 registeredTurns29.mNRkPAFk：矿泉水、琥珀拉格、梨酒、清酒四条回程几何预检均通过，0 执行动作。矿泉水两份路径摘要与 96 独立复核一致。其余三件由 auditedTurns29.sOzm0v9N 复验接触记录；原几何结果不作为实际持物验收。

96 registeredCarry96.psx9gcO3：矿泉水夹持转正，视觉倾角 0.379°、中心误差 2.107 mm，41344 次表面检查无相交，邻品位移峰值 0。第 3 关节相对恒定负载预测误差 5.055 mrad 超过 5 mrad，未回程。registeredTurnTrim96.XYoq8w1r 加入末 8 步编码器补偿，保留恒定负载扫掠和原目标误差检查。

### 撤指视觉延迟回放

29 离线 RGB-D 压力测试，shapeMirror29.PnkxnIbr 和 shapeFallSurvey29.I5ymGFX3 各 36 件，原五帧全部预警方向与施加扰动方向一致。用静止帧替代前四帧后均无预警。改在既有撤指指令上观察十帧，不改变接触和撤退动作。前置 5 帧静止图后追加原始 5 帧，两组共 67 条在第 7 帧、4 条在第 8 帧、1 条在第 9 帧预警，方向一致。shapePostTouch29.9DXmHWC0 黑咖啡轻触未倒对照无预警。此为合成延迟测试，不是遮挡实测或机械臂碰倒后扶正。

96 registeredRise96.6ncfzojq：矿泉水瓶完整抬离 26.707 mm，145/145 步持物，掌内滑移 1.304 mm，连续离板 635 子步，邻品位移峰值 0，23095 次表面检测无相交。回执 3d13af3e53a8cceb91c9e4961585c4b0a418c6acb295e47e9c089ee9a8930854。瓶身仍横置；退架转正、放回、撤臂另验。

96 registeredTrim96.hcAizNxk：同工位同路径编码器补偿试提通过。53/53 步夹持，上升 8.056 mm，掌内滑移 1.305 mm，倾角变化 0.088°，连续离板 175 子步。邻品位移峰值 0，18955 次表面检测无相交。回执 71f19db31cb1facd3c9bb43e3a324db4fbecbfa5ca8f7ea41807559a9b8f208e，仅供该路径完整抬离复验。

96 矿泉水瓶预置横倒：registeredClose96.5C1t8RWc 复现 312 步接近，闭爪 84 步，末 8 步持续夹持，回执 80c83fd4d8a7c581d424c2af5e86768729385ecd2f87ba0d5dd2ccbbc19190cd。registeredLift96.GKfDXsAQ 采用 12 N 预载，53/53 步夹持，连续离板 142 个物理子步，上升 3.923 mm、掌内滑移 1.285 mm、倾角变化 0.083°。邻品位移峰值 0，18955 次表面检测未命中；上升不足 6 mm 停止。回执 72f829a88520b82e29e3bbcdedd8f6963f59a5b9e0c306b5a573c6c122aefd71 只用作同路径编码器补偿参考。

96 矿泉水瓶，2/6/1，原工位、108 件商品。auditSplitTurn96.vN9K3tJK 使用 stock_contact_audit.py 重新预检，800 物理步无误碰，dry_grasp.json 和 tip_sweep.json 与 splitTurn96.johFt7Ha 的 SHA256 一致。registeredEntry96.KJfFpkP7 独立仿真接近：312 条指令，1560 物理步，145、212 及近端腕部确认均通过；邻品位移峰值 0，2360 步 8650 次表面检测无相交。闭爪指令 0。回执 SHA256 891984063a1408cb3b748ce0a9f48d007a34899c03137fc900d7b205712c50e4。预置横倒，不计为碰倒恢复。

29 的 shoulderBands29.6tnAh50u 共 7 件。MineralWater、AmberLagerBottle、PearCiderBottle、SakeBottle 的横倒几何预检在过道转正段超过单段 31 路点限制，另 3 件未通过夹持预检。registeredTurns29.mNRkPAFk 复核前四件。96 的 donorBands96.mBrbohDH 中 6 种罐体保留原模板接近角后仍未找到通过全部预检的路径。

96 的 splitTurn96.johFt7Ha 在 2/6/1 货位以红酒瓶为参考，矿泉水瓶 38 个转正路点分两段插值，转正 760 点、回程 2380 点。回程每个横向假设（0、+1、-1 mm）检查 4760 次，末端瓶底预测偏差 0.00941 mm。名义指令与编码器路径相同，仅计算一次。该回合和上述批次直接运行 shared_wall_batch.py，未采集逐步接触证据，仅供几何诊断。无实际闭爪、放回或撤臂验收。

后续 shape_batch_sim.py 统一使用 stock_contact_audit.py 入口。96 的 auditSplitTurn96.vN9K3tJK 单独复验矿泉水。只有检查预置横倒和动作前接触、表面相交、完整轨迹、当前工位及两份路径摘要后，才可登记独立仿真接近预检；机械臂意外碰倒的恢复另计。

两台服务器独立原始观测复核（side_clearance_review.review_archive）：第 2 层汤力水与樱桃汽水朝第 8 列姜汁汽水侧倒。目标来自早期与稳定后的深度图，相邻首件用碰倒前的深度拟合；其余邻件仅按原布局与 row_gap3 偏移估计。用商品 GLB 绕轴任意自转的最大投影，对每个邻件取 1440 个水平法向中整段直线平移的最佳分离下界。仅评估初始拟合姿态下的水平平移，不含手指和动态误差。4 个样本均维持 gap_unresolved、motion_authorized=false。几何模板复用时不能复用静态间隙。

|观测|商品|起点 mm|远离邻列 4 mm 后|整段下界 mm|
|---|---|---:|---:|---:|
|shapeFallSurvey29.I5ymGFX3|汤力水|0.944|4.942|0.944|
|wideActual96.QD8cmMK4|汤力水|2.117|6.116|2.117|
|shapeMirror29.PnkxnIbr|樱桃汽水|2.120|6.120|2.120|
|shapeCherrySeat96.JVvFPz0X|樱桃汽水|2.121|6.121|2.121|

29 的 72 条旧外扰中，12 条无碰撞。原横向初筛未直接通过的 8 条由上述两条近邻、5 条边列和 Duff 掉出层板组成，不能一概归因于误报。

29 shapeLitPlace29.reDhQ9Rh/vision/full_shelf_visual_readback.json，SHA256 410f8002f9f8aca43bec818b508056f0498511b852e48e4524bb9d3978d2628b。Lit 预置横倒，非机械臂碰倒。89.911° 到回执显示 0°，114 条下放指令执行完，支撑 0 步、松爪 0 条；rest_placement_guarded_stop: no support within verified descent。下放两指峰值 20.736/20.708 N。以 pose_audit_only 将 posthoc_geometry 各部件顶点变换至货架坐标，最低点相对 nominal_box_shelf_m[0][2]+0.004 仍高约 0.0141 mm，仅为事后诊断。不可用后验真值做控制或直接视为支撑。进程已退出。

该次 16,730 步无误碰，邻品位移峰值 0。初始横向余量 9.160 mm，5838–8228 步越界，7934 步向右最大 8.699 mm。倾角补偿未在此回合执行。后续须分开复核架内转正净空与落底支撑，原 4.154 mm 路径碰撞预检未通过，禁止直接加深。

历史 8 种外力扶正按末端撤离复核：review_free_stand.py 校验原始 SHA256、连续 tick、末尾独立支撑与撤手标记。下表六种及 wideActual96.QD8cmMK4 的汤力水均为 full_shelf_release_verified，合计 174,360 步无误碰，末尾独立支撑至少 1,900 步，末 101 步无位置变化，手已撤出。汤力水旧档缺 posthoc_geometry.json，未重算越界。黑咖啡罐 pooledLand29.4EWhQSq4、fullEncoder29.ez2zDz1C 分别连续独立站稳 1,550、4,279 步，无误碰，但均 opening_guarded_stop、hand_withdrawn=false。历史 8 种中只有 7 种同时证实撤手，黑咖啡罐仅作为夹持与扶正参考，不复用未验证的撤离段。

历史外力倒伏样本的逐步复核：按各自 release_evidence.sha256 校验，样本数与 contact_verdict.steps 一致。使用 posthoc_geometry.json 的凸体与层板前沿相交裁切。正值为余量，负值为越界，单位 mm。以下六次共 153,190 步均无机械臂误碰、目标接触邻品、新增商品间接触或邻品扰动记录。越界从首次观测开始计，非预期接触另计。

|回合|商品|子步|初始余量|最小余量|新增越界|
|---|---|---:|---:|---:|---:|
|shapeClearance96.VHtUL57D|西柚汽水罐|26485|-0.055|-0.065|0.011|
|shapeMilkAxis96.dYP9WCOT|牛奶咖啡罐|23440|-61.430|-61.437|0.007|
|shapeWineHigh96.gq7A2kpv|红酒瓶|31245|-39.747|-41.276|1.529|
|shapeAppleDiagonal29.YJJkQAWJ|苹果汁瓶|26680|-50.945|-50.969|0.025|
|shapeMonsterStage29.9R0XzW5g|Monster|19655|17.753|17.480|0|
|shapePivot29.SolV2UwU|酸奶瓶|25685|-1.346|-1.385|0.039|

96 静态复核：lateral_tilt_36.csv 使用 shapeArmRing96.qO12Bepo 的 36 个前排商品 GLB 和对应货列，净宽已扣除两侧各 2 mm。bottle_rotation_budget.spin_limits 求从直立开始侧倾、允许水平平移、轴向自转未知时的连续角度上限。结果向下取整到 0.001°。19 种商品可容纳完整 90° 侧转的横向包络，17 种从 34.61° 到 60.73° 之间开始受限。对于后一组，若初始姿态超限，不能承诺全程保持在原货列内，应先按实际倒向和相邻空间复核。未包含机械臂、上层板和后排的可达性。rotation_budget_36.csv 为单个转角与自转姿态下的最大跨度另表，固定夹持支点还需检查偏置。

29 Lit：shapeLitAir29.nSZstYOP 中退架前 10 个腕部复核端点仍在架内。保留 2 mm 边距时，常量横移区间下界 -5.54 mm 高于上界 -11.35 mm。按观测轴竖直分量 u，试算 dx = -21.192 × (u - u₀) mm，从 0 到 -14.90 mm，满足这 10 个端点。仅供比较，未应用于 shapeLitPlace29.reDhQ9Rh。连续碰撞壳另用 audit_lanes 逐步裁切，仅计算层板前沿以内部分，越界与接触分别计数。

29 shapeLitSeat29.QVkQKx97/vision/full_shelf_visual_readback.json，SHA256 852bfd9fdfe0387dccbbd296281712ed465a3c2b064d95b1a35db160413f4bdc。36 组 432 个数组与 shapeLitAir29.nSZstYOP 相同。下放 4.154 mm 碰撞预检拒绝；4.004 mm 通过 17 段、114 指令预检。直退和横向 -4 mm 的 IK 分支中断，+4 mm 的 39 路点撤出与 9 组开爪偏差检查通过。此回合未下放或松爪。

96 瓶肩适配预检：使用 shapeArmRing96.qO12Bepo/vision/scene 与 shelf_recovery_assets_v01 的原始网格，目录轮廓 SHA256 f41d958d3357e322ed19f54469f12676503e71b1ed0a8bb741cc6041ed414af1。bottle_registration.py 按 90%/55% 半径交点对齐瓶肩，保持原有瓶身差异和尺度上限。候选带上下各 10 mm，逐毫米检查 21 个截面、每截面 360 个方向。只做静态网格复核，未下发关节指令。96 上 test_bottle_registration 三项通过。

|商品|参考|距瓶底 mm|夹持带宽度 mm|最大半径差 mm|
|---|---|---:|---:|---:|
|SpritePETProxy|AppleJuicePET|47.539|71.866–72.000|0.067|
|LemonTeaPET|AppleJuicePET|40.182|63.881–64.000|0.060|
|MineralWater|GenericRedWineBottle|71.724|61.884–62.000|0.058|
|AmberLagerBottle|GenericRedWineBottle|72.035|60.886–61.000|0.057|
|PearCiderBottle|GenericRedWineBottle|76.381|63.881–64.000|0.060|
|PlumWineBottle|GenericRedWineBottle|93.879|65.877–66.000|0.062|
|SakeBottle|GenericRedWineBottle|77.003|59.888–60.000|0.056|

这 7 种属于原 10 种待建模板中的补充候选；可口可乐、百事、芬达仍无匹配。长颈组瓶底端点归一化差达到 0.751，须单独按本体支撑几何复核落座。现有执行模板和外扰验收数量不变。

96 瓶底复核：bottle_support_review.review_slot 对照 shapeLateralLeft96.ToC7vpBQ 与 shapeLateralRight96.gNmokjEI，两版各 108 件，核对货位、第二排 3 mm 偏移、碰撞凸包顶点及层板位置，原位用 original_slot_rgbd_36.csv 的视觉偏差。假设第二件直立且未被推移，以罐底坐标固定、首件倾角最多 0.25°、任意偏航计算纵向净空下界；按后件保留 1 mm、原位纵向 ±10 mm 选取对称容错最大的整毫米外移量。直立支撑按中心和偏差两端投影。单位 mm。

|商品|原位净空|向外移|新净空|三处支撑余量最小值|
|---|---:|---:|---:|---:|
|SpritePETProxy|1.860|5|6.860|25.245|
|LemonTeaPET|1.915|5|6.915|21.343|
|MineralWater|2.164|4|6.164|21.054|
|AmberLagerBottle|2.232|4|6.232|20.421|
|PearCiderBottle|2.071|4|6.071|22.198|
|PlumWineBottle|2.187|4|6.187|23.044|
|SakeBottle|2.295|4|6.295|20.020|

仅筛选落点，非下放轨迹。现场仍需视觉核对第二件未倾倒或前移，复验双指和全部臂段的净空，再独立松爪、撤臂。

29 shapeLitAir29.nSZstYOP/vision/full_shelf_visual_readback.json，SHA256 163239b58cc09446485a3fcf49546ca75c8ac17b141a7f1b7723decea98e7079。Lit [3,2,1] 从预置横倒开始，初始倾角 89.911°。inspect_rest_hover.review_in_air 对照 shapeLevelDry29.aUxpyzrU：868/868 步返回，两次各 108 步空中调平，各 1296 个碰撞预检点。双目与腕部复核倾角 2.291° → 0.022°，终点平移误差 0.142 mm，两段单指读数 20.56–20.92 N。16960 个物理步，55828 次表面检查无命中，邻物最大位移 0。仍持物，standing_ticks=0，非完整恢复。

rest_landing_review.project_seat 以原位及调平后的 RGBD 复算：横向 +0.476 mm，纵向 -0.375 mm，预计下放 4.004 mm，支撑投影最小余量 7.783 mm。shapeLitSeat29.QVkQKx97 独立仿真用于复现并预检下放、张爪和撤臂，不执行松爪。

96 BerryEnergyCan：shapeRestRight96.1QMpgm5w 和 shapeSlowRight96.ipz9hWVd 均 145 步夹持、抬高 26.32 mm，第二退架段分别完成 17/33 步后触发保护。前 16 对等进度指令最大差 0，实测最大差 0.000710 rad。慢速回合的单步冲量从 0.1102618 增至 0.1802977 N·s，增幅超过 0.045 N·s；没有邻物接触记录。新版 SIM_LIFT_PAD_HISTORY=1 可保留触发前 10 个物理步，待仿真验证。

原位视觉复核：[逐货位数据](original_slot_rgbd_36.csv)，由 rest_landing_review.py 对 29 shapeFallSurvey29.I5ymGFX3/vision 的 36 组 upright.npz 复算。108 件满架，36 个唯一首件货位，全部可恢复原位并独立拟合双目层板。14 个等径罐用筒身方法，Lit 与 15 个肩瓶、6 个长颈瓶用实际轮廓。与标称位置的最大绝对差横向 0.199 mm（DuffBeerCan），纵向 0.459 mm（FantaSaborNaranja2L）；左右相机层板高度最大差 0.057 mm。这是碰倒前的定位覆盖率，不是扶正成功率。

Lit 高清归档画面与预计直立位姿的离线投影：原位偏差 +0.242/-0.519 mm，预计下放 4 mm，重心投影到支撑边缘的最小距离 7.653 mm。实际落座需重新读取调平后的位姿、原始与实时双目和接触状态。

29 shapeLevelDry29.aUxpyzrU 回执 24ccd1b84fced2aedcaf2d5f8b5833410fa3e9feb05fd6cee32d767832dab6e4 已复核。145/145 步持物，868 条返回指令、编码器及指力与原悬停回执最大差为零。与高清回合 32 组影像/深度/外参相同。首段调平目标倾角 2.2735°，108 条规划指令，双路径、三偏移（0、±1 mm）各检查 216 点，共 1296 个无碰撞采样点。仅预检通过。

Lit 货列复查（shapeLitDetail29.KMOjNgIw）：inspect_hover_lane.py 将七个臂段、掌部和双指的 URDF 碰撞凸包在货架前沿截断，再算进入部分到各边界的余量。悬停端点按记录的两种指序取最坏值，左指深入 45.67 mm，掌部 0.96 mm，右指仍在外侧 3.58 mm。--all 将两指整个直线行程取凸包，逐条检查返回的 868 组指令和实测关节角，七个臂段均在架外，最小货列余量为第 848 步左指 21.728 mm（已扣 2 mm）。仅为采样点几何复查，不代替运动中点碰撞检查或罐体到后罐的间隙。

Lit 视野预估：inspect_level_visibility.py 读取 shapeLitDetail29.KMOjNgIw 的高清悬停、工位与机械臂 URDF。头/右头预测可见 75/68 像素，实测在 1 mm 内匹配 71/68，均在预测集合内。以第三关节固定的末端逆解估算，半程调平、完全调平、竖直落座分别为 78/94、81/114、77/113；在相同可见射线上，理想深度量化后均可区分上下 6 mm 高度假设。仅考虑机械臂遮挡，未计环境遮挡、滑移和实际接触，后三项需由实测核对。

29 shapeVisualReview29.CQS7DgJx：独立只读复核目录，5 个源码 SHA256 与本地一致。SingleSidedVisual 仅影响视觉投影，原图像和碰撞几何保持完整。在 shapeLitCarry29.76XbT2PH 上复现 4.537°。按原悬停位姿估算，前后两件同形罐在任意轴向旋转下，调平插值间隙下界为 2.948 mm（固定后罐且不计滑移）；预计下放 4 mm、两指各开至 42 mm 时左指距后罐的水平投影间隙 14.062 mm。未执行下放。

29 shapeLitDetail29.KMOjNgIw（fe0ade9a1d3626c906beabaf4399f803bb793c141b12a7e95153aaf44cf8e526）：同位 512 右头和 256 腕部悬停采集完成。31 组对应 NPZ 的头、右头、腕部 RGB/深度/外参最大差值为零；868 步返回关节指令、实测关节角和指力最大差值均为零，末 8 帧平台复核通过。双面网格两组均拒绝。剔除背面后高清无须补估自转角即可通过，倾角 4.547°，头/右头/腕高度计数 71/50/52、68/10/18、3597/2981/2916。与低分辨率补估自转角的 4.537° 结果相比，位置差约 0.040 mm，轴线一致性通过。未松爪。

29 shapeLevelDry29.aUxpyzrU：独立满架重放，SIM_REST_LEVEL_PREVIEW 绑定 shapeLitCarry29 原始回执。两套光学读数与原腕部轮廓核对后，使用 checked_level_path 预检首段调平的指令/实测关节、货架内各臂段以及携物碰撞，不执行调平。需查 rest_level_preview.status 和 sweep，不以启动或悬停判通过。

29 shapeLitCarry29.76XbT2PH（a793e81c2a1d1d28cc8a1206b399914b819b52915facc2db55e518daacc41b72）：Lit 预置横倒，第三关节偏置 +0.24 rad 保留到高位。868/868 步无保护触发或邻品碰撞，双指峰值 20.64/20.93 N，悬停误差 0.583 mm。未下放或松爪。离线 FK 扫描的罐体水平投影最小间隙 3.645 mm，不计滑移时段间下界 3.427 mm。

归档复核 inspect_rest_stereo.py <receipt> <project> --review-spin：原生网格双面渲染拒绝；仅剔背面仍拒绝。两组各 449 条腕部深度射线在 ±15° 内都选 +7°，次优差仅 0.000427/0.000794 mm，不能唯一辨识转角。重做三视角拟合通过，倾角 4.537°，左头/右头/腕高度计数 76/53/54、13/4/6、899/748/727。仅供单面材质离线分析，不改变在线判定或授权运动。

29 shapeRearWrist29.6pwSUn49（9d033792bcc47b3f459127788d23949916a6ab98382e82e60a5e661a75858b9b）：黑咖啡罐独立指垫探测，非机械臂扶正。前罐横纵偏移 37.740/2.912 mm。后罐左头 25 点跨度 45.50 mm，原生 512 腕部 44 点跨度 36.68 mm，两视角位置差 0.183 mm，投影余量 2.740 mm。右头 21 点跨度仅 9.29 mm，原后排双头检查未放行。

29 shapeRearDetail29.HAMOBthF（86452fb886f4fad4651a75d7f3aa5b32dd11361f33e7985e32a22f8a9f10bbbb）：黑咖啡罐指垫侧移 190 个物理样本与 marginPad29 完全一致。原生 512 右头与左头估计前罐横纵偏移 37.579/3.027 mm，后罐直筒段左/右 25/21 点，右侧横向跨度不足，rear_unresolved，实际臂指令 0。仅离线将取样带扩至连续等半径截面 4–58，头/右头/腕点数 39/32/16，横跨 45.496/10.585/35.106 mm，要求至少 20 点、33.750 mm；优先复核腕部高分辨率数据，不以左头单独放行。

29 shapeLitCarry29.76XbT2PH 已启动保持调肘进入高位悬停的独立仿真。主进程 438329，start_ticks 17652468，full_shelf_recipe_close96.py SHA256 71c73603dd71589f99998ee6a2be20490fe176874b6a0115f63a4938012403cc。结果以结束回执为准。

黑咖啡罐 3/7/1：29 marginPad29.90OS0vxo 的独立指垫记录（主回执 0157e8436b93956a7330d1d4d86692b53e6ab214035fbe6b37cd864b6b72f06e，shift_views.npz 301dfeb69da45afa94cd79207e8c0c401f41538b1272ea502bc37b506246a0e2）。滑动后仿真横纵偏移 37.740/2.912 mm，双头 RGB-D displaced_upright 估计 37.630/2.947 mm，颜色重合 0.945。原指垫对照回推后合计偏移 14.905/1.934 mm，末 100 物理步无指垫受力、倾角 0°，双阶段邻品位移峰值 0。仅为平移对照，未驱动整臂。原后排两头有效点 25/5，扩大至全直筒段也只有 39/8，维持 rear_unresolved。

SIM_PAD_REAR_DETAIL=1 仅用于 CONTACT_PAD_CYCLE 独立指垫预检；需开启同光心原生右头高分辨率与双腕相机，拒绝同时设置 CONTACT_PAD_RECENTER=1。单独保存 rear_detail_views.npz 并按原标准拟合后排，不执行回推。

满架横向侧倒预筛 lateral_tip_bounds.py：29 原场景 manifest.json（SHA256 9470c01771525874ca994d60d37cd8e15988850ee99cfa071309473aa28a3adb）。按首件碰撞包围盒旋转 0–90°，对相邻三排横向边界或层板边缘保守下界取较小值。绕底边原地转动时，双向正余量 7/36：BlackCoffeeCan、MilkCoffeeCan、TonicWaterCan、GingerAleCan、CherrySodaCan、GrapeSodaCan、DuffBeerCan。黑咖啡 20.190 mm、汤力水 9.189 mm，优先复核真实接触情景。Lit -49.810 mm，芬达 -174.810 mm，负值表示包围盒无法保证分离，需看真实轨迹。固定中心横坐标旋转则 36/36 双向正余量，但不是自由倒伏的预测。以上均未评估后排、机械臂、滚动或动力学，不能用来放行接触。

Lit 调肘进架候选（仅离线）：SIM_LIT_SIGHT_ENTRY 指向下述已核验的悬停回执，要求同时启用 SIM_LIT_SIGHT_LOOP=1 和 SIM_VERTICAL_RESERVE=1。保持原夹爪位姿路径，第三关节相对原轨迹增加 0.24 rad。按 shapeReentry29.ZY17ckXU 的过道观测和 URDF 推算，33 个进架路点逆解通过，保留最后一个下降步后，前 32 个路点扣除机械臂遮挡的目标投影左头 81–92、右头 18–32 像素，末点 82/21。未计其他货物遮挡、夹持滑移和深度噪声；待独立带载验证。原往返调肘路径仍为默认调肘方案。

29 shapeLitSight29.q3Ff3CV4 回执 d292773dba8d26da8598e6727973a94d1df38196d0f00fb9258d4b46e7f8d23d。居中横倒 Lit 已带载回到悬停，独立 inspect_hover 检查 1090/1090 条，errors=[]。调肘后腕/左头/右头拟合点数 899/84/23，原右头 0。回送段左右指峰值 20.64/20.93 N，16990 个物理子步无禁碰接触。悬停相对规划误差 0.566 mm，视觉倾角 4.513°，206 点碰撞模型最低点距层板：视觉推算 1.246 mm，事后仿真核对 1.156 mm。未执行落座、松爪或撤臂，不计完整恢复。

29 shapeLitReserve29.jNo01kt8：回执 8737be822ece6e5124ee96a7e2bef2149bfffa6b6a66c17bbc1389cb11f43ee6。单独启用 SIM_VERTICAL_RESERVE=1，保留视野调肘，提前最后一个垂直路点悬停。1084/1084 指令，inspect_hover errors=[]，实测倾角 4.512°、最低点净空 4.588 mm，视觉估计 4.660 mm。右头遮挡 126/126，左头与腕部在 1.5 mm 内匹配 71/890 点。仍处于夹持，未松爪。

离线朝向复核 inspect_rim_direction.py：读取 29 的 shapeDelayedVision29.ZiKTehLf/observations.json 所列 17 种商品、34 个居中横倒对照，直立与 disturbed_100 为输入。左右头拟合两个相反方向，用每个视角两种假设共同覆盖的射线比较截断深度误差，腕部不参与初始拟合。按基准 0.5 mm 深度补偿，34/34 方向与事后真值一致，最大原点误差 0.711 mm；固定初始拟合，仅将评分深度补偿调整到 0、1 mm 两端，32/34 仍一致。LemonRadlerCan 负向右头、GingerAleCan 正向腕部发生分歧，标记 require_new_view。结果只评估居中横倒的方向，不替代原先 22/34 的完整视觉验收，不授权执行。

inspect_rest_hover.deck_clearance_review 用目标局部碰撞网格求任意倾斜方向下的层板净空下界。原 Lit 放回预估路径最后两个点：4.190、0.761 mm，垂直步长 3.428 mm，横向 0.008 mm。实际运动仍以接触和视觉核验为准。

29 shapeTouchGrid29.KqTGQxdo：Lit 实际左指轻触并撤回，未叠加外力，3046 条指令，首次接触在第 1517 条，按原始子步去重共 4 条接触指令，峰值 0.090512 N。旧版 empty_trial.contact_commands 未在本入口更新，以 touch.samples 为准。物理记录峰值倾角 0°，视觉 upright_no_visible_displacement；邻品位移 0，16030 个物理子步未发现禁碰接触。不计为扶正成功。回执 5f68d3cacbabd65f37c916d8bb1143bfd4a939af0aaac321fb5a1b5f36059227。

独立横倒带载复核目录 shapeLitSight29.q3Ff3CV4，full_shelf_recipe_close96.py SHA256 21957bc6cfccce678209f9b891392a7d0255521a2b59f43e6b6c144fb4f242c0。

Lit 货架外视野复核：基于 shapeReentry29.ZY17ckXU 第 440 条实测臂角，在原 70 个过渡节点后追加 36 个固定工具位姿的调肘节点，第三关节增量 0.24 rad，再反向 36 个节点复原。用同站位 URDF 重算，最大相邻步长 0.0147541 rad。仅 SIM_LIT_SIGHT_LOOP=1 且匹配原始抬升、翻正回执和载荷偏差时使用；仍需全程碰撞、插值、夹持、当前双目和腕部视觉核验。到悬停为止，不放开夹爪。此前的轻触任务 shapeTouchGrid29.KqTGQxdo 与这个横倒对照独立。

29 shapeEmptyGrid29.Gm5xf6M3：Lit 3/2/1 空载往返 2930 条指令，9 × 2907 点路径检查，15450 个物理子步无碰撞，邻品位移为零。独立回执 e7e842b77ac3bc004b0e1455cbecf625a54fe6bf7e4b07288bf688caa2f17b8b。此回合没有接触商品。

对 shapeReentry29.ZY17ckXU 的独立只读分析：136 个右头遮挡点到上臂和肘部可视网格的最近距离均小于 0.93 mm，分别 97 / 39 点。inspect_aisle_visibility.py 固定夹爪位姿，含双指两种开度顺序取较少可见数，第三关节相对原位增加 0、0.18、0.21、0.24、0.27 rad 时，右头预计未被机械臂遮挡的罐体像素为 0、9、21、32、33。仅做可见性筛选，尚需负载全路径预检和当前双目实测。

29 shapeReentry29.ZY17ckXU，回执 b41de64a31a24032b16eef4cdb87091025cccb13f208e8e1a916d0bed54da770：Lit 复现翻正，货架外放回第一段执行 440 条指令，终点误差 0.853 mm，无物品碰撞；右头相机 136 条预期射线全部被近处表面遮挡，原流程报 insufficient fixed views for joint fit，未进架悬停或松爪。离线用同一回合 disturbed_100 和 upright 重新提取 283 个参考色像素，把 recipe_retreat_12 的左右头分别按腕部位姿变换到 recipe_return_aisle，配合当前腕部和左头联合拟合。两次点数 [899,85,102]、[899,85,5]，分组位置差 0.078、0.118 mm，角度差 0.044、0.017°，倾角 4.511、4.516°。两次均过腕部偏移复核，第二个历史视角仅 5 点。历史观测只作诊断，不作为当前右头或执行凭据。

站位来源复核：29 的 full_shelf_aligned_36.ldGv2BjX/work/aligned_stations.json 与 recovery_v01/shelf_calibration.json 对比，36/36 的 trace_sha256、首帧实测臂角、夹爪开度相同，底盘世界坐标和升降柱绝对值则均不同。新货架用首件 XY 中心、层板上 60 mm 作为锚点，统一到升降柱安装系 (1.0, 0, 0.212351927) m，36 列最大锚点误差 0.0021 mm。第 2/3/4 层升降柱分别 50/450/850 mm；Lit 从首帧 351.55 mm 改为 450 mm。应称为新货架对齐站位，不能称为原始底盘、升降柱绝对位姿复现。

离线轮廓分析：shelf_profile_clearance.py 读取当前试验 vision/row_gap3.json 和 recovery_profiles.json。假设第二件保持直立，首件在原中心向后倾斜，两件同轴截面间距在 0.25° 时均超过 1.78 mm；1° 时 32 列不足 1 mm，4 列出现截面重叠。Lit 在 0.25°、1° 时分别为 2.16、0.22 mm。该分析用于判断调平时机，实际验收仍查物理接触。

29 shapeTurnCheck29.uiIUFDW9：Lit 末段关节补偿后视觉倾角 0.149°，仿真实测 0.158°。退架和翻正复核 15,600 点，无碰撞。放回 103 个路点通过实测和指令双路径、每条三个横向偏移的预检，预测悬停位置误差 1.52 mm、倾角 4.61°。本轮止于持物翻正，不计放回成功。

29 shapeRestRight29.w9HY7Agk：Lit 横倒对照 11 段退架及第 12 段翻正均通过腕部核验，视觉倾角 0.431°、仿真实测 0.442°，无邻品接触。放回路径 103 个路点，最大关节步长 0.014754 rad；第 3 关节实测相对目标 -0.005317 rad，指令减实测 +0.005096 rad，均超出原 0.005 rad 连续性门槛。未放回或松爪。后续只允许使用同一轨迹、同一驱动终点下的末八帧编码器补偿复验。

形状迁移复核：8 个完整恢复模板来自外力扰动。其余 18 个有模板的商品全部属于 adapt，未达到 same；苹果汁瓶可供 8 个候选调整，汤力水罐 4 个，西柚汽水罐 5 个，Monster 能量饮料 1 个。没有模板的 10 个商品，优先验证芬达、矿泉水和梅酒瓶三组代表。机械臂首次触碰后自行倒伏再恢复的结果独立统计。轻触必须匹配原站位的几何摘要、货位和无碰撞空载往返摘要，形状迁移只提供候选抓取点。

96 shapeArmRing96.qO12Bepo：莓果罐独立几何复核通过，尚无空载往返凭据。29 shapeRest82Lift29.ojCglVpI：Lit 横倒对照长行程抬升 24.873 mm，145/145 步夹持，末端相对滑移 1.767 mm，未见邻品碰撞；此阶段尚未翻正。

第一轮直立接近预检 shapeArmGrid29.VLNjI2pz 与 shapeArmGrid96.lGUzlTxm 已结束：Lit、牛奶咖啡、酸奶瓶、西柚汽水罐、苹果汁瓶通过，莓果罐的原始底部估计与层板差 1.861 mm，未通过 1.5 mm 门槛。保留真实罐沿的三视角联合拟合离线误差 0.651 mm，另以双头独立拟合圆柱中心并复核支撑面。苹果汁瓶 shapeEmptyGrid96.N8YDeP1Q 独立空手复验与批次场景的视觉原点横向差 1.842 微米、纵向差 1.350 微米，在 1 微米复现门槛前停止，未执行动作。

29 shapeDelayedVision29.ZiKTehLf/observations.json：将五个早期观测替换成同一原始静帧，测试延迟倒伏的视觉分支。17 种商品两个朝向共 34 个静置横倒对照，22 个通过，最大原点误差 0.515 mm。实测接触历史仍要求五帧连续，已有冲突、单帧方向信号、原位未空或腕部无法区分朝向时不使用此分支。离线对照不作为误碰回合。

Lit shape82Encoder29.X3U86fF7：试提 6.225 mm，已按原补偿系数绑定独立长行程复验。莓果罐 shapeSlowRight96.ipz9hWVd：第二段减速一半后第 34 步触发 0.1102618 → 0.1802977 N·s 增量保护，无邻品接触。上一物理步左右指合力约 19.446/21.342 N；增量保护按单点最大冲量计算。新日志增加保护触发帧的逐接触点记录，阈值不变。

直立原位预检：29 shapeArmGrid29.VLNjI2pz（Lit、牛奶咖啡罐、酸奶瓶），96 shapeArmGrid96.lGUzlTxm（西柚汽水罐、苹果汁瓶、莓果罐）。29 的 Lit 3/2/1 左指几何预检覆盖 9 个横纵偏移，最早、标称、最晚接触索引为 42、50、57。该步骤未执行动作。批量输出按站位、货位、单条试验摘要绑定，空载往返与实际轻触需分别复核。

横倒独立对照：

- 29 shape82Encoder29.X3U86fF7 使用 82% 关节补偿，53 步持续夹持，抬升 6.225 mm，连续离板 155 个物理步，掌内位移 1.768 mm，倾角变化 0.082°，指力峰值 22.11 N。无非目标接触。后续完整抬升保留同样补偿比例。
- 96 shapeRestRight96.1QMpgm5w 抬升 26.320 mm，第一段 72 步完成，第二段第 18 步触发手指冲量保护。峰值 0.200872 N·s，仿真 100 Hz，未达到绝对上限，触发逐步增量保护。无非目标接触，邻品位移峰值为 0。下一次仅第二段插值从 20 改为 40，保留保护判据，记录触发前后冲量。

上述两组均没有新增机械臂误碰后完整扶正的通过案例。

## 满架横倒对照：闭合方向与受载补偿

这组将首件置于本列横倒支撑面。与机械臂误碰、外力倒伏分别统计。共同规则由货物轮廓选择抓取带和朝向；受载补偿只用同一工位、抓位及预紧值下的关节编码器误差，不跨商品套用。

- 29 Lit：shapeContinuousJaw29.N9JNNcdx 用连续逆解复核端部抓位，两个候选在回架转向无解，一个退架第 7 段无解，一个第 6 段预计夹爪碰邻列芬达 1.5 mm，均未执行。切回已验证的接近轨迹，shapeRestEncoder29.1Jed3MGB 在试提前扫掠第 69 点预计接触第二件，未抬升。
- 96 BerryEnergyCan：端部抓位 shapeLevelJaw96.PKu49iNh 通过插值碰撞检查。shapeLevelEntry96.HI40tqxI 张爪接近 360 步，168/246 步与近距离腕部复核通过，未闭爪。
- 96 原抓位 shapeRestEncoder96.HZXlb9XE：20 N 预紧，抬升由 4.263 mm 提升至 7.670 mm，53 步持续夹持，离板 178 个物理步，掌内位移 1.166 mm，单指峰值 21.37 N。无非目标接触。按相同轨迹与补偿重放前 53 步合格后才允许继续抬升。

- 96 shapeRestFullLift96.vIh0InaD 已复现试提并完成六路点抬升，145 步均持物、连续离板 638 个物理步、抬升 26.320 mm、掌内位移 1.167 mm，无非目标接触。SHA256 6d6f9027e187a6f60b7676713c3d0abe325d5419fe155cda922355aecb116c89。罐仍横置，下一段 shapeRestRight96.1QMpgm5w 为 10 段退架与过道转正，单独检查。
- 29 shapeHalfEncoder29.0gHmSvoB 使用一半补偿，抬升 4.665 mm，连续离板 143 个物理步，53 步均持物，无非目标接触，未过 6 mm。shape82Encoder29.X3U86fF7 为单独的 82% 补偿试验。

## 两指中点与手掌位移对照

两路点试提，完整保留 50 N 单指上限和原始手掌坐标滑移保护。20 N 下 Lit 与 BerryEnergyCan 均持续夹持 53 步，无非目标接触，均未达到 6 mm 试提高度。shape_skill.jaw_motion_audit 离线对齐每条指令结束时的左右指关节和罐体原点。Fetch 左指沿 -Y、右指沿 +Y，两指中点变化为 (Δ右指 − Δ左指)/2。这里统计原点相对指间中点的平移，不代表指垫接触点的切向滑动，不用于放行。

| 商品 | 预紧 | 末次相对手掌 Y / mm | 末次两指中点 Y 变化 / mm | 相对中点三维位移峰值 / mm | 抬高 / mm |
|---|---:|---:|---:|---:|---:|
| Lit | 12 N | 1.549 | 1.426 | 2.292 | 第 37 步中止，表中仅含前 36 步 |
| Lit | 20 N | 1.737 | 1.726 | 0.327 | 2.227 |
| BerryEnergyCan | 12 N | 1.119 | 1.106 | 0.335 | 4.583 |
| BerryEnergyCan | 20 N | 1.136 | 1.121 | 0.328 | 4.263 |

20 N 回执：29 shapeRestLoad2029.ZyKlaBsT；96 shapeRestLoad2096.mNJu2AiS。中部抓点预检 shapeBalanced29.Oq0FIQox 和 shapeBalanced96.JfYY64Wp 中，Lit 的 10 个和浆果罐的 30 个候选都记录到与同列第二件的碰撞。改用端部抓点，按半径配准 24 mm 指垫深度，测试更接近水平的闭合轴：shapeLevelJaw29.fONFFUvU 和 shapeLevelJaw96.PKu49iNh。浆果罐规划候选接近角 69°、回架转角 -24°；以独立扫掠与闭环仿真验收为准。

## 12 月 16 日：满架横倒对照，闭爪与试提

* Lit（29）：shapeRestEntry29.63N1jCSr 张爪接近 320 步，shapeRestClose29.adfAM5wB 闭爪 80 步，shapeRestLift29.m6lk3q2Z 在 12 N 预紧试提第 37 步触发 3 mm 滑移保护，实测 3.010 mm。
* BerryEnergyCan（96）：shapeRestEntry96.KaQjkwbn 接近 348 步，shapeRestClose96.xxJMgWHE 闭爪 83 步，shapeRestLift96.TUXv8NId 在 12 N 预紧下 53 步均持物，连续离板 157 个物理步，抬高 4.583 mm，滑移 1.140 mm。试提未达 6 mm，且滑移大于延长试提所需的 1 mm 上限。
* 两个回合均由静置横倒开始，不算碰倒恢复。双指在闭爪末 8 次采样均夹持，试提时无非目标接触和表面相交。

## 短罐接近净空对照

更正：下方早期 shapeShortHand29、shapeFitted29、shapeClear29 以及旧 shapeHandFit29 的离线接近方向误用了局部 X，原文件只保留溯源。Fetch build_grasp_pose 的三列为正交轴、闭合轴、接近轴。按局部 Z 修正后，已用五个偏转角对照 pregrasp_positions 的 60 mm 起点、闭合轴和 24 mm 指垫中心。以下短罐数字重新核实自 shapeZAxis29.FgygRYrf/{short-cans,fitted,clearance,ends}.json。原位直抓 147、较小预开度 105、端部 ±25°/±45° 斜抓 168，均出现相交；630 个净空对照中有 348 个无环境相交。下方首次可行档位与最佳净空数值仍一致。全臂轨迹预检一直使用局部 Z，不受离线脚本错误影响。

满架静置对照：29 的 shapeCenteredYaw29.vtZEIB2d 中 Monster、Lit，以及 96 的 shapeCanSites96.XEfAjZJj 中 BerryEnergyCan 均通过至回架悬停的全路径几何扫掠。轨迹与扫掠摘要见 fallen_transfer.REST_ENTRIES。此项不计外力倒伏或误碰恢复成功。

96 的 shapeCanSites96.XEfAjZJj 中，GingerAleCan、GrapeSodaCan 在本列中央横倒时各 22 个逆解候选均记录到手指与同列第二件相交。29 用 audit_centered_hand.py、Monster 的手部相对姿态和原满架网格做独立静态诊断。三组原始记录在各自目录的 check.json：

* shapeShortHand29.zhY2m9vi：7 种 × 7 个绕罐轴角 × 3 个轴向抓位，147 个候选均在接近阶段相交。
* shapeFitted29.T9eziyY5：预开度改为夹持带直径 +6 mm（上限 80 mm），7 种 × 5 个角 × 3 个抓位，105 个候选均在接近阶段相交。
* shapeClear29.IFo62rcJ：只改变假设的倒伏中心，向前 0 至 32 mm，步长 4 mm；未移动后排。筛选手部无外部相交且两指首次触碰目标均在闭合段。首次有候选的档位：DuffBeerCan 8 mm，CherrySodaCan、GingerAleCan、GrapeSodaCan、TonicWaterCan 12 mm，BlackCoffeeCan、MilkCoffeeCan 16 mm。姜汁和葡萄罐在 12 mm 处的最佳采样净空分别为 2.07、2.39 mm。

这些是离散采样，不是最小安全距离。未核验横倒支撑、载荷、整臂和放回，不允许据此移动商品、放宽放回范围或直接执行。

## 12 月 16 日：横倒姿态与视觉定位对照

29 的独立静置场景保留 108 件商品和原采集工位。仅将首件横放到自身列中心，用实际凸包支撑面确定滚转角，不施加持续外力。初始水平姿态下 Monster 滚落、Lit 接触后件，记录见 shapeRestPair29.G4CmVNTm。支撑面初始化后，shapeFacetPair29.SlgFgMMH、shapeFacetSurvey29.9jUHFBhk、shapeFacetMirror29.Zkh3IhdW 共 17 种 × 2 朝向均通过 800 个物理步的静置检查。这是可复现的对照，不是机械臂碰倒后恢复。

shapeSideVision29.euVtFZKL：使用货位对应的外形轮廓、双头深度定位、腕部独立复核。34 个姿态中 22 个通过，朝向符号均正确，最大原点误差 0.515 mm；其余 12 个不下发动作。两个方向都通过的有 GingerAleCan、GrapeSodaCan、MonsterEnergyDrink、LitEnergyDrinkClassic、BerryEnergyCan、AppleJuicePET、WheatBeerCan、DryAppleCiderCan、YogurtDrinkBottle。

shapeRestPlan29.qZ46tC3h：Monster 正偏移约 47 mm 的两个抓位能通过张爪接近预检，但回架转向无连续逆解。负偏移约 49 mm 的候选在退架通道第 8 段被拒，存在夹爪与相邻 Lit 的碰撞解。只做规划，未发机械臂指令。

## 12 月 16 日：形状迁移和独立复核

阶段统计：8 种已在外部扰动后完成全臂恢复，18 种匹配已有形状模板但仍待完整验证，10 种需要新的形状验证。见 shape_route_36.csv。

96 的长颈红酒瓶：shapeWineHigh96.gq7A2kpv/vision/full_shelf_visual_readback.json，SHA256 561980dbd50ba9a902c4593ef0cc660bb307dba720be82ea7e17afcb68ca46b3。外力侧倒后视觉定位，回架调平时用同外参 512×512 右头部深度复核。倾角 89.770° → 0.020°，最终相对货位中心偏差横向 -0.334 mm、纵向 -0.130 mm。100 Hz 连续 31245 个恢复采样，无非目标接触或邻品扰动；末 105 帧撤臂、无夹持、层板支撑，1.04 秒无位置漂移。正反向历史预筛结果不覆盖。当前其他长颈瓶未达到直接迁移条件。

以下是独立对照，不计为新增成功：

- 29 的 audit_centered_hand.py 仅做静态手部与商品网格检查。采用相同满架、后排 +3/+6 mm，假设首件已横倒在本列中央。接近 60 mm、闭合、试提 26 mm；不含整臂 IK、持物动力学或实际倒伏过程。shapeHandFit29.68Jx0xRF 与加速版 shapeHandFit29.TIfXbJru 的 60 条检查结果完全相同。魔爪罐 14/30、Lit 12/30 无手部对周边的网格相交。
- 29 shapeHandFit29.mtBp2K7p：按高度换算抓点，沿罐轴从原模板抓点平移 +48 mm（Lit +47.727 mm），保持原角或绕轴 -10°。货位横向 {-5,0,5} mm、纵向 {-2,0,2} mm，夹爪随观测位置同步平移。两物品两种角度分别 9/9 未相交，但各仅 6/9 的最小净空达到 2 mm。最小值 1.000、0.894 mm；+35 mm 方案各有 1 次碰撞。原始 Lit 两方向的倒伏均存在先期碰撞，尚无完整成功。
- 96 shapeWineSeat96.5qmg7658：红酒瓶完成第一段调平，右头视角 44 条射线中 1 条与预测深度差 533.85 mm，因超过 2% 门槛保护停止。物理审计倾角 2.219°，没有放开。shapeWineHigh96.gq7A2kpv 独立复验，仅调平时启用同光心 512×512 右头深度，保留原阈值。

29 魔爪罐独立完整扶正已通过。外部扰动倒伏 89.733°，回位横向 +0.686 mm，纵向 +0.232 mm，最终 0°。连续 19655 个物理步中，机械臂误碰、目标碰邻货、新增商品接触、邻货扰动均为 0。最后 105 个采样点已撤臂、无夹持、层板独立支撑，跨度 1.04 秒。档案：audits/recovery_v02/shapeMonsterStage29.9R0XzW5g/vision/full_shelf_visual_readback.json，SHA256 7fff836ab2f6d4b3e0d96b7ac915099b41c6de96ada9ccab69b113a12c611e54。采用 shapeMonsterCenter29.gGutUyq1 的候选 1：轴向偏移 -0.977 mm，接近角 62°，插入比例 0.67926，闭合轴 -8°。

同形同尺寸优先复用夹持位和姿态；近似形状按高度换算轴向抓点、按局部直径重算开度，再用目标本身的碰撞外形复核。只有通过完整恢复的模板才参与跨商品迁移。关节轨迹、受载偏差和悬停记录必须对应本次商品及站位，不能直接套用另一件商品的凭据。

- 29 魔爪罐：shapeReserveHover29.LmsGCh9f 留出最后一小段下降量，shapeMonsterSeat29.3vYttOc6 用原生网格测得约 4.42°，超过单段调平范围。shapeMonsterStage29.9R0XzW5g 分两段调平，中途重新观测后才继续。
- 96 红酒瓶：shapeStereoHover96.6N3XZ7vS 提前接触层板。shapeWineReserve96.GK2qVLxY 留出约 3.43 mm 后，844 条回架指令完成，悬停三视角测得 4.4232°，91463 次表面检查零命中，未松爪。shapeWineSeat96.5qmg7658 是独立放置复验。
- 29 黑咖啡罐与 96 汤力水罐：shapePostTouch29.9DXmHWC0、shapeTonicTouch96.ABcHFTAs 为仿真机械臂轻触后保持直立的对照，不计为倒伏扶正。
- 29 平移对照：samePad29.cnFDAvRr 仅由指垫代理产生。shapeOffsetAudit29.qWBNlTUE 估计横移 37.63 mm，平面误差 0.116 mm。shapeRearCheck29.Bbzal74O 检查拟回移 19.63 mm 的整段路径，后罐左右视角分别仅 25、5 点，后罐位置未获双视角确认，未发出动作。该检查只筛除平面碰撞风险，不能代替全臂扫掠。

## 12 月 16 日：按形状选取货位定位方法

29 和 96 分别读取 36 个 GLB，65 个轴向截面与本地目录半径的最大差异为 0.000499 mm，分类一致。15 个有肩瓶、6 个长颈瓶、1 个非等径罐采用完整轮廓；14 个等径罐采用直筒侧壁。Lit 的侧壁半径跨度 0.165 mm，超过 0.1 mm，不套用等径模型。不同商品中没有两件同时满足形状和尺寸误差均小于 1% 的原样复用条件。几何路由不替代独立抓持、转正、悬停凭据。

边列：从两台头部相机分别拟合后排，对静态货架的非支撑面用 64 段径向轮廓的包围盒估计净空下界。正值为留在层板内，负值为伸出；单位 mm。输入为两组历史外力倒伏录像，不是模型动作。

| 商品 | 层板边距 | 非支撑面净空 | 后排净空 | 可做静态路径预检 |
|---|---:|---:|---:|---|
| Monster | 17.071 | 18.970 | 17.460 | 是 |
| 西柚汽水 | 3.068 | 25.074 | 13.166 | 否 |
| 酸奶饮料 | 0.069 | 26.936 | 12.545 | 否 |
| 苹果汁 | -48.903 | 12.899 | 8.130 | 否 |
| 可口可乐 | -49.133 | 1.439 | 9.550 | 否 |

29 shapeCalibratedHover29.eVMsq8QV 的通道检查点：492 条指令、位置误差 0.977 mm，无违规接触。第 3 轴带载偏差 5.342 mrad，转正基准 5.426 mrad。shapeAisleResweep29.5duJTStQ 在相同负载复核后比较实测和已扫掠带载路径，保留 5 mrad 跟踪误差、9 mrad 带载偏差上限；增加 8 个静止周期和通道处三视角拟合，再用两组姿态复查余下路径。

96 shapeCalibratedTurn96.rbz7GrG6：补偿后红酒瓶实际倾角 0.040°，腕部 27.25，三视角 90.25，回架仅诊断扫掠通过，未执行。shapeNativeTurn96.YLyAErR3 为独立高清复核。

## 12 月 15 日双机实测

### Monster 货架外持物转正

29 shapePadTurn29.EcMbhjjF：视觉回执 3fb812a556f2f565491a80fc81ac65417ddaf04c9b6b58e03d3913fe6cbecace。抬高 25.935 mm，完成 11 段退架和第 12 段转正。视觉倾角 0.581°，事后物理审计 0.322°，无非预期碰撞。抬升至转正共 1,709 条控制记录，双指单指力范围 10.775–13.809 N。未放回：第三关节相对规划差 -5.561 mrad，驱动与实测差 5.432 mrad，超过回架预检的 5 mrad。

后续 29 shapePadTurn29.m3pIjga4 只验证转正末段关节补偿与回架预检，禁止松爪。其启动时引用目录前缀有误，已将上述原始回执按相同 SHA256 复制到 shapeTrimTurn29.EcMbhjjF 并标记 REFERENCE_ONLY，后者不是独立试验。

### 连续抬升与退架前复核

- 96 shapeLoadTurn96.hRJA1niU：酒瓶 145/145 步夹持，升高 26.122 mm，末 622 物理步离板，未检出非预期碰撞。按手掌刚性附着估计，腕部目标与 6 mm 偏移候选分差 -66.8，首段退架前停止。
- 离线复现时对原生毫米深度使用 read_views(..., match_sensor=True)。直接使用 float32 米数会把本应排除的 80 mm 像素算进深度有效区。按原生毫米重算可复现 513 个匹配点、分差 -66.8。
- 96 shapePadTurn96.wEDPRcIM：按夹持中心的 1.557 mm 实测位移修正目标位置，腕部 663 个匹配点、分差 +354.8，与离线一致。随后首段限位检查拒绝，退架命令 0。六个抬升节点后三个腕部旋转角均贴 2 rad 上限，最大指令 1.998490 rad，最大实测 2.000690 rad。没有把此轮计为成功。
- 96 shapeRollTurn96.wY70n2Cd：另测首 53 步后逐渐引入 2.5 mrad 腕部余量，逐指令检查实测限位。29 shapePadTurn29.EcMbhjjF 对应能量饮料罐，独立记录。

### 两节点试提：同抓点关节负载前馈对照

| 主机 / 商品 | 预紧 | 原试提 → 补偿后净升高 | 最后连续离板物理步 | 补偿后相对指垫中心最大平移 |
|---|---:|---:|---:|---:|
| 29 MonsterEnergyDrink | 12 N | 2.302 → 7.290 mm | 160 | 0.092 mm |
| 96 GenericRedWineBottle | 20 N | 3.597 → 7.371 mm | 162 | 0.143 mm |

两组仿真均为倒伏后试提，53/53 步夹持，未记录非预期碰撞。未执行转正、落座和撤臂，不计入完整成功。独立 76° 罐体对照中 16 个 IK 候选全部失败，未执行。

- 29：shapeBalanceLift29.lO5mt7PG → shapeFeedforward29.TazuBftO，后者 vision/full_shelf_visual_readback.json SHA256 692601d05aeb06af067e8b15631bb68bc660f3fa171ea9df4b347d6a310995f4。
- 96：shapeBalanceLoad96.xT3EnHRR → shapeFeedforward96.Wh0RQVLn，后者同名记录 SHA256 78ecb3e69267122e548007c15a2fa93502296beed65d8d2497922639a2d8dbec。
- SIM_ENCODER_LOAD_REPLAY 只读同轨迹、同预紧的已锁定历史关节指令与实测角度，平滑引入最大 4.45 mrad 补偿。原始及修正驱动路径均通过检查。不能直接向其他负载复制偏移量。
- 离线核对：Fetch 掌内 Y 轴指垫中心平移为 (右指增量 - 左指增量)/2。两组试提末端掌内总偏移仍约 1.55 mm，主要由两指共同让位解释。相对指垫平移仅用于审计，不替代掌内位移保护。后续需验证保持补偿的连续抬升与携物退出。

### 抓点和平衡位置

- 29 shapeMonster2029.PsKaVNg0：Monster 预紧 12 → 20 N，53 步持续夹持，离板高度 2.407 → 2.114 mm，掌内相对滑移 1.518 → 1.690 mm。增加预紧未改善承重。
- 96 shapeAxialLift96.I7oqHBGa：红酒瓶 12 N 在第 31 步出现层板接触保护。shapeAxialLoad96.Y8PP3qhl 同轨迹 20 N，末 113 物理步离板，净升高 3.619 mm、滑移 1.548 mm。均未达到 6 mm 试提门槛，原检查保留。
- SIM_CENTROID_BANDS 仅用于无动作预检。以商品轴向半径积分估计匀密度体积中心，在已知夹持带和平衡位置间按 100%、75%、50%、25% 插值，重新检查货列、指垫与携物路径。原红酒瓶仅登记为 grip_only，不能作为已扶正模板。
- 96 pairAxis96.41ClgZN2/checks.json：樱桃罐架外与回架画面双向拟合，腕部坐标系内两端分别相差 0.0755、0.0836 mm。将早期腕部相机外参沿三个轴各移 ±6 mm，六个反例全部拦截。仅审计，不替代实时碰撞、夹持和放置保护。

### 反向倒伏与多视角复核

- 29 shapeMonsterGrip29.3lV3Xwya、96 shapeAxialGrip96.fxh03FHa 分别闭爪 86、89 步，末 8 帧全夹持，指垫复现偏差均为 0，未检出碰邻品或机械臂误碰。29 shapeMonsterLift29.uIcQMcJ5 以 12 N 预紧试提，53 步全程夹持，末 96 物理步离板，抬升 2.407 mm，掌内滑移 1.518 mm，未达到试提 6 mm 门槛。

- 96 shapeAxial96.gY22LMvS 的架外 25° 轴向转动解决了原关节限位问题，但连续 75 个转正路点超出单段 31 点约束。shapePartition96.qg7DkXi8 拆成 25/25/25 后整段插值扫掠通过。两次载物及回架的 307 个路点逐项相等，展平后 JSON SHA256 均为 da8c653ca487a30fea595587ac73db8d53f6e0b17db0e24f0b9c93d45d5f06fb。
- 29 shapeMonsterStereo29.BOWkEIjK 张爪 408 步，192、280 步三相机联合最小分差为 41.05、43.60。独立闭爪前腕部分差 123.2，8213 次表面核对无相交。张爪轨迹回执已登记，复现时须重检同一对观测时刻与指垫几何。

- 29 shapeCoffeeMirror29.wMJ64xjr 两罐的独立反向几何复核通过，黑咖啡罐与牛奶咖啡罐末端位置误差分别 0.009410 和 0.009410 mm。均为 0 条机械臂指令，尚无反向夹持证明。
- 29 shapeMonsterEntry29.XCxeUQjC 的第 192 步，腕部单独比较横移 6 mm 候选的最小分差 22.05。shapeWitness29.HfyFKGaC/review.json 同时比较两头相机同一候选，合计最小分差 41.05，三个轴各 ±6 mm 反例均拒绝。此验证只用于张爪接近；不代替闭爪前的近距离独立检查。
- 96 shapeCherrySeat96.JVvFPz0X 回架时右头 83 条投影射线全被遮挡。用同一回合左头架外、左头回架、腕部回架深度与腕部相机相对运动离线复核，倾角 4.577°，多初值位置极差 0.093 mm、角度极差 0.067°。给早期腕部相机高度人为添加 ±6 mm 两个反例均拒绝。仅是遮挡诊断，不可据此松爪。

### 双目静止复核和长颈瓶避限

- 96 shapeTonicTouch96.ABcHFTAs：左指轻触汤力水罐 0.333 N，3546 条接近及撤臂指令，无误碰，目标仍直立。撤手 5 帧无倒伏预警。腕部缺可信深度，原流程要求新视角。headCheck96.PVsVGUX2 用同一对保存的前后观测对照：两头部相机分别估计位移小于 0.002 mm，联合拟合 148 点，新增复核判定无需动作。仅为轻碰反例，不是机械臂碰倒后扶正。
- 96 shapeNeckReserve96.HtLDT3Tn：长颈瓶 36 个候选，4 个通过接近后在转正时连续 IK 失败，0 条机械臂指令。新增 SIM_AXIAL_TURN 仅用于独立几何预检，在架外试验绕瓶轴旋转，回架扣除已有角度。jointCheck96.CdLdlo8V 的 44 项测试通过，不算实物轨迹通过。
- 29 shapeAppleDiagonal29.YJJkQAWJ：苹果汁瓶 89.758° → 0°，半程调平前横移 -14 mm、外移 8.6 mm、偏航 4°。最终横向/纵深偏差 -16.73/-8.39 mm，撤臂净空 26.13 mm。
- 96 shapeMilkAxis96.dYP9WCOT：牛奶咖啡罐 90.145° → 0°，二次调平前外移 6 mm、偏航 20°，三视角微调轴向和位置。最终偏差 +0.01/-6.84 mm，撤臂净空 18.44 mm。
- 两条均为外力倒伏后仿真恢复，松爪撤臂后稳定 1.04 秒，未检出机械臂误碰或目标碰到其他商品。轨迹与恢复证据 SHA256 见 recovery_profiles.json。累计 6 种有外力倒伏后完整案例，其中黑咖啡罐为撤臂记录独立复核。尚无机械臂碰倒再扶正的完整案例。
- shape_route_36.csv 按外形重算。模板的调平时机、横移量与偏航只作规划参考；不同货位和倒向须重新检查邻件、可达性与碰撞。29 neighborProfile29.8aNHQETK 的 72 条历史倒伏观测中，4 条无邻件预警，60 条有碰撞记录的均被提示风险或要求重观测，另 8 条无碰撞记录也被保守拦下。


96 shapeCherryLift96.wUs97p9C 两路点 5.387 mm，未达到 6 mm。shapeCherryThird96.49iruy93 维持 12 N 预紧，第三路点达 10.050 mm，连续 334 个物理步离开层板，无误碰。只作为试抬通过，下一阶段需完整退架与转正。

96 shapeCherryExact96.QF3DXyFL 复验 364 步接近与指垫检查通过；shapeCherryGrip96.MxS82QAq 复现指垫差 0，闭爪 81 步，末 8 帧均夹持，12962 次表面检查无碰撞。仅为层板上夹持。shapeTallCola96.8qgy0WxQ 预检长瓶 13 段退架与转正几何通过，原 22.5° 至 26.5° 正向偏航与 Monster 同样无连续回位解，独立反向预检使用 SIM_MIRROR_YAW_SCREEN。

96 shapeCherryEntry96.H7rPZZTN 张爪接近 364 步，无碰邻品，闭爪 0 步。末帧粗采样深度投影 413/484 匹配、59 冲突，原判据拒绝。同一帧使用接近阶段的精确径向投影，542/546 匹配、3 冲突，偏移对照分差 222.05。后续反向抓取按精确投影验证，保留 sampled_wrist_comparison，不调整阈值。

29 shapeAppleHome29.ZUCTqWe9 的苹果汁瓶到达悬停位置，腕部匹配 168/169，但覆盖不足（spread=False）。仅取最后 8 帧载荷和关节读数作为参考，shapeAppleSeat29.IJtuk33S 需在新回合重新三视角定位，未通过前不允许下降。

96 shapePadMirror96.7OxhiyFA：三条反向倒伏预检完成，无执行异常。樱桃汽水罐指垫内移后通过插值回位 2460 个采样点，终点偏差 0.00941 mm，倒伏阶段零碰邻品。反向轨迹及 tip_sweep.json 分别锁定 SHA256 ba08608a0c50bedf0c4e77db4f674713049aa1efbde9de983bb63e9949bb6a81 和 da10f465a4571cab1526de0579b5d1bf06df74996afdacf9f3dc2b5d2a9cc41e。张爪接近回放 shapeCherryEntry96.H7rPZZTN 独立验证。

可乐 4 个闭爪候选在水平退架时被货架阻挡，各检查 872 次。SIM_TALL_SCREEN=1 仅用于无动作可乐反向几何筛查：先抬瓶底，再逐段倾斜退出，保留碰撞及关节检查。Monster 4 个携物候选中 2 个无局部偏航逆解、2 个关节分支跳变。

[36 种商品形状分工](shape_route_36.csv)：verified_external 为外部扰动后完整恢复，transfer_check 为可借用模板做独立复验，new_geometry_check 需独立几何预检，review_scene 为两向均无干净起点。screen 只表示倒伏后可检查，不能直接驱动机械臂。29 复验苹果汁瓶，96 复验奶咖罐后以 shapePadMirror96.7OxhiyFA 复查可乐、樱桃汽水罐、Monster 的指垫接触位置。

96 shapeMilkPaths96.T88BD9GA：4.08616 mm 被初筛拒绝，4.07366 mm 在 drive 第 101 步偏移 [0,-1] mm 检查被拒；4.06741 mm 实际下降后层板支撑不持续，松爪指令 0。持物最终倾角 0.0343°，105256 次表面检测无命中，未完成。回执 SHA256 c622de5192da5e176b27f7a14ea6e09648ef22255e9c77facbb4c3ff941dea70。

### 36 货位双方向对照

逐次证据见 [fall_vision_pair_72.csv](fall_vision_pair_72.csv)。72 次中 55 次横倒拟合、2 次离线倾斜拟合、15 次拒绝。拒绝中 11 次由网格确认掉架，另 2 次芬达缺最终网格，但第 100 帧根坐标加包围盒对角线仍低于原层板。剩余 MineralWater 和 GenericRedWineBottle 两次拒绝需要单独检查。掉架与碰邻品可能同时发生。视觉拟合不授权运动。

29 的 shapeMirror29.PnkxnIbr 记录 36/36，零执行异常。audit_shape_falls.compare_surveys 核对两组的站位轨迹哈希、货位、起始包围盒、扰动作用点和冲量镜像。反向有 5 件未触碰其他商品且未掉到层板以下：黑咖啡罐、牛奶咖啡罐、可口可乐、樱桃汽水罐和 Monster。正向为 6 件；两组去重合计 9 件。这是外部扰动后的场景筛选，未驱动机械臂。

replay_fall_vision.py 用变化深度点与商品轴对称轮廓离线拟合，输出列依次是商品、方式、内点数、轴误差（度）、原点误差（毫米）。仿真真值只在拟合完成后评分。原方向 27 个横倒拟合，加 2 个倾斜拟合（MineralWater 0.29°/0.89 mm，AmberLagerBottle 0.35°/1.44 mm），共 29/36；反向 28/36。反向三条新增场景 cola 0.03°/0.29 mm、CherrySodaCan 0.19°/1.25 mm、MonsterEnergyDrink 0.27°/1.02 mm。倾斜估计只做离线分析，未接入运动执行。

### 轨迹复验

29 shapeAppleOut29.eBP1PdNG 实测：第 15 段外移后 17 段退架和第 18 段转正通过，视觉倾角 0.418°，离线物理倾角 0.226°，终点中心误差 2.745 mm。14,245 个恢复子步、76,629 次网格检查未见碰撞，返回预检 dry_sweep_checked，未松爪。转正回执 SHA256 4f69207f0a940d28c988d0e82ca4cb21508e22c0a1e6413a396810fc3d9d83a8。

96 shapeMilkBracket96.Ae6WjKzP：4.07366 mm 落点通过初筛但指令路径复检失败，下降和松爪均为 0 指令。shapeMilkPaths96.T88BD9GA 将指令与实测路径的五偏移检查提前到各落点筛选，并在下降前再次核对。

96 反向无动作预检 shapeMirrorCans96.v3CnMgvb：樱桃汽水罐有闭爪可行候选但转正遇关节分支跳变；Monster 两侧指垫接触未获通过。shapeMirrorColaFix96.mD9JFsDl：可乐 18 个非初始候选均未通过指尖接触检查。下一次按局部半径指定指垫接触深度 22、24 mm，只做无动作几何对照。

29 shapeAppleTrim29.s3OKcCr7：补偿后抬高 26.16 mm，15 段退架通过，第 16 段驱动轨迹预检在第 87 步发现右指与同列第二瓶冲突，未执行该段；停时倾角 20.22°，实际接触审计与网格均无碰撞。第 15 段渐进外移的结果见上文 shapeAppleOut29。

96 shapeMilkFine96.4eMdq6O2：下降 4.06116 mm 后首次触板，但最多持续 12 子步，未达 40，松爪指令 0。shapeMilkBracket96.Ae6WjKzP 在原有 0.025 和 0.05 mm 余量之间加入 0.03125 与 0.0375 mm 预检，碰撞和松爪门槛不变。

离线落点复核：35 份货架坐标系碰撞网格中，DuffBeerCan、KombuchaBottle、PepsiPETProxy、SportsDrinkPET、cola、lit 的最高点已低于原层板。其中除 DuffBeerCan 外均同时碰过邻列；不能将 6 与 29 相加。芬达因首件身份未解析而缺少网格记录。Duff 的视觉拒绝发生在掉架后，不能靠放宽拟合门槛解决。仿真真值仅用于离线分类。

29 的 shapeFallSurvey29.I5ymGFX3 对 36 个首件使用相同外部扰动方向 (1, 0.08)，尚未驱动机械臂时，29 个已经碰到邻列，其中 12 个也碰到后排。这些样本保留为碰撞对照。无商品间碰撞的 7 个是 BlackCoffeeCan、TonicWaterCan、GrapefruitSodaCan、YogurtDrinkBottle、AppleJuicePET、MilkCoffeeCan 和 DuffBeerCan。前四个已有外部倒伏后的完整扶正案例；DuffBeerCan 因未识别出连续层板支撑面而停止。机械臂实际轻触黑咖啡罐后它仍直立，单列为无需扶正。

| 主机 | 轨迹与证据 | 实测边界 |
|---|---|---|
| 29 | shapeAppleThird29.xupW40MM | 苹果汁瓶 20 N 预载，85 条抬升指令全部持物，抬离 9.14 mm，邻件位移 0。 |
| 29 | shapeAppleTurn29.Ag1uT1Hu | 复现前缀后共执行 157 条抬升指令，持物 157/157，连续离板 661 子步，抬高 23.123 mm，未达 24 mm，未开始退架。最大关节误差 0.004763 rad，shapeAppleTrim29.s3OKcCr7 在原路径检查下试验 60% 误差补偿。 |
| 96 | shapeMilkTrim96.2rEKyMEM | 牛奶咖啡罐调平误差从 1.140 mm 降至 0.055 mm，但下降后未确认支撑，保持夹持。shapeMilkFine96.4eMdq6O2 单独检查再下降 0.05 或 0.025 mm 的路径。 |

同形复用抓点参数，近形按夹持带和半径适配，各自重新验证带物路径、支撑、释放和撤臂。下方分工表为初始计划，实际执行以运行目录为准。

## 形状覆盖与下一批代表物

执行 `python -B -c "from shape_skill import coverage_plan; print(coverage_plan())"` 复算。当前 4 个完整回合模板、16 个可适配商品、16 个缺少已成功模板的商品。按 65 层半径轮廓、尺寸比例和夹持带筛选；每轮选择潜在覆盖数最多的代表物，以下只是假设抓点，未写入成功库。

| 代表物 | 相对中心轴向偏移 mm | 待单独验证的同组物体 |
|---|---:|---|
| SpringWater | -3 | FantaSaborNaranja2L、GreenTeaPET、LemonTeaPET、OolongTeaPET、PepsiPETProxy、SparklingLime、SportsDrinkPET、SpritePETProxy |
| MineralWater | -0.5 | AmberLagerBottle、PearCiderBottle、SakeBottle |
| GenericRedWineBottle | 0 | 无 |
| PlumWineBottle | 0 | 无 |
| CocaColaPETProxy | -12.5 | 无 |

29 shapeAppleEntry29.Z10ZClLp：408 步接近，无邻物位移，接近终点稀疏腕部 246/309 匹配、41 个矛盾点，未闭爪。shapeAppleExact29.qGxSCAK5 在同一轨迹终点增加精确轮廓复核，保留稀疏结果。

29 精确轮廓接近验证通过，腕部 509/523 匹配，12 个矛盾点。SHA256 6a08f849e5570a7c710dcd1cb4cd86fc93d4999e0f23563494e1c83a9d180f5f。闭爪复验单独记录在 shapeAppleGrip29.KpsKVMto。

96 shapeMilkTwoStage96.cyDKjCxV：回执 73f7f896bb37d2c920c4fdb84caa0142ae088a6b53700539403b7cb1d5db2ba4。外力倒伏后实测倾角由 90.145° 降到 2.412°，后续扫掠第 145 点 gripper_link 与层板冲突，未松爪。12845 个恢复步无实际违规碰撞。96 shapeFamily96.FBVk06Oj 单独预检 MineralWater、SpringWater。

## 独立仿真记录

### 形状迁移对照

- 29 shapeAppleDonor29.1xAezOGW：实际套用酸奶瓶 -22.72 mm、-68°、0.83 半径的抓点时，两种夹爪朝向均未通过 IK，零执行。current_arm_pose 缺少双指接触是初始状态的诊断，不是两个候选的拒绝原因。
- 组合预检 SIM_SHAPE_BRIDGE=1：在已有匹配形状的夹持记录和相近形状的完整扶正记录之间，保留前者角度、插入比例和倾角，朝后者抓点迁移 100%、75%、50%、25%。只接纳半径差不超过 1 mm 的平直段，仍要逐点核验货列和碰撞。组合结果标记为 unverified，不继承模板成功。
- 29 shapePostTouch29.9DXmHWC0：真实仿真指尖接触后撤回；记录接触后的 5 对头部深度图和退出后的复核结果。已直立、需重新观察、倒伏待规划三类判断分开统计。

- 29 shapeAppleGrip29.KpsKVMto：闭爪 74 步，末 8 帧持续夹持，回执 383d419d77828625dd33c073ac5d409bcfde1f5a6e053a3dc698d693df3290dd。shapeAppleLift29.8fZ0e0Do：53 步试提均有夹持，物理步 137 首次离板，265 时重新接触层板，净升高 6.24 mm，掌内滑移 1.74 mm，倾角改变 2.77°。未通过。回执 9b1695b50e8b235093ac4dd3318a192599c59da8790e94b40b934b9246e7fd7c。
- 29 shapeAppleDonor29.1xAezOGW：仅几何预检，SIM_RECOVERED_TEMPLATES_ONLY=1 配合 SIM_SHAPE_PROPOSALS=1，采用酸奶瓶已验证模板，候选轴向偏移由 -53.5 改为 -22.72 mm，仍须货列和抓持带复核。
- 96 shapeFamily96.FBVk06Oj：泉水瓶倒伏第 332 步接触矿泉水瓶，矿泉水瓶倒伏第 336 步接触汤力水罐，均在规划前拒绝，机械臂零指令。
- 96 shapeMilkEarly96.7P9UzmUj：仅牛奶咖啡罐两段调平对照，SIM_PALM_CLEARANCE=before_level。前一轮半程调平后实测关节角离线刚性扫掠：单独外移 4/6/8 mm 均与货架相交，外移 6 mm 同时偏航 20° 后调平再下降，掌部最小间隙约 1.45 mm。整臂实测须另查独立回执。

### 苹果汁瓶倾斜退架

29 shapeApple29.3OBJ0QfB，dry_grasp.json SHA256 31dc0a39a30bfa4b89a265c45ae216c339b2d5c5403be8a59bdeeaa86ce8e4b4。17 段退架，过道转正 6 个路点，回架横向 0、±1 mm 各 5520 个采样均无支撑接触，末点误差 0.0094 mm，整臂货列约束通过。只计入几何检查。

### 牛奶咖啡罐调平

96 shapeMilkEarly96.7P9UzmUj，回执 0d52cd357ed34a22fc8040d4d01e6084f1f51b24cf62b10a4fab93180bd70c4c。完成 108 条半程调平和 1314 条外移偏航及调平指令，后验倾角 0.028°，三视角拟合倾角 0.044°、相对悬停目标偏差 (-0.924,+0.602,+0.289) mm，合计 1.140 mm。超过 1 mm，未松爪。含倒伏共 20215 物理步，100106 次表面检查未见误碰。96 shapeMilkTrim96.2rEKyMEM 独立验证三视角残差纠偏，单次平移上限 2 mm，纠偏后仍需满足原目标 1 mm 和 0.25°。

### 已验证模板来源

黑咖啡罐与汤力水罐的原始夹持参数分别来自 localReturn29.lx98aKg7 与 localReturn96.07X9efAn 的 dry_grasp.json。完整放回记录为 fullEncoder29.ez2zDz1C（636/636 撤手，原在线退出检查数组维度不符，另见 recheckExit29.EBNyEYM4 编码器复核 26.828 mm）与 wideActual96.QD8cmMK4（1356/1356 撤手，在线净空 18.399 mm）。释放记录分别核对 18010 和 21170 行与压缩文件摘要。recovery_profiles.json 分开记录主回执与退出复核摘要，不用 pooledLand29 的部分撤手回合。

96 shapeMilkLanding96.JEPzGIwJ，回执 26cb11e0980caecc9a3f450db3c3df77cd427201b7e315b397555d6252e5d9c2。三视角悬停倾角 4.738°，超过单段 3°，未执行调平。shapeMilkTwoStage96.cyDKjCxV 在本条轨迹上试验先绕底部旋转一半，中间三视角重新确认后再调平；保持逐段碰撞和双指检查。

### 机械臂轻触后复核

离线时序复核见 [warning_time_72.csv](warning_time_72.csv)。29 的 shapeFallSurvey29.I5ymGFX3 和 shapeMirror29.PnkxnIbr 均使用各自原始站位的直立图及前 5 帧。36 种商品正反方向的 72 段外扰中，67 段第 2 帧判出倒向，全部 72 段与扰动横向符号一致。先做双目判别，再核对物理记录。60 段有接触，按物理接触和网格交叉中较早者计算，图像时刻早 8 至 49 个物理步。首帧前已站稳 60 个控制周期，首次接触步数扣除 300 物理步。未扣计算与响应时延；12 段没有接触，预警表示倒伏而非必然撞邻货。黑咖啡罐 shapeVisualTouch29.bXpxsf3I、汤力水罐 shapeTonicTouch96.ABcHFTAs 左指接触后各 5 帧均未触发预警。

29 shapeCalibratedTurn29.P0hROtHk，SHA256 1217fce625df182a015ea3088016978a2f8ec61b9f9e9c2de128ce86b393a0fd。转正后实测倾角 0.066°，视觉 0.207°，两路扫掠均通过，预测悬停误差 1.53 mm，末端倾角 4.699°。shapeCalibratedHover29.eVMsq8QV 用同一轨迹校准后复核关节和双指负载，只验证回架悬停。

29 shapePostTouch29.9DXmHWC0：回执 1585c69ce4ad96dc01180a73a488af6d35cf1de03cd9053d56ca229c0e4c7e1f。黑咖啡罐第 1810 条指令首次接触，峰值 0.093635 N，撤指后五帧齐全，3632 条接近、轻触及撤手指令完成。固定相机复核 upright_no_visible_displacement，规划分支 already_upright，后续抓取 0 指令。18960 物理步、85167 次表面检查，无误碰，末倾角 0°。只计为轻触未倒时的正确判断。

29 shapeAppleBridge29.PHCNp7a5 接续运行组合预检，独立于轻触记录。

29 shapeVisualTouch29.bXpxsf3I，回执 e4dff8bdfae93ee30526635e7d9d89bccc4a4abf08e36e8140704ff295599935。黑咖啡罐第 1810 条指令接触，左指峰值 0.093635 N，第 1811 至 1815 条指令各有一对头部深度图。物理记录仅目标罐和左指接触，峰值倾角 0°。新版双目函数对本回合撤回末帧离线复核判为直立，无需扶正，不计成功。

29 黑咖啡罐 boundedTouch29.vhxN8yIl 的 upright_empty_retreat.npz，三个视角单独拟合均缺少可信深度。用原定位时同一对固定相机复核，联合 101 点，输出 upright_no_visible_displacement。倒伏对照 compoundBack29.bUwQ2Pbv 的 disturbed_100.npz 不通过直立复核，输出 require_new_view。两次均未授权运动。仅用于启用了双目参考且各单视角均未取得位姿的回合；不覆盖不一致的已有单视角观测。

### 牛奶咖啡罐试抬

96 shapeMilkHover96.ZVbOkqHH，回执 1e0e54cc9bbd92d80fc8151e5d5d45532c61d152f7d36c3f18b5ccea1158605a。省略末个竖直下降点后悬停投影高度偏差 +0.883 mm，双路径预检通过，546 条返回指令，13105 步未误碰。单腕无法定位，保护停止，未松爪。离线三视角重算匹配点 170/41/58，倾角 4.738°，末 8 帧编码器检查通过。仅作为带载参考，下放前必须独立重算。

96 shapeMilkTurn96.ymaPSslG，回执 bd93faa507de38b738ac9da0f091eb0d46ae115bae603aa17af8f4c33a29a719。抬升 25.44 mm，7 段退架加转正，8 次腕部确认，持物倾角 0.526°，10375 步无误碰。预测回架末位低于悬停目标 2.54 mm，扫掠第 175 步报层板接触，未执行回架。shapeMilkHover96.ZVbOkqHH 独立验证去除最后一个纯下降点后重新扫掠的方案。

96 shapeMilkProofLift96.0I0szsPn，53 步试抬 6.783 mm，末 8 次持物确认，腕部确认通过，含倒伏 4095 步无误碰。回执 aa7164d2e8f9354fc38aec10d05a5d788d6c2db35b10200c77353a6a6bb986b0。后续 shapeMilkTurn96.ymaPSslG 仍须完整抬升至少 24 mm 后才能退架。

### 酸奶饮料瓶完整扶正

29 shapePivot29.SolV2UwU，外力倒伏 90.258° → 0°，外移 6 mm、偏航 +10°。落点相对原区域中心偏差 -0.082 mm、-6.589 mm。独立站立 23.85 s，最终 1.04 s 无漂移。撤臂 246/246，最小退架余量 10.251 mm。含倒伏共 26485 步，112742 次表面检查无相交，无误碰。vision/full_shelf_visual_readback.json SHA256 623d5db9f076937c3fbfc84e288df743f8f0b94aed2ba92caa7211d5444382c7，25685 行释放证据摘要一致。椰子水、康普茶、橙汁瓶只继承候选参数，不继承结果。

### 短罐跨货位预检

- 96 shapeMilkGrip96.z4Yi67qo：牛奶咖啡罐闭爪 81 步，末 8 次均持物，含倒伏 3365 个物理步无误碰，回执 b72083039a894bc8fa18001c723299a111ea9fd4b3cab14b57f260dbdfa6cd29。首次试抬 shapeMilkLift96.3wgNvtdx 在动作前被 unverified side grip 拒绝，已按回执补登记复现步数。
- 29 shapeFruit29.8r9zWsOm：椰子水瓶、橙汁瓶分别在倒伏第 327、331 步触碰邻列橙汁瓶、苹果汁瓶，未执行抓取。

- 96 shapeMilkEntry96.u8dicj7s：牛奶咖啡罐 432 步接近，203、296 步腕部确认，2960 个物理步未碰撞，未闭爪。回执 2f97d30001cfde741bcec1adb63f5b7767a1ca2f671b24b5449f48e17dc27727。
- 29 shapeShoulder29.vU9qvU5B：康普茶瓶在倒伏第 330 步与运动饮料瓶表面相交，第 331 步物理接触，未启动机械臂。

- 96 shapeTransfer96.VpJTkzeS：ColaZeroCan 在外力倒伏时击中邻列 GrapefruitSodaCan，第 329 步起表面相交，第 330 步起物理接触。保留整回合失败；分工表的旧场景接触统计不适用于本次试验。新形状筛选在仿真倒伏后核对物理与表面接触及覆盖步数，已发生碰撞或观测缺失则跳过规划。
- 同目录 MilkCoffeeCan 无误碰，但 114 mm 短罐被送入仅适用于 (165,240] mm 的高瓶通道，且模板中已含的约 -7.14 mm 偏移重复叠加成 -14.28 mm。已改按高度分流，只补不足的货列偏移。96 shapeBand96.sQuJxViv 复核：约 -7.14 mm、-68°、0.83 倍半径、腕倾 -8°，首个模板候选通过进爪和携物几何检查。dry_grasp.json SHA256 b400ff42fe73e180063b548cb340e3d578bf07884ce374e40f824edfbd5f7187。几何记录不计入物理扶正成功。

### 西柚罐完整扶正

96 shapeClearance96.VHtUL57D，外力倒伏，90.134° → 0°，最终位置偏差横向 -0.273 mm、纵向 -8.734 mm。独立站稳 1899 个物理步，撤臂后 1.04 s 窗口漂移为零。撤臂 168/168 指令，实测退架余量最小 2.651 mm。全程 27285 步，81618 次表面检测无相交，未碰邻物。vision/full_shelf_visual_readback.json SHA256 225c42d809175d09313b4115a3fe0ab8e584034fd7fcc99cb97fa30279aaf15a，release_substeps.jsonl.gz 共 26485 行，SHA256 1b09691dc4524f8149bfa7401be35d5a92e153f2bc5b3d8473d6c30d7c8f2949。8 mm 只作候选参考，其他商品须按本身货位复核。

机械臂触碰分支独立采集 after_touch_001 至 005，在真实接触后撤指时采样，固定双头判断倒向。外力倒伏的西柚罐与酸奶瓶历史重算中双头方向与原结果一致。旧黑咖啡罐 boundedTouch29.vhxN8yIl 轻触未倒，不含这五帧，不用于验证新触碰分支。

### 放回复验

- 29 shapeLanding29.WTI9EdVb，回执 SHA256 a8d40c92359f61763874207419bd4891a73e06dbeef89c31e7ef7be801c4a4dc。酸奶瓶调平后倾角 0.020°，含倒伏 19605 步无误碰。下放预检拒绝掌部与层板相交，未开爪。shapePivot29.SolV2UwU 在独立仿真中预移 6 mm 并绕瓶轴偏航 +10°，100 个增量；离线纵向偏差 -6.801 mm，预计支撑边界余量 20.381 mm。
- 预筛命令：仿真 Python 运行 `audit_return_palm.py <上次调平的vision目录> <同一路线dry_grasp.json> --landing`。按上次调平实测关节 FK 和目标中心刚性变换，分别检测可视及碰撞网格。直降 44 点中酸奶瓶 14 点、西柚罐 28 点相交。酸奶瓶外移加偏航 143 点最小间距 2.798 mm，西柚罐外移 8 mm 共 83 点最小间距 1.145 mm。仅检测掌部对层板，实际载荷跟踪和整臂扫掠仍由完整仿真核验。
- 按上轮第 2 段起相邻退架图像写入时间估计，29 的 2396 条指令耗时约 660 秒，96 的 2692 条耗时约 558 秒。后续版本每段 timing_seconds 单列初始视觉、轨迹生成、碰撞扫描、带保护的仿真执行及终点视觉核验耗时。

- 96 shapeLanding96.40Z03n7W，回执 SHA256 87261c09988e088eca26dca33b7430e7f03a1f56525b46e338517620b80a7bdd。西柚汽水罐三视角调平至 0.028°，含倒伏共 22715 步无误碰。直降预检第 5 段后 gripper_link 对层板预测相交 7.96 mm，未下放或松爪。FK 三角网格复核：实测悬停净空 1.145 mm，直降 4.163 mm 会相交。横向 ±16 mm 每 4 mm 采样均未解除。过道方向预移 8 mm 后模拟末点净空 3.116 mm，原位纵向偏差 -8.639 mm，预计支撑边界余量 20.617 mm。shapeClearance96.VHtUL57D 仅在原计划哈希与罐体条件均匹配时开启 SIM_PALM_CLEARANCE=1；以上预测不能替代实际落座、开爪、撤臂检查。

- 29 shapeSettle29.523lo8ZM：酸奶瓶 474 条返回指令，19095 步无误碰和表面相交。triAudit.cyM4K2jJ 两时刻视觉估计倾角 0.630°，底部离板 0.854 mm，末 8 帧稳定性通过。shapeLanding29.WTI9EdVb 独立复验。
- 上述酸奶瓶和西柚汽水罐的模板只验证到带载悬停，左、右夹指朝向参数 jaw_side 均为 +1。recovery_profiles.json 保留悬停回执 SHA256。相同轮廓优先，其余在尺寸和轮廓匹配范围内按完整扶正、带载悬停、夹持、进爪、几何检查排序。备用朝向保留，实测结果不跨商品继承。

- 96 西柚汽水罐，shapeRaised96.n6gH9v9U：858 条返回指令，含倒伏的 22415 个物理步全覆盖，商品与机械臂未记录误碰，表面相交为零。腕部单独定位不足，停在悬停。triAudit.vUOE2zwP 联合腕部和两台固定相机得到 246/48/60 个匹配点，倾角 0.501°，分组中心差 0.086 mm，末 8 帧编码器和双指受力通过。shapeLanding96.40Z03n7W 从头复验，仍须现场重算位姿、落座、松爪、独立稳定和撤臂。
- 29 非等径酸奶瓶，triAudit.o3G7TGIa：同一夹持期间，按腕部相机变换投影前一时刻的固定相机观测，不重复累计旧腕部像素。历史悬停的中心与事后真值差约 0.034 mm，倾角差约 0.007°；编码器平台不合格，未用作放回凭据。shapeSettle29.523lo8ZM 独立采集延长保持后的轨迹。

- 29 原回架完成 462 条指令，含倒伏 19035 步无误碰；末 8 帧肘关节变化 0.000359 rad，超过 0.000300 rad。shapeSeat29.6B3vXbgL 在读取凭据时拒绝，未执行动作。新版在悬停端多保持 12 个控制周期，不降低稳定要求。
- 96 原回架前臂限位复验通过，驱动最小余量 0.002 rad。掌部可见网格在第 22398 至 22445 物理步与货架相交。audit_return_palm.py 用实测关节 FK 复现最后 10 帧相交，指令路径末端则有 1.785 mm 空隙。此记录拒绝用于松爪。shapeRaised96.n6gH9v9U 独立复测按带载位置选择垂直悬停点。

- 29：shapeReturn29.Vlv6Maem，酸奶瓶。用本次 upright.npz、多视角轮廓和对应站位变换重建：原货位中心约 (1.08149, -0.22425) m。瓶身非等径，不使用圆柱定位。
- 96：shapeReturn96.jKGSJ5hs，西柚汽水罐。原位参考腕部前侧可见度不够，左右头部相机各有 36 个测点，拟合中心差约 0.14 mm，中心约 (1.09049, -0.22192) m。仅初始定位使用双头相机，回架后仍需三视角确认。第 84 点加入平滑限位补偿。
- 本轮两目录只验证到回架悬停。后续要核验同商品、同路径、同转正记录、回架实测与驱动路径、无碰撞记录、连续 8 帧双指受力及编码器平台。独立复验须再次匹配编码器并用实时视觉确认目标姿态；不能用旧回合的位姿直接松爪。

### 退架转正

- 29：shapeSequence29.wDSLk2T3/vision/full_shelf_visual_readback.json，SHA256 a2b2c48d439432178eab51333397fb1593571b9820fddfebd92ff9e697f03eb2。酸奶瓶抬升 25.36 mm，13 段退架加转正，14 次腕部确认，实际倾角 0.547°。15925 步仅双指接触目标，回架预检 dry_sweep_checked，未实际放回。
- 96：shapeSequence96.2EtYFF7O/vision/full_shelf_visual_readback.json，SHA256 5f36ba0910ae2d7076d65d64c8f3eb6260399d2ee92c92dc9b53278502c30965。西柚汽水罐抬升 25.01 mm，16 段退架加转正，17 次腕部确认，实际倾角 0.464°。17325 步仅双指接触目标。原回架第 84 点前臂旋转低于下限 0.000114 rad，未执行。25 点平滑补偿峰值 0.002114 rad，离线复算指令与实测偏差两条路径余量分别 0.002 和 0.002644 rad，待独立碰撞预检。
- 两个回合均在夹持状态结束，未松爪。两次试验使用独立核验的轨迹，不计入跨商品自动迁移成功。完整验收需独立站稳、全程无禁碰、手臂安全退出。

## 形状分工

原货位定位独立复核见 [逐件图像哈希、方法和结果](shape_home_audit.json)。29 的 fallenStatic29.aWupOjKw 和 96 的 footFall96.5ou8VVqm 各 36 件。14 种采用等径定位、22 种采用轴向轮廓拟合。原先两机红酒瓶均未通过多视角一致性，29 纵深极差 1.076 mm。将截断深度按毫米区间中点还原后，29 极差 0.726 mm。保留原有 1 mm 门槛，两台均 36/36 定位通过，中心估计跨机最大差 0.109 mm。此处统计的是同一布置的重复性，不是真值误差或扶正成功率。

每台 18 种，表中是候选分配，不是已运行队列。两台 CPU 生成的 proposals.json SHA256 同为 02d6c723c78a07b51d12010e8515e0d43741e6d7fae338258b1a75f4a94b429c。
29：shapeCatalog29.4BU25ntv。96：shapeCatalog96.u71uG5kM。均在各自仿真实验根目录下。

首选来源含 6 个模板自身、19 个近似匹配、11 个几何候选。BlackCoffeeCan、TonicWaterCan 和 GrapefruitSodaCan 已通过外力倒伏后完整扶正。排除自身后有 15 个商品可匹配另一已成功模板，其中 12 个尚待首次完整验证。
高度和半径取自商品视觉网格 65 个截面。复用轴向夹持比例、接近角、深度比例和腕倾角；按倒伏方向镜像。现场仍须从图像估计位姿、按通道修正并重新检查关节和携物路径。脚本 shape_skill.py 生成清单，SIM_SHAPE_PROPOSALS=1 选择独立仿真几何预检。候选不自动提升为完整成功模板。

倒伏与动作前两列来自 96 的 footFall96.5ou8VVqm，分别检查 800 步扰动和末端单次快照。按商品间物理接触距离 ≤ 0 统计。历史回合只作场景诊断，不参与视觉控制。无接触并不保证物品仍留在货架或视觉可辨识。

| 商品 | 轮廓 | 主机 | 首选来源 | 仅用其他已成功模板时 | 倒伏期间接触 | 动作前接触 |
|---|---|---|---|---|---|---|
| BerryEnergyCan | 罐体 | 29 | GrapefruitSodaCan | GrapefruitSodaCan | 有 | 有 |
| BlackCoffeeCan | 罐体 | 29 | BlackCoffeeCan | TonicWaterCan | 无 | 无 |
| CherrySodaCan | 罐体 | 29 | TonicWaterCan | TonicWaterCan | 有 | 有 |
| ColaZeroCan | 罐体 | 96 | GrapefruitSodaCan | GrapefruitSodaCan | 无 | 无 |
| DryAppleCiderCan | 罐体 | 29 | GrapefruitSodaCan | GrapefruitSodaCan | 有 | 无 |
| DuffBeerCan | 罐体 | 96 | TonicWaterCan | TonicWaterCan | 无 | 无 |
| GingerAleCan | 罐体 | 29 | TonicWaterCan | TonicWaterCan | 有 | 有 |
| GrapeSodaCan | 罐体 | 96 | TonicWaterCan | TonicWaterCan | 有 | 无 |
| GrapefruitSodaCan | 罐体 | 96 | GrapefruitSodaCan | TonicWaterCan | 无 | 无 |
| LemonRadlerCan | 罐体 | 96 | GrapefruitSodaCan | GrapefruitSodaCan | 有 | 无 |
| LitEnergyDrinkClassic | 罐体 | 29 | GrapefruitSodaCan | GrapefruitSodaCan | 有 | 无 |
| MilkCoffeeCan | 罐体 | 96 | MilkCoffeeCan | BlackCoffeeCan | 无 | 无 |
| MonsterEnergyDrink | 罐体 | 29 | GrapefruitSodaCan | GrapefruitSodaCan | 有 | 无 |
| TonicWaterCan | 罐体 | 96 | TonicWaterCan | GrapefruitSodaCan | 无 | 无 |
| WheatBeerCan | 罐体 | 29 | GrapefruitSodaCan | GrapefruitSodaCan | 有 | 有 |
| AmberLagerBottle | 长颈瓶 | 96 | 几何扫描 | 无 | 有 | 有 |
| GenericRedWineBottle | 长颈瓶 | 29 | 几何扫描 | 无 | 有 | 无 |
| MineralWater | 长颈瓶 | 96 | 几何扫描 | 无 | 有 | 有 |
| PearCiderBottle | 长颈瓶 | 29 | 几何扫描 | 无 | 有 | 有 |
| PlumWineBottle | 长颈瓶 | 96 | 几何扫描 | 无 | 有 | 无 |
| SakeBottle | 长颈瓶 | 29 | 几何扫描 | 无 | 有 | 有 |
| AppleJuicePET | 有肩瓶 | 96 | AppleJuicePET | 无 | 无 | 无 |
| CocaColaPETProxy | 有肩瓶 | 96 | 几何扫描 | 无 | 有 | 无 |
| CoconutWaterPET | 有肩瓶 | 96 | YogurtDrinkBottle | 无 | 有 | 无 |
| FantaSaborNaranja2L | 有肩瓶 | 29 | 几何扫描 | 无 | 有 | 缺记录 |
| GreenTeaPET | 有肩瓶 | 96 | AppleJuicePET | 无 | 有 | 无 |
| KombuchaBottle | 有肩瓶 | 29 | YogurtDrinkBottle | 无 | 有 | 无 |
| LemonTeaPET | 有肩瓶 | 96 | 几何扫描 | 无 | 有 | 无 |
| OolongTeaPET | 有肩瓶 | 29 | AppleJuicePET | 无 | 有 | 无 |
| OrangeJuicePET | 有肩瓶 | 96 | YogurtDrinkBottle | 无 | 有 | 无 |
| PepsiPETProxy | 有肩瓶 | 29 | 几何扫描 | 无 | 有 | 有 |
| SparklingLime | 有肩瓶 | 96 | AppleJuicePET | 无 | 有 | 无 |
| SportsDrinkPET | 有肩瓶 | 29 | AppleJuicePET | 无 | 有 | 无 |
| SpringWater | 有肩瓶 | 96 | AppleJuicePET | 无 | 有 | 无 |
| SpritePETProxy | 有肩瓶 | 29 | 几何扫描 | 无 | 有 | 无 |
| YogurtDrinkBottle | 有肩瓶 | 29 | YogurtDrinkBottle | 无 | 无 | 无 |

### 转正与放回分开核验（12 月 15 日）

按 65 个轴向截面比较几何。魔爪罐验证前为 6 种外扰扶正、19 种候选。相同形状复用抓取参数，不复用旧关节路径或验收结果。

96 的 shapeDwellTurn96.06hMCBwb（SHA256 ad64cc42237b7cc9d641c7f664aa4ab72a9fb88465ae6444b3ad1950caad2689）转正实测 0.328°，抬升 26.224 mm，3613 次采样，双指 18.82 至 21.83 N，无非预期接触。腕部 27.75 仍未通过；三视角离线分差 90.7，±6 mm 竖直负对照均拒绝。原回合多视角重拟合后腕部分差仅 26.2，未采用。关节补偿复验目录 shapeCalibratedTurn96.rbz7GrG6。

新增可选高清复核仅用于仿真诊断。SIM_LANDING_DETAIL=1 时保留原 128×128 腕图，转正末端若出现腕部歧义，使用同一时刻同外参 256×256 原生深度图，分解为四组交错射线，每组按像素中心修正内参，均需独立通过原腕部检查。不把四组当四台相机，也不把诊断结果当作回架许可。

* 29：MonsterEnergyDrink，shapePadTurn29.EcMbhjjF，架外转正后实测 0.322°；最后八次关节波动 0.235 mrad 超过 0.2，shapePadTurn29.m3pIjga4 拒用该负载参考。新增 shapeDwellTurn29.1ybnVGvt 采集更长静止段。
* 96：GenericRedWineBottle，shapeRollTurn96.wY70n2Cd，实测 0.330°。recipe_retreat_15.npz 的毫米深度回放：腕部定位分差 27.5；头部匹配 173、右头部 73。用三视角逐一比较同一组六个偏移，最小联合分差 90.45，竖直 ±6 mm 负对照均被拒。axial_witness(standing=True) 仅用于诊断。新增 shapeDwellTurn96.06hMCBwb 检查静止读数。
* 两次新实验将转正后的保持从 12 延长到 20 个控制周期，保持期间逐步检查夹持、受力、关节和碰撞。上述两种商品均未计入完整放回。
* 机械臂意外接触另记：96 上 shapeTonicTouch96.ABcHFTAs 的退让后五帧没有可见倒伏。禁止用触碰前图像代替触碰后的新观测。
* 29 的 shapeDwellTurn29.1ybnVGvt 已结束，回执 SHA256 为 3256174b157997533ed21f79b20a003a23ae30dbea1651d6c074bd368d112363。实际抬升 25.935 mm，转正后实测倾角 0.315°，视觉倾角 0.581°，抬升和退架共 1717 次采样，双指各 10.78 到 13.81 N；全程无非预期接触，末 8 帧最大波动 0.00465 mrad，回架起点仍不连续。shapeCalibratedTurn29.P0hROtHk 使用该记录校准，限于转正和回架预检，不能作为松爪成功样本。
