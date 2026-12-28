# 传统视觉定位复核：满架 36 种商品

29 号机，原始观测见 [初始接触表](FALLEN_CONTACT_36_ZH.md)。每件一次固定方向扰动，离线重放，不执行机械臂动作。

25 件未跌离层板且无起始贴碰，均输出了位置，瓶或罐底部原点的三维误差中位数 1.270 mm、最大 2.492 mm。另有 3 件已接触其他商品，有位置但不纳入这 25 件。跌离层板的 8 件均未给出扶正位置。

仅在首轮轮廓不匹配或轴向位置歧义时，扩展匹配将候选高度上界限制为直径加 3 mm。保留 70% 内点比、轴向覆盖、多视角重投影及跟踪检查。橙汁瓶从无结果变为误差 1.280 mm；其他 35 例的输出与原先一致（误差保留三位小数）。

复核入口：在 29 项目根目录，使用本版源码及该试验的依赖环境，运行 `sim_runtime_v01/venv/bin/python -B fallen_transfer.py audits/recovery_v02/fallenStatic29.aWupOjKw/vision shelf_recovery_assets_v01`。输入为直立、早期倒伏和最终观测；模拟器位置仅在拟合之后用于计算误差。每个案例的结果与在线规划入口使用的同一估计器离线结果已逐项核对。

|商品|底部原点误差 mm|内点数|结果|
|---|---:|---:|---|
|cola|0.727|357|定位通过|
|SpritePETProxy|1.647|485|定位通过|
|PepsiPETProxy|1.928|554|定位通过|
|SparklingLime|1.556|381|定位通过|
|SpringWater|0.896|350|定位通过|
|MineralWater|无|无|无连续层板目标点|
|TonicWaterCan|0.831|243|已贴碰，单列|
|GingerAleCan|1.424|252|已贴碰，单列|
|CherrySodaCan|1.025|258|定位通过|
|GrapeSodaCan|1.460|256|定位通过|
|ColaZeroCan|1.425|239|定位通过|
|GrapefruitSodaCan|1.606|199|定位通过|
|MonsterEnergyDrink|0.619|413|定位通过|
|lit|无|无|无连续层板目标点|
|FantaSaborNaranja2L|无|无|跟踪中断|
|GreenTeaPET|无|无|无连续层板目标点|
|OolongTeaPET|1.681|451|定位通过|
|LemonTeaPET|无|无|可见轴向长度不足|
|BlackCoffeeCan|1.270|227|定位通过|
|MilkCoffeeCan|1.409|222|定位通过|
|BerryEnergyCan|1.813|242|已贴碰，单列|
|CoconutWaterPET|1.249|369|定位通过|
|OrangeJuicePET|1.280|363|定位通过|
|AppleJuicePET|0.922|267|定位通过|
|GenericRedWineBottle|无|无|无连续层板目标点|
|DuffBeerCan|0.598|282|定位通过|
|AmberLagerBottle|无|无|无连续层板目标点|
|WheatBeerCan|0.220|275|定位通过|
|DryAppleCiderCan|1.383|302|定位通过|
|PearCiderBottle|2.115|442|定位通过|
|LemonRadlerCan|1.039|218|定位通过|
|PlumWineBottle|2.492|413|定位通过|
|SakeBottle|0.784|293|定位通过|
|KombuchaBottle|无|无|无连续层板目标点|
|SportsDrinkPET|1.192|383|定位通过|
|YogurtDrinkBottle|0.972|208|定位通过|
