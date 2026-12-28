# 满架倒伏后的起始接触：36 列

29：/work/robot/robobenchmart-dexgraspvla/audits/recovery_v02/fallenStatic29.aWupOjKw/vision

36 列分别复位，定向扰动首件，每列一次，机械臂不出手。25 件位于原层板高度附近且未检测到起始碰撞，3 件停下时还贴住其他商品，8 件跌离原层板。不是扶正成功率。

高度差为目标根坐标相对原始包围盒底面的高度差。倒伏期间列出 500 个物理步里求解器报告的邻件对（含正间隙候选），不作为碰撞判定。起始贴碰取扰动结束后动作前的非正间隙对。物品名后三个数字依次是层索引、列索引、纵深索引。每列原始证据为 visual_trial.json、before_motion_contacts.json、recovery_contacts.json；芬达因视觉丢失在进入动作前检查前停止。

|商品|倾角 °|高度差 mm|倒伏期间求解器邻件对|扶正前实际贴碰对|状态|
|---|---:|---:|---|---|---|
|cola|90|42|CocaColaPETProxy:0:1:0:1；SpritePETProxy:0:1:1:0；SpritePETProxy:0:1:1:1|无|候选|
|SpritePETProxy|89.8|39|SpritePETProxy:0:1:1:1；PepsiPETProxy:0:1:2:0；PepsiPETProxy:0:1:2:1|无|候选|
|PepsiPETProxy|89.8|41|PepsiPETProxy:0:1:2:1；SparklingLime:0:1:3:0；SparklingLime:0:1:3:1|无|候选|
|SparklingLime|89.9|36|SparklingLime:0:1:3:1；SpringWater:0:1:4:0；SpringWater:0:1:4:1|无|候选|
|SpringWater|90|38|MineralWater:0:1:5:0；MineralWater:0:1:5:1|无|候选|
|MineralWater|90.1|-565|TonicWaterCan:0:1:6:0|无|跌离层板|
|TonicWaterCan|90.2|37|GingerAleCan:0:1:7:0|GingerAleCan:0:1:7:0 / TonicWaterCan:0:1:6:0|已有贴碰|
|GingerAleCan|90|35|CherrySodaCan:0:1:8:0|CherrySodaCan:0:1:8:0 / GingerAleCan:0:1:7:0|已有贴碰|
|CherrySodaCan|89.9|36|无|无|候选|
|GrapeSodaCan|89.7|36|ColaZeroCan:0:1:10:0|无|候选|
|ColaZeroCan|89.8|32|GrapefruitSodaCan:0:1:11:0|无|候选|
|GrapefruitSodaCan|89.7|33|无|无|候选|
|MonsterEnergyDrink|90.3|39|MonsterEnergyDrink:0:2:0:1；LitEnergyDrinkClassic:0:2:1:0；LitEnergyDrinkClassic:0:2:1:1|无|候选|
|lit|89.6|-963|FantaSaborNaranja2L:0:2:2:0|无|跌离层板|
|FantaSaborNaranja2L|90.8|-951|GreenTeaPET:0:2:3:0|视觉丢失，未采样|跌离层板|
|GreenTeaPET|90.2|-961|OolongTeaPET:0:2:4:0|无|跌离层板|
|OolongTeaPET|89.8|38|LemonTeaPET:0:2:5:0；LemonTeaPET:0:2:5:1|无|候选|
|LemonTeaPET|89.8|-964|BlackCoffeeCan:0:2:6:0|无|跌离层板|
|BlackCoffeeCan|90|30|无|无|候选|
|MilkCoffeeCan|89.7|32|无|无|候选|
|BerryEnergyCan|90.2|33|BerryEnergyCan:0:2:8:1；CoconutWaterPET:0:2:9:0；CoconutWaterPET:0:2:9:1|BerryEnergyCan:0:2:8:0 / BerryEnergyCan:0:2:8:1；BerryEnergyCan:0:2:8:0 / CoconutWaterPET:0:2:9:0|已有贴碰|
|CoconutWaterPET|89.9|36|CoconutWaterPET:0:2:9:1；OrangeJuicePET:0:2:10:0；OrangeJuicePET:0:2:10:1|无|候选|
|OrangeJuicePET|89.8|39|OrangeJuicePET:0:2:10:1；AppleJuicePET:0:2:11:0；AppleJuicePET:0:2:11:1|无|候选|
|AppleJuicePET|90.1|37|无|无|候选|
|GenericRedWineBottle|90|-1362|GenericRedWineBottle:0:3:0:1；DuffBeerCan:0:3:1:0；DuffBeerCan:0:3:1:1|无|跌离层板|
|DuffBeerCan|90.1|36|AmberLagerBottle:0:3:2:0|无|候选|
|AmberLagerBottle|90.3|-1365|WheatBeerCan:0:3:3:0|无|跌离层板|
|WheatBeerCan|90|37|WheatBeerCan:0:3:3:1；DryAppleCiderCan:0:3:4:0；DryAppleCiderCan:0:3:4:1|无|候选|
|DryAppleCiderCan|90|37|PearCiderBottle:0:3:5:0|无|候选|
|PearCiderBottle|90|36|LemonRadlerCan:0:3:6:0；LemonRadlerCan:0:3:6:1|无|候选|
|LemonRadlerCan|90.2|34|LemonRadlerCan:0:3:6:1；PlumWineBottle:0:3:7:0|无|候选|
|PlumWineBottle|90|36|SakeBottle:0:3:8:0；SakeBottle:0:3:8:1|无|候选|
|SakeBottle|90|34|KombuchaBottle:0:3:9:0；KombuchaBottle:0:3:9:1|无|候选|
|KombuchaBottle|90.2|-1363|SportsDrinkPET:0:3:10:0|无|跌离层板|
|SportsDrinkPET|90|41|YogurtDrinkBottle:0:3:11:0；YogurtDrinkBottle:0:3:11:1|无|候选|
|YogurtDrinkBottle|89.7|31|无|无|候选|
