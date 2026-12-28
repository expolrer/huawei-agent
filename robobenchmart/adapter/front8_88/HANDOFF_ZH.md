# 88 首排抓取示教：待用户确认

根目录 /work/operator/workspace/dexgraspvla_front8_v01。仅预览，不计入已验收400条。未确认前只读。
可口可乐 idx0，code.PANnfMNn/pilot0.log，episode-000-az7xqcpp/ep_000.npz；独立重放 code.YQbiaQE7/replay.log，episode-000-agl3qvy9/ep_000.npz。合成 code.aqwtoJGZ/preview.py，cola88_preview.mp4 SHA256 1190d5e818d571635d8cc99a37e8e10deecf2b824f2859d1098994195a72ef43，347帧30fps。
候选训练动作为20Hz [86,265)，到达交接状态后截止。每条须按正对停稳和伸入起点独立定界，不能硬套86。16步标签末端屏蔽越界位置。交接实测七轴 rad [0.05985768,-0.74537313,-0.02733439,2.168159,0.023126,-1.2299614,0.01599966]，保夹。黄色段以实测角起步，继续退出60mm上移20mm，仅验证传统起步，不是原固定放篮路径验证。
确认后需完善逐条接触保护、局部深度和对齐mask、有效图及8维相对状态转换、独立回放与DDP训练门禁。按远端planned.csv；不沿用旧17维训练器。仿真实例真值仅示教监督，不视为RGB自动定位验证。
