"""Paired comparisons, stratified by SKU cohort, shelf depth and intended fault."""
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
data = json.loads((HERE / "stats.json").read_bytes())
groups = {"base9": "基础 9 款", "novel27": "追加 27 款", "all": "全部"}
scenarios = {"all": "全部", "normal": "常规", "empty": "抓空", "slip": "滑脱", "ood": "分布外"}
head = ["对照", "款式", "排", "扰动", "指标", "配对数", "原成功", "新成功", "共同成功",
        "挽回", "新增失败", "共同失败", "净增", "变化（百分点）", "净增款数", "持平款数", "净减款数"]
rows = []
for a, b, label in [("base", "tune", "基础→微调"), ("previous", "neutral", "完整→关闭动作残差")]:
    left = {r["seed"]: r for r in data["rows"][a]}
    right = {r["seed"]: r for r in data["rows"][b]}
    assert left.keys() == right.keys()
    for group, name in groups.items():
        for depth, fault in [(0, "all"), (1, "all"), (2, "all"), (3, "all"),
                             (0, "normal"), (0, "empty"), (0, "slip"), (0, "ood")]:
            keys = [i for i, r in left.items()
                    if (not depth or depth == r["depth"] + 1)
                    and group in ("all", r["cohort"]) and fault in ("all", r["fault"])]
            if not keys:
                continue
            for metric in ["首试", "最终"]:
                def success(r):
                    return r["ok"] if metric == "最终" else r["outcome"] == "first"
                pairs = [(success(left[i]), success(right[i])) for i in keys]
                both = pairs.count((True, True))
                saved = pairs.count((False, True))
                lost = pairs.count((True, False))
                fail = pairs.count((False, False))
                net = saved - lost
                delta = {}
                for i, (u, v) in zip(keys, pairs):
                    sku = left[i]["sku"]
                    delta[sku] = delta.get(sku, 0) + int(v) - int(u)
                assert sum(delta.values()) == net
                rows.append([label, name, depth or "全部", scenarios[fault], metric, len(keys),
                             both + lost, both + saved, both, saved, lost, fail, net,
                             round(100 * net / len(keys), 3), sum(v > 0 for v in delta.values()),
                             sum(v == 0 for v in delta.values()), sum(v < 0 for v in delta.values())])
with (HERE / "paired.csv").open("w", encoding="utf-8-sig", newline="") as out:
    csv.writer(out).writerows([head, *rows])
