from pathlib import Path
import csv, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
d = Path(__file__).resolve().parent / "results"
plt.rcParams.update({"font.family":"Microsoft YaHei","font.size":11,"axes.unicode_minus":False})
def read(name):
    return [json.loads(line) for line in (d/name).read_text(encoding="utf8").splitlines()]
sets = [read("calibration_predictions.jsonl"), read("evaluation_predictions.jsonl")]
assert [len(s) for s in sets] == [5668,2368]
assert len({r["scene_id"] for s in sets for r in s}) == 8036
cfg=json.loads((d/"calibration.json").read_text())["models"]["clip"]
with (d/"metrics.csv").open(encoding="utf-8-sig") as src:
    official = {r["field"]:int(r["miss_count"]) for r in csv.DictReader(src) if r["model"]=="clip"}
fig, axes=plt.subplots(1,2,figsize=(11,5.1))
fig.subplots_adjust(left=.08,right=.98,bottom=.23,top=.73,wspace=.22)
colors=["#126b79","#aa471f"]
for ax, (idx,key,title,unit) in zip(axes,[(1,"total_calories_kcal","热量","kcal"),(3,"fat_g","脂肪","g")]):
    q=cfg["q"][idx]
    for j, s in enumerate(sets):
        err=np.array([r["target"][key]-r["points"]["clip"][idx] for r in s])
        absolute=np.sort(abs(err))
        ax.step(np.r_[0,absolute],np.arange(len(s)+1)/len(s),where="post",color=colors[j],lw=2,label=["校准集","评估集"][j])
        if j==0: assert absolute[cfg["rank"]-1]==q
        else:
            low=int((err < -q).sum())
            high=int((err > q).sum())
            assert high+low == official[key]
            cover=1-(low+high)/len(s)
            print(key,high,low,cover,flush=True)
    ax.axhline(.9,color="#65727a",ls=":",lw=1)
    ax.axvline(q,color="#65727a",ls="--",lw=1)
    ax.scatter(q,cover,color=colors[1],zorder=5)
    ax.annotate(f"{cover:.2%}",(q,cover),xytext=(9,-15),textcoords="offset points",color=colors[1],weight="bold")
    ax.set(xlim=(0,3*q),ylim=(0,1.04),xlabel=f"绝对误差（{unit}）",title=f"{title}   ·   冻结半径 {q:.2f} {unit}")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.spines[["right","top"]].set_visible(False)
    ax.text(0,-.33,f"评估集越界方向　真值高于上界 {high} 例　｜　低于下界 {low} 例",transform=ax.transAxes,fontsize=9)
axes[0].set_ylabel("绝对误差不超过横轴值的场景占比")
fig.suptitle("同一校准半径下，热量和脂肪在评估集均出现欠覆盖",fontsize=18,y=.98)
fig.text(.5,.865,"OmniFood8K  ·  历史 CLIP  ·  校准集 5,668 个场景，评估集 2,368 个场景",ha="center")
axes[1].legend(loc="lower right",frameon=False)
fig.text(.08,.025,"虚线为冻结半径，点线为 90% 目标覆盖。横轴显示至半径的三倍，比例按全体场景计算。",fontsize=9)
fig.savefig(d/"omni_undercoverage.png",dpi=200)
