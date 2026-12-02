"""Read seed-zero loss curves from both training hosts and compare matched budgets."""
import argparse
import json
import math
import subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, ticker

STYLES = {
    "step_round_robin": ("逐步换块", "#AD4624", "-", "o"),
    "fedmezo": ("FedMeZO", "#225D89", "--", "s"),
    "decomfl": ("DeComFL", "#7350A1", "-", "D"),
    "fedkseed": ("FedKSeed", "#997016", "--", "v"),
    "ours": ("ACL Ours（已暂停）", "#4B5161", ":", "X"),
}
ORIGINAL = ("step_round_robin", "fedmezo")
READ = """
import json, sys
from pathlib import Path
root = Path.home() / 'ZeroOrderAsync_state/kdd_rr_20261202/runs'
def get(folder):
    metrics = json.loads((folder/'metrics.json').read_text())
    manifest = json.loads((folder/'manifest.json').read_text())
    keys = ('task','seed','local_steps','clients','batch_size','mu','heldout','client_sizes',
            'trainable','lr','learning_rate','directions','source_sha256','split_sha')
    return [metrics,{key:manifest[key] for key in keys if key in manifest}]
result = {}
if sys.argv[1] == 'gpuserver':
    for task in ('gsm8k','code'):
        result[task] = {method:get(root/task/'seed-0'/method)
                        for method in ('step_round_robin','fedmezo')}
    for method in ('decomfl','fedkseed'):
        result['code'][method] = get(root/'code-native'/'seed-0'/method)
for method in (('ours',) if sys.argv[1] == 'gpuserver' else ('fedkseed','decomfl')):
    result.setdefault('gsm8k',{})[method] = get(root/'gsm-native'/'seed-0'/method)
print(json.dumps(result))
"""


def read_host(host):
    result = subprocess.run(["ssh","-C","-o","ControlMaster=auto","-o","ControlPersist=120",
                             "-o","ControlPath=/tmp/kdd-desk-%C","-o","BatchMode=yes",
                             "-o","ConnectTimeout=12",host,"python3","-",host],
                            input=READ,text=True,capture_output=True,check=True,timeout=90)
    return json.loads(result.stdout)


def checked_curves(task, entries):
    reference = entries["fedmezo"][1]
    curves = {}
    for method, (metrics, manifest) in entries.items():
        for key in ("task","seed","local_steps","clients","batch_size","mu","heldout","client_sizes","trainable"):
            if manifest[key] != reference[key]:
                raise ValueError((task,method,key))
        lr = manifest.get("lr",manifest.get("learning_rate"))
        if lr != reference["learning_rate"] or manifest.get("directions",1) != 1:
            raise ValueError((task,method,"training budget or lr"))
        if method in ORIGINAL:
            if manifest["source_sha256"] != reference["source_sha256"] or metrics["0"] != entries["fedmezo"][0]["0"]:
                raise ValueError((task,method,"split or initialization"))
        elif manifest["split_sha"] != {
            "gsm8k":"938499984c9dad7f591dd00a6a9c2bdffd7df84a630518eef7087499a6c511ce",
            "code":"686114f74d5bd7bbf81c4cacc275ed87a82a5e460ac6430ca63c55022ff32c7e",
        }[task]:
            raise ValueError((task,method,"split"))
        curve = {int(k):v for k,v in metrics.items()}
        if set(curve) != {0,1,*range(10,max(curve)+1,10)} or not all(map(math.isfinite,curve.values())):
            raise ValueError((task,method,"evaluation history"))
        curves[method] = curve
    expected = set(STYLES if task=="gsm8k" else ORIGINAL)
    if task == "code":
        expected.update(("decomfl","fedkseed"))
    if set(curves) != expected:
        raise ValueError((task,"incomplete methods"))
    return curves


def plot_panel(ax, curves, title, full=False):
    matched = sorted(set.intersection(*(set(v) for v in curves.values())))
    for method,(label,color,style,marker) in STYLES.items():
        if method not in curves:
            continue
        rounds = sorted(curves[method]) if full else matched
        ax.plot(rounds,[curves[method][t] for t in rounds],label=label,color=color,ls=style,
                marker=marker,markevery=[len(rounds)-1],lw=2,ms=5)
    if full:
        if "ours" in curves:
            end = max(curves["ours"])
            ax.annotate(f"暂停于第 {end} 轮", (end,curves["ours"][end]), xytext=(7,-1),
                        textcoords="offset points",fontsize=8.5,color="#4B5161",va="center")
        ax.axvline(matched[-1],color="#7A878C",lw=.9,alpha=.75)
        subtitle = "各线截至实测末轮"
    else:
        subtitle = f"{len(curves)} 组共同至第 {matched[-1]} 轮"
    ax.set_title(title,loc="left",fontsize=14,fontweight="bold",pad=10)
    ax.set_title(subtitle,loc="right",fontsize=9,color="#526572",pad=11)
    ax.set_xlabel("通信轮次")
    ax.set_ylabel("留出损失")
    ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=6,integer=True))
    ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=5))
    ax.ticklabel_format(axis="y",style="plain",useOffset=False)
    ax.margins(x=.025,y=.09)
    ax.spines[["top","right"]].set_visible(False)
    for side in ("left","bottom"):
        ax.spines[side].set_color("#B2BEC5")
    ax.grid(axis="y",color="#DFE6E9",linewidth=.8)
    ax.set_axisbelow(True)
    return matched[-1]


def main(output):
    with ThreadPoolExecutor(2) as pool:
        desktop, server = pool.map(read_host,["desktop","gpuserver"])
    server["gsm8k"].update(desktop["gsm8k"])
    curves = {task:checked_curves(task,entries) for task,entries in server.items()}
    font = Path("/System/Library/Fonts/Hiragino Sans GB.ttc")
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=font).get_name()
    plt.rcParams.update({"axes.unicode_minus":False,"font.size":10,"text.color":"#243947",
                         "axes.labelcolor":"#384F5D","xtick.color":"#516674","ytick.color":"#516674"})
    fig, axes = plt.subplots(2,2,figsize=(14.3,9.7))
    fig.subplots_adjust(left=.072,right=.975,bottom=.102,top=.796,wspace=.20,hspace=.43)
    fig.text(.072,.948,"联邦零阶方法在两个任务上的留出损失",size=23,weight="bold")
    fig.text(.073,.907,"OpenLLaMA-3B v2   /   LoRA   /   种子 0   /   每轮 180 次训练前向",size=12)
    for row,(task,name) in enumerate((("gsm8k","Fed-GSM8K"),("code","Fed-CodeAlpaca"))):
        data = curves[task]
        plot_panel(axes[row,0],data,f"{name} 全程",full=True)
        common = plot_panel(axes[row,1],data,f"{name} 同轮比较")
        print(task,common,{k:(v[common],max(v),v[max(v)]) for k,v in data.items()})
    handles, labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=len(labels),loc="upper left",bbox_to_anchor=(.063,.892),
               frameon=False,handlelength=2.6,columnspacing=1.55,fontsize=11)
    stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y-%m-%d %H:%M")
    fig.text(.073,.028,f"损失越低越好。左图竖线标出各方法均有评估的最后一轮，右图展开该区间。    北京时间 {stamp}",color="#526572")
    fig.savefig(output,dpi=175,facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    main(parser.parse_args().output)
