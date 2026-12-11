# FederatedZO

BFIC-Full 是当前主算法，FedMeZO、FedKSeed、DeComFL 使用同一预算做对照。当前正式协议覆盖 SST-2、SST-5、MNLI matched、RTE、QNLI。

## 正式协议

- 20 个客户端，每轮抽取 5 个
- 500 轮，batch size 4，每客户端每轮 10 个本地步
- 每个本地步 2 次训练前向，学习率 1e-6，扰动幅度 1e-3
- seed 0/1/2
- 每组训练预算为 50,000 次前向
- MNLI 使用 matched 验证集
- BFIC-Full、FedMeZO、FedKSeed、DeComFL 按同一协议比较

BFIC 的方法实现和自检保留在 [bfic/](bfic/README.md)。BFIC 的方法说明和复现约定见 [docs/bfic.md](docs/bfic.md)。FedKSeed、FedMeZO、DeComFL 的共享训练入口保留在 [launchers/](launchers/)，上游身份见 [docs/upstream.md](docs/upstream.md)。

## 仓库结构

- bfic/ 保存 BFIC 训练包、自检和报告入口
- configs/ 保存当前协议、数据资产哈希和 CUDA 环境定义
- launchers/ 保存共享训练、数据准备、曲线和验证入口
- docs/ 保存 BFIC 方法、对照实现说明和代码来源
- patches/ 保存仍在使用的轻量代码补丁

实验结果、历史部署包、旧队列脚本和旧实验配置已从当前分支移除。运行数据、日志、断点和结果留在计算节点，不提交到 GitHub。

## 复现入口

在 Linux CUDA 主机上准备独立环境和外部状态目录。

    uv sync --locked --project configs/desktop_project
    PY="$PWD/configs/desktop_project/.venv/bin/python"
    STATE=/path/to/experiment-state
    mkdir -p "$STATE/acl_table1" "$STATE/repos"

    git clone https://github.com/ZidongLiu/DeComFL.git "$STATE/repos/DeComFL"
    git -C "$STATE/repos/DeComFL" checkout --detach 7fbab7725ae54c71f64019598da5b9c5d77656d8

    "$PY" launchers/acl_table1_autodl_assets.py "$STATE/acl_table1" opt configs/zo_native_fp32.json
    (cd "$STATE" && sha256sum -c "$OLDPWD/configs/acl_table1_inputs.sha256" \
                  && sha256sum -c "$OLDPWD/configs/acl_table1_opt_assets.sha256")

共享训练入口使用 [launchers/zo_native.py](launchers/zo_native.py)。FedMeZO、FedKSeed 和 DeComFL 的配置与训练身份从 configs/ 和 docs/upstream.md 读取。正式 BFIC 训练使用 [bfic/bfic_500b4_run.sh](bfic/bfic_500b4_run.sh) 或 [bfic/bfic_500b4_queue.sh](bfic/bfic_500b4_queue.sh)。

    python launchers/zo_native_verify.py --device cpu
    python bfic/bfic_tests.py /path/to/experiment-state

模型、数据、运行状态和检查点只存放在训练节点。上游 DeComFL 采用固定提交 7fbab7725ae54c71f64019598da5b9c5d77656d8。