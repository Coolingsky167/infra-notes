# vLLM-Ascend PD 分离与 Mooncake 池化验证 Wiki

> 作者：x00946662
> 实验日期：2026-11-27 至 2026-11-28
> 环境：A5 服务器 / Ascend 950DT ×8 / 镜像 vllm-ascend nightly-main-a5 / Qwen3.5-2B
> 验证状态：**PD 直传、池写入、跨实例池读取全部通过功能验收**，完成一组流式压测（TTFT/TPOT/吞吐）。
> 本文依据 866 行实验记录与新人指南整理；数值来自留档实验，环境状态以最新检查为准。

---

## 1. 背景与目标

大模型推理分两个阶段：**Prefill**（处理输入、生成 KV Cache，算力密集）与 **Decode**（基于 KV 逐 token 生成，带宽密集）。两条技术各自解决一个部署痛点：

- **PD 分离**：两阶段分别部署在不同实例上，按各自特性独立配置算力，通过 KV 传输协作完成请求；
- **Mooncake KV 池化**：多实例部署中，相同前缀可能被不同 Prefill 实例重复计算——池化提供**跨实例缓存共享**，本地没有该前缀的实例直接从池加载，跳过重复 prefill。

### 本次验证的五个问题

| 验证问题 | 实验方式 | 结果 |
|---|---|---|
| 950DT 上 P→D 的 KV 直传能否工作 | 1P+1D 经 proxy 生成，查 D 侧传输日志 | ✅ 通过 |
| PD 直传与池化能否同时工作 | MultiConnector 组合双 connector | ✅ 通过 |
| Prefill 的 KV 能否写入共享池 | 固定长前缀请求 + 池指标差值 | ✅ 通过 |
| 本地冷实例能否读其他实例写入的 KV | P1 写入、P2 首读受控实验 | ✅ 通过 |
| 前缀复用对延迟/吞吐的影响 | 冷/热前缀流式压测对照 | ✅ 一组数据 |

## 2. 原理速览（新人 5 分钟版）

```
curl ──HTTP──▶ proxy(18080) ──编排（先P后D）──▶ P 实例（prefill）
                                               │ prefill 完成的 KV 留在显存
                                               ▼
                D 实例（decode）主动拉取 KV（MooncakeConnectorV1，UB 设备直连）
                                               │
                                               ▼ 逐 token 生成，流式返回

池化（与直传并行）：
P/D 各内嵌 Store client，各贡献 8GB DRAM 组成共享池；
mooncake_master（独立 CPU 进程）管账本（key→segment 映射）；
写方 put → master 记账；读方查 master → TransferEngine 从对端 segment 直拉。
```

**三个最容易混淆的认知**：

1. **PD 直传与池化共用同一条底层 UB 通道**——通道配置出错时两者一起挂；
2. **master 是账本不是仓库**——数据本体在贡献实例的内存段里，**实例死则数据段亡**（账本还在）；
3. **池只在本地缓存没有时出手**——同实例重复请求优先走本地缓存（调度闸门 `num_computed_tokens >= token_len` 直接跳过池查询）。

## 3. 环境与拓扑

### 3.1 版本基线

| 项目 | 配置 |
|---|---|
| 服务器 | `195.121.27.11`，8 × Ascend 950DT |
| 镜像 | `quay.io/ascend/vllm-ascend:nightly-main-a5` |
| 镜像 digest | `sha256:53e29708fd73...`（2026-11-18 构建） |
| vLLM / vLLM-Ascend | 0.33.0 / dev3673（解包源码，以 digest 为基线） |
| Mooncake | 0.3.14（git e1ea5d31），**镜像自带，无需安装** |
| 模型 | `/home/weight/Qwen3.5-2B` |
| 推理参数 | TP=1 / max-len 8192 / max-num-seqs 8 / mem-util 0.8 / enforce-eager |
| 实验目录 | `/home/x00946662/mooncake-pd-mc1127/` |

> **镜像能力验证法**：用一次性容器检查，别看运行中容器的 pip 指向（会被外挂源码误导）：
> `docker run --rm --entrypoint bash <镜像> -c "pip show mooncake-transfer-engine-npu"`

### 3.2 最终拓扑（2P+1D）

```mermaid
flowchart LR
    Client[请求客户端] --> Proxy[Proxy 18080]
    Proxy --> P1[P1 / NPU 0 / API 18100]
    Proxy --> P2[P2 / NPU 2 / API 18101]
    Proxy --> D[D / NPU 1 / API 18200]
    D -->|主动拉取 Prefill KV| P1
    D -->|主动拉取 Prefill KV| P2
    P1 -->|put| Pool[Mooncake 存储 segment]
    Pool -->|get / 首读验证| P2
    P1 -.元数据查询.-> Master[Master 50088 / Metrics 9003]
    P2 -.元数据查询.-> Master
    D -.存储客户端注册.-> Master
    Master -.管理对象与副本位置.-> Pool
```

P1/P2/master/proxy 在 `mc-p1` 容器，D 在 `mc-d` 容器。初期用卡 4/5，后因共享机器占用切到卡 0/1，加 P2 用卡 2。

| 实例 | 容器 | 物理 NPU | API | KV 握手 | Lookup IPC |
|---|---|---|---|---|---|
| P1 | mc-p1 | 0 | 18100 | 31000 | 110 |
| P2 | mc-p1 | 2 | 18101 | 35000 | 111 |
| D | mc-d | 1 | 18200 | 33000 | 120 |
| Master | mc-p1 | CPU | 50088（metrics **9003**） | — | — |
| Proxy | mc-p1 | CPU | 18080 | — | — |

> Lookup IPC 标识多实例共存必须互异；TransferEngine 动态端口从启动日志确认。

## 4. 部署核心命令（带注释）

### 4.1 容器（P 侧，D 侧改 name/device/w 即可）

```bash
docker run -u root -it -d --name mc-p1 \
  --net=host \        # 共享宿主网络：容器内 127.0.0.1=宿主，跨容器互访零配置
  --pid=host \        # ★ UB 通信依赖内核线程跨命名空间可见（缺了通道建不起来）
  --privileged=true \ # 特权模式：设备全量透传（--device 在此模式下不收窄）
  --device /dev/davinci0 \
  -v /usr/bin/urma_admin:/usr/bin/urma_admin \          # UB 网络管理工具
  -v /etc/hccl_rootinfo.json:/etc/hccl_rootinfo.json \  # 集合通信拓扑
  -v /etc/hccn.conf:/etc/hccn.conf \                    # NPU 网络平面配置
  -v /usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /var/log/npu/:/usr/slog \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /home:/home \   # ★ 脚本/配置/权重全放 /home，容器删了文件还在
  -w /home/x00946662/mooncake-pd-mc1127/p1 \
  quay.io/ascend/vllm-ascend:nightly-main-a5 bash
```

### 4.2 mooncake 配置 + master

```bash
# mooncake.json（P/D 各一份，内容相同）
{
  "metadata_server": "P2PHANDSHAKE",     # 实例间直接握手（小规模最简；大规模用 ETCD）
  "protocol": "ascend",                  # 昇腾设备侧传输协议
  "master_server_address": "127.0.0.1:50088",  # 跨机时改真实业务 IP
  "global_segment_size": "8GB",          # 每 worker 贡献的池内存（P+D=16GB）
  "prefer_alloc_in_same_node": true,
  "enable_ssd_offload": false
}

# master 启动（mc-p1 内，最先启动且常驻）
nohup mooncake_master --port 50088 \
  --eviction_high_watermark_ratio 0.9 \  # 池 90% 满触发逐出
  --eviction_ratio 0.1 \                 # 每次逐出 10%
  --default_kv_lease_ttl 11000 \         # KV 租约 11s（须>传输超时）
  --client_ttl=120 \                     # ★ 默认 10s 太短，模型加载 90s 会误判实例死亡
  --enable_offload=false \
  > master.log 2>&1 &
```

### 4.3 P 实例（MultiConnector 完整版，逐字段注释）

```bash
#!/usr/bin/env bash
set -eo pipefail                # ★ 不要 -u！atb 的 set_env.sh 引用未定义 ZSH_VERSION 会崩

export MC_TRANSFER_TIMEOUT=180  # 外层传输超时（须 > Ascend 内部 33s×重试预算）
export ASCEND_RT_VISIBLE_DEVICES=0   # ★ 物理卡号（privileged 容器内编号=宿主卡号，已实测）
export PYTHONHASHSEED=0
export MOONCAKE_CONFIG_PATH=.../mooncake.json
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh

exec vllm serve /home/weight/Qwen3.5-2B \
  --host 0.0.0.0 --port 18100 \
  --served-model-name qwen35-2b-pd \
  --trust-remote-code --tensor-parallel-size 1 \
  --max-model-len 8192 --max-num-seqs 8 \
  --gpu-memory-utilization 0.8 --enforce-eager \
  --kv-transfer-config '{"kv_connector":"MultiConnector",
    "kv_role":"kv_producer",
    "kv_load_failure_policy":"fail",
    "kv_connector_extra_config":{
      "ascend_local_comm_res_path":"/etc/hixlep",  ★ 950DT 隐藏必填项（见 §5.1）
      "connectors":[
        {"kv_connector":"MooncakeConnectorV1",    # 子通道1：PD 直传
         "kv_role":"kv_producer","kv_port":"31000",
         "kv_connector_extra_config":{
           "ascend_local_comm_res_path":"/etc/hixlep",
           "prefill":{"dp_size":1,"tp_size":1},
           "decode":{"dp_size":1,"tp_size":1}}},
        {"kv_connector":"AscendStoreConnector",   # 子通道2：池化
         "kv_role":"kv_producer",
         "kv_connector_extra_config":{
           "backend":"mooncake",
           "lookup_rpc_port":"110",               # 本机 IPC 标识，多实例必须互异
           "use_layerwise":false,"load_async":false,
           "consumer_is_to_load":false,"consumer_is_to_put":false,
           "ascend_local_comm_res_path":"/etc/hixlep"}}]}}'
```

**启动后三项验收**（缺一不可）：

```bash
curl -s http://127.0.0.1:18100/health          # 200
grep "Set LocalCommRes" vllm_p1.log            # ★ 必须含 comm_id 完整 JSON；只有
                                               #   {"version":"1.3"} = §5.1 坑复现
npu-smi info | grep "^\| 0 "                   # worker 落物理卡 0
```

### 4.4 D 实例（参数替换法生成，别手写嵌套 JSON）

```bash
python3 - <<'PYEOF'
src = open("p1/run_p1_mc.sh").read()
dst = src.replace("ASCEND_RT_VISIBLE_DEVICES=0", "ASCEND_RT_VISIBLE_DEVICES=1")
dst = dst.replace("--port 18100", "--port 18200")
dst = dst.replace('kv_role":"kv_producer', 'kv_role":"kv_consumer')   # 三层角色都要换
dst = dst.replace('kv_port":"31000', 'kv_port":"33000')
dst = dst.replace('lookup_rpc_port":"110', 'lookup_rpc_port":"120')
dst = dst.replace("p1/mooncake.json", "d/mooncake.json")
open("d/run_d_mc.sh", "w").write(dst)
PYEOF
```

### 4.5 proxy + 端到端

```bash
cd /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1
nohup python3 load_balance_proxy_server_example.py \
  --host 127.0.0.1 --port 18080 \
  --prefiller-hosts 127.0.0.1 --prefiller-ports 18100 \
  --decoder-hosts 127.0.0.1 --decoder-ports 18200 \
  > proxy.log 2>&1 &
# 双 P 扩展：--prefiller-ports 18100 18101

# 端到端验收
curl -s http://127.0.0.1:18080/v1/completions -H "Content-Type: application/json" \
  -d '{"model":"qwen35-2b-pd","prompt":"...","max_tokens":64,"temperature":0.0}'
# D 侧日志应出现 "KV cache transfer for request ... took XXX ms"
```

## 5. 关键问题定位与配置沉淀（本文最核心的部分）

### 5.1 🔴 UB 端点配置加载缺失（最难也最值钱的坑）

- **现象**：PD 请求 500；D 日志 `ub_ctp CreateChannel failed` + 30 秒超时；**EID 前缀 `3f0300`（症状特征：自生成 EID，未走官方端点，官方应为 `7f0500`）**。**没有任何"缺配置"的直接报错**。
- **定位（四轮单变量排查）**：① 调大超时 → 仍失败；② 加 `--pid=host`（内核线程可见）→ 警告消失但仍失败；③ 复制 `/etc/hixlep` 进容器 → EID 没变（文件在但没被读）；④ **源码分析命中**：`vllm_ascend/utils.py:717` 的 `setup_ascend_local_comm_res()` 只在 `ascend_local_comm_res_path` 显式设置时才加载端点文件，否则直接 return。
- **修复三件套**：`/etc/hixlep` 目录（挂载或 cp）+ **字段写进 kv-transfer-config** + `--pid=host`。
- **官方两份文档均未记载此字段**。

```json
"kv_connector_extra_config": { "ascend_local_comm_res_path": "/etc/hixlep", ... }
```

### 5.2 🟠 MultiConnector 嵌套陷阱

字段必须写在**顶层** `kv_connector_extra_config`——setup 函数只读顶层，**子 connector 里的不生效**。单 connector 时顶层=唯一层天然正确；套 MultiConnector 嵌套后必踩（本实验踩过：子层配了字段，PD 仍失败，日志全裸 version）。

另经源码核查：普通请求 Mooncake 返回 `(0, False)` 后 MultiConnector 会继续调用 AscendStore（顺序无碍）；缺 `kvpool hit` 日志也可能只是 lookup miss，排查须结合指标差值。

### 5.3 其他复现要点速查

| 问题 | 经验 |
|---|---|
| 指南字段过时 | `kv_parallel_size`/`kv_rank` 已废弃（pydantic 拒绝），以当前版本校验为准 |
| 物理卡映射 | privileged 容器内 `ASCEND_RT_VISIBLE_DEVICES`=宿主物理卡号；用持显存进程+npu-smi 归属实测 |
| 启动脚本 | `set -eo pipefail`（去 -u） |
| metrics 端口 | 本版本 **9003**（从 master 日志确认，非文档的 50089） |
| 心跳 TTL | `client_ttl=120`（默认 10s 配 90s 模型加载会误判） |
| prompt 构造 | 随机字符串 ~2.25 字符/token，真实英文 ~6.7——**用真实文本**，token 数以响应 usage 为准 |
| 进程/容器归属 | 共享 /home 的脚本 + docker exec 目标写错 = 实例跑错容器 + pkill 连杀邻居（真实事故） |
| 指标归因 | 固定请求前后差值；累计值不做差不归因 |
| 池写入延迟 | 请求后等 60 秒再查；用 /metrics 端点，别信 master.log 周期行 |
| <640 token | 不写池也不查池（hash block 粒度门槛） |
| 残留 master | pkill 匹配不到时用 `ss -ltnp` 找 PID 定点 kill |

## 6. 分阶段验收证据（已达成）

### 6.1 PD 直传

| 场景 | 观测 | 结论 |
|---|---|---|
| 单 connector 首次成功 | 完整 64 token，KV 拉取 231.55ms | ✅ 基础链路 |
| 换卡恢复 | 2.17s，KV 拉取 227.94ms，0 ERROR | ✅ 端点按物理卡自动匹配 |
| MultiConnector 长前缀 | 1081 tok，1.10s，KV 拉取 220.14ms | ✅ 组合部署不回归 |

### 6.2 池写入

固定 1528 token 请求后 `master_key_count` 4→9、allocated 27.4→62.7MB（segment 维度有实际分配）。P 侧 producer 负责写池（D 侧 `consumer_is_to_put=false` 关闭）；337 token 短请求未写入（<640 粒度门槛，符合预期）。

### 6.3 跨实例池读取（受控差值法，P2 本地冷）

| 验收维度 | 证据 | 判定 |
|---|---|---|
| P2 本地冷 | `prefix_cache_hits_total` 保持 0 | ✅ |
| 外部池命中 | `kvpool hit tokens: 1280, need to load: 1280` | ✅ 复用 1280/1528=83.8% |
| 后端查询取副本 | batch-exist 36→40，batch-get-replica-list 1→2 | ✅ |
| 请求执行 | 成功，0 ERROR | ✅ |
| 输出一致性 | 固定采样下 `P2 text == P1 text: True` | ✅ 逐字符一致 |

### 6.4 数据段生命周期（边界认知）

重启 P1 制造本地冷时：lookup 命中 640 token，但 BatchGet 连旧实例端口 `Connection refused`——**命中的对象指向已退出进程贡献的 segment**。结论：colocated 形态下**数据段随写入实例生死**（账本持久≠数据持久）；跨重启复用需独立存储客户端（后续验证项）。

## 7. 流式压测（TTFT/TPOT/吞吐）

工具 `bench/bench_pd.py`（SSE 流式解析，口径同 aisbench：TTFT=POST→首个非空内容事件，TPOT=(E2E-TTFT)/(输出token-1)，`include_usage` 取真实 token 数）。32 请求 × 并发 8 × 输出 64 tok，经 proxy：

| 指标 | Run1 冷随机前缀 | Run2 单P热前缀 | Run3 双P热前缀 |
|---|---|---|---|
| TTFT p50 | 0.384s | 0.279s | 0.254s |
| TTFT p99 | 5.592s | **0.314s** | 0.542s |
| TTFT avg | 1.584s | **0.270s** | 0.272s |
| TPOT p50 | 27.9ms | 27.8ms | 27.9ms |
| E2E p99 | 7.33s | 2.06s | 2.31s |
| 吞吐 | 2.3 req/s | **3.9 req/s** | 3.9 req/s |
| 输出吞吐 | 149 tok/s | **252 tok/s** | 247 tok/s |

**核心读数**：热前缀较冷前缀 TTFT avg 改善 **5.9×**、p99 **17.8×**、吞吐 +70%；TPOT 稳定 ~28ms（decode 由 D 主导与前缀无关）。

**适用范围（诚实声明）**：热轮复用主要由**实例本地前缀缓存**服务；上表应表述为"本组负载下的前缀缓存复用收益"。跨实例池读取的**功能**证据见 §6.3，其独立性能收益需专项对照（本地冷池冷 vs 本地冷池热）。P2 冷读 1.42s vs P1 冷写 1.33s 未显示端到端加速（两者条件有差异）；样本 32 条偏小，p99 易受单请求影响；正式报告需扩样本/重复轮次。

## 8. 复现流程（8 步）

1. 核对镜像 digest、空闲 NPU、端口、`/etc/hixlep` 可读；
2. 检查脚本卡号/端口/握手/IPC 标识，**核对顶层端点配置**；
3. 依次启动 master → P1 → D → proxy（双 P 按需）；
4. health + `Set LocalCommRes` + 卡归属三验收；
5. 经 proxy 发请求验收 PD（完整输出 + D 侧传输日志）；
6. 固定长前缀（≥640 tok 真实文本）写池，60 秒后确认增量；
7. **保持写入实例存活**，本地冷 P2 首读同一请求，采四项证据（本地冷/外部命中/get 操作/输出一致）；
8. 压测分冷热记录命中来源，收工按进程归属释放。

```bash
# 常用只读观测（宿主机）
curl -fsS http://127.0.0.1:18080/healthcheck
curl -fsS http://127.0.0.1:18101/metrics | grep -E '^vllm:(prefix_cache_hits|external_prefix_cache_hits)'
curl -fsS http://127.0.0.1:9003/metrics | grep -E '^master_(key_count|allocated_bytes|batch_exist_key_requests|batch_get_replica_list)'
grep -E 'Set LocalCommRes|kvpool hit tokens|BatchGet|TRANSFER_FAIL|ERROR' vllm_p2.log
```

## 9. 后续验证计划

| 验证项 | 建议实验 | 交付证据 |
|---|---|---|
| 池读取性能 | 本地冷池冷 / 本地冷池热 / 本地热 三态对照 | 命中来源、加载字节耗时、TTFT/TPOT/吞吐 |
| 读取正确性 | 多组前缀、640 边界、长短输入 | token 数、命中范围、输出差异统计 |
| 数据段生命周期 | 独立存储客户端、实例重启、副本失效 | segment 存活/可达性/清理恢复 |
| 指标可见延迟 | 请求期间连续采样 | put 完成到指标可见的时间分布 |
| 扩展性 | 更高并发、跨机拓扑 | 重复压测、资源利用率、瓶颈分析 |

## 10. 交付资产与证据索引

| 资产 | 位置 | 用途 |
|---|---|---|
| 完整实验档案（866 行） | 服务器 `mooncake-pd-mc1127/实验记录.md` / 本地同名 | 原始步骤/故障/结果 |
| 新人上手指南 | 本地 `PD分离-Mooncake池化-新人上手指南.md` | 部署路径与配置讲解 |
| P 侧脚本配置 | `p1/`：run_p1.sh / run_p1_mc.sh / run_p2_mc.sh / mooncake.json | 复现 P 部署 |
| D 侧脚本配置 | `d/`：run_d.sh / run_d_mc.sh / mooncake.json | 复现 D 部署 |
| 固定请求与响应 | `bench/fixed_req.json` + 响应留档 | 复现受控读写实验 |
| 流式压测脚本 | `bench/bench_pd.py` | TTFT/TPOT/吞吐采集 |
| 源码入口 | utils.py:717 / ascend_multi_connector.py / kv_pool/ascend_store/ / kv_p2p/ | 配置加载/调度/传输行为 |

关键结论对应原始记录：Step 7（PD 修复）、Step 8（MultiConnector）、Step 9（池写入）、Step 10（数据段生命周期）、Step 11（跨实例读取）、Step 12（压测）。

## 11. 阶段工作总结

入组三天内完成 Ascend 950DT 上 vLLM-Ascend **PD 分离 + Mooncake 池化端到端验证**，覆盖环境准备、部署集成、源码排障、读写验收与性能观测。定位 **UB 端点配置加载缺失**（`ascend_local_comm_res_path` 隐藏必填项，官方文档未记载）及 **MultiConnector 顶层配置**问题，打通 P/D 直传；通过 P1 写入、P2 本地冷首读验证 **1280 token 前缀复用 + 输出逐字符一致**。

同步沉淀启动脚本、流式压测工具、866 行实验档案与新人指南。本组负载下观测热前缀 TTFT p99 **17.8×** 改善、吞吐 **+70%**，并明确划分本地缓存收益、跨实例池读取功能、数据段生命周期各自的验证边界，为后续池化专项性能评估与独立存储部署提供实验基础。
