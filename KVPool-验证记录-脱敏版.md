# A5 服务器 vLLM-Ascend KVPool + Memcache 全链路验证记录（脱敏外发版）

> 时间：2026-11 | 环境：昇腾推理加速卡 ×8（A5 系，内部代号脱敏） | 验证人：（内部同事）
> 结论先行：**全链路跑通**——容器构建 → vllm-ascend 拉起 → KVPool（memcache 后端）写入+命中 → 性能压测（共享前缀场景吞吐 +12%）
> ⚠️ 本文档为脱敏版：性能绝对数字、内部 IP、工号、未发布型号已移除；完整数据见内部版。

---

## 1. 背景与目标

新人验证 vllm-ascend 的 KVPool（AscendStore 架构）能力，完整流程：

1. 构建容器（vllm-ascend 镜像 + NPU 直通）
2. 拉起 vLLM 服务（含 KVPool connector）
3. 启用 KVPool，memcache 作为后端（MetaService + LocalService）
4. curl 发送测试请求验证
5. 压测收集 TTFT/TPOT/吞吐等数据

**选型**：单卡 PD-Mixed 模式（`kv_role=kv_both`），2B 级测试模型。

## 2. 环境调研结论（动手前完成，避免踩坑）

| 项    | 结论                                                                                                                                  |
| ---- | ----------------------------------------------------------------------------------------------------------------------------------- |
| 服务器  | 内网测试服务器（SSH 免密已配，别名 npu），8×A5 系昇腾卡，openEuler，TB 级内存                                                                                 |
| 镜像   | vllm-ascend 官方 nightly 镜像**自带全部能力**：vllm 最新版 + vllm-ascend（含 AscendStoreConnector）+ memcache_hybrid + memfabric_hybrid，**无需再装任何插件** |
| 关键认知 | 同事容器里 vllm-ascend 指向外挂源码是"跑更新代码"，不是镜像缺能力。判断镜像能力要用 `docker run --rm` 一次性容器验证，不能看运行中容器的 pip 指向                                        |
| 空闲卡  | 共享服务器，占用随时变化，**起服务前必查 `npu-smi info`**（本次原计划卡 4-7 被他人占用，改用卡 0）                                                                      |
| 权重   | 2B 级测试模型权重（GB 级，单卡可跑）                                                                                                               |
| 端口   | 8000 被同事 GLM 服务占用（后踩坑），8008/8010/5000/6000 空闲                                                                                       |

## 3. 部署流程（五步）

### Step 1 容器启动（宿主机）

```bash
docker run -u root -it -d --name <你的容器名> \
  --net=host --privileged=true \
  --device /dev/davinci0 \
  -v /usr/bin/urma_admin:/usr/bin/urma_admin \
  -v /etc/hccl_rootinfo.json:/etc/hccl_rootinfo.json \
  -v /etc/hccn.conf:/etc/hccn.conf \
  -v /usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /var/log/npu/:/usr/slog \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /home:/home \
  -w /home/<工号> \
  <vllm-ascend 官方镜像> \
  bash
```

要点：
- `--device /dev/davinci<N>` 决定用哪张卡（计算隔离）；npu-smi 在容器内会显示全机 8 卡（管理通道），以 `--device` 为准
- A5 memcache 路径必备挂载：`urma_admin`、`hccl_rootinfo.json`、`hccn.conf`
- `--net=host` 使容器网络栈=宿主机（跨机部署时所有 IP 直接用宿主业务 IP）

**容器自检（五层验证法）**：

```bash
# ① 生命周期：docker ps / inspect（Up、RestartCount=0、无 OOM）
# ② 挂载与设备：docker inspect Mounts；ls /dev/davinci0（容器内）
# ③ NPU 真连通（最有含金量）：容器内跑一次真实矩阵乘
docker exec <容器> <镜像内python> -c "
import torch, torch_npu
print(torch_npu.npu.is_available())
x = torch.ones(1024, 1024, device='npu'); y = x @ x; print(y[0,0].item())"
# ④ KVPool 依赖：import memcache_hybrid / MetaService；vllm 版本
# ⑤ CANN 环境：env | grep ASCEND（ENTRYPOINT 已 source 三段 set_env）
```

### Step 2 写 Memcache 配置（容器内，/home/<工号>/）

`mmc-meta.conf`（MetaService 用）：

```ini
ock.mmc.meta_service_url = tcp://127.0.0.1:5000
ock.mmc.meta_service.config_store_url = tcp://127.0.0.1:6000
ock.mmc.meta_service.metrics_url = http://127.0.0.1:8001   # 8000 被占，改 8001
ock.mmc.log_level = info
```

`mmc-local.conf`（vLLM LocalService 用）：

```ini
ock.mmc.meta_service_url = tcp://127.0.0.1:5000
ock.mmc.local_service.config_store_url = tcp://127.0.0.1:6000
ock.mmc.log_level = info
ock.mmc.local_service.world_size = 256
ock.mmc.local_service.protocol = device_urma     # A5 UB 推荐协议
ock.mmc.local_service.dram.size = 10GB           # 每 worker 贡献的 DRAM 池
ock.mmc.local_service.max.dram.size = 1TB
```

**URL 规则**：单机同容器用 127.0.0.1；跨机时 meta.conf 填 meta 机**真实业务 IP**、所有 local.conf 指向同一 meta IP（不要用 127.0.0.1 或 docker0 的 172.17.0.1）。确定 IP 在**服务所在网络命名空间**里用 `ip route get <对端>`（容器无 ip 命令时用 python UDP connect 法）。

### Step 3 启动 MetaService（容器内）

```bash
export MMC_META_CONFIG_PATH=/home/<工号>/mmc-meta.conf
nohup <镜像内python> -c \
  "from memcache_hybrid import MetaService; MetaService.main()" \
  > /home/<工号>/metaservice.log 2>&1 &

# 验证：进程存活 + 三端口 LISTEN（容器无 ss，用 python socket 探测）
# 5000=meta, 6000=config store, 8001=metrics
curl -s http://127.0.0.1:8001/metrics | grep memcache_   # Prometheus 指标
```

重复启动会报 `process lock file is locked`（单实例保护，属正常拒绝）。

### Step 4 启动 vLLM（容器内，run_kvpool_2b.sh）

```bash
#!/usr/bin/env bash
set -eo pipefail        # ⚠️ 不要用 -u：atb set_env.sh 引用未定义 ZSH_VERSION 会崩

export ASCEND_RT_VISIBLE_DEVICES=0      # 容器内相对编号（0=davinci0）
export PYTHONHASHSEED=0
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'    # A5 UB 通信
export MMC_LOCAL_CONFIG_PATH=/home/<工号>/mmc-local.conf

source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh

exec vllm serve <模型路径> \
  --host 0.0.0.0 --port 8008 \
  --served-model-name <服务名> \
  --trust-remote-code \
  --tensor-parallel-size 1 \
  --max-model-len 8192 \
  --max-num-seqs 8 \
  --gpu-memory-utilization 0.9 \
  --enforce-eager \
  --kv-transfer-config '{"kv_connector":"AscendStoreConnector","kv_role":"kv_both","kv_connector_extra_config":{"backend":"memcache","lookup_rpc_port":"0","use_layerwise":false}}'
```

启动后轮询 `curl http://127.0.0.1:8008/health` 至 200（约 1-1.5 分钟）。
日志确认：`Creating v1 connector with name: AscendStoreConnector`、MetaService 侧 `FindOrInsertRank ok rank:0`、`Mount bm ... capacity:10737418240`。

### Step 5 验证（curl + 指标）

```bash
# 同前缀两次请求
PROMPT="...(≥640 token 长前缀)..."
time curl -s http://127.0.0.1:8008/v1/completions -H "Content-Type: application/json" \
  -d "{\"model\":\"<服务名>\",\"prompt\":\"$PROMPT\",\"max_completion_tokens\":64,\"temperature\":0.0}"
```

## 4. 踩坑记录（每条都是真金白银）

| # | 现象 | 根因 | 解法 |
|---|---|---|---|
| 1 | MetaService 启动报 `failed to start the HTTP Service`（-17 EADDRINUSE） | 8000 端口被同事 vLLM 占用 | metrics 改 8001；**教训：所有端口写配置前先查占用** |
| 2 | vLLM 启动一闪退，日志仅 `ZSH_VERSION: unbound variable` | `set -euo pipefail` 的 `-u` 与华为 atb `set_env.sh` 不兼容 | 去掉 `-u`，保留 `-e -o pipefail` |
| 3 | SSH 远程执行复杂命令结果诡异（"目录为空"、"ss not found"） | PowerShell→ssh 嵌套引号被中间 shell 剥掉，命令被截断 | **复杂命令一律 base64 编码传输**：`echo <b64> \| base64 -d \| bash` |
| 4 | 脚本写入后 vllm "参数全丢"（用默认端口 8000 撞他人服务） | heredoc/转义过程中续行反斜杠丢失，`exec vllm serve` 在首行截断 | 以已验证脚本为底用 python 做**参数替换**生成新脚本，别手写嵌套转义 |
| 5 | 短前缀（49 tok）两次请求：池指标全 0 | hash block 粒度 640 token（hybrid 模型：attention 128 与 mamba 块的 LCM），前缀没过门槛 | **前缀 ≥640 token 才写池**；用长前缀重测 |
| 6 | 长前缀二次请求：`External prefix cache hit rate 0%`、池 get 计数 0 | 调度闸门：`num_computed_tokens >= token_len` 时跳过查池——**同实例重复请求优先走本地缓存**（设计如此） | 见第 5 节"池化行为深度分析" |

## 5. KVPool 行为深度分析（本次最有价值的产出）

### 三层"用到 memcache 了吗"

| 层面 | 用到池？ | 证据 |
|---|---|---|
| 写入（KV 落池） | ✅ | `stored_keys=710`、`allocated_bytes=5.06GB`（memcache 自身指标） |
| 命中判定（查索引） | ✅ | `kvpool hit tokens: 1280`（pool_scheduler lookup） |
| 读取（数据搬运 batch_get） | ❌（本次未触发） | `batch_get_requests_total=0`，数据来自 vLLM 本地 KV 缓存 |

### 触发读取路径的条件（源码级结论，pool_scheduler.py）

```python
if token_len < self.cache_transfer_granularity or num_computed_tokens >= token_len:
    return None   # 本地已覆盖或前缀太短 → 跳过池查询
```

真实触发 `batch_get` 的场景：① 本地缓存被逐出后（容量百万 token 级，需先压爆）；② 跨实例（新实例本地为空）；③ 关闭本地前缀缓存 `--no-enable-prefix-caching` 强制走池。

### 重要架构认知：混部模式下池随进程生死

vLLM 停止时 MetaService 日志出现 `all client link broken, will clear data`——**colocated 模式池数据随 vLLM LocalService 断连被清空**。"重启后复用 KV"需要官方文档的 Separated Deployment（独立 memcache 进程，`dram.size=0` 的 vLLM 侧 + 独立贡献 DRAM 的池进程）。

### 跨实例实验尝试（失败但排除路径有价值）

起第二容器（卡 1、端口 8010、`lookup_rpc_port=1` 区分）共享同一 MetaService——因脚本转义连环问题未跑成即清理。**已确认的坑**：跨实例时 `lookup_rpc_port` 必须各实例不同（官方参数表要求，本机 IPC 标识隔离）。

## 6. 压测数据（2B 模型，单卡，随机 vs 共享前缀）

自研轻量压测脚本 bench_kvpool.py（仅依赖 requests，固定线程池并发，支持 `--shared-prefix` 构造共享前缀变体）：

| 场景（32 请求 × 并发 8 × 1024 tok 输入） | req/s | prefill tok/s | p50 | p99 | 池行为 |
|---|---|---|---|---|---|
| 随机前缀（无复用） | 基线 | 基线 | 基线 | 基线 | 写入 580 keys / 4.17GB |
| **800 tok 共享前缀** | **+12%** | **+12%** | **-12%** | 更优 | **32/32 命中 1280 tok/条**，池涨至 710 keys / 5.06GB |

> 绝对性能数字为未发布硬件实测值，已按脱敏要求移除，仅保留相对比例。完整数据见内部版文档。

命中明细（pool_scheduler.py 源码日志）：

```
Reqid: cmpl-xxxx, Total tokens 1984, kvpool hit tokens: 1280, need to load: 0
（32 条请求全部命中：800 共享前缀按 640 粒度对齐取整 2 块 = 1280 token，prefill 省约 64%）
```

**性能收益实测**：共享前缀场景吞吐 +12%、p50 延迟 -12%（命中省掉约 64% prefill 计算，但数据来自本地缓存，池尚未参与搬运）。

## 7. 压测工具对比（三种姿势）

| | bench_kvpool.py（自研） | benchmark.py（同事） | ais_bench（框架） |
|---|---|---|---|
| 本质 | 裸 HTTP 压测 ~100 行 | 定制评测脚本 699 行 | opencompass 系完整框架 |
| TTFT/TPOT | ❌（非流式） | ✅（流式 SSE，`POST→首 delta` 为 TTFT） | ✅ |
| 数据 | 合成文本 | 真实 jsonl（GSM8K 格式 question/answer） | 注册数据集 |
| 并发 | 固定线程池 | `--concurrencies 1 8 32` 阶梯扫描 | batch-size |
| 输出 | stdout | summary.json + report.md 归档 | 结构化+精度评测 |
| 依赖 | requests（零安装） | aiohttp（容器内现成） | mmengine 全家桶（连环装） |
| 定位 | 行为/机制验证 | 性能报告 | 正式评测 |

团队实际习惯：**轻脚本验证行为，框架出正式报告**。ais_bench 在宿主机使用需复制源码 + venv 装依赖（本次已备好副本与隔离环境，最终因依赖链含 torch 未走通，改用自研脚本）。

## 8. 资产清单（个人目录）

| 文件 | 说明 |
|---|---|
| `mmc-meta.conf` / `mmc-local.conf` | 池配置（meta 三端口 + local device_urma/10GB） |
| `run_kvpool_2b.sh` | vLLM 启动脚本（含全部环境变量与 KVPool 参数） |
| `bench_kvpool.py` | 轻量压测工具（支持共享前缀实验） |
| `vllm_kvpool.log` / `metaservice.log` | 运行日志 |
| `ais_bench/` + `venv-aistest/` | 框架源码副本与隔离环境（可续装 torch 启用） |
| 容器 | 卡 0，MetaService + vLLM(8008) 运行中 |

## 9. 后续路线（个人学习 + 验证矩阵）

- [ ] 读源码：`kv_pool/ascend_store/pool_scheduler.py`（决策大脑）→ `ascend_store_connector.py` → backend 三后端对比
- [ ] 验证矩阵扩展：官方 SIT 用例同款 w4a4c8 模型、TP=4、PD 分离（P2+D2 + MultiConnector 双通道 + proxy_server）、mooncake 后端对比、layerwise 模式
- [ ] 触发池真实读取：`--no-enable-prefix-caching` 对照实验 或 压爆本地缓存（百万 token 级）
- [ ] Separated Deployment：验证池独立于 vLLM 生死（重启复用）
- [ ] 深挖 vLLM V1 引擎（Scheduler/Worker 执行循环、PagedAttention）与昇腾特有层（CANN/HCCL/torch_npu）

## 附：官方文档与本机源码索引

- 用户文档：vllm-ascend 仓库 `docs/source/user_guide/feature_guide/kv_cache_pool_ascend_store.md`（Scenario 2: Memcache Backend）
- SIT 用例：vllm-ascend 仓库 tests 下 A5 Memcache 变体 yaml（含完整 kv_pool 配置段）
- 本机源码：容器内 vllm-ascend 源码树 `distributed/kv_transfer/kv_pool/`
- 上游 PR：AscendStore V1 架构、a5 kvpool 测试、池化指标相关 PR（特性未 GA，细节以仓库为准）

---

*内部资料，脱敏版仅供技术交流；完整版（含绝对性能数据、IP、工号）仅限内部流转。*
