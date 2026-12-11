# vLLM-Ascend PD 分离 + Mooncake 池化：新人上手指南

> 基于 2026-11-27 ~ 11-28 真实实验整理（A5 服务器 / Ascend 950DT ×8 / 镜像 vllm-ascend nightly-main-a5）。
> 完整过程档案见同目录《Mooncake-PD-实验记录.md》（866 行，含每步原始命令与日志）。
> 本文目标：**新人读完即可独立复现 1P1D + mooncake 池化部署，并知道每个坑在哪。**

---

## 1. 实验目标：要验证什么

**PD 分离**：把一个推理请求拆成两半——Prefill（算 prompt 的 KV，算力密集）和 Decode（逐 token 生成，带宽密集）——分别放在两张卡上的两个 vLLM 实例里协作完成。

**Mooncake 池化**：Prefill 算出的 KV 缓存不只用一次，存进"池子"，后续请求（哪怕落在另一个实例上）命中相同前缀就能直接复用，跳过这部分的 prefill 计算。

**一句话的业务价值**：TTFT（首 token 延迟）大幅下降——实验实测前缀复用后 TTFT p99 **17.8 倍**提速、吞吐 +70%。

### 验证分层（也是本文的章节顺序）

| 阶段 | 验证内容 | 通过标准 |
|---|---|---|
| A | 容器/环境就绪 | NPU 可计算、依赖可导入 |
| B | PD 直传（1P+1D） | 经 proxy 请求返回完整生成结果，KV 从 P 传到 D |
| C | 池写入 | 长前缀 KV 落池（master 指标增长） |
| D | 池跨实例读取 | 新实例本地冷 + 池热 → 命中、搬运、输出一致 |

---

## 2. 原理速览（5 分钟建立心智模型）

```
curl ──HTTP──▶ proxy(18080) ──编排──▶ P 实例（prefill, 卡A）
                                        │ prefill 完成的 KV 留在显存
                                        ▼
                 D 实例（decode, 卡B）主动拉取 KV（MooncakeConnectorV1, ub_ctp 直连）
                                        │
                                        ▼ 逐 token 生成，流式返回 curl

池化（与上面并行工作）：
P/D 各自进程内嵌 Store client，各贡献 8GB 主机内存(DRAM)组成共享池；
mooncake_master（独立 CPU 进程）记账：哪个 key 在哪个 segment；
写入方 put KV → master 记账；读取方查 master → TransferEngine 直接从对端 segment 拉数据。
```

**四个组件，只有 master 是"独立启动"的**：

| 组件 | 形态 | 端口（本实验约定） | 何时启动 |
|---|---|---|---|
| mooncake_master | 独立 CPU 进程 | RPC 50088 / metrics **9003** | 最先，且常驻 |
| P / D | vLLM 实例（mooncake 能力内嵌） | 18100 / 18200（KV 握手 31000/33000） | master 之后 |
| proxy | python 脚本进程 | 18080 | 最后 |

**关键认知**（新人最容易混淆的三点）：
1. **PD 的 KV 直传和池化的数据搬运走同一条底层通道**（UB 设备直连），所以通道配置出问题时两者一起挂；
2. **master 只是账本，不是仓库**——数据本体存在各实例贡献的内存段里，**实例死了它的数据段就没了**（账本还在）。所以"重启后复用"需要独立存储进程，当前形态做不到；
3. **池只在"本地缓存没有"时才被查询**——同一实例重复请求优先走本地缓存，池服务的是"新实例/被逐出的前缀"。

---

## 3. 环境准备（带注释的命令）

### 3.1 起容器（两容器拓扑）

```bash
docker run -u root -it -d --name mc-p1 \
  --net=host \                    # 共享宿主机网络栈：容器内 127.0.0.1 = 宿主机，跨容器互访零配置
  --pid=host \                    # ★ 共享宿主机 PID 命名空间：UB 通信依赖内核线程可见（缺了通道建不起来）
  --privileged=true \             # 特权模式：透传全部设备节点（注意：--device 在此模式下不收窄范围）
  --device /dev/davinci0 \        # 声明目标卡（习惯性保留；实际隔离靠 ASCEND_RT_VISIBLE_DEVICES）
  -v /usr/bin/urma_admin:/usr/bin/urma_admin \        # UB 网络管理工具
  -v /etc/hccl_rootinfo.json:/etc/hccl_rootinfo.json \ # 集合通信拓扑信息
  -v /etc/hccn.conf:/etc/hccn.conf \                  # NPU 网络平面配置
  -v /usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi \
  -v /usr/local/dcmi:/usr/local/dcmi \                # 设备管理接口
  -v /var/log/npu/:/usr/slog \                        # NPU 日志
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \ # 驱动
  -v /home:/home \                # ★ 权重/配置/脚本全放 /home，容器删了文件还在
  -w /home/<工号>/mooncake-pd \
  quay.io/ascend/vllm-ascend:nightly-main-a5 bash
```

D 容器（`mc-d`）同上，只改 `--name`、`--device`、`-w`。

> ⚠️ **镜像自带全套依赖**（vllm 0.33 + AscendStoreConnector + mooncake-transfer-engine-npu +
> mooncake_master 二进制），**不需要 pip 安装任何东西**。判断镜像能力请用一次性容器验证：
> `docker run --rm --entrypoint bash <镜像> -c "pip show mooncake-transfer-engine-npu"`
> （看运行中容器的 pip 指向会被"同事外挂源码"误导。）

### 3.2 必备前置检查（每次部署前跑一遍）

```bash
npu-smi info          # 卡占用：共享机器，占用随时变，起服务前必查！
ss -ltn | grep -E ":(50088|18100|18200|18080)"   # 端口占用检查
```

### 3.3 物理卡映射（必须实测，不能想当然）

`--privileged` 容器内能看到全部 8 张卡，**`ASCEND_RT_VISIBLE_DEVICES` 的编号 = 宿主机物理卡号**：

```bash
# 验证方法：起一个持显存进程，看宿主机 npu-smi 归属
docker exec -e ASCEND_RT_VISIBLE_DEVICES=0 mc-p1 python3 -c "
import torch, torch_npu, time
x = torch.ones(1024, 1024, device='npu'); time.sleep(60)"
# 然后宿主机 npu-smi info 查看该进程挂在哪张卡上
```

---

## 4. 部署四步曲（核心流程）

### Step 1：mooncake 配置 + master 启动

```bash
# mooncake.json（P/D 共用一份，P 侧放 p1/ 目录，D 侧放副本）
cat > /home/<工号>/mooncake-pd/p1/mooncake.json <<'EOF'
{
  "metadata_server": "P2PHANDSHAKE",       # 服务发现方式：实例间直接握手（小规模最简）
  "protocol": "ascend",                    # 昇腾设备侧传输协议族
  "device_name": "",                       # 网卡自动选择
  "master_server_address": "127.0.0.1:50088",  # master 地址（跨机时改真实业务 IP）
  "global_segment_size": "8GB",            # 每个 worker 贡献给池的内存（P+D=16GB 池）
  "preferred_segment": false,
  "prefer_alloc_in_same_node": true,
  "enable_ssd_offload": false,
  "tenant_id": "default"
}
EOF

# 启动 master（在 mc-p1 容器内）
nohup mooncake_master --port 50088 \
  --eviction_high_watermark_ratio 0.9 \    # 池 90% 满触发逐出
  --eviction_ratio 0.1 \                   # 每次逐出 10% 空间
  --default_kv_lease_ttl 11000 \           # KV 对象租约 11s（须 > 传输超时）
  --enable_offload=false \
  --client_ttl=120 \                       # ★ 心跳容忍 120s（默认 10s 太短，初始化慢会误判实例死亡）
  > /home/<工号>/mooncake-pd/p1/master.log 2>&1 &

# 验证：进程 + 50088/9003 监听（注意：本版本 metrics 端口是 9003，不是文档写的 50089！）
curl -s http://127.0.0.1:9003/metrics | grep master_key_count
```

### Step 2：P 实例启动（MultiConnector 完整版）

```bash
cat > /home/<工号>/mooncake-pd/p1/run_p1_mc.sh <<'EOF'
#!/usr/bin/env bash
set -eo pipefail                    # ★ 不要 -u！华为 atb 的 set_env.sh 引用未定义变量会崩

export MC_TRANSFER_TIMEOUT=180      # 外层传输超时（须 > Ascend 内部 33s×重试预算）
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export ASCEND_RT_VISIBLE_DEVICES=0  # ★ 物理卡号（容器内编号=宿主机编号，已实测）
export PYTHONHASHSEED=0
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
export MOONCAKE_CONFIG_PATH=/home/<工号>/mooncake-pd/p1/mooncake.json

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
      "ascend_local_comm_res_path":"/etc/hixlep",   ★★★ 950DT 隐藏必填项，见坑 #1
      "connectors":[
        {"kv_connector":"MooncakeConnectorV1",      # 子通道1：PD 直传
         "kv_role":"kv_producer",
         "kv_port":"31000",
         "kv_connector_extra_config":{
           "ascend_local_comm_res_path":"/etc/hixlep",
           "prefill":{"dp_size":1,"tp_size":1},
           "decode":{"dp_size":1,"tp_size":1}}},
        {"kv_connector":"AscendStoreConnector",     # 子通道2：池化
         "kv_role":"kv_producer",
         "kv_connector_extra_config":{
           "backend":"mooncake",
           "lookup_rpc_port":"110",                 # 本机 IPC 标识，多实例共存时必须互异
           "use_layerwise":false,
           "load_async":false,
           "consumer_is_to_load":false,
           "consumer_is_to_put":false,
           "ascend_local_comm_res_path":"/etc/hixlep"}}]}}'
EOF

# 启动并验证（约 90 秒加载）
nohup run_p1_mc.sh > vllm_p1.log 2>&1 &
curl -s http://127.0.0.1:18100/health        # 200 = 就绪
grep "Set LocalCommRes" vllm_p1.log          # ★ 关键：必须看到含 comm_id 的完整端点 JSON
                                             # 如果只有 {"version":"1.3"} → 坑 #1 复现
npu-smi info | grep "^\| 0 "                 # 确认 worker 落在物理卡 0
```

### Step 3：D 实例启动

**以 P 脚本为底做参数替换生成**（别手写嵌套 JSON，转义地狱）：

```bash
python3 - <<'PYEOF'
src = open("p1/run_p1_mc.sh").read()
dst = src.replace("ASCEND_RT_VISIBLE_DEVICES=0", "ASCEND_RT_VISIBLE_DEVICES=1")  # 换卡
dst = dst.replace("--port 18100", "--port 18200")                                # 换端口
dst = dst.replace("kv_role\":\"kv_producer", "kv_role\":\"kv_consumer")          # 换角色（三层都要换）
dst = dst.replace("kv_port\":\"31000", "kv_port\":\"33000")                      # 换 KV 握手端口
dst = dst.replace("lookup_rpc_port\":\"110", "lookup_rpc_port\":\"120")          # 换 IPC 标识
dst = dst.replace("p1/mooncake.json", "d/mooncake.json")                         # 换配置路径
open("d/run_d_mc.sh", "w").write(dst)
PYEOF
```

验证同 P：health 200 + LocalCommRes 含卡 1 端点 + npu-smi 归属卡 1。

### Step 4：proxy 启动 + 端到端验证

```bash
cd /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1
nohup python3 load_balance_proxy_server_example.py \
  --host 127.0.0.1 --port 18080 \
  --prefiller-hosts 127.0.0.1 --prefiller-ports 18100 \
  --decoder-hosts 127.0.0.1  --decoder-ports 18200 \
  > proxy.log 2>&1 &

curl -s http://127.0.0.1:18080/healthcheck
# {"status":"ok","prefill_instances":1,"decode_instances":1,...}

# 端到端验收（经 proxy 的第一个请求）
curl -s http://127.0.0.1:18080/v1/completions -H "Content-Type: application/json" \
  -d '{"model":"qwen35-2b-pd","prompt":"Kubernetes is ...","max_tokens":64,"temperature":0.0}'
# 期待：完整生成文本（阶段 B 通过）
# D 侧日志应有 "KV cache transfer for request ... took XXX ms"
```

**2P+1D 扩展**（可选）：`--prefiller-ports 18100 18101` 注册双 P；P2 脚本再复制一份改卡号/端口/lookup 标识（111）。

---

## 5. 分阶段验收方法

### 阶段 B（PD 直传）验收

| 证据 | 获取方式 |
|---|---|
| 完整响应 | curl 返回正常生成文本 |
| KV 传输 | D 日志 `grep "KV cache transfer"` |
| 卡归属 | npu-smi 两卡各有 EngineCore |

### 阶段 C（池写入）验收

```bash
# 发一条 ≥640 token 的请求（真实英文文本！随机字符串分词会膨胀 3 倍导致超长）
# 等 60 秒（池写入有延迟，立即查会误判"没写入"）
curl -s http://127.0.0.1:9003/metrics | grep -E "master_key_count|master_allocated_bytes"
# 期待：key_count 和 allocated_bytes 较请求前增长
# ★ 用 /metrics 端点（实时），别信 master.log 的周期性 Admin 行
```

### 阶段 D（池跨实例读取）验收——受控差值法

```bash
# 1. 固定请求落盘（消除变量）
# 2. 采集基线：master_key_count / batch_exist_key_requests_total / P2 的 hits 计数
# 3. P1 写入（直打 18100）→ 等 60s → 确认池增长
# 4. P2 首读（直打 18101，同一份 JSON）→ 再采指标 → 做差
# 四项全过才算通过：
#   ① P2 本地命中 = 0（本地冷）
#   ② P2 日志 "kvpool hit tokens: N, need to load: N"（外部命中）
#   ③ master batch_get_replica_list 增长（数据真搬运了）
#   ④ P2 输出 == P1 输出（temperature=0 下逐字符一致）
```

### 压测（TTFT/TPOT/吞吐）

```bash
# 工具：bench/bench_pd.py（流式 SSE 解析，口径=aisbench）
# 冷基线（随机前缀）
python3 bench_pd.py --num 32 --concurrency 8 --input-tokens 1500 --output-tokens 64
# 热复用（共享前缀）
python3 bench_pd.py --num 32 --concurrency 8 --output-tokens 64 \
  --shared-prefix-file bench/fixed_req.json
# 指标：TTFT（发请求→首 token）、TPOT（后续每 token 间隔）、E2E、req/s、tok/s
```

---

## 6. 踩坑大全（按出现频率排序）

### 🔴 坑 #1：`ascend_local_comm_res_path` 隐藏必填项（最难也最值钱）

- **现象**：PD 请求 500；D 日志 `ub_ctp CreateChannel failed` / `EID[...3f0300...]`（**前缀 3f0300 就是症状**：自生成 EID，没走官方端点）+ 30 秒超时。**无任何"缺配置"的直接报错**。
- **根因**：950DT 的 UB 通信需要按物理卡加载官方端点（`/etc/hixlep/ub_endpoint_npu_<卡号>.json`），加载开关是 `kv_connector_extra_config` 里的 `ascend_local_comm_res_path` 字段——不设置时源码直接 return（`vllm_ascend/utils.py:717`），静默降级。
- **修复三件套**：① 容器挂 `/etc/hixlep`（cp 进去也行）；② **字段写进 kv-transfer-config**；③ `--pid=host`。
- **⚠️ MultiConnector 陷阱**：字段必须写在**顶层** `kv_connector_extra_config`（子 connector 里的不生效，因为 setup 函数只读顶层）。单 connector 时顶层=唯一层天然正确，套上 MultiConnector 嵌套后必踩。
- **官方文档没写这个字段**（部署指南和 kv_cache_pool 文档都没提），靠 EID 前缀比对 + 对照跑通容器挂载 + 源码分析三步锁定。

### 🟠 坑 #2：废弃字段 `kv_parallel_size` / `kv_rank`

- **现象**：vllm 启动即退出，`Unexpected keyword argument`（pydantic 校验失败）。
- **根因**：镜像内部署指南是 v0.10.1 时代的示例，这两个字段在 v0.33 已删除。
- **解法**：删掉即可。**教训：指南的参数要过当前版本校验，报 unexpected_keyword 就是废弃。**

### 🟠 坑 #3：`set -euo pipefail` 的 `-u` 与华为脚本冲突

- **现象**：启动脚本一行就崩，日志只有 `ZSH_VERSION: unbound variable`。
- **根因**：atb 的 `set_env.sh` 引用未定义变量（bash 下必然未定义），`-u` 把它变致命错误，`-e` 直接退出。
- **解法**：`set -eo pipefail`（去掉 -u）。或者 source 前后 `set +u` / `set -u` 包夹。

### 🟡 坑 #4：池写入有几十秒延迟

- **现象**：请求完成后立即查 master 指标是 0，误判"没写入"。
- **解法**：等 60 秒再查；用 `/metrics` 端点（`master_key_count`、`segment_allocated_bytes`），别信 master.log 的周期性 Admin 行（有延迟）。

### 🟡 坑 #5：随机字符串构造的 prompt 分词膨胀

- **现象**：按字符数估算 token 超出 max-model-len，400 报错。
- **根因**：随机字母串 ~2.25 字符/token，真实英文 ~6.7 字符/token，差 3 倍。
- **解法**：构造测试数据用真实语言文本。

### 🟡 坑 #6：`--privileged` 下设备全可见

- **现象**：容器内 npu-smi 显示 8 张卡（哪怕 --device 只挂一张）。
- **认知**：设备隔离实际由 `ASCEND_RT_VISIBLE_DEVICES`（=宿主物理卡号）决定；`--device` 在 privileged 下不收窄。
- **必做**：部署后用"持显存进程 + npu-smi 归属"法实测核对（见 3.3）。

### 🟡 坑 #7：master 心跳 TTL 默认太短

- `client_ttl` 默认 10 秒，实例初始化慢（模型加载 90 秒）会被误判死亡/逐出 segment。**显式设 120**。

### ⚪ 其他小坑（一句话版）

- 容器内 base64 脚本误用 docker 命令 → 容器内没有 docker 二进制，分清执行通道；
- 共享 /home 的脚本 + docker exec 目标容器写错 → 实例跑错容器、pkill 连杀邻居（发生过的真实事故）；
- `docker ps --format` 经 SSH 直传引号被剥 → 复杂命令一律 base64；
- master 用 docker exec nohup 拉起时 pkill 匹配不到 → 用 `ss -ltnp` 找 PID 定点 kill；
- mooncake_master metrics 端口是 **9003**（日志 dump 可查），不是文档的 50089；
- 短前缀（<640 token）不写池也不查池——hash block 粒度门槛，构造实验数据要过线；
- 同实例重复请求优先走本地缓存，池只在"本地没有"时出手（`num_computed_tokens >= token_len` 闸门，源码 `pool_scheduler.py:824`）。

---

## 7. 常见疑问 FAQ

**Q1：为什么必须有 proxy？**
PD 分离后没有任何一个后端能独立完成请求（P 只做 prefill，D 没有 KV 算不了第一步）。proxy 负责把一条请求按"先 P 后 D"编排、聚合 D 的流式输出转发给客户端。**KV 数据不经过 proxy**，走 P→D 设备直连。

**Q2：池的物理存储在哪？**
所有贡献内存的实例的 DRAM 段之和（P 贡献 8GB + D 贡献 8GB = 16GB 池）。数据具体放哪由 master 分配。**注意：数据段随贡献实例的进程生死**——实例重启后它写入的数据不可达（账本还在），这是 colocated 形态的边界；跨重启复用需要独立存储进程。

**Q3：P/D 需要单独启动 mooncake 的 worker 吗？**
不需要。mooncake 的 Store client 和 TransferEngine 都**寄生在 vLLM 进程内**，随 `vllm serve` 自动初始化。唯一手动启动的 mooncake 进程是 master。

**Q4：为什么我的请求明明有池却不命中？**
排查顺序：① 前缀 ≥640 token 了吗（hash block 门槛）；② 是不是同一实例重复请求（本地缓存优先，闸门会跳过池查询）；③ 该前缀真的写入池了吗（master_key_count 做差）；④ 写入它的实例还活着吗（数据段随实例生死）。

**Q5：怎么判断通道配置对不对？**
看启动日志 `grep "Set LocalCommRes"`——正确时应看到完整 JSON（含 `comm_id` 和 `net_instance_id`）；只有 `{"version":"1.3"}` 就是坑 #1 复现。运行期症状是 EID 前缀 `3f0300`（错）vs `7f0500`（官方端点，对）。

---

## 8. 日常操作速查

```bash
# 恢复全套（约 5 分钟，顺序：master → P → D → proxy）
docker exec -d mc-p1 bash -c "nohup mooncake_master --port 50088 ... > master.log 2>&1 &"
docker exec -d mc-p1 bash -c "nohup run_p1_mc.sh > vllm_p1.log 2>&1 &"
docker exec -d mc-d  bash -c "nohup run_d_mc.sh  > vllm_d.log  2>&1 &"
docker exec -d mc-p1 bash -c "cd .../disaggregated_prefill_v1 && nohup python3 load_balance_proxy_server_example.py ... &"
# 逐个 curl health 验收

# 收工释放（顺序：先进程后验证）
docker exec mc-p1 bash -c "pkill -f 'vllm serve'; pkill -f load_balance_proxy; pkill -f mooncake_master"
docker exec mc-d  bash -c "pkill -f 'vllm serve'"
# 残留端口用 ss -ltnp 找 PID 定点 kill；最后 npu-smi 确认显存归零

# 池状态随手查
curl -s http://127.0.0.1:9003/metrics | grep -E "master_key_count|master_allocated_bytes|active_clients"
```

---

## 9. 参考索引

- AscendStore 官方文档：vllm-ascend 仓库 `docs/source/user_guide/feature_guide/kv_cache_pool_ascend_store.md`（Scenario 1: Mooncake）
- PD proxy 示例：`examples/disaggregated_prefill_v1/`（含 load_balance_proxy_server_example.py 和 mooncake_connector_deployment_guide.md——后者是老版本字段，参读需过滤）
- 本机源码：容器内 `/vllm-workspace/vllm-ascend/vllm_ascend/distributed/kv_transfer/`
  - `kv_pool/ascend_store/pool_scheduler.py`（调度决策：lookup 闸门/can_put）
  - `kv_p2p/mooncake_connector.py`（PD 直传）
  - `vllm_ascend/utils.py:717`（ascend_local_comm_res_path 加载逻辑）
- 完整实验档案：服务器 `/home/x00946662/mooncake-pd-mc1127/实验记录.md`（12 个 Step 全过程）
