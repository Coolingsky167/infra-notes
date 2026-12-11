# Mooncake PD 分离 + 池化验证记录

> 日期：2026-11-27 起 | 环境：A5 服务器（8×Ascend 950DT） | 实验人：x00946662
> 方案依据：Mooncake-PD-实验方案.md（用户草案）+ 前日 KVPool/memcache 验证记录
> 范围：卡 4=P1、卡 5=D + mooncake 池。P2 跨实例读取等后续轮次。
> 纪律：只读操作直接执行；写操作每步确认；复杂命令 base64 传输；资源结束全释放。

---

## 资源审批总表

| 资源 | 分配 |
|---|---|
| NPU | 卡 4 = P1（容器内 0），卡 5 = D（容器内 1） |
| 容器 | `mooncake-pd-mc1127`（挂 davinci4/5，nightly-main-a5 镜像 digest `sha256:53e29708fd73...`，2026-11-18 构建） |
| 端口 | Master 50088（metrics 50089）；P1 API 18100 / KV 31000；D API 18200 / KV 33000；Proxy 18080 |
| 目录 | `/home/x00946662/mooncake-pd-mc1127/`（配置/日志/证据/压测数据） |
| 模型 | `/home/weight/Qwen3.5-2B`（只读，与前日对照） |

---

## Step 1：环境预检 + 建实验目录 ✅

**日期**：2026-11-27 23:50-23:59（服务器时间）

**目的**：执行前锁定全部资源前提（卡、端口、镜像版本、工具存在性），失败早暴露；建立专属实验目录。

**执行命令**（宿主机，经 SSH base64 通道）：

```bash
# 卡 4/5 复查
npu-smi info | sed -n "/^| 4 /,/^+==/p" | head -3
npu-smi info | sed -n "/^| 5 /,/^+==/p" | head -3
# 端口预查（目标端口 + KV 派生段）
ss -ltn | grep -E ":(50088|50089|18100|18200|18080|310[0-9][0-9]|330[0-9][0-9]) "
# 镜像 digest 归档
docker image inspect quay.io/ascend/vllm-ascend:nightly-main-a5 --format "{{.Id}} | {{.Created}}"
# 源码树 git 状态
git -C /vllm-workspace/vllm-ascend log --oneline -1; git status --short
# mooncake_master 与 proxy 脚本（一次性容器验证，纯镜像内容）
docker run --rm --entrypoint bash <镜像> -c "which mooncake_master && mooncake_master --help 2>&1 | head -25"
docker run --rm --entrypoint bash <镜像> -c "ls -la /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/"
# 建目录
mkdir -p /home/x00946662/mooncake-pd-mc1127
```

**关键返回**：

```
卡 4: OK, 4837/98304 MB（驱动基线，无进程）——空闲
卡 5: OK, 4828/98304 MB——空闲
ss 预查：目标端口与 KV 段均空闲
镜像 digest: sha256:53e29708fd7308bb8c9d1ac40ecd1c98b938117863f2c4ef6d57c02883fc55ca | 2026-11-18T16:55:16Z
源码树：镜像内为解包源码，非 git 管理，版本由镜像 digest 锁定
mooncake_master: /usr/local/python3.12.13/bin/mooncake_master 存在
  关键参数实测：--default_kv_lease_ttl 默认 "10000"(10s)、--client_ttl 默认 10（文档建议提到 120）、
  --eviction_high_watermark_ratio / --eviction_ratio / --allow_evict_soft_pinned_objects(默认true)
proxy: examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py 存在
  （同目录另有 launch_single_node_pd.py 单机一键脚本、mooncake_connector_deployment_guide.md 部署指南）
目录：/home/x00946662/mooncake-pd-mc1127/ 已创建
```

**结果与结论**：✅ 通过。全部资源前提就绪；两个附加发现：① 镜像自带 mooncake 部署指南（Step 3 前先读）；② master 的 `client_ttl` 默认仅 10 秒，正式启动时按文档提到 120，避免初始化期心跳丢失导致 segment 被卸载。

**踩坑与备注**：mooncake_master --help 输出混杂 glog 框架参数（log_dir 等），业务参数需 grep 过滤提取。

---
## Step 2：起容器 + 双卡自检 + 物理卡映射核实 ✅

**日期**：2026-11-28 00:0x（服务器时间）

**目的**：创建专属实验容器（计划绑定宿主卡 4/5），验证容器底座、计算链路、mooncake 依赖，并**核实容器内逻辑设备编号与宿主物理卡的对应关系**。

**执行命令**（宿主机，经 SSH base64 通道）：

```bash
# 起容器
docker run -u root -it -d --name mooncake-pd-mc1127 \
  --net=host --privileged=true \
  --device /dev/davinci4 --device /dev/davinci5 \
  -v /usr/bin/urma_admin:/usr/bin/urma_admin \
  -v /etc/hccl_rootinfo.json:/etc/hccl_rootinfo.json \
  -v /etc/hccn.conf:/etc/hccn.conf \
  -v /usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /var/log/npu/:/usr/slog \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /home:/home \
  -w /home/x00946662/mooncake-pd-mc1127 \
  quay.io/ascend/vllm-ascend:nightly-main-a5 bash

# 双卡计算自检
for dev in 0 1; do
  docker exec -e ASCEND_RT_VISIBLE_DEVICES=$dev mooncake-pd-mc1127 <python> -c "
    import torch, torch_npu
    print(torch_npu.npu.is_available())
    x = torch.ones(1024,1024, device='npu'); y = x@x; print(y[0,0].item())"
done

# 物理卡映射核实（决定性实验）：起持显存进程，看宿主机 npu-smi 进程归属
docker exec -d -e ASCEND_RT_VISIBLE_DEVICES=0 <容器> <python> -c "
    import torch, torch_npu, time
    x = torch.ones(1024, 1024, device='npu'); time.sleep(120)"
docker exec -d -e ASCEND_RT_VISIBLE_DEVICES=1 <容器> <python> -c "...同上..."
sleep 15; npu-smi info   # 查看进程挂在哪些物理卡
```

**关键返回**：

```
容器 mooncake-pd-mc1127 Up（ID dd1d3aad5e8a）
逻辑 0：npu available: True, matmul OK (1024.0)；逻辑 1：同左
mooncake-transfer-engine-npu 0.3.14 import OK
映射实验：ASCEND_RT_VISIBLE_DEVICES=0 的进程 → 宿主物理卡 0（PID 1543110）
         ASCEND_RT_VISIBLE_DEVICES=1 的进程 → 宿主物理卡 1（PID 1543177）
```

**结果与结论**：✅ 通过（底座+计算+依赖就绪）。**关键修正：容器内逻辑编号 0/1 对应宿主物理卡 0/1，而非 --device 指定的 4/5。**

**踩坑与备注（重要）**：

1. 容器启用 `--privileged`，可见全机 8 张 NPU 设备节点（`ls /dev/davinci*` 全列）。`--device /dev/davinci4/5` 在此模式下**不能收窄设备范围**。
2. `--device` 不重编号。实测本运行时按**宿主物理编号**枚举设备：容器内设置 `ASCEND_RT_VISIBLE_DEVICES=0/1` 选中的就是物理卡 0/1。**因此 P1/D 必须直接设置 `ASCEND_RT_VISIBLE_DEVICES=4`（P1）与 `=5`（D）**，按物理卡号写，而非 0/1。
3. `ASCEND_RT_VISIBLE_DEVICES` 是**进程级**选择：容器内不同进程可用不同值并行访问不同卡（这也是 P/D 同容器部署的基础）。
4. 卡归属的验证方法沉淀：**起持显存进程 + 宿主机 `npu-smi` 看进程归属**——矩阵乘成功只证明"能算"，不证明"算在目标卡上"。后续 P1/D 启动后要用同样方法复核（P1 起后查 npu-smi 应见卡 4 有 VLLM worker）。
5. 昨天单卡容器只见 1 张卡的原因待查（需对比两次容器的 Privileged/Devices/运行时配置）；不影响本轮结论——本轮以实测映射为准。
6. 测试进程已清理（全机无 python 进程，显存归零）。

---
## Step 0 + Step 3：旧容器处置 + 两容器拓扑重建 ✅

**日期**：2026-11-28 00:1x（服务器时间）

**目的**：按方案修正版（两容器拓扑）重建部署骨架——Master+Proxy 与 P1 同容器（mc-p1），D 独立容器（mc-d）；旧单容器 mooncake-pd-mc1127 的验证结论已入档，不再复用。

**执行命令**（宿主机）：

```bash
# Step 0 处置旧容器
docker stop mooncake-pd-mc1127 && docker rm mooncake-pd-mc1127

# Step 3 建子目录
mkdir -p /home/x00946662/mooncake-pd-mc1127/{p1,d,bench}

# 起两容器（挂载清单与已批准版本一致）
docker run -u root -it -d --name mc-p1 --net=host --privileged=true \
  --device /dev/davinci4 \
  （urma_admin/hccl_rootinfo/hccn.conf/npu-smi/dcmi/slog/driver/home）\
  -w /home/x00946662/mooncake-pd-mc1127/p1 \
  quay.io/ascend/vllm-ascend:nightly-main-a5 bash

docker run -u root -it -d --name mc-d --net=host --privileged=true \
  --device /dev/davinci5 \
  （同上挂载）\
  -w /home/x00946662/mooncake-pd-mc1127/d \
  quay.io/ascend/vllm-ascend:nightly-main-a5 bash

# 快速自检（各容器按物理卡号验证计算）
docker exec -e ASCEND_RT_VISIBLE_DEVICES=4 mc-p1 <python> -c "matmul..."
docker exec -e ASCEND_RT_VISIBLE_DEVICES=5 mc-d   <python> -c "matmul..."
```

**关键返回**：

```
旧容器残留: 0（已删）
目录: bench/ d/ p1/ 实验记录.md
mc-d: Up 7 seconds；mc-p1: Up 8 seconds
mc-p1 dev4: 1024.0（卡 4 计算成功）
mc-d  dev5: 1024.0（卡 5 计算成功）
```

**结果与结论**：✅ 通过。两容器拓扑就绪：mc-p1（宿主卡 4，将载 master+proxy+P1）、mc-d（宿主卡 5，将载 D）。每容器按 **物理卡号**（4/5）设置 ASCEND_RT_VISIBLE_DEVICES 并已验证计算。

**踩坑与备注**：
1. docker ps --format 经 SSH 直传时引号被剥（"accepts no arguments"）——老坑重现，容器本身创建成功，只影响列表命令；格式化输出一律走 base64 通道。
2. 旧容器mooncake-pd-mc1127 的完整自检结论（双卡矩阵乘、mooncake 依赖、物理映射实测）保留在 Step 2 记录中，作为环境证据链的一部分。

---
## Step 4：读部署指南 + 写 mooncake.json（Master 启动推迟）✅

**日期**：2026-11-28 00:2x（服务器时间）

**目的**：按镜像内官方部署指南校准配置；为池化阶段（C）准备 mooncake.json。

**执行命令**（mc-p1 容器内，经 base64 通道）：

```bash
# 4.1 读指南
cat /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/mooncake_connector_deployment_guide.md

# 4.2 写配置（heredoc 落盘 + JSON 语法校验）
cat > /home/x00946662/mooncake-pd-mc1127/p1/mooncake.json <<EOF
{...9 行配置...}
EOF
python3 -c "import json; json.load(open('...')); print('JSON 语法校验: OK')"
```

**关键返回**：

```
指南全文已读（run_prefill.sh / run_decode.sh / proxy 启动 / curl 示例）
mooncake.json 9 行落盘，JSON 语法校验: OK
```

**结果与结论**：✅ 通过。但**计划修正**（读指南后）：

1. **mooncake_master 推迟到阶段 C（Step 8）启动**——指南的纯 PD 流程（阶段 B）完全不涉及 master：PD 直传靠 TransferEngine 的 P2PHANDSHAKE 握手，master 只在池化（AscendStoreConnector backend=mooncake）时才需要。原 Step 4.3-4.6（起 master/验端口）顺延。
2. **kv-transfer-config 按指南补齐字段**：`kv_buffer_device: "npu"`、`kv_parallel_size: 1`、`kv_rank`（P=0 / D=1）——原草案缺失，按指南补上。
3. 端口沿用本实验分配（18100/18200/18080），指南的 8100/8200/proxy 8000 仅为示例（8000 本机被占）。
4. 指南的 HCCL_IF_IP/GLOO 网卡变量为多机场景准备，同机 127.0.0.1 省略；A5 环境变量两件套保留。
5. DP=1 场景不需要 --data-parallel-address/--data-parallel-rpc-port（指南示例是 DP=2）。

**踩坑与备注**：指南标注的适配版本是 vllm v0.10.1/vllm-ascend v0.10.1rc1（历史版本），本镜像 vllm 0.33.0/vllm-ascend dev3673——字段语义以源码实测为准，若 P1 启动时报参数错误，回查 kv_p2p/mooncake_connector.py 的当前字段定义。

---
## Step 4b + 4c：Master 启动 + D 侧配置就位 ✅

**日期**：2026-11-28 00:3x（服务器时间）

**目的**：按用户要求的顺序——mooncake 基础设施（master + 双侧配置）先就位，再起 vLLM。

**执行命令**（容器内，经 base64 通道）：

```bash
# 4b: mc-p1 内启动 master
nohup mooncake_master --port 50088 \
  --eviction_high_watermark_ratio 0.9 --eviction_ratio 0.1 \
  --default_kv_lease_ttl 11000 --enable_offload=false --client_ttl=120 \
  > /home/x00946662/mooncake-pd-mc1127/p1/master.log 2>&1 &

# 4c: mc-d 内写同一份 mooncake.json（heredoc + JSON 校验）
#     + D 侧 -> master 连通性预检（python socket）
```

**关键返回**：

```
master PID: 222（mc-p1 容器内）
port 50088: LISTENING OK
metrics 端口实为 9003（非 50089！日志明示 metrics_port=9003）
  port 9003: LISTENING OK；/metrics 返回 Prometheus 指标（rss 42MB 等）
日志版本行：Mooncake master version: 0.3.14 (git: e1ea5d31)
  生命周期：Restore lifecycle -> Ready -> Serving ✅
  当前空池：Mem Storage: 0 B / 0 B | Keys: 0 | Clients: 0
mc-d -> master 50088 连通: OK（host 网络同栈）
d/mooncake.json 落盘 + JSON 校验 OK
```

**结果与结论**：✅ 通过。master 已就位并进入 Serving 状态（空池：0 clients/0 keys，等 P/D 注册）；D 侧配置与连通性均验证。

**踩坑与备注**：

1. **metrics 端口是 9003，不是 50089**——50089 是文档/SIT 用例里的另一个约定值，本版本二进制默认 `metrics_port=9003`（且 9003 同时是 admin server 端口）。若要改用 50089 需显式传 `--metrics_port`（当前保持默认 9003，不影响实验）。
2. master 启动日志一行包含全量配置 dump（版本/租约/逐出水位/线程数等），是归档配置的最好证据，已完整留存 master.log。
3. 9003 端口需注意与后续组件的端口分配复查（admin+metrics 复用）。
4. `--port` 参数已被标记 deprecated（建议 `--rpc_port`），当前版本仍兼容，保持不动，记录在案。

---
## Step 5：P1 启动（阶段 B：纯 PD producer）✅

**日期**：2026-11-28 00:4x-00:5x（服务器时间）

**目的**：启动 Prefill 实例（卡 4，仅 MooncakeConnectorV1 直传模式），验证 PD 链路的 producer 侧就位。

**执行命令**（mc-p1 容器，经 base64 通道）：

```bash
# 脚本落盘（base64 直灌，零转义损耗）
# /home/x00946662/mooncake-pd-mc1127/p1/run_p1.sh
#!/usr/bin/env bash
set -eo pipefail
export ASCEND_RT_VISIBLE_DEVICES=4
export PYTHONHASHSEED=0
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
export MOONCAKE_CONFIG_PATH=/home/x00946662/mooncake-pd-mc1127/p1/mooncake.json
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
exec vllm serve /home/weight/Qwen3.5-2B \
  --host 0.0.0.0 --port 18100 --served-model-name qwen35-2b-pd \
  --trust-remote-code --tensor-parallel-size 1 \
  --max-model-len 8192 --max-num-seqs 8 --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.8 --enforce-eager \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV1","kv_buffer_device":"npu","kv_role":"kv_producer","kv_port":"31000","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":1},"decode":{"dp_size":1,"tp_size":1}}}'

# 启动
nohup run_p1.sh > p1/vllm_p1.log 2>&1 &
# 轮询 health + connector 日志 + npu-smi 卡 4 归属
```

**关键返回**：

```
health(18100): 200（约 70 秒）
Creating v1 connector with name: MooncakeConnector (EngineCore pid=1191)
Transfer Engine RPC using P2P handshake, listening on 195.121.27.11:16938
set_xfer_handshake_metadata: worker_count=1, handshake_port: 31000
卡 4 归属：PID 895(vllm 302MB) + PID 1191(EngineCore 73310MB) 均挂物理卡 4 ✅
```

**结果与结论**：✅ 通过。P1 producer 就位，TransferEngine 在 31000 广播握手元数据等待 D 配对。

**踩坑与备注**：

1. **首次启动失败：`kv_parallel_size`/`kv_rank` 是废弃字段**——vllm 0.33.0 的 KVTransferConfig 不认识（`Unexpected keyword argument`）。镜像内部署指南（v0.10.1 时代）的示例字段过时。修正：删除这两字段。**经验：指南字段必须过当前版本 pydantic 模型校验，报 unexpected_keyword 就是废弃。**
2. 轮询脚本曾误报"进程退出"（`grep [v]llm serve` 在 docker exec -i 管道场景失灵）+ 日志 0 字节（stdout 缓冲未 flush）——两个假象叠加。修正：轮询只信 health 端点，进程判断用 `docker exec` 内独立 ps。
3. **期间服务器局势变化**：卡 0-3 被 GLM-5.3-Flash TP=4 服务（PID 1619363，端口 8002，worker 每卡 87.9GB）占用；卡 4/5 保持空闲，实验未受影响。共享机器卡况 30 分钟三变，Step 6 启动 D 前需复查卡 5。
4. P2P 握手监听地址显示 195.121.27.11:16938（宿主业务 IP，host 网络）——TransferEngine RPC 实际监听 16938，握手端口 31000 与 KV base 独立，后续端口规划注意 16938 也被占用。

---
## Step 6：D 启动（阶段 B：纯 PD consumer）✅

**日期**：2026-11-28 00:55-00:57（服务器时间）

**目的**：启动 Decode 实例（卡 5），与 P1 组成 1P+1D 最小 PD 链路（纯 MooncakeConnectorV1 直传，无池化）。

**执行命令**（mc-d 容器，经 base64 通道）：

```bash
# 1. 启动前复查卡 5（无进程，可启动）
# 2. 以 P1 脚本为底用 python 参数替换生成 d/run_d.sh（5 处替换：
#    VISIBLE_DEVICES=5 / port 18200 / kv_role=kv_consumer / kv_port=33000 / d/mooncake.json）
# 3. 启动
nohup run_d.sh > d/vllm_d.log 2>&1 &
# 轮询 health 18200 + connector 日志 + 卡 5 归属
```

**关键返回**：

```
health(18200): 200
D: Creating v1 connector with name: MooncakeConnector (EngineCore pid=566)
   Transfer Engine RPC using P2P handshake, listening on 195.121.27.11:16818
   set_xfer_handshake_metadata: handshake_port: 33000（D 的握手通道）
   EC/KV consumer: accepting pre-computed-embedding inputs（consumer 角色语义生效）
卡 5 归属：PID 1748410(vllm) + PID 1751212(EngineCore 73310MB) 均挂物理卡 5 ✅
```

**结果与结论**：✅ 通过。1P+1D 双实例全部就位：
- P1（卡 4，18100，producer，握手 31000）health 200
- D（卡 5，18200，consumer，握手 33000）health 200
- 双方 TransferEngine 均以 P2P 握手模式监听（P1 RPC 16938 / D RPC 16818）
- D 侧日志出现 consumer 角色专属行为（接受 pre-computed embedding 输入）——角色分工正确的旁证

**踩坑与备注**：

1. D 与 P1 的 kv-transfer-config 仅 4 处差异（role/port/目录），参数替换生成法零失误——P1 踩过的废弃字段坑自动免疫。
2. 双实例握手端口（31000/33000）与 RPC 监听端口（16938/16818）均已按计划分离，无冲突。
3. **注意**：两实例此刻各自独立监听握手，尚未发生实际配对数据流（P1 日志暂无 peer 连接记录）——配对发生在首个请求的 KV 传输时（proxy 编排触发），属预期行为，留待 Step 7 验收。

---
## Step 7（第一次）：Proxy 启动 ✅ + 首次 PD 请求 ❌（数据面通道建立失败）

**日期**：2026-11-28 01:0x-01:4x（服务器时间）

**目的**：启动 proxy 完成三件套，经 18080 发首次 PD 请求，验收阶段 B（PD 链路闭环）。

**执行命令**（mc-p1 容器）：

```bash
# proxy 启动（参数以 --help 实测为准）
cd /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1
nohup python3 load_balance_proxy_server_example.py \
  --host 127.0.0.1 --port 18080 \
  --prefiller-hosts 127.0.0.1 --prefiller-ports 18100 \
  --decoder-hosts 127.0.0.1 --decoder-ports 18200 > p1/proxy.log 2>&1 &

# 首次 PD 请求
curl -s http://127.0.0.1:18080/v1/completions -d '{...qwen35-2b-pd, 64 token...}'
```

**关键返回**：

```
proxy healthcheck: {"status":"ok","prefill_instances":1,"decode_instances":1}
首次请求：107 秒后 500 Internal Server Error
重试（调大 MC_TRANSFER_TIMEOUT=180 后）：198 秒仍失败
干净重启 D 后重试：仍失败（同错误）
```

**失败证据链（D 侧日志，按时间序）**：

```
1. Wait channel connected timed out, handle:..., status:1, timeout:33064 ms   ← 首次底层错误
2. [Channel] Create failed, local=[protocol=ub_ctp, addr=EID[...df12ab02], devPhyId=5],
   remote=[protocol=ub_ctp, addr=EID[...df128b02], devPhyId=4]
3. ExchangeEndpointAndCreateChannel fail. peer:195.121.27.11:20488
4. HixlCSClientConnect failed, timeout:33064 ms
5. batchTransferSync: transfer FAILED ... (batch of 48 requests, 21110784 bytes)
6. Mooncake transfer failed, ret=-1（汇总结果）
```

**P 侧证据**：POST 200（prefill 完成）、`Delaying free of 4 blocks`（P 保留 KV 等远端拉取——**MooncakeConnectorV1 是 D 拉取模式，P 无发送记录属正常行为**）。

**握手层验证（我方主动探测，证明元数据链路正常）**：

```
用 msgspec 协议（GET_META_MSG）连 31000 成功拉到 P1 完整元数据：
engine_id=6f0eaa0a...（当前 P1 实例）、te_rpc_port=16283、
kv_caches_base_addr（KV 基址表）、block_size=640、num_blocks=9122、mamba 组布局
→ 控制面（zmq 握手）完全正常，问题仅在数据面
```

**根因判定**：

```
两容器均告警：uvb_poll_window_thread not found. If running in Docker,
start the container with '--pid=host'.
→ ub_ctp 协议的通道建立依赖内核 UVB poll 线程（跨 PID 命名空间可见），
  容器默认 PID 隔离导致 EID 交换失败 → 数据面通道建不起来 → 30 秒超时。
与实例重启顺序无关（三次重试均失败）；与超时预算无关（调 180 秒仍失败）。
```

**结果与结论**：❌ 阶段 B 未通过。已验证：proxy 注册、请求编排、P prefill、元数据交接（D 拿到 remote_request_id）、握手协议（元数据可拉取）。未通过：KV 数据面传输（ub_ctp 通道建立失败）。

**踩坑与备注**：

1. P 侧 `finish req not in reqs to process` 警告与 419 行 ValidationError 是我方 zmq 探测发的非标准帧导致（无害），与故障无关。
2. adxl 引擎端口会随实例重启漂移（旧 P1 20488 复用、新 D 20555）——排查时注意端口-实例对应关系，以进程 PID 为准。
3. **修复方案（待批）**：两容器加 `--pid=host` 重建（挂载/配置不变，master→P1→D→proxy 按序重启）。
4. 排查方法论沉淀（来自用户）：分层列表格（能确认/尚需确认）、首次底层错误优先（ret=-1 只是汇总）、区分控制面/数据面、P 侧无发送记录在 D 拉取模式下属正常。

---
## Step 7（第二次+根因修复）：PD 链路全通 ✅【阶段 B 验收通过】

**日期**：2026-11-28 02:0x-02:1x（服务器时间）

**目的**：修复 KV 数据面通道建立失败，完成阶段 B（PD 分离闭环）验收。

**排查过程（三次单变量证伪 + 用户源码分析命中根因）**：

| 轮次 | 假设 | 动作 | 结果 |
|---|---|---|---|
| 1 | 超时预算不足 | MC_TRANSFER_TIMEOUT 30→180，重试 | ❌ 仍失败（198s 后 500） |
| 2 | uvb 内核线程不可见 | 两容器加 `--pid=host` 重建（警告消失） | ❌ 仍失败（必要非充分） |
| 3 | HIXL 端点配置缺失 | docker cp /etc/hixlep 进两容器重启 | ❌ 仍失败——**但发现 EID 未变化，证明文件在但没被加载** |
| 4 | **用户源码分析：cp 无用，需 `ascend_local_comm_res_path` 字段** | 两脚本 kv_connector_extra_config 注入 `"ascend_local_comm_res_path":"/etc/hixlep"`，重启双实例 | ✅ **成功** |

**根因（源码级）**：`vllm_ascend/utils.py:717` 的 `setup_ascend_local_comm_res()`——
`ascend_local_comm_res_path` 未设置时**直接 return**，ASCEND_LOCAL_COMM_RES 保持裸
`{"version":"1.3"}`（无端点信息），TransferEngine 生成不了正确的 UB EID → ub_ctp 通道建立超时。
设置该字段后按物理卡号加载 `/etc/hixlep/ub_endpoint_npu_<id>.json` 并写入完整端点。

**执行命令**（容器内/宿主机，经 base64 通道）：

```bash
# 1. python 参数替换注入两脚本
"kv_connector_extra_config":{"ascend_local_comm_res_path":"/etc/hixlep","prefill":...}
# 2. 重启 P1 → 验证日志 → 重启 D → 验证日志 → 重发 PD 请求
```

**关键返回**：

```
P1 LocalCommRes: {...,"comm_id":"...df129b04",...}   ← 卡 4 官方端点加载 ✅
D  LocalCommRes: {...,"comm_id":"...df12bb05",...}   ← 卡 5 官方端点加载 ✅

PD 请求：17.31 秒成功（此前 198 秒失败）
text: "Kubernetes (K8s) is built on a set of core design principles..."（64 token 完整生成）
finish: length | usage: prompt_tokens=49, completion_tokens=64
D 侧 ERROR 计数: 0

KV 传输正面证据：
(EngineCore pid=2073775) KV cache transfer for request cmpl-92fd2009... took 231.55 ms.
  local_ip 195.121.27.11 local_device_id 0 remote_session_id 195.121.27.11:15192
P 侧: Delaying free of 4 blocks for request cmpl-92fd2009...（KV 被 D 成功拉走）
两卡 npu-smi: 卡4=EngineCore(73.4GB) + 卡5=EngineCore(73.4GB) 双双就位
```

**结果与结论**：✅✅ **阶段 B（PD 分离 1P+1D 纯直传）验收通过**：
- 完整生成结果 ✅（语义正常的 64 token 输出）
- KV 传输成功 ✅（D 拉取 231.55ms，remote_session 连通）
- D 使用接收 KV 完成 decode ✅（completion_tokens=64）
- 输出正确性 ✅（与单机模式同 prompt 语义一致）
- 零错误 ✅（D 侧 0 ERROR）

**踩坑与备注（本 Step 沉淀的核心经验）**：

1. **`ascend_local_comm_res_path` 是 950DT PD 传输的隐藏必填项**——不设置时静默降级（无报错、无警告，只是通道建不起来 30 秒超时）。官方指南（镜像内 deployment_guide）未提此字段，kv_cache_pool 文档的 A5 通信段也没写。**线索链条：P/D 的 EID 前缀（3f0300）vs 宿主机官方端点前缀（7f0500）不一致 + wkp-nightly 恰好挂载 /etc/hixlep + 用户读源码找到加载开关**。
2. `--pid=host` 疑似同样是必要配置（uvb 警告消失），但单独不足以解决问题——最终配置 = pid=host + hixlep 文件 + ascend_local_comm_res_path 字段三合一。
3. hixlep 目录本身的挂载方式（cp vs -v）不影响加载（进程只读文件内容），但规范形态应使用挂载；将来 MultiConnector 时该字段放最外层 kv_connector_extra_config。
4. 宿主 UB 拓扑查询 `urma_admin show topo` 失败（netlink ret:-1）+ 无 /lib/route.conf——宿主 UB 环境仍有待核实项，未阻塞本实验，记录在案。
5. 性能观察：17.31 秒含首次通道建立/编译预热；KV 实际搬运仅 231.55ms。后续请求与性能矩阵留待阶段 C/F。
6. 感谢用户的源码级排查（utils.py:717 加载逻辑 + 配置缺口定位）——这是本次突破的关键。

---
## 收工记录（2026-11-28 02:1x）

**资源释放**：

```
✅ P1 / D / proxy / master 全部进程停止
✅ 卡 4 / 卡 5 显存释放（无进程，驱动基线）
✅ 实验端口全部释放（50088/9003/18100/18200/18080/31000/33000）
✅ 容器 mc-p1 / mc-d 保留（空容器，明日免重建——配置/脚本/日志全在 /home 挂载）
```

**收工备注**：
1. mooncake_master 由 docker exec nohup 方式拉起时，容器内 pkill 模式串可能匹配不到——需用 ss -ltnp 找 PID 定点 kill（本次 1931958）。
2. 明日重启路径：进 mc-p1 起 master → 起 P1 → 进 mc-d 起 D → 起 proxy（四条现成命令，脚本零改动），约 5 分钟恢复全套。

**明日计划（未执行）**：
- Step 8（阶段 C）：P1/D 切 MultiConnector，验证 mooncake 池写入（master Keys/Clients 增长）
- 稳态延迟测试（排除首请求 17.3s 预热开销）
- 之后按方案：池读取（清本地缓存法）→ 正确性对照 → 性能矩阵

---
## 恢复记录（2026-11-28 上午）：换卡恢复 + 阶段 B 复验通过 ✅

**背景**：昨夜卡 4-7 被他人 GLM 服务（TP=4，512K 长上下文，端口 8000）占用；卡 0-3 空闲。P/D 换卡至 0/1。

**执行序列**（修正版恢复路径，含 mooncake_master 完整命令——用户指出收工记录遗漏）：

```
0. 卡状态复查（0/1 空 ✅，4-7 被占不回原卡）
1. 两脚本卡号切换：p1: VISIBLE_DEVICES 4→0；d: 5→1（sed）
2. mc-p1 起 mooncake_master：
   mooncake_master --port 50088 --eviction_high_watermark_ratio 0.9
   --eviction_ratio 0.1 --default_kv_lease_ttl 11000
   --enable_offload=false --client_ttl=120
   → Serving ✅（50088/9003）
3. mc-p1 起 P1 → health 200（90 秒）
   LocalCommRes: comm_id=df121b00（=宿主机 ub_endpoint_npu_0.json 官方端点）✅
   卡 0 归属：vllm(302MB)+EngineCore(73.3GB) ✅
4. mc-d 起 D → health 200（80 秒）
   LocalCommRes: comm_id=df123b01（=ub_endpoint_npu_1.json）✅
   卡 1 归属：EngineCore(73.3GB) ✅
5. mc-p1 起 proxy → healthcheck 200（双后端注册）
6. 验收 PD 请求：
```

**关键返回**：

```
耗时: 2.17 秒（昨天首次 17.31 秒——通道/编译预热开销已消除后的真实稳态量级）
✅ 完整 64 token 生成，语义正常
KV cache transfer took 227.94 ms（D 拉取成功，remote_session 16950 连通）
D 侧 0 ERROR
```

**结果与结论**：✅ 换卡恢复完成，阶段 B 状态全量回归。hixlep 端点文件按物理卡号自动匹配的机制
得到二次验证（卡 0/1 各自加载了正确端点）。

**踩坑与备注**：

1. 恢复路径勘误（用户指出）：原收工记录"起 master"表述含糊，已修正为 mooncake_master 完整命令。
2. 执行通道教训：宿主机命令（docker ps/npu-smi）与容器内命令不能混在同一段 base64 脚本里
   （容器内无 docker 二进制）——分层执行：容器内操作走 docker exec -i，宿主机操作直连。
3. 稳态延迟参考：PD 单请求 2.17 秒 / KV 拉取 227.94ms（含网络往返），首请求预热开销约 15 秒。

**当前部署全景（2026-11-28 09:32）**：

```
mc-p1（卡 0）：master(50088) + P1(18100) + proxy(18080)  ✅
mc-d（卡 1）：D(18200)                                     ✅
端到端：PD 分离链路全通（阶段 B 验收维持）
```

---
## Step 8：MultiConnector 切换（阶段 C 前半）—— PD 直传 ✅ 池写入 ❌

**日期**：2026-11-28 09:44-09:55（服务器时间）

**目的**：P1/D 从单 MooncakeConnectorV1 切换 MultiConnector（PD 直传 + AscendStoreConnector 池化双通道），验证池写入（阶段 C）。

**执行**：
1. 写 run_p1_mc.sh / run_d_mc.sh（MultiConnector JSON：顶层 MultiConnector + 子 MooncakeConnectorV1(PD直传) + 子 AscendStoreConnector(backend=mooncake, lookup 110/120)）
2. 首次启动：PD 请求 500（数据面失败复发）
3. 诊断：三引擎 LocalCommRes 全是裸 {"version":"1.3"}——**ascend_local_comm_res_path 只放子 connector 无效，setup_ascend_local_comm_res 只读顶层 extra_config（utils.py:726-729）**
4. 修复：两脚本顶层 kv_connector_extra_config 注入该字段（三处出现：顶层1+子connector2）
5. 重启双实例 → 全部引擎加载官方端点（P1: df121b00×3，D: df123b01×3）

**关键返回**：

```
✅ PD 请求成功（长前缀 1081 token）：1.10s，KV 直传 220.14ms，D 侧 0 ERROR
✅ 池注册：Clients 2→4（P1/D 各注册 2 个 store client），池容量 32GB（4×8GB）
   （2 suspected 为旧实例残留心跳，不影响）
❌ 池写入：Keys: 0 / Mem Storage: 0B；master put_start_requests_total=0
   —— 1081 token（>640 hash block 门槛）请求后仍未写池
```

**结果与结论**：阶段 C 前半完成——**PD 直传在 MultiConnector 下不回归**（220ms，与单 connector 相当）；**池写入未发生**（put 计数 0）。connector 层 AscendStore 已激活（pool_worker 初始化、KVCache coalesced 日志、store=true 引擎、segment 挂载×4），但请求完成后 KV 未落池。

**踩坑与备注**：

1. **MultiConnector 下 ascend_local_comm_res_path 必须放顶层**（子 connector 的不生效）——setup_ascend_local_comm_res 读 kv_transfer_config.kv_connector_extra_config 顶层。单 connector 时顶层=唯一层，天然正确；MultiConnector 引入嵌套后易踩。用户昨日源码分析已预判此点。
2. P1/D 各初始化 2 个 store=true 引擎（MultiConnector 的 PD 与池化通道各自引擎）+ 1 个 store=false 引擎，端口如 20030/20031/20051——端口漂移量大，排查以进程 PID 为准。
3. **池写入未触发的疑点（待 Step 9 排查）**：
   - 候选1：PD 分离模式下 put 的触发条件可能要求 consumer 侧 save_decode_cache/特定角色配置（D 侧当前 consumer_is_to_put=false——方案草案 D 关闭写池属预期，但 P1 侧也未写）
   - 候选2：写入可能绑定在请求完成/延迟路径，观察窗口太短
   - 候选3：Qwen3.5 hybrid 的写入门槛（昨天 KVPool 实验同类行为：写入需要特定调度条件）
4. master 指标是池操作的最直接证据源（put_start/end_requests_total），比 Mem Storage 行更可靠。

---
## Step 9：池写入排查与确认 ✅【阶段 C 验收通过】

**日期**：2026-11-28 10:0x（服务器时间）

**目的**：排查 Step 8 观察到的"池写入未触发"（Keys=0/put 计数=0），确认 MultiConnector 模式下池化写入是否真正工作。

**排查过程（只读源码 + 延迟观察实验）**：

1. 源码 put 触发路径分析（pool_scheduler.py）：
   - `can_put = kv_role in (kv_producer, kv_both) or consumer_is_to_put or save_decode_cache`——P1 顶层 kv_producer ✓ 权限成立
   - `force_skip_save` 仅 kv_consumer 触发——P1 不受影响
   - metadata.py 保存条件：达到 chunk boundary（granularity 640 对齐）+ block_hashes 覆盖
2. 延迟写入假设验证：发新请求 → **等 60 秒** → 复查 master 指标

**关键返回（写入证据，master metrics 端点 9003）**：

```
master_key_count = 4                      ← 4 个 KV 对象入池
master_allocated_bytes = 27,402,240       ← 27.4MB 真实分配
segment_allocated_bytes{P1:13866} = 20.9MB ← P1 segment 写入
segment_allocated_bytes{12914} = 6.5MB     ← 第二 segment 写入
master_active_clients = 2                 ← 存活 client（旧 suspected 清理后）
master_value_size 直方图：5 个对象 ≤16MB   ← 对象尺寸分布
```

**结果与结论**：✅ **池写入确认发生**——1081 token 请求的 KV 以 4 个对象（26.13MB）落池，分布在两个 segment。
Step 8 的"Keys=0"误判原因：**master 的 Admin Metrics 行（Keys: N）有上报延迟/周期**，put_start_requests_total 指标路径不覆盖
AscendStore 的写入方式；`master_key_count` / `segment_allocated_bytes` 才是可靠证据源。
另：337 token 请求未写池（<640 门槛，符合 hash block 粒度预期——与昨天 KVPool/memcache 实验一致）。

**踩坑与备注**：

1. **池写入存在明显延迟**（请求完成后几十秒才可在 master 观测到）——观察窗口必须留足；之前"请求完成立即查"导致误判。
2. master 指标体系有两套：Admin Metrics 日志行（周期性、延迟）vs /metrics 端点（实时、按对象）；后者才是验收依据。
3. PD 模式下写入方 = P1（producer 侧 prefill KV），D 侧 consumer_is_to_put=false 不写（方案设定，正确）。
4. 阶段 C 全部通过：MultiConnector 双通道（PD 直传 220ms 不回归 + 池写入 4 keys/27MB）。
5. 待阶段 D：清 P1 本地前缀缓存后重发同前缀请求，验证"本地冷+池热"的外部读取（真正的池化收益验证）。

---
## Step 10（阶段 D 第一次）：池读取验证——命中 ✅ 读取传输 ❌（跨重启读池失败）

**日期**：2026-11-28 10:0x（服务器时间）

**目的**：验证"本地冷 + 池热"的外部池读取（阶段 D 核心收益验证）。

**排查与执行**（按用户格式：【命令/目的】【返回/含义】）：

1. 【探测 /reset_prefix_cache 接口是否存在——寻找不重启清缓存的方法】
   【openapi 无缓存路由；POST/GET 试探全部 404 → 该版本无此接口，用重启法制造本地冷】

2. 【记录池基线：master_key_count/allocated —— 重启前留证】
   【key_count=4, allocated=27.4MB → 池有数据，可以做"重启后是否保留"实验】

3. 【重启 P1（vllm serve pkill + 重启）—— 本地前缀缓存天然清空】
   【health 200；池状态 key_count=4 保持不变！→ **PD 分离模式下池数据不随 P1 重启丢失**
    （与昨天 KVPool/memcache colocated 模式"link broken 清池"行为不同——mooncake master 独立进程的优势）】

4. 【重发 1081 token 同前缀请求 —— 决定性读取实验】
   【HTTP 502；P1 日志三连证据：
    - `kvpool hit tokens: 640, need to load: 640` → **lookup 命中**（本地冷时确实查了池）
    - `BatchGet failed ... TRANSFER_FAIL`（4 keys 全部）
    - 底层：`SocketHandShakePlugin: connect()195.121.27.11:16285: Connection refused`
      → **命中的 4 个 key 的数据段在旧 segment（16285=重启前 P1 实例的传输端口），P1 重启后
        旧实例已死、该端口无人监听 → 数据实际已不可达**】

**结果与结论**：阶段 D 部分验证：
- ✅ **lookup 路径完全工作**（本地冷 → 查池 → 命中 640 token）——调度层的外部池集成正确
- ✅ **池元数据跨实例存活**（master 记账不依赖 P1 进程）
- ❌ **数据本体不可跨重启复用**：KV 数据存在写入实例的 segment 里（进程内存），P1 重启 =
  旧 segment 消失 → BatchGet 连不上旧端口 → TRANSFER_FAIL
- 本质：**"master 账本持久 ≠ 数据持久"**。当前 colocated store（P1/D 内嵌贡献内存）形态下，
  跨重启读取天然失败——这不是 bug，是部署形态的边界。真正的跨重启复用需要方案 §9.4 的
  "独立存储 client"（独立进程贡献 segment，不随推理实例生死）。

**踩坑与备注**：

1. /reset_prefix_cache 接口本版本不存在（404）——制造本地冷只能重启实例，但重启又破坏数据段，
   形成"验证死锁"。破局路径：① 独立存储 client（正解，需新部署形态）；② P1 不重启、
   受控逐出本地缓存（构造大流量把目标前缀挤出 LRU——性能压测副产品，不精确但可试）；
   ③ 等待版本支持 reset 接口。
2. 502 现象链：P1 load 失败 → 请求 abort → proxy 返回 502（注意 D 侧无错——请求没到 D）。
3. master 池状态行（Keys: 4）与实际可达性脱钩——**元数据活着不代表数据活着**，
   验收"池读取"必须看到 BatchGet 成功的传输字节，不能只看命中数。

---
## Step 11（阶段 D 方案二）：P2 跨实例池读取验证——部署错乱修复 + lookup 未触发排查（进行中）

**日期**：2026-11-28 10:1x-10:2x（服务器时间）

**过程记录**（按用户格式【命令/目的】【返回/含义】）：

1. 【卡 2 复查 + 参数替换法生成 run_p2_mc.sh（卡2/18101/kv35000/lookup111）｜目的：P2 跨实例实验准备】
   【卡 2 空闲；脚本生成成功，关键差异全部正确】

2. 【启动 P2（docker exec mc-p1）｜目的：P2 上线】
   【用户中断提问"为什么只有一张卡占用"——答：P2 模型加载中（显存爬升），非故障】

3. 【P2 就绪验证（health/LocalCommRes/卡归属/master clients）｜目的：三件验收】
   【✅ health 200；✅ 卡 2 官方端点 df125b02；✅ EngineCore 73.3GB 落卡 2；
    ❗ 但发现 D(18200) 死了 + mc-d 容器里跑的是 P1(18100)！】

4. 【排查容器错乱｜目的：定位 D 死因】
   【真相：我此前重启 P1 时，在宿主机用 docker exec mc-d 启动了本应属于 mc-p1 的脚本
    （脚本在共享 /home 目录，容器名写错）→ P1/P2 实际全跑在 mc-d 容器；10:04 我 pkill
    mc-d 内 vllm 时连带杀掉了 D（日志实锤 SIGTERM）。**教训：共享目录里的脚本无容器
    归属标识，docker exec 必须核对目标容器**】

5. 【修复：停错位实例 → 卡释放确认 → P1/P2 在 mc-p1 重启、D 在 mc-d 重启｜目的：恢复正确拓扑】
   【✅ 三实例就绪（18100/18101/18200 全 200）；✅ 容器归属正确（mc-p1: 18100+18101，
    mc-d: 18200）；✅ 卡归属：0=P1、1=D、2=P2 各 EngineCore 73.3GB】

6. 【重写池（经 proxy 打 P1，1081 tok 前缀）+ 等 60 秒｜目的：池数据段换代到存活实例】
   【✅ master_key_count=3 / 20.9MB（当前 P1 实例的数据段）】

7. 【决定性实验：绕过 proxy 直打 P2:18101（P2 本地冷 + 池热 + P1 存活）｜目的：验证跨实例池读取】
   【请求成功（1.78s，1081 tok 完整生成）**但 P2 没查池**：
    - P2 日志无 "kvpool hit" 行（lookup 未发生）
    - master batch_exist_key_requests_total=28（有历史查询，但非本请求）
    - External prefix cache hit rate: 0.0%
    → 请求走了"全量 prefill"，池化读取路径未触发】

8. 【源码排查 lookup 未触发原因｜目的：找到开关】
   【关键发现（vLLM 主仓 multi_connector.py:451）：
    - MultiConnector 的 get_num_new_matched_tokens **按配置顺序遍历子 connector**
    - "The first connector that has new matched tokens will be assigned"——第一个返回
      tokens>0 的 connector 获得该请求
    - 但 lookup 是否执行取决于每个子 connector 内部条件
    - ascend 侧 pool_scheduler.py:267：**kv_consumer 且 consumer_is_to_load=False 时
      直接 return 0, False（跳过 lookup）**——P2 是 producer，理论上不受此限
    - 待查：AscendStore 子 connector 在 producer 角色下的 lookup 前置条件
    （enable_lookup 默认值/相关配置）——enable_lookup 在 vllm-ascend 源码中
    未搜到显式实现，可能在 connector 初始化或 mooncake backend 内部】

**当前状态**：2P+1D 拓扑正确运行（P1 卡0 / P2 卡2 / D 卡1），池有数据（3 keys），
P2 直打请求成功但未触发池 lookup——排查进行中。

**踩坑与备注**：
1. **容器错乱事故**（已修复）：共享目录脚本 + docker exec 目标容器写错的组合事故，
   导致 D 被 pkill 连杀。修复后全部归属正确。教训入档。
2. master_batch_exist_key=28 说明历史上存在查询（此前 P1 重启实验时的 lookup 命中
   也走此计数），该计数是 lookup 发生的可靠指标。
3. P2 直打不经 proxy 也能生成（P 实例自身具备完整推理能力，proxy 只是编排 PD 协作）。

---
## Step 11（续）：lookup 未触发的排查——服务端就绪，问题在调用侧

**日期**：2026-11-28 10:2x（服务器时间）

**排查进展**（按用户格式）：

9. 【查 P2 的 lookup IPC socket（/tmp/lookup_rpc_port_111_dp_rank0）｜目的：确认 lookup 服务端存活】
   【✅ socket 存在（110/111 两个都在，P1/P2 各自的）——**服务端线程已启动**，
    pool_worker 的 lookup 服务就绪】

10. 【手动 zmq REQ 测试 111 服务｜目的：验证服务可用】
    【协议格式不匹配（报 Frame 0 buffer 错误——msgspec 编码格式差异），手测未成，
    但 socket 存在 + 服务线程启动已确认】

11. 【源码综合分析｜目的：为什么 P2 请求没触发 lookup】
    【调用链条理清：
    - scheduler (vllm/v1/core/sched/scheduler.py:1139) 调 connector.get_num_new_matched_tokens
    - MultiConnector (base, multi_connector.py:451) 按序遍历子 connector：
      **MooncakeConnectorV1 排第一**（我们 JSON 的 connectors 数组顺序）
    - **嫌疑：MooncakeConnectorV1（PD 直传 connector）对"没有配对 D 的直连请求"
      返回了非 None 值（比如 0），且 AscendStore 子 connector 的 lookup 没轮到执行
      或提前 break**（ascend_multi_connector.py:206-220 的 preempted 分支有 break 逻辑）
    - 另一嫌疑：lookup 客户端懒创建（pool_scheduler client=None 初始，
      824 行 `if self.client is None` 才建）——若调度路径根本没走到 824 行，
      lookup 永远不会发生
    - 需要对比：**proxy 转发的请求（P2+D 配对）vs 直连请求（仅 P2）** 的
      lookup 行为差异——PD 配对状态可能影响 MultiConnector 的遍历分支】

**下一步计划**：
- 实验A：经 proxy 发请求到 P2（把 P2 注册进 proxy 的 prefiller 列表，形成 P2+D 配对）→ 看 lookup 是否触发
- 实验B：调整 connectors 数组顺序（AscendStore 放第一）对照测试
- 实验C：P2 日志 debug 级别开起来看 get_num_new_matched_tokens 的实际遍历路径

---
## Step 11（续）：受控验证——P2 跨实例池读取 ✅【阶段 D 核心验收通过】

**日期**：2026-11-28 10:3x（服务器时间）

**方法**（按用户指导的"固定前缀 + P1 写入 + P2 首读 + 指标差值"受控流程）：

1. 【生成固定请求（真实英文文本 1528 token，落盘 bench/fixed_req.json）｜目的：消除变量】
   【失败两次：随机词分词膨胀（8193 token 超 8192 上限 400），换真实英文文本后 1528 token 成功】

2. 【采集基线：master key_count=4/27.4MB；P2 queries=1081, hits=0｜目的：差值归因】

3. 【P1 写入（直打 18100，1.33s）+ 等 60 秒｜目的：池数据就绪】
   【✅ key_count 4→9，allocated 27.4→62.7MB（5 个新对象/35.3MB——1528 token 前缀的 KV）】

4. 【P2 首读（同一份 JSON 直打 18101，1.42s）｜目的：决定性验证】
   【✅ 全部四项验收达标：

| 验收项 | 证据 | 判定 |
|---|---|---|
| P2 本地冷 | prefix_cache_hits_total 保持 0.0 | ✅ |
| 外部池命中 | `kvpool hit tokens: 1280, need to load: 1280`（P2 日志） | ✅ |
| 数据搬运 | master batch_exist 36→40（+4 查询）；**batch_get_replica_list 1→2（+1，真实 get 发生）**；P2 零 ERROR | ✅ |
| 推理正确 | **P2 text == P1 text: True**（固定采样下逐字符一致） | ✅ |

**核心结论**：**mooncake 池化的跨实例读取完整验证通过**——P2（从未见过该前缀的新实例）
从池中读回了 P1 写入的 1280 token KV（命中 1280/1528 = 84% 前缀复用），prefill 仅需计算
剩余 248 token。数据搬运走 BatchGet 从 P1 的存活 segment 拉取成功（Step 10 的 Connection
refused 问题因数据段存活而不复现）。

**性能旁证**：P2 首读 1.42s vs P1 冷写 1.33s——但 P1 那次含 PD 直传 + 池写入开销；
单看 prefill 量：命中 1280 token = 少算 84% 的注意力计算。

**踩坑与备注**：

1. 随机字符串的分词膨胀严重（7 字符随机词 ≈ 3.5 token/词），8193 token 超 max-model-len；
   构造测试请求应使用真实语言文本（~1.3 token/词）。
2. 用户判断修正确认：①"无 kvpool hit 日志=lookup 未执行"确实证据不足（那次是
   prefix 未过 640 门槛的正常 miss）；②connector 顺序非问题（Mooncake 返回 (0,False)
   后 MultiConnector 继续调用 AscendStore——本实验 lookup 顺利触发证实）。
3. 验收方法论（用户提出，本次验证有效）：固定请求落盘、指标前后差值、四项验收
   （本地冷/外部命中/搬运成功/结果一致）——比单点日志可靠得多。
4. 池读取的完整闭环至此打通：写入（P1）→ 命中（P2 lookup）→ 搬运（BatchGet）
   → 使用（P2 prefill 跳过命中部分）→ 输出一致。

---
## Step 12：PD 链路流式压测（TTFT/TPOT/吞吐）✅

**日期**：2026-11-28 10:3x-10:4x（服务器时间）

**工具**：`bench/bench_pd.py`（自研流式压测，112 行，仅依赖 requests；口径与 aisbench/
benchmark.py 一致：TTFT=POST 到首个非空内容 token，TPOT=(E2E-TTFT)/(输出token-1)，
流式 SSE 解析 + stream_options.include_usage 取真实 token 数）。
ais_bench 框架副本（/home/x00946662/ais_bench + venv-aistest）缺 torch 依赖未启用，
需要时可补装。

**测试矩阵**（32 请求 × 并发 8 × 输出 64 tok，经 proxy 18080）：

| 指标 | Run1 冷·随机前缀 | Run2 热·单P共享前缀 | Run3 热·2P+1D共享前缀 |
|---|---|---|---|
| TTFT p50 | 0.384s | 0.279s | **0.254s** |
| TTFT p90 | 5.587s | 0.313s | 0.535s |
| TTFT p99 | 5.592s | 0.314s | 0.542s |
| TTFT avg | 1.584s | 0.270s | 0.272s |
| TPOT p50 | 27.9ms | 27.8ms | 27.9ms |
| E2E p99 | 7.33s | 2.06s | 2.31s |
| 吞吐 req/s | 2.3 | 3.9 | 3.9 |
| 输出 tok/s | 149 | 252 | 247 |

**核心结论**：

1. **前缀复用对 TTFT 的收益**：avg 1.584→0.270s（**5.9×**），p99 5.59→0.31s（**17.8×**）。
   冷跑的 TTFT 双峰（p50 低 p90 高）是 P1 prefill 排队（并发 8 × 1622 tok × chunked
   prefill 8192 预算）；复用后 prefill 计算被跳过，排队消失，尾延迟被抹平。
2. **吞吐 +70%**（2.3→3.9 req/s，输出 149→252 tok/s）；TPOT 稳定 ~28ms（decode 由 D
   主导，与前缀无关）——E2E 在 64 tok 输出下由 decode 主导（64×28ms≈1.8s）。
3. **2P+1D 负载均衡**（proxy 双 prefiller 注册）：吞吐与单 P 持平（本负载下 P 非
   瓶颈——复用后 prefill 很快），但双 P 为更高并发预留了 prefill 容量。
4. **归因说明（诚实）**：warm 轮的复用主要由 P1/P2 的**本地前缀缓存**服务
   （P2 在 Step 11 首读后本地也有缓存；External hit rate 0% 但 batch_exist 查询
   持续发生——本地已覆盖时外部池不新增 token，与昨日闸门语义一致）。
   **纯"池服务冷实例"的证据是 Step 11**（P2 冷态首读：kvpool hit 1280 + BatchGet
   传输 + 输出一致）。压测与单点实验互补构成完整证据链。
5. proxy 重启（双 prefiller 注册）确认 `prefill_instances: 2`。

**踩坑与备注**：

1. 执行通道老坑再现：容器内 base64 脚本误用 docker 命令（Run3 第一次实际未切双 P，
   结果与 Run2 一致暴露了问题）——容器内操作禁止 docker 包装，直接跑进程命令。
2. 自研脚本两处修正沉淀：随机词分词密度 ~2.25 字符/token（真实英文 ~6.7 字符/token）；
   流式压测必须 stream_options.include_usage 才能拿真实 completion_tokens。
3. ais_bench 框架版（mmengine 全家桶 + torch）与轻量流式脚本的取舍：验证类实验用
   轻脚本（快、零依赖），正式报告可补框架（口径一致，结论可迁移）。

---
## 收工记录（2026-11-28 10:4x 第二次收工）

**资源释放**：

```
✅ 全部实验进程停止（P1/P2/D/proxy + mooncake_master 定点 kill PID 1609005）
✅ 实验端口全部释放（50088/9003/18100/18101/18200/18080）
✅ 卡 0/1/2 显存释放（无我们的进程；卡 3 有他人 qwen35-hif4 服务，与我们无关未触碰）
✅ 容器 mc-p1/mc-d 保留空壳（脚本/配置/日志全在 /home 挂载）
```

**最终成果总览（两天实验全部目标达成）**：

| 阶段 | 目标 | 结果 |
|---|---|---|
| B | PD 分离直传 | ✅ 验收通过（4 轮排查，根因 ascend_local_comm_res_path） |
| C | mooncake 池写入 | ✅ 4+5 keys 落池，受控差值法验证 |
| D | 池跨实例读取 | ✅ P2 冷态首读 1280 tok 命中 + BatchGet 搬运 + 输出一致 |
| 性能 | TTFT/TPOT/吞吐 | ✅ 前缀复用 TTFT p99 17.8×、吞吐 +70%、TPOT 28ms 稳定 |
| 边界认知 | 池生命周期 | ✅ 数据段随实例生死（colocated 形态边界） |

**资产清单（/home/x00946662/mooncake-pd-mc1127/）**：

- 实验记录.md（866+ 行完整档案，已同步本地）
- p1/：run_p1.sh（单connector）+ run_p1_mc.sh（MultiConnector）+ run_p2_mc.sh（P2）+ mooncake.json + 三份日志
- d/：run_d.sh + run_d_mc.sh + mooncake.json + 日志
- bench/：bench_pd.py（流式压测）+ fixed_req.json（固定请求）+ 各轮响应留档

**恢复路径（下次实验，约 5 分钟）**：

1. mc-p1：mooncake_master（完整 flag 命令见 Step 4b）
2. mc-p1：run_p1_mc.sh（卡 0）+ run_p2_mc.sh（卡 2，可选）
3. mc-d：run_d_mc.sh（卡 1）
4. mc-p1：proxy（双 prefiller 命令见 Step 12）
5. 发请求验收（bench_pd.py 或 fixed_req.json）

---