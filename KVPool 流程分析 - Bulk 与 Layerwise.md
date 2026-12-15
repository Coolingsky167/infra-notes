# KV Cache 池化流程分析

**一段前缀已经在别处算过，当前请求怎样复用它的 KV？** KV 池（KVPool）保存可复用的历史 KV。请求到来时，vLLM 先用本机已有的前缀，再从池里补齐缺少的部分。模型计算剩余 token，符合条件的新 KV 又能写回池中，供后续请求复用。

[一、池化原理](#一、池化如何复用历史%20KV) · [二、请求调度](#二、池化请求的调度与分发) · [三、Bulk](#三、Bulk%20整块传输) · [四、Layerwise](#四、Layerwise%20逐层传输) · [五、命中失效](#五、命中失效与失败处理) · [六、源码自查](#六、路径对照与源码自查)

## 一、池化如何复用历史 KV

### 1. 从一次写入到下一次复用

假设两个实例共享 KV 池，使用相同模型和兼容的缓存布局。实例甲已经把前两个块写进池里。实例乙收到请求 REQ1，前两个块与那次请求相同，但本机只有第一个块。**只要从池里取回第二个块，就能从第三个块开始计算。**

```mermaid
flowchart TB
    S["实例甲 · 算出前两个块的 KV"]
    S -->|"PUT 写回"| P["KV 池 · 前两个块可读"]
    B["实例乙 · 本地已有第一块"] --> Q["按前缀查询 KV 池"]
    P -.->|"命中"| Q
    Q --> D["为第二块分配本机槽位"]
    D --> G["GET 第二块到本机 HBM"]
    P -->|"历史 KV"| G
    G --> F["REQ1 从第三块开始计算"]
    classDef pool fill:#E1F2FF,stroke:#377CA0,color:#13364E
    classDef mem fill:#DDF5ED,stroke:#318577,color:#123F36
    class P,Q pool
    class S,D,G mem
```

本机前缀缓存直接复用 NPU 显存（HBM）中的 KV。池化把可复用的范围扩展到本机以外，也多出了数据搬运的成本。

- **查命中（Lookup）** 确定池里能恢复多长的连续前缀，查询期间没有 KV 写入 HBM。
- **加载（GET）** 把本机缺少的历史 KV 从池里取回，供 Attention 使用。
- **写回（PUT）** 把新算出的 KV 从 HBM 存进池里，供后续请求使用。

Bulk 和 Layerwise 都支持这三步。两种模式的区别可以从两个问题看清。**一次搬多少数据？计算要在哪里等？**

**本文范围**

- 分析 vLLM 调度器如何通过 `AscendStoreConnector` 复用和保存 KV，跟踪到 Mooncake 后端的读写接口。
- 源码基线为 vLLM `e87f2af7a562` 和 vLLM-Ascend `34253261a450`。
- 使用 V1 Scheduler、Ascend V2 Model Runner、单卡、单 KV Cache Group，直接配置 `AscendStoreConnector` 和 `kv_role="kv_both"`。开启前缀缓存，只看普通完整块，`discard_partial_chunks=True`，不开启共享槽、投机解码和混合模型。
- 示例的 `block_size` 和传输粒度都是 4 个 token。假设预算充足，一次完成 Prefill，无抢占。

**代码阅读约定**

- Python 片段按示例配置裁剪。注释标明当前对象和省略的分支。调用树列出关键方法，跨进程、线程和算子分派处单独标注。
- 源码位置采用 `文件名:行号`。池化相关文件以 `vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/` 为起点。其他实现文件从 `vllm/` 或 `vllm_ascend/` 包开始。单元测试路径以仓库名开头。

### 2. 两个请求分别读写哪些块

再给实例乙加一个没有命中的请求 REQ2。两个请求的前缀不同，各有 13 个 token。后文用 **REQ1 跟踪读取，用 REQ2 跟踪写回**。下表的数量都以 token 为单位。

| 请求   | 本地命中 | 外部可恢复前缀 | 需要 GET | 需要计算 |
| ---- | ---: | ------: | -----: | ---: |
| REQ1 |    4 |       8 |      4 |    5 |
| REQ2 |    0 |       0 |      0 |   13 |

**REQ1 的 8 包含本地已有的 4。** 因此只取区间 `[4, 8)`，对应下面第二行。区间表示请求里的位置，方括号中的数字是 token ID。

| 逻辑块             | token ID           | 本机物理块    | 数据来源           |
| --------------- | ------------------ | -------- | -------------- |
| B0 · `[0, 4)`   | `[10, 11, 12, 13]` | ID 8     | HBM 已有         |
| B1 · `[4, 8)`   | `[20, 21, 22, 23]` | **ID 3** | Mooncake 加载    |
| B2 · `[8, 12)`  | `[30, 31, 32, 33]` | ID 5     | forward 计算     |
| B3 · `[12, 13)` | `[99]`             | ID 6     | forward 计算，未填满 |

上表展示 REQ1 **进入计算时**的完整块表。异步加载刚启动时，示例中只需要先持有 `[8, 3]`，后两个块等到真正安排计算时再分配。

REQ2 的物理块表设为 `[7, 2, 9, 11]`。它没有 GET，假设三个完整块都能保存，分别写入 Mooncake 的 `P0`、`P1`、`P2`。尾块 ID 11 只有一个 token，本例跳过。以下所有章节都沿用这组块号。

### 3. 外部 key 和 HBM 地址如何配对

看上一张块表里的 `20`。它是 REQ1 的第 5 个 token。**如果它的 KV 已经在别的实例上算过，本机怎么找回这份 KV，又怎么知道往 HBM 的哪个位置写？**

本节只看一次成功的 Bulk 同步 GET。**请求的内容决定从池里读哪份 KV，本机的块表决定把它写到哪里。** 两条线索都从这个 token 所属的逻辑块开始。

#### 3.1 从 token 找到逻辑块 B1

把 REQ1 的前 8 个 token 展开。位置从 0 开始计数，token ID 是它在词表中的编号。

| 请求中的位置 | 0 | 1 | 2 | 3 | **4** | 5 | 6 | 7 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| token ID | 10 | 11 | 12 | 13 | **20** | 21 | 22 | 23 |
| 所属逻辑块 | B0 | B0 | B0 | B0 | **B1** | B1 | B1 | B1 |

每块放 4 个 token。计算逻辑块号时用 token 在请求中的**位置**做整数除法。即使词表编号 `20` 在请求里重复出现，每次出现的位置也各不相同。

```python
position = 4                  # 第 5 个 token 在请求中的位置
block_size = 4                # 每块容纳 4 个 token
block_idx = position // block_size  # 4 // 4 = 1，即逻辑块 B1
```

本机已命中前 4 个 token，池中能恢复前 8 个。两者之间缺的恰好是位置 4～7，也就是整个 B1。**这次要取回的是 `[20, 21, 22, 23]` 这四个 token 的各层 KV。** 它们的 token ID 在请求到达时就已经知道了。

#### 3.2 从 B1 的前缀找到池中对象 K1（prefix hash的计算方法）

实例甲算完 B1，准备把它的 KV 写进池里。为什么不能只用 B1 的四个 token 生成 key？

假设有两个请求，它们的第二块完全一样，但第一块不同。

| 请求    | B0              | B1          |
| ----- | --------------- | ----------- |
| REQ1  | 10，11，12，13     | 20，21，22，23 |
| 另一个请求 | **99**，11，12，13 | 20，21，22，23 |

第二块的 token 在不同上下文中可能产生不同的 KV。如果只看 B1 的四个 token，就有可能取错数据。因此 vLLM 计算 B1 的哈希时，会把前一块的哈希也算进去。

```python
# 对应 vLLM 的 hash_block_tokens()，只展示普通文本前缀。
# hash_fn 是已配置的哈希函数，省略可选的额外信息。
h0 = hash_block_tokens(hash_fn, None, [10, 11, 12, 13])  # 第一块
h1 = hash_block_tokens(hash_fn, h0, [20, 21, 22, 23])    # 继承 B0 的上下文

# 转到 AscendStore，self 是 ChunkedTokenDatabase。
# 它把模型、分组、并行分片等信息拼到哈希前面。
prefix = self._get_key_prefix(0)      # 本例只有第 0 个 KV Cache Group
key = prefix + block_hash_to_str(h1)  # 下文把这个完整字符串简写为 K1
```

**用前 8 个 token 识别，取回后 4 个 token 的 KV。** `h1` 反映的是 B0 和 B1 组成的前缀。`K1` 是示例简写，这个对象只保存 B1 的 KV。B0 的 KV 单独保存，本机已经有了。

现在实例乙收到 REQ1。两边的模型、分组、哈希配置等条件相同，前 8 个 token 也相同，乙就能生成同一个 K1。到这里，Worker 已经知道**读哪个对象**。

#### 3.3 用 B1 的下标查本机块表

实例甲当时可能把 B1 放在自己的 17 号槽。轮到实例乙加载时，乙的 17 号槽可能早已被别的请求占用。乙的 Scheduler 通过 `KVCacheManager` 给 B1 分配本机可用的槽位，假设这次分到的是 **3 号槽**。此时只是预留了写入位置，B1 的 KV 还没有搬过来。

```mermaid
flowchart LR
    A["实例甲 · 17 号槽"] -->|"先前 PUT"| P["池中对象 K1"]
    P -->|"本次 GET"| B["实例乙 · 3 号槽"]
    classDef mem fill:#DDF5ED,stroke:#318577,color:#123F36
    classDef pool fill:#E1F2FF,stroke:#377CA0,color:#13364E
    class A,B mem
    class P pool
```

**Worker 怎么知道 K1 应该和 3 配在一起？** 调度侧下发的 `ReqMeta` 里有 REQ1 的前缀哈希和本机块表。本例每 4 个 token 生成一个哈希，块表从 B0 开始。把前缀哈希和物理块号按逻辑块顺序排成两行，**只看 B1 这一列**。

| 同一个请求里的两组数据 | 下标 0 · B0 | **下标 1 · B1** | 下标 2 · B2 | 下标 3 · B3 |
| --- | --- | --- | --- | --- |
| 前缀哈希 | h0 | **h1** | h2 | 未满块 |
| 本机物理块号 | 8 | **3** | 5 | 6 |

Bulk 加载时，`process_token_key_strings_with_block_ids()` 按逻辑块遍历。它跳过了本机已有的 B0，但 B1 在原始数组里的下标仍然是 1。下面展开处理 B1 的这一次迭代。

```python
# request 是 Worker 收到的 REQ1 元数据。此例哈希粒度和 KV 块大小相同。
grouped_hashes = request.block_hashes     # 简化为 [h0, h1, h2]
block_ids = request.block_ids_by_group[0] # 第 0 组的块表 [8, 3, 5, 6]

# 沿用 3.1 算出的 block_idx = 1，同时取两行的第 2 项。
hash_val = grouped_hashes[block_idx]      # h1
block_id = block_ids[block_idx]           # 3

# 同一次迭代产生这对结果，后面按 block_id 计算目标地址。
key = prefix + block_hash_to_str(hash_val)  # 得到 K1
```

**`K1 → 3` 只描述这一次加载。** 如果调度器给 B1 分配了 12 号槽，前缀没有变，Worker 仍然读 K1。

ps：
由于本文只关注了池化相关的逻辑，实际上，scheduler在查询远端的kv后，执行本地kv分配的kv manager的入参里其实就包含了远端的命中情况。所以他分配的时候，会把这部分kv在本地HBM哪个逻辑block也安排好，但是此时还没有传输数据（所以key缓存也没暴露给别的请求）。
#### 3.4 从 3 号槽算出各层的 HBM 地址

本节把模型简化为 3 层，每层有一块独立的 KV 缓冲区。可以把每层缓冲区想成一排槽位，**每个槽容纳一个逻辑块在这一层的 KV**。层号和槽号都从 0 开始。

先看 L2。假设它的缓冲区从地址 `30000` 开始，相邻两个槽的起点相距 `100 B`。这个距离叫**步长**。从 0 号槽开始往后数 3 次，就到了 3 号槽。

| L2 的槽号 | 0 | 1 | 2 | **3** |
| --- | ---: | ---: | ---: | ---: |
| 槽的起始地址 | 30000 | 30100 | 30200 | **30300** |

再看其他层。Worker 注册 KV Cache 时就能从张量获取各缓冲区的基址和步长。**同一个块号 3，在不同层对应不同的地址。**

| 层 | 该层的 0 号槽起点 | 3 号槽的地址计算 | GET 的写入起点 |
| --- | ---: | --- | ---: |
| L0 | 10000 | 10000 + 3 × 100 | **10300** |
| L1 | 20000 | 20000 + 3 × 100 | **20300** |
| L2 | 30000 | 30000 + 3 × 100 | **30300** |

`30300` 是 L2 中整个 B1 的写入起点。块内各 token 的 K、V 如何排列由张量布局决定。本次加载完整块，Worker 只需给出每段的起点和长度。

#### 3.5 把一个 key 和多段地址交给 GET

假设每层每块只有一段 80 B 的有效数据。K1 里三段数据紧挨着存放，共 240 B。本机每个槽的步长是 100 B，只写其中的 80 B。

```mermaid
flowchart LR
    subgraph S["Mooncake · 同一个对象 K1"]
        S0["L0 · 偏移 0 B"]
        S1["L1 · 偏移 80 B"]
        S2["L2 · 偏移 160 B"]
    end
    subgraph D["本机 HBM · 各层的 3 号槽"]
        D0["L0 · 地址 10300"]
        D1["L1 · 地址 20300"]
        D2["L2 · 地址 30300"]
    end
    S0 -->|"复制 80 B"| D0
    S1 -->|"复制 80 B"| D1
    S2 -->|"复制 80 B"| D2
    classDef src fill:#E1F2FF,stroke:#377CA0,color:#13364E
    classDef dst fill:#DDF5ED,stroke:#318577,color:#123F36
    class S0,S1,S2 src
    class D0,D1,D2 dst
```

读最后一条箭头。跳过 K1 中 L0 和 L1 各 80 B 的数据，从对象内偏移 `160 B` 处开始，取出 L2 的 80 B，写到本机地址 `30300`。左边的偏移决定从哪里读，右边的地址决定往哪里写。

```python
# 展开 prepare_value() 的完整块分支，沿用 3.3 得到的 block_id = 3。
# 每一对数字分别表示该层缓冲区的基址、块步长，单位均为字节。
descriptors = [(10000, 100), (20000, 100), (30000, 100)]
addrs = [base + block_id * stride for base, stride in descriptors]
sizes = [80, 80, 80]  # 每段的有效长度，跳过槽尾的 20 B 间隔

# KVPoolWorker.start_load_kv() 组装三个列表。本例只搬一个块。
key_list = [key]       # [K1]，沿用 3.3 拼出的完整 key
addr_list = [addrs]    # [[10300, 20300, 30300]]
size_list = [sizes]    # [[80, 80, 80]]
ret = self.m_store.get(key_list, addr_list, size_list)  # 发起 Bulk GET
```

这里有两个下标。`key_list[0]` 是本次 GET 的第一个对象。B0 已在本地，所以第一个要搬的对象就是 B1 的 K1。`addr_list[0][2]` 是这个对象的第 3 段写入地址，也就是 L2 的 `30300`。

GET 成功后，B1 的三层 KV 都已就位。模型计算后续 token 时，沿用 REQ1 的同一张块表，在每层的 3 号槽就能读到这段历史 KV。

在这个布局下，Bulk 一次给出全部地址和长度，后端按顺序分段写入。Layerwise 单独搬 L2 时，还要明确给出这段数据在 K1 里面的偏移 `160`。两种方式都把 B1 的 L2 数据写进同一个 3 号槽。

**把整条关系串起来。** 从上向下读，分叉的两边分别回答“读哪份”和“写到哪”。下图只展开 L2。

```mermaid
flowchart TB
    T["token ID 20 · 位于下标 4"] -->|"每块 4 个 token"| B["逻辑块 B1"]
    B -->|"用 B0 的哈希和 B1 的内容"| H["前缀哈希 h1"]
    B -->|"在本机块表中取下标 1"| N["物理块号 3"]
    H -->|"拼上模型和分组等前缀"| K["读 · 对象 K1 的 L2 数据"]
    N -->|"L2 基址 30000 加 3 × 100"| A["写 · HBM 地址 30300"]
    K --> G["复制 L2 的 80 B"]
    A --> G
    classDef input fill:#FFF0CC,stroke:#B27B1B,color:#603D09
    classDef src fill:#E1F2FF,stroke:#377CA0,color:#13364E
    classDef dst fill:#DDF5ED,stroke:#318577,color:#123F36
    class T,B,G input
    class H,K src
    class N,A dst
```

源码定位　`vllm/v1/core/kv_cache_utils.py:747–777` · `metadata.py:398–420, 573–575, 659–712, 764–794` · `pool_worker.py:542–566, 1639–1673, 1690`

## 二、池化请求的调度与分发

### 1. vLLM 如何进入 AscendStore

`Scheduler` 决定本轮执行哪些请求、计算多少 token、使用哪些本地块。`Worker` 拿到 `SchedulerOutput`，把传输计划里的块号转换成设备地址。`role` 区分调度侧与执行侧实例，`kv_role` 决定能否生产或消费 KV。

先看一轮请求的起点和终点。`EngineCore.step()` 把本轮的 `scheduler_output` 交给执行器，随后用它解释 Worker 返回的结果。

```python
# vllm/v1/engine/core.py · EngineCore.step()，常规单步执行路径
scheduler_output = self.scheduler.schedule(self._should_throttle_prefills())
# 调度结束时已有本轮块表和传输计划，执行器负责把计划发给 Worker。
future = self.model_executor.execute_model(scheduler_output, non_block=True)

grammar_output = self.scheduler.get_grammar_bitmask(scheduler_output)
model_output = self._wait_for_output(future)  # 取得这一轮的执行结果
if model_output is None:
    # 普通生成路径可能还需要单独采样，post_forward 也可以在采样阶段触发。
    model_output = self.model_executor.sample_tokens(grammar_output)

# 省略中止请求等处理。Scheduler 在这里消费本轮输出中的 KV 传输信息。
engine_core_outputs = self.scheduler.update_from_output(scheduler_output, model_output)
```

`_wait_for_output()` 等的是执行器返回结果。若 REQ1 只在后台排队，本次返回的结果可以还没有它的完成记录。

```mermaid
sequenceDiagram
    participant E as EngineCore
    participant S as vLLM Scheduler
    participant C as 调度侧 Connector
    participant R as NPU Runner
    participant W as 执行侧 Connector
    E->>S: schedule
    S->>C: 查询外部前缀
    C-->>S: 额外命中长度、是否跨轮等待
    S->>S: 分配本机块
    S->>C: 登记块表，构建传输计划
    C-->>S: AscendConnectorMetadata
    S-->>E: SchedulerOutput
    E->>R: 经 ModelExecutor 和 NPUWorker 下发计划
    R->>W: 经 ActiveKVConnector 绑定元数据
```

图中两个 Connector 是 `AscendStoreConnector` 在调度侧和执行侧的两个实例。它们通过 `SchedulerOutput.kv_connector_metadata` 交接传输计划。**一轮调度产生一份输出**，其中可以有多个请求。同一个请求也可能跨轮。

| 选择 | 调度侧实现 | Worker 侧实现 | 加载入口 |
| --- | --- | --- | --- |
| `use_layerwise=False` | `KVPoolScheduler` | `KVPoolWorker` | `start_load_kv()` 直接加载或交给接收线程 |
| `use_layerwise=True` | `LayerwiseKVPoolScheduler` | `LayerwiseKVPoolWorker` | Attention 调用 `wait_for_layer_load()` |

`use_layerwise` 在初始化时就决定两侧使用的实现。调度侧的 `KVPoolScheduler` 和 `LayerwiseKVPoolScheduler` 都继承自 `BaseKVPoolScheduler`。它们共用命中长度计算、块表登记和传输计划组装的主要逻辑，分别实现外部查询。

在调度侧和 Worker 侧都能看到 `AscendStoreConnector`。两侧初始化时分别选择自己的实现，后续方法委托给相应成员。

```python
# ascend_store_connector.py · 两个工厂函数的选择逻辑
# 调度侧实例用选中的类构造 self.connector_scheduler。
scheduler_class = LayerwiseKVPoolScheduler if use_layerwise else KVPoolScheduler

# 执行侧实例用选中的类构造 self.connector_worker。
worker_class = LayerwiseKVPoolWorker if use_layerwise else KVPoolWorker
```

源码定位　`vllm/v1/engine/core.py:722, 725, 736` · `ascend_store_connector.py:67, 70, 79, 235` · `pool_scheduler.py:65, 897` · `layerwise/pool_scheduler.py:33`

### 2. 查询外部前缀，确定加载量

`Scheduler.schedule()` 先查本机前缀缓存，再把按块对齐的命中长度交给调度侧 `AscendStoreConnector`。REQ1 已有 4 个 token，接下来要知道池里还能补多少。

```python
# self 是 vLLM Scheduler。REQ1 的本地命中长度为 4。
ext_tokens, load_kv_async = self.connector.get_num_new_matched_tokens(
    request, block_aligned_local
)
# 本例 ext_tokens 为 4。第二个返回值决定是否先让 REQ1 等待。
```

本例两种模式都得到 `ext_tokens=4`，因为可恢复前缀为 8，本机已有 4。第二个返回值 `load_kv_async` 决定 Scheduler 是否先挂起请求、等结果返回后再调度。Worker 用不用后台线程，还要根据执行路径判断。

从调度器的调用点往下看，`AscendStoreConnector` 负责转发，`BaseKVPoolScheduler` 负责计算额外命中长度。

```text
Scheduler.schedule()                                    # vLLM 调度器
└─ AscendStoreConnector.get_num_new_matched_tokens()     # 调度侧入口
   └─ BaseKVPoolScheduler.get_num_new_matched_tokens()   # 两种实现共用
      └─ self._lookup_external_hit_tokens()              # 按实例类型分派
         ├─ Bulk       → KVPoolScheduler
         └─ Layerwise  → LayerwiseKVPoolScheduler
```

```python
# pool_scheduler.py · BaseKVPoolScheduler.get_num_new_matched_tokens()
def get_num_new_matched_tokens(self, request, num_computed_tokens):
    # 子类负责查询，基类接收可恢复的前缀总长。
    lookup_result = self._lookup_external_hit_tokens(request, num_computed_tokens)
    if lookup_result is None or not lookup_result.hit_length:
        return 0, False  # 外部没有新增命中，本轮无需为 GET 挂起请求

    num_external_hit_tokens = lookup_result.hit_length  # REQ1 为 8，包含本地 4 个
    store_skip_tokens = num_external_hit_tokens  # 已有前缀无需重复写回
    # 省略特殊模型和末块修正，外部前缀较短时新增命中量为零。
    if num_external_hit_tokens < num_computed_tokens:
        need_to_allocate = 0
    else:
        need_to_allocate = num_external_hit_tokens - num_computed_tokens  # 8 - 4 = 4

    process_hit_without_alloc = self._process_hit_without_alloc(store_skip_tokens)
    if need_to_allocate <= 0 and not process_hit_without_alloc:
        return 0, False  # 无新增块，也无需保留命中信息

    # 此处只有长度和加载策略。B1 的本地物理块号要在分配后才能确定。
    self.load_specs[request.request_id] = LoadSpec(
        vllm_cached_tokens=num_computed_tokens,          # 本地前缀 4
        kvpool_cached_tokens=num_external_hit_tokens,    # 可恢复前缀 8
        can_load=process_hit_without_alloc,              # 两种模式的初值可以不同
        kvpool_store_skip_tokens=store_skip_tokens,
        tail_key_boundaries=lookup_result.tail_key_boundaries,
    )
    return need_to_allocate, self.load_async  # 返回给 Scheduler.schedule()
```

源码定位　`vllm/v1/core/sched/scheduler.py:1189` · `ascend_store_connector.py:316` · `pool_scheduler.py:272, 299, 336, 368`

ps、感觉了解到2.1的实现即可，反正就是去远端查某个key的exist情况

#### 2.1 Bulk 通过 Worker 查 key

`AscendStoreConnector.get_num_new_matched_tokens()` 将请求交给 `KVPoolScheduler`。后者通过 `LookupKeyClient` 发送查询上限、block 哈希、KV Cache 分组和本地命中长度。Worker 的 `LookupKeyServer` 收到消息后调用 `lookup_scheduler()`，由 Worker 拼出完整存储 key。此时还没有向本机 HBM 搬运 KV。

```mermaid
sequenceDiagram
    participant S as Scheduler
    participant C as 池化调度侧
    participant W as Worker 查询端
    participant M as Mooncake
    S->>C: REQ1，本地命中 4
    C->>W: ZMQ 查询前缀
    W->>M: exists 查询 key
    M-->>W: 各 key 是否存在
    W-->>C: 可恢复前缀为 8
    C->>C: 记录 LoadSpec
    C-->>S: 多命中 4，加载模式
```

这里跨了进程。`LookupKeyClient.lookup()` 发送查询并等待响应，Worker 的查询线程接收消息后单独执行后半段。

```text
调度侧   KVPoolScheduler._lookup_external_hit_tokens()
         └─ LookupKeyClient.lookup()                 # 发送哈希、查询上限和本地命中量
                         ↓ ZMQ 请求
Worker   LookupKeyServer 内部的 process_request()
         └─ BaseKVPoolWorker.lookup_scheduler()
            ├─ _build_lookup_keys()                  # 生成后端 key
            ├─ _expand_lookup_keys_by_rank()         # 本例只有一个 rank
            └─ MooncakeBackend.exists()              # 查存在性，暂不搬运 KV
                         ↑ ZMQ 响应，返回连续可恢复长度
```

源码定位　`pool_scheduler.py:1072` · `lookup_key.py:76, 176` · `pool_worker.py:1316, 1354`

#### 2.2 Layerwise 在调度侧查可读性

本文的 Layerwise 使用 Mooncake 的 `block_key` 布局，一个外部对象存一个块的各层 KV。`LayerwiseKVPoolScheduler` 直接调用 `store_scheduler.batch_is_readable()`。逐层写入的对象要在最后提交成功后才能计入命中。

对 REQ1，调度侧从 B0 开始检查。B0、B1 连续可读，B2 不可读，于是前缀长度为 8。**查询从 B0 开始，搬运从 B1 开始**，因为本机已经持有 B0。REQ2 的 B0 就没命中，外部可恢复前缀为 0。

```text
LayerwiseKVPoolScheduler._lookup_external_hit_tokens()
└─ _get_block_key_layerwise_hit_tokens()              # 选中 block_key
   └─ _lookup_block_key_contiguous()                  # 单组，跳过长度传 0
      └─ _query_contiguous_group_hits()
         └─ _query_layerwise_block_hits()
            └─ MooncakeBackend.batch_is_readable()    # 调度侧直接查询
```

```python
# layerwise/pool_scheduler.py · _query_contiguous_group_hits()
# 本例按 B0、B1、B2 检查，block_hits 为 [True, True, False]。
block_hits = self._query_layerwise_block_hits(keys_by_block)
num_hit_blocks = 0
for hit in block_hits:
    if hit:
        num_hit_blocks += 1  # 每个连续命中块贡献 4 个 token
    else:
        break  # B2 失败就在这里停下，不能跨过缺口拼接前缀
```

源码定位　`layerwise/pool_scheduler.py:59, 130, 267, 318, 379` · `backend/mooncake_backend.py:666`

### 3. 分配本地块，生成传输计划

**逐个请求分配块，整批请求共用一份传输计划。** 以 Bulk 同步 GET 为例，REQ1 的 `LoadSpec` 已记录本地命中 4、外部前缀 8。下面为缺少的 4 个 token 找到写入位置。

```mermaid
sequenceDiagram
    participant S as Scheduler
    participant M as KVCacheManager
    participant C as AscendStoreConnector
    participant P as KVPoolScheduler
    loop 逐个请求分配并登记，图中展开 REQ1
        S->>M: allocate_slots()
        M-->>S: 分配成功，B1 获得 ID 3
        S->>M: get_blocks()
        M-->>S: 完整块表 [8, 3, 5, 6]
        S->>C: update_state_after_alloc(REQ1, 块表, 4)
        C->>P: 转交请求、块表和新增命中量
        P->>P: 保存请求和块表
        Note over C,P: REQ1 的 can_load 置为 True，尚未执行 GET
    end
    Note over S,P: REQ1 和 REQ2 都已登记，整批只组装一次
    S->>S: 创建 SchedulerOutput
    S->>C: build_connector_meta(scheduler_output)
    C->>P: 委托组装本轮计划
    P->>P: 汇总两份 ReqMeta
    P-->>C: AscendConnectorMetadata
    C-->>S: 返回本轮计划
    S->>S: 写入 kv_connector_metadata
```

本轮 `SchedulerOutput.kv_connector_metadata.requests` 包含两份 `ReqMeta`。

| 请求 | Worker 要做的事 | 原因 |
| --- | --- | --- |
| REQ1 | GET，加载 B1 到 ID 3 | `can_load=True` 且 `save_partial_block=False`，因此 `skip_save=True` |
| REQ2 | PUT，计算后保存 ID 7、2、9 | 没有 GET，13 个 token 中有 3 个完整块可保存 |

```python
# Scheduler.schedule() 循环内，每个请求登记一次完整块表。
blocks = self.kv_cache_manager.get_blocks(request_id)
self.connector.update_state_after_alloc(request, blocks, num_external_computed_tokens)

# 循环外，整批只调用一次 build_connector_meta()。
meta = self._build_kv_connector_meta(self.connector, scheduler_output)
scheduler_output.kv_connector_metadata = meta
```

**此时 ID 3 只分配了空间。** `can_load=True` 表示允许加载。Layerwise 在创建 `LoadSpec` 时就可能设置这个标记，也要等 Worker 完成对应层的 GET 才能读取。

源码定位　`vllm/v1/core/sched/scheduler.py:1517, 1564, 1824, 1863` · `ascend_store_connector.py:320–329` · `pool_scheduler.py:350, 395, 669` · `layerwise/pool_scheduler.py:85, 118` · `metadata.py:1337`

### 4. Worker 如何接收本轮计划

`EngineCore` 经 `ModelExecutor` 把计划交给 NPU Worker。普通计算轮中，`NPUModelRunner` 复用 vLLM 父类的执行逻辑。要找 `pre_forward()` 的定义，先看每个对象的 `self.kv_connector` 指向谁。

| 当前对象 | 成员 | 这个成员做什么 |
| --- | --- | --- |
| `NPUModelRunner` | `self.kv_connector` | `ActiveKVConnector` 管理 forward 前后的调用时机 |
| `ActiveKVConnector` | `self.kv_connector` | 配置选中的 `AscendStoreConnector`，负责绑定元数据并委托给 Worker |
| `AscendStoreConnector` | `self.connector_worker` | 按 `use_layerwise` 选择执行传输的 Worker |

```text
EngineCore.step()
└─ model_executor.execute_model(scheduler_output, non_block=True)
   ↓ 执行器向 Worker 分发任务
   NPUWorker.execute_model()
   └─ NPUModelRunner.execute_model()
      └─ super().execute_model()                      # 进入 GPUModelRunner 的共用逻辑
         ├─ ActiveKVConnector.pre_forward()           # 绑定本轮计划
         │  └─ AscendStoreConnector.bind_connector_metadata()
         └─ self.model(**model_inputs)                # 普通计算轮，开始执行模型
```

```python
# Ascend V2 Runner 进入父类 execute_model()。这里只看普通 Eager 路径。
self.kv_connector.pre_forward(scheduler_output, input_batch, attn_metadata=attn_metadata)
# pre_forward 内部已调用 AscendStoreConnector.bind_connector_metadata()。
model_output = self.model(**model_inputs)  # 整个 batch 一起进入模型
```

源码定位　`vllm_ascend/worker/worker.py:992` · `vllm_ascend/worker/v2/model_runner.py:866` · `vllm/v1/worker/gpu/model_runner.py:2208, 2226` · `vllm/v1/worker/gpu/kv_connector.py:107`

**按配置选择传输路径。** `use_layerwise` 决定是否逐层搬运。在 Bulk 内部，`load_async` 再决定请求是否跨轮等待。Layerwise 调度侧固定 `load_async=False`，逐层 Worker 仍可以用后台线程预取。

| 读取路径 | REQ1 本轮是否计算 | 什么时候必须有历史 KV |
| --- | --- | --- |
| [Bulk 同步 GET](#1.%20同步%20GET，先加载再计算) | 算 5 个 token | 整批进入 forward 之前 |
| [Bulk 异步 GET](#2.%20异步%20GET，请求跨轮等待) | 先等加载完成 | 后续调度恢复 REQ1 之前 |
| [Layerwise 逐层 GET](#2.%20逐层%20GET，预取并等待当前层) | 算 5 个 token | 每层 Attention 读取本层 KV 之前 |

写回看 REQ2。两条 Bulk 加载路径共用[后台 PUT](#3.%20后台%20PUT，计算后写回整块)，Layerwise 走[逐层 PUT](#3.%20逐层%20PUT，写完再发布)。

## 三、Bulk 整块传输

`use_layerwise=False` 时，Worker 为 K1 一次准备好所有层中 3 号槽的地址。沿着 REQ1 看 **GET 在哪一步等**，沿着 REQ2 看 **PUT 何时允许下一轮复用 HBM**。

### 1. 同步 GET，先加载再计算

`load_async=False`。REQ1 和 REQ2 在同一个 batch，分别要算 5 和 13 个 token。**只有 REQ1 要加载 K1，但整个 batch 都要等这次 GET 返回。**

```mermaid
sequenceDiagram
    participant R as Runner
    participant A as ActiveKVConnector
    participant C as AscendStoreConnector
    participant W as KVPoolWorker
    R->>A: pre_forward
    A->>C: bind_connector_metadata
    Note over A,C: 本轮 has_sync_kv_loads 为 True
    A->>A: _start_load_kv
    A->>C: start_load_kv
    C->>W: start_load_kv(metadata)
    W->>W: 跳过 B0，定位 K1 和 ID 3
    W->>W: 等待 Mooncake GET 返回
    W-->>C: K1 各层已写入 ID 3
    C-->>A: 加载结束
    A-->>R: pre_forward 返回
    R->>R: forward 计算 18 个 token
```

#### 1.1 Runner 在 forward 前启动加载

图中四个对象由同一条模型执行线程依次调用。`ActiveKVConnector` 决定何时启动，`AscendStoreConnector` 调用 `_get_connector_metadata()` 取出计划，`KVPoolWorker` 执行 GET。即使配置了同步模式，本轮没有外部加载时 `has_sync_kv_loads` 仍为 `False`。

```python
# ActiveKVConnector.pre_forward()，先把本轮计划绑定到 AscendStoreConnector。
self.kv_connector.bind_connector_metadata(kv_connector_metadata)
self._pending_load_kwargs = self._build_load_kwargs(
    scheduler_output, input_batch, attn_metadata
)

# Scheduler 确认本轮有请求依赖同步 GET 时，才在 forward 前启动。
self._has_sync_loads = scheduler_output.has_sync_kv_loads
if self._has_sync_loads:
    self._start_load_kv()  # 消费待启动参数，再调用实际 Connector
```

#### 1.2 Worker 将整块 KV 写入 HBM

REQ1 的加载上限 `token_len=8`，跳过本地 `mask_num=4`，因此只生成一项 `[4, 8) → K1 → ID 3`。

```python
# KVPoolWorker 在当前执行线程中发起 GET，三个列表按 key 一一对应。
ret = self.m_store.get(key_list_c, addr_list_c, size_list_c)

# 普通单组场景下，记录未成功写入的本机块号。
if ret is not None and any(code != 0 for code in ret):
    missing = record_failed_blocks(block_id_list_c, ret)
    self._record_invalid_blocks_ids(missing)
# 后端返回 None 时，另一个分支会把本次涉及的目标块都标为失败。
```

GET 成功时，REQ1 可直接读取 ID 3 中的历史 KV。模型执行到 Attention 的 `wait_for_layer_load()` 时，Bulk 分支直接返回。若 GET 失败，见 [命中失效与失败处理](#五、命中失效与失败处理)。

源码定位　`vllm/v1/core/sched/scheduler.py:1630` · `vllm/v1/worker/gpu/kv_connector.py:153, 202` · `ascend_store_connector.py:430, 447, 461` · `pool_worker.py:1690`

### 2. 异步 GET，请求跨轮等待

`load_async=True`。**REQ1 本轮只搬运，REQ2 先计算。** 先看任务怎么入队，再看 GET 结束后请求怎么回到计算队列。

#### 2.1 Scheduler 分开安排计算和搬运

同一份 `SchedulerOutput` 分别列出计算与传输任务。REQ1 不参加本轮 forward，Worker 仍会收到它的 GET 计划。

| 字段                                      | 本轮内容            | Worker 如何使用         |
| --------------------------------------- | --------------- | ------------------- |
| `num_scheduled_tokens`                  | `{"REQ2": 13}`  | 只给 REQ2 执行 forward  |
| `kv_connector_metadata.requests`        | REQ1 加载，REQ2 保存 | 按每份 `ReqMeta` 的标志分派 |
| `kv_connector_metadata.loading_req_ids` | `{"REQ1"}`      | 收集仍在追踪的加载结果         |

| REQ1 在调度侧的变化                                              | 实际效果                                                                                        |
| --------------------------------------------------------- | ------------------------------------------------------------------------------------------- |
| `num_new_tokens=0`，分配 ID 3                                | 保留目标块的引用。`delay_cache_blocks=True` 推迟发布前缀                                                   |
| `num_computed_tokens=8`，进入 `WAITING_FOR_REMOTE_KVS`       | 8 是预期进度。`skip_request()` 暂存请求，扫描结束后放入 `kv_holding_waiting`                                  |
| `build_connector_meta()` 从 `_unfinished_requests` 找到 REQ1 | `_process_async_load_request()` 用 `load_specs.pop()` 取走计划，`_async_loading_req_ids` 继续追踪完成结果 |

源码定位　`vllm/v1/core/sched/scheduler.py:1353, 1596, 1685` · `vllm/v1/core/kv_cache_manager.py:675` · `pool_scheduler.py:635, 744`

#### 2.2 Runner 将 GET 交给接收线程

本例走普通生成路径，本轮没有同步加载。REQ2 的 forward 已提交后，`GPUModelRunner.sample_tokens()` 调用 `ActiveKVConnector.post_forward()`。图中展示首次收集结果时 GET 仍在执行的情况。

```mermaid
sequenceDiagram
    participant R as Runner
    participant W as KVPoolWorker
    participant T as 接收线程
    participant M as Mooncake
    R->>R: pre_forward 绑定计划
    R->>R: forward 只计算 REQ2
    R->>W: post_forward 经 Connector 启动加载
    W->>T: add_request 将 REQ1 入队
    W-->>R: 已提交，Runner 继续执行
    par Runner 处理本轮收尾
        R->>R: 提交 REQ2 的保存任务
        R->>R: 首次收集结果，暂未收到 REQ1
    and 接收线程执行 GET
        T->>T: 从队列取出 REQ1
        T->>M: GET K1 到 ID 3
        M-->>T: 返回加载结果
        T->>T: set_finished_request 登记 REQ1
    end
    Note over R,T: 完成记录还在 Worker 内，等待 Runner 收集
```

和同步 GET 一样，`_start_load_kv()` 经 `AscendStoreConnector.start_load_kv()` 委托给 `KVPoolWorker`。两处判断分别决定**何时启动**和**谁来搬运**。

```python
# vllm/v1/worker/gpu/kv_connector.py · ActiveKVConnector.post_forward()
if self._pending_load_kwargs is not None:
    self._start_load_kv()  # 发起 REQ1 的加载。同步路径已在 pre_forward 消费参数。

if not defer_finalize:
    self.kv_connector.wait_for_save()  # 本例把 REQ2 的保存任务交给发送线程

output = self._get_transfer_results(finished_req_ids)  # 只取已经结束的传输
```

```python
# KVPoolWorker.start_load_kv()，此时仍在模型执行线程中。
for request in metadata.requests:
    if request.load_spec is None or not request.load_spec.can_load:
        continue  # 跳过没有 GET 计划的请求
    # 省略加载范围的计算，此时 REQ1 的 load_spec.token_len 为 8。
    if self.load_async:
        self.kv_recv_thread.add_request(request)  # 交给后台接收线程
        continue  # 跳过当前线程中后面的同步 GET
```

`KVTransferThread.run()` 出队后调用 `KVCacheStoreRecvingThread._handle_request()`。若 GET 足够快，Runner 第一次收集就能拿到结果。

源码定位　`vllm/v1/worker/gpu/model_runner.py:2399` · `vllm/v1/worker/gpu/kv_connector.py:220` · `pool_worker.py:1609` · `kv_transfer.py:363, 1249, 1337, 1373`

#### 2.3 Scheduler 收到结果后恢复调度

**HBM 里已有 K1，REQ1 为什么还在等？** 下面只看加载成功、未抢占的路径。`update_from_output()` 登记结果，后续 `schedule()` 才消费记录。

```mermaid
sequenceDiagram
    participant T as 接收完成集合
    participant R as Runner
    participant S as Scheduler
    participant B as KVCacheManager
    Note over T,R: GET 已结束，REQ1 在 finished_requests 中
    R->>T: 取出仍在追踪的完成记录
    T-->>R: 取走 REQ1，清除本地记录
    R-->>S: 模型输出的 finished_recving 含 REQ1
    S->>S: update_from_output 登记完成
    Note over S,B: 请求仍为 WAITING_FOR_REMOTE_KVS
    S->>S: 后续 schedule 复查等待队列
    S->>B: cache_blocks 发布前 8 个 token
    B-->>S: 已有前缀可复用
    S->>S: 消费完成记录，恢复 WAITING
    opt 本轮资源与计算预算充足
        S->>B: 分配 B2 和 B3
        S->>S: REQ1 进入 running
        S->>R: 安排剩余 5 个 token
    end
```

| 交接点            | 在源码中检查什么                                                                                                                                            |
| -------------- | --------------------------------------------------------------------------------------------------------------------------------------------------- |
| Worker 收集结果    | `ActiveKVConnector._get_transfer_results()` 经 `AscendStoreConnector.get_transfer_results()` 和 `get_finished()` 到达 `BaseKVPoolWorker.get_finished()` |
| 接收线程交出记录       | `get_and_clear_receive_results()` 按 `loading_req_ids` 过滤。另查 `get_block_ids_with_load_errors()`，确认没有失败块                                              |
| Scheduler 登记   | `ModelRunnerOutput.kv_connector_output` 携带结果，`_update_from_kv_xfer_finished()` 把 REQ1 加入 `finished_recving_kv_req_ids`                              |
| Scheduler 恢复请求 | 优先扫描 `kv_holding_waiting`。`_handle_blocked_waiting_request()` 发现完成记录后调用 `_update_waiting_for_remote_kv()`，没有记录则继续等待                                 |

```python
# 接收线程在锁内只取出 Scheduler 仍然关注的完成记录。
finished = self.finished_requests & loading_req_ids
failed = self.failed_requests & finished  # 同时带出请求级失败

# 已取走的记录及时清除，避免重复汇报。
self.finished_requests.difference_update(finished)
self.failed_requests.difference_update(failed)
```

```python
# Scheduler._update_from_kv_xfer_finished()，收到结果先登记。
for req_id in kv_connector_output.finished_recving or ():
    self._kv_transfer_req_ids.discard(req_id)  # 不再属于传输中的请求
    req = self.requests[req_id]
    if req.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
        self.finished_recving_kv_req_ids.add(req_id)  # 等后续调度消费
```

#### 2.4 本轮没有计算任务时如何推进

当 `total_num_scheduled_tokens == 0` 时，Runner 调用 `no_forward()`。它仍执行 `pre_forward() → finish_forward() → post_forward()`，省掉模型计算。这样首轮能提交 GET，后续空计算轮次也能收集完成记录。

源码定位　`kv_transfer.py:193, 1236` · `vllm/v1/worker/gpu/kv_connector.py:261, 304` · `vllm/v1/core/sched/scheduler.py:1129, 2769, 3810, 3862, 3872, 3901` · `pool_worker.py:1015` · `ascend_store_connector.py:544, 556`

### 3. 后台 PUT，计算后写回整块

回到 REQ2。新算出的 13 个 token 只有前 12 个组成完整块，发送线程要读 ID 7、2、9，跳过只写了一个位置的 ID 11。

Worker 注册 KV Cache 时，`can_put` 控制发送线程，`load_async` 控制接收线程。**两种 Bulk GET 都可以搭配后台 PUT。**

#### 3.1 提交保存任务与批次标记

`ActiveKVConnector.post_forward()` 经 `AscendStoreConnector.wait_for_save()` 调到 `KVPoolWorker.wait_for_save()`。本轮提交保存任务，下一轮执行前检查批次是否结束。

```mermaid
sequenceDiagram
    participant R as Runner
    participant N as NPU 计算流
    participant T as 发送线程
    participant M as Mooncake
    R->>N: 提交计算并记录事件 E
    R->>T: 先入队 REQ2，再放批次标记
    par NPU 完成计算
        N->>N: 写入 ID 7、2、9 的 KV
    and 发送线程准备
        T->>M: exists 检查已保存的 key
        M-->>T: 返回存在性结果
        T->>T: 为缺失的 key 准备地址
    end
    T->>N: synchronize 等待事件 E
    N-->>T: 源数据已就绪
    T->>M: PUT 写入缺失的块
    M-->>T: 返回每个 key 的结果
    T->>T: 取到批次标记，执行 done.set
    Note over R,T: 下一轮 Runner 检查的就是这个 done
```

`KVCacheStoreSendingThread.add_save_batch()` 按 FIFO 顺序放入各请求的 `ReqMeta` 和队尾的 `KVCacheStoreBatch`。队列里只有任务描述，KV 仍在 HBM。

```python
# KVPoolWorker.wait_for_save()，当前仍在 Runner 线程。
requests = [req for req in connector_metadata.requests if req.can_save]
if requests:
    current_event = torch.npu.Event()  # 这一批请求共享同一个就绪事件
    current_event.record()            # 在当前 NPU 流中记录完成位置
    for req in requests:
        req.current_event = current_event  # 让发送线程拿到该事件

    # 注册任务并入队，保留批次标记供下一轮检查。
    self._previous_save_batch = send_thread.add_save_batch(requests)
```

`KVTransferThread.run()` 从队列取任务。发送线程的 `_handle_request()` 把普通任务交给 `_handle_stored_request()`。过滤已保存的块、准备地址可以和计算重叠，读取 HBM 前必须等设备事件。

```python
# 发送线程已准备好缺失 key 的地址，马上要读 HBM。
if current_event is not None:
    current_event.synchronize()  # 等 NPU 流执行到 E

# addrs 是源地址。按 key 检查后端返回结果，失败不推进整次保存进度。
put_result = self.m_store.put(keys, addrs, sizes)
```

Bulk 的 `MooncakeBackend.get()` 最终使用 `batch_get_into_multi_buffers` 写入 HBM，`put()` 使用 `batch_put_from_multi_buffers` 从 HBM 读取。

后端接口　`backend/mooncake_backend.py:777, 832`

源码定位　`metadata.py:1287, 1337` · `pool_worker.py:1523, 1739` · `kv_transfer.py:616, 771, 808, 948, 1137, 1151` · `ascend_store_connector.py:523`

#### 3.2 设备事件和批次事件分别保护什么

| 对比项  | `current_event`   | `save_batch.done` |
| ---- | ----------------- | ----------------- |
| 类型   | `torch.npu.Event` | `threading.Event` |
| 完成条件 | NPU 流执行到记录位置      | 发送线程处理到队尾的批次标记    |
| 等待者  | 发送线程              | 下一轮 Worker 的执行线程  |
| 保护目标 | 防止过早读取还没写完的 KV    | 防止过早覆盖发送线程还在读的 KV |

`done.set()` 说明这一批任务都处理过了。每个 key 是否成功由 PUT 返回值决定，成功时 `record_saved_offset()` 才推进保存进度。

ps. 可以把npu的任务执行想象成单线程池，前面cpu提交了相应的计算就往下执行了，在发送前往npu任务队列里提交一个event事件，必须等这个event同步了，才说明前面的npu计算都已经做完了。

#### 3.3 下一轮执行前要等谁

**下一轮即使使用完全不同的块，也会检查上一批。** `NPUModelRunner.execute_model()` 在清零或复用块之前调用 `handle_preemptions()`。这一步不要求发生抢占。

| 下一轮 Worker 到达时  | `wait_for_previous_save()` 的行为            |
| --------------- | ----------------------------------------- |
| 没有上一批任务         | 直接返回                                      |
| 上一批的 `done` 已置位 | 立即通过，清除批次引用                               |
| 上一批仍在执行         | 等待 `done`。例如第 3 ms 到达、第 10 ms 完成，就等约 7 ms |

```python
# AscendStoreConnector.handle_preemptions() 委托给 KVPoolWorker。
self.connector_worker.wait_for_previous_save()

# 下方是 KVPoolWorker.wait_for_previous_save() 的主干。
def wait_for_previous_save(self):
    save_batch = self._previous_save_batch
    if save_batch is None:
        return  # 上一轮没有待检查的批次

    send_thread = self.kv_send_thread
    while True:
        send_thread.raise_if_failed()  # 定期检查线程是否异常
        if save_batch.done.wait(timeout=SAVE_BATCH_FAILURE_POLL_INTERVAL_S):
            break  # 若事件早已置位，这里立即通过

    self._previous_save_batch = None  # 本轮后续检查无需重复等待
```

**块引用单独管理。** 普通 Bulk 的批次等待发生在 Worker 侧，Scheduler 可能已安排下一轮。`wait_for_previous_save()` 不负责释放请求的块，普通保存也不依赖 `finished_sending` 逐请求释放。

对显式 `boundary_puts` 来源和部分滑动窗口注意力（SWA）组，`InFlightSaveBlockTracker` 还会用 `block_pool.touch()` 额外持有引用。Worker 通过 `completed_events` 上报 `event_id`，Scheduler 收齐预期数量的确认后才释放额外引用。这里的 `event_id` 是跨进程跟踪用的编号，与上面的两种 Event 分开理解。（本次未关注特殊模型路线）

特殊块　`in_flight_save_blocks.py:18` · `pool_scheduler.py:912`

源码定位　`kv_transfer.py:771` · `vllm_ascend/worker/v2/model_runner.py:837` · `ascend_store_connector.py:409` · `pool_worker.py:962`

## 四、Layerwise 逐层传输

`use_layerwise=True` 时，REQ1 仍从 K1 读到 ID 3，REQ2 仍写回三个完整块。**外部按块标识，传输按层推进。** 本章使用 Mooncake `block_key`，主流程关闭 `layerwise_offload`。

### 1. 在 forward 前准备读写任务

#### 1.1 开启 GET 和 PUT 会话

接着[调度侧的可读性查询](#2.2%20Layerwise%20在调度侧查可读性)，本轮 REQ1 算 5 个 token、REQ2 算 13 个。**进入 forward 前先开会话、建任务。第一笔数据拷贝由 Attention 触发。**

```mermaid
sequenceDiagram
    participant A as ActiveKVConnector
    participant C as AscendStoreConnector
    participant W as 逐层 Worker
    participant M as Mooncake
    A->>C: pre_forward 中绑定本轮计划
    C->>W: prepare_layerwise_step
    W->>W: 重置层号和预取起点
    W->>W: process_layer_data
    W->>M: batch_get_start 为 REQ1 打开 K1
    W->>M: batch_put_start 为 REQ2 准备 P0、P1、P2
    W->>W: 先建逐层 PUT 任务，再建 GET 任务
    W-->>C: 读写任务已准备好
    C-->>A: 绑定完成
    Note over A,M: 尚未传输各层 KV，Runner 接下来进入 forward
```

`bind_connector_metadata()` 触发准备工作，`current_layer` 和 `next_layer_to_submit` 都从 0 开始。`LayerwiseKVPoolWorker.start_load_kv()` 在此版本直接返回。下面展开 `process_layer_data()`，其中 `self._data_plane` 是 `BlockKeyDataPlane`。（GVA路径本次没分析）

```python
# LayerwiseKVPoolWorker.process_layer_data() 的单组简化版
self.layer_load_tasks = [[] for _ in range(self.num_layers)]  # 每层一个 GET 列表
self.layer_save_tasks = [[] for _ in range(self.num_layers)]  # PUT 单独建表

self._data_plane.prepare_sessions(requests)  # 单组路径就地填写请求的 key 并准备会话
for layer in range(self.num_layers):
    self._process_save_for_layer_batch(requests, layer, 0, layer)  # 收集可保存的块
self._build_shared_save_data()  # 各层共用保存映射

for layer in range(self.num_layers):
    self._process_load_for_layer_batch(requests, layer, 0, layer)  # 收集需要恢复的块
self._build_shared_load_data()  # 各层共用加载映射
```

源码定位　`ascend_store_connector.py:418` · `layerwise/pool_worker.py:620, 664, 1561` · `layerwise/planes/block_key.py:78, 102`

#### 1.2 把一个 batch 拆成逐层任务

普通 Eager 路径用一次 forward 处理这 18 个 token。模型逐层处理整批输入，各请求按自己的块表读取历史 KV。**计算名单、GET 名单和 PUT 名单可以不同。**

| 任务方向 | 请求 | 请求内的逻辑块范围 | key 与物理 ID 的配对 |
| --- | --- | --- | --- |
| GET | REQ1 | `[1, 2)`，只有 B1 | `K1 → 3` |
| PUT | REQ2 | `[0, 3)`，包含 B0、B1、B2 | `7 → P0`、`2 → P1`、`9 → P2` |

REQ1 的 `load_block_keys` 为 `[None, "K1"]`，下标 0 对应本地已有的 B0。下面以第 0 层为例，沿着任务从构造到进入接收线程的顺序读。

| 源码对象                | 看它回答什么问题            | 本轮第 0 层的例子                 |
| ------------------- | ------------------- | -------------------------- |
| `LayerBlockRange`   | 这个请求要动哪段逻辑块？        | REQ1 从块下标 1 到 2，不含 2       |
| `LayerTransferTask` | 当前层、当前组有哪些请求范围？     | GET 任务内有 REQ1 的一条范围        |
| `SharedBlockData`   | 有哪些跨层相同的 key 和本地块号？ | GET 共用 `K1 → 3`，PUT 另有一份映射 |
| `LayerLoadTask`     | 接收线程处理哪一层，开工前要等谁？   | 入队时封装层号、传输任务列表和同步条件        |

```mermaid
flowchart TB
    A["REQ1 的加载范围 B1"] --> B["第 0 层 GET 任务"]
    A --> C["第 1 层 GET 任务"]
    A --> D["其余层 GET 任务"]
    B --> S["共用映射 K1 到 ID 3"]
    C --> S
    D --> S
    S --> F["结合层号计算读写地址"]
    classDef shared fill:#DDF5ED,stroke:#318577,color:#123F36
    class S shared
```

`_process_load_for_layer_batch()` 先在请求循环内收集范围，退出循环后再创建非空的层任务。以单组、每层都有任务为例，若 10 个请求各需加载 5 个连续块，32 层会生成 **32 个 GET 传输任务**。每个任务含 10 个范围，合计搬 50 个块的当前层数据。后端还可按字节数或块数分批调用。

`_build_shared_load_data()` 取该组第一个有效任务，把逻辑范围展开，按相同下标配对 key 与物理 ID，再让其余层引用同一份结果。这里只共享 CPU 上的映射表。HBM 中不同层仍然各有空间。

源码定位　`layerwise/planes/block_key.py:181` · `layerwise/pool_worker.py:1299, 1409, 1446` · `layerwise/metadata.py:134` · `layerwise/kv_transfer.py:377` · `metadata.py:1337`

### 2. 逐层 GET，预取并等待当前层

#### 2.1 Attention 触发预取窗口

从第二章的 `self.model(**model_inputs)` 继续向下。这里以 DeepSeek 普通 MLA 的 Prefill 为例，预取层数设为 2。**模型首次进入 L0 时提交 L0、L1、L2，模型只等 L0。**

```mermaid
sequenceDiagram
    participant A as MLA Attention
    participant C as AscendStoreConnector
    participant W as 逐层 Worker
    participant Q as 接收队列
    Note over A,W: 模型线程进入 L0
    A->>C: wait_for_layer_load(L0)
    C->>W: 去重后调用 wait_for_layer_load()
    W->>Q: 依次放入 L0、L1、L2
    W->>W: 只等 L0 的结束信号
    W-->>C: 检查接收线程异常后返回
    C-->>A: 返回 Attention 等待钩子
    A->>A: 记录预取事件，再继续 L0 计算
    Note over A,W: 模型线程进入 L1
    A->>C: wait_for_layer_load(L1)
    C->>W: 处理新的物理层
    W->>Q: 只补交 L3
    W->>W: 只等 L1，已完成就直接通过
```

`LayerwiseKVPoolWorker._submit_ready_layer_loads()` 按预取窗口入队。`current_layer` 是当前层，`next_layer_to_submit` 是下一个尚未尝试提交的层。表中假设 32 层都有 GET 任务。

| 当前层 | 窗口覆盖 | 新入队 | 下次从哪层提交 | 模型等谁 |
| --- | --- | --- | ---: | --- |
| L0 | L0～L2 | L0、L1、L2 | 3 | L0 |
| L1 | L1～L3 | L3 | 4 | L1 |
| L2 | L2～L4 | L4 | 5 | L2 |
| L29 | L29～L31 | L31 | 32 | L29 |
| L30 | L30～L31 | 无 | 32 | L30 |
| L31 | L31 | 无 | 32 | L31 |

`recv_thread.add_request()` 把 `LayerLoadTask` 放进 FIFO。一个接收线程顺序取任务，入队三层不等于三层 GET 同时执行。具体等待关系见[本层完成信号与预取 Gate](#2.3%20区分本层完成信号与预取%20Gate)。

**定位模型侧入口。** 下列调用树保留从模型到自定义算子的路径。不同模型的钩子位置可以不同，使用历史 KV 前都要检查本层加载结果。

```text
GPUModelRunner.execute_model()
└─ self.model(**model_inputs)
   └─ DeepseekV2ForCausalLM.forward()
      └─ DeepseekV2Model.forward()                   # Ascend 适配后的逐层循环
         └─ DeepseekV2DecoderLayer.forward()
            └─ DeepseekV2MLAAttention.forward()
               └─ AscendMultiHeadLatentAttention.forward()
                  └─ torch.ops.vllm.mla_forward()   # 自定义算子分派到 mla_forward
                     └─ AscendMLAImpl.forward()
                        ├─ _mla_preprocess()         # 读取本层 KV 前进入等待钩子
                        └─ 输出投影后进入保存钩子
```

`wait_for_kv_layer_from_connector()` 通过 `get_kv_transfer_group()` 找到执行侧的 `AscendStoreConnector`。此时已在模型 forward 内。

```python
# attention/mla_v1.py · AscendMLAImpl._mla_preprocess() 中的调用点
wait_for_kv_layer_from_connector(layer_name)  # 例如当前层 L0

# attention/utils.py · 进入上面的辅助函数后，省略禁用和无元数据时的提前返回
connector = get_kv_transfer_group()  # 取执行侧 Connector
forward_context = get_forward_context()
prefetch_gate_ready = False
for layer_connector in _kv_layer_transfer_connectors(
    connector, forward_context.no_compile_layers.get(layer_name)
):
    layer_connector.wait_for_layer_load(layer_name)  # 提交预取，只等当前层
    prefetch_gate_ready |= _supports_attention_prefetch_gate(layer_connector)

if prefetch_gate_ready:
    record_attention_load_kv()  # 当前层返回后，才记录允许后续预取的设备事件
```

```python
# ascend_store_connector.py · AscendStoreConnector.wait_for_layer_load() 方法节选
# Bulk 在方法开头直接返回。以下仅展开普通 Layerwise 路径，省略草稿层分支。
worker = cast(LayerwiseKVPoolWorker, self.connector_worker)
layer = worker._extract_physical_layer_index(layer_name)  # 将层名转换成物理层号
if self._loaded_layer != layer:
    worker.wait_for_layer_load()  # Worker 依据自己的 current_layer 操作任务表
    self._loaded_layer = layer    # 防止同一物理层重复提交
```

```python
# _submit_ready_layer_loads() 的普通单组主干。上界包含在窗口内。
window_end = min(self.current_layer + self.num_prefetch_layers, self.num_layers - 1)
while self.next_layer_to_submit <= window_end:
    layer_id = self.next_layer_to_submit       # 取下一个尚未检查的层
    self.next_layer_to_submit += 1             # 推进一次，避免重提
    if submit_layer_load(layer_id, compute_boundary):
        compute_boundary = None                # 普通路径中本来就为 None
```

源码定位　`vllm_ascend/patch/worker/patch_deepseek_v2.py:422` · `vllm/model_executor/models/deepseek_v2.py:1186, 1321, 1906` · `vllm_ascend/ops/mla.py:306, 324` · `vllm_ascend/attention/mla_v1.py:3610, 3783` · `vllm_ascend/attention/utils.py:694` · `ascend_store_connector.py:461` · `layerwise/pool_worker.py:1682, 1717`

#### 2.2 计算对象偏移和 HBM 地址

接收线程取出 `LayerLoadTask` 后，`KVCacheStoreLayerRecvingThread._handle_request()` 按 `use_key_major_ranges` 进入 `_handle_range_layer_task()`。通过同步检查后，`LayerBatchBuilder.build_addrs()` 算出地址，`_handle_range_request()` 再分批调用 `batch_copy_get()`。

**从 Mooncake 读时，在一个块里找当前层。从 HBM 定位时，在当前层里找物理块。**

继续用 REQ1 的 `K1 → ID 3`。假设 32 层，每层每块只有一个 80 B 的有效数据段，外部紧密排列。本地每个物理块起点相距 100 B，其中 20 B 是间隔。L0、L1、L2 的 HBM 基址分别为 10000、20000、30000。所有地址和长度都按字节计，区间右端不包含在内。

```mermaid
flowchart TB
    K["Mooncake 对象 K1"] --> O["跳过 L0 和 L1 共 160 B"]
    O --> S["K1 内的起始偏移为 160 B"]
    L["L2 基址 30000"] --> H["物理 ID 3 乘步长 100 B"]
    H --> D["目标地址 30300"]
    S --> G["GET 复制 80 B"]
    D --> G
    G --> R["L2 的块 3 已写入"]
    classDef pool fill:#E1F2FF,stroke:#377CA0,color:#13364E
    classDef mem fill:#DDF5ED,stroke:#318577,color:#123F36
    class K,O,S pool
    class L,H,D,R mem
```

| 要算的量             | 计算过程                 | L2 的结果                    |
| ---------------- | -------------------- | ------------------------- |
| `offsets`，外部起点   | 前面各层有效长度之和，再加层内段偏移   | `80 + 80 + 0 = 160`       |
| `buffers`，HBM 起点 | 本层该段基址 + 物理块号 × 本地步长 | `30000 + 3 × 100 = 30300` |
| `sizes`，拷贝长度     | 本层该段的有效字节数           | `80`，不复制填充                |

Worker 注册 KV Cache 时从张量的 `data_ptr()`、步长和元素大小得到布局。`build_addrs()` 取出当前层的描述项，按下式批量计算。`base_offset` 是布局数组的下标，`layer_object_offset` 才是对象内的字节偏移。

```python
# LayerBatchBuilder.build_addrs() 的 block_key 分支节选
layer_object_offset = int(self._block_len_np[:base_offset].sum())  # 前面所有段的有效长度
offsets = (layer_object_offset + layer_inner_offsets).tolist()     # 本层各段在外部的起点
sizes = layer_block_len.tolist()                                 # 各段实际搬运长度
all_buffers = (
    layer_base_addrs + shared.block_ids_arr[:, None] * layer_block_stride
).tolist()  # 对每个本机块号，分别计算这一层各段的地址
```

接收线程把结果按 key 分批交给后端。下面两种布局是互相独立的示例。

```python
# 单段布局。读取 K1 的 [160, 240)，写入本地 [30300, 30380)。
self.m_store.batch_copy_get(["K1"], [[30300]], [[80]], [[160]])

# 如果本层的 K、V 分为两段，各 40 B，目标基址分别是 30000 和 40000。
# K 分段读 [160, 200)，V 分段读 [200, 240)，两段仍属于同一个外部对象。
self.m_store.batch_copy_get(["K1"], [[30300, 40300]], [[40, 40]], [[160, 200]])
```

二维列表的外层按 key 排列，内层按这个 key 在本层的各段排列。实际模型可能每层长度不同，也可能合并相邻的段。不能把 `层号 × 固定大小` 当成通用公式。

源码定位　`pool_worker.py:691` · `kv_transfer.py:363` · `layerwise/kv_transfer.py:447, 955, 970, 999, 1017, 1055` · `backend/mooncake_backend.py:737`

#### 2.3 区分本层完成信号与预取 Gate

**① 接收线程告诉模型，L0 的 GET 已结束。② 模型线程给接收线程放行，允许预取后续层。** 图、表和代码中的 ①～④ 用来对应信号，同一个编号可以出现在等待和通知两端。下标 `[0]` 表示 L0。

```mermaid
sequenceDiagram
    participant R as 模型线程
    participant T as 接收线程
    participant N as NPU 计算流
    R->>T: 依次入队 L0、L1、L2
    R->>R: ① 等待 L0 完成事件
    T->>T: L0 不等 Gate，执行 GET
    T-->>R: ① layer_load_finished_events[0].set()
    T->>T: ② 取出 L1，等待 load_gate
    R->>R: ① wait 返回，检查线程异常
    R->>N: ② record_attention_load_kv 记录事件
    R-->>T: ② 事件已记录，唤醒接收线程
    par 模型继续计算
        R->>N: 提交 L0 后续计算
    and 接收线程继续预取
        T->>N: ② synchronize 等计算流到达记录点
        N-->>T: ② 可以开始预取
        T->>T: 依次 GET L1、L2
    end
```

| 图中信号                              | 谁发出                    | 谁等待，等到后做什么                        | Java 类比                                       |
| --------------------------------- | ---------------------- | --------------------------------- | --------------------------------------------- |
| ① `layer_load_finished_events[0]` | 接收线程在 L0 任务结束时 `set()` | 模型线程的 `wait()` 返回，检查异常后继续         | `CountDownLatch(1)`，Python Event 还可 `clear()` |
| ② `load_gate`                     | 模型线程记录设备事件，通知接收线程      | 接收线程先拿到事件，再等 NPU 到达记录点，随后加载 L1、L2 | 先用 `Condition` 等到一个 `Future`，再等它完成            |

**为什么 L0 不等 ②？** 模型线程要先收到 ① 才会记录 ②。若接收线程读 L0 之前也要等 ②，双方就会一直互等。

本例中 L1 和 L2 共用一个 Gate。图中画的是接收线程先取到 L1 的情况。若 Gate 已放行，接收线程可以直接加载。预取只需等 NPU 到达记录点，无需等 L0 的 Attention 全部算完。进入 L1 后新提交的 L3 使用新的 Gate。

**① 的两端**　即使接收线程遇到异常，`finally` 也会发出结束信号，所以模型线程在等待结束后仍要检查异常。

```python
# layerwise/pool_worker.py · LayerwiseKVPoolWorker.wait_for_layer_load()
self._submit_ready_layer_loads(compute_boundary)  # 到 L0 时先提交 L0、L1、L2
if should_wait:
    # ① 模型线程只等当前层。超时后检查接收线程，再继续等待。
    while not self.layer_load_finished_events[self.current_layer].wait(timeout=10):
        self.kv_recv_thread.raise_if_failed()
    self.kv_recv_thread.raise_if_failed()  # 即使事件已置位，仍需排除后台异常
```

```python
# layerwise/kv_transfer.py · 接收线程 _handle_range_layer_task() 的 finally 块
if not self.layer_load_finished_events[layer_id].is_set():
    self.layer_load_finished_events[layer_id].set()  # ① 接收线程唤醒模型线程
self.request_queue.task_done()                       # 这项队列任务已处理结束
```

**② 的两步等待**　模型线程在 `wait_for_kv_layer_from_connector()` 内调用 `record_attention_load_kv()`。接收线程在 `AttentionLoadGate.wait()` 中依次通过下面两个等待点。

```python
# attention_fence.py · 接收线程上的 AttentionLoadGate.wait()，省略超时分支
with self._condition:
    while self._event is None:
        self._condition.wait()  # ② 先等模型线程记录设备事件并通知
    event = self._event
event.synchronize()             # ② 再等 NPU 计算流实际到达记录点
```

预取窗口决定提前提交的层数，Gate 控制后续层 GET 的启动时机。移除 Gate 只会放宽启动时机。调节预取层数时要同时观察首 token 延迟、吞吐量和通信带宽争用。


源码定位　`layerwise/pool_worker.py:1686, 1787, 1817` · `layerwise/kv_transfer.py:1007, 1038` · `vllm_ascend/attention/utils.py:707, 710` · `attention_fence.py:28, 39, 54, 82`

### 3. 逐层 PUT，写完再发布

#### 3.1 每层计算后提交写入

**③ 标记本层 KV 何时可读，④ 标记本层保存任务何时结束。** 这里跟踪 REQ2 的 L2，所以下标是 `[2]`。P0、P1、P2 已开启写入会话，每个对象共 `32 × 80 = 2560 B`，本层各写 80 B。

```mermaid
sequenceDiagram
    participant R as 模型线程
    participant N as NPU 计算流
    participant T as 发送线程
    participant M as Mooncake
    R->>N: 提交 L2 输出投影
    R->>N: ③ sync_save_events[2].record()
    R->>T: 入队 L2 的保存任务
    par 模型推进到下一层
        R->>R: 进入 L3，按需等待 L3 的 GET
    and 后台处理 L2 的 PUT
        T->>T: build_addrs 计算三段源地址
        T->>N: ③ 等待 L2 保存事件完成
        N-->>T: ③ 可以读取 L2 的 HBM
        T->>M: batch_copy_put 写入三个对象的 L2
        M-->>T: 返回本层各 key 的结果
        T->>T: ④ layer_save_finished_events[2].set()
        T->>T: task_done 让未完成任务数减一
    end
    Note over T,M: ④ 只表示本层任务结束，完整对象仍未发布
```

| 图中信号                              | 谁发出                     | 谁等待，等到后做什么                                 | Java 类比                 |
| --------------------------------- | ----------------------- | ------------------------------------------ | ----------------------- |
| ③ `sync_save_events[2]`           | 模型线程在 NPU 流上 `record()` | 发送线程等 `synchronize()` 返回，才从 HBM 读取 L2 的 KV | 等设备队列中一个已提交的标记执行完       |
| ④ `layer_save_finished_events[2]` | 发送线程处理完 L2 任务后 `set()`  | 普通路径模型可直接进 L3。开启共享槽时，接收线程复用该槽前要等 ④         | 本层的 `CountDownLatch(1)` |

**④ 画成发送线程指向自己的箭头**，因为它只设置本层的完成标志。谁会等它，见[共享槽复用](#5.%20共享槽复用（可选）)。其他请求能否读到整个对象，还要看[最后一层的提交结果](#3.2%20最后一层提交可读对象)。

| 调用位置 | 代码路径 |
| --- | --- |
| 模型线程 | `AscendMLAImpl.forward()` 在输出投影后调用 `maybe_save_kv_layer_to_connector()`，经 `AscendStoreConnector.save_kv_layer()` 进入 `LayerwiseKVPoolWorker.save_kv_layer()` |
| 发送线程 | `KVCacheStoreLayerSendingThread._handle_request()` 进入 `_handle_range_layer_tasks()`，由 `_handle_range_request()` 等待设备并写入 |

```python
# 模型线程 · _submit_layer_save()，省略去重与任务登记
self.sync_save_events[layer_id].record()  # ③ 在 NPU 计算流上记录本层写入进度
tasks = self.layer_save_tasks[layer_id]
if tasks:
    send_thread.add_request(tasks)  # 只入队任务描述，不复制 HBM 数据
else:
    self.layer_save_finished_events[layer_id].set()  # ④ 无任务时由模型线程置位
```

发送线程也用 `build_addrs()`。和 GET 相比，HBM 地址现在是数据源，外部偏移是写入位置。L2 的第一个块从本地 `30000 + 7 × 100 = 30700` 读出，写入 `P0` 的 `[160, 240)`。

```python
# 发送线程处理 L2，实际按配置分批。这里用一次调用展示 REQ2 三个完整块。
self.sync_save_events[2].synchronize()  # ③ 等 NPU 写好 L2 的 KV
results = self.m_store.batch_copy_put(
    ["P0", "P1", "P2"],              # 三个不同的目标对象
    [[30700], [30200], [30900]],     # 对应本地块号 7、2、9
    [[80], [80], [80]],              # 每个对象本层各写 80 B
    [[160], [160], [160]],           # 三个对象都从 L2 的起点写
)
```

```python
# 发送线程 · _handle_range_layer_tasks() 的 finally 块
self.layer_save_finished_events[layer_id].set()  # ④ 本层处理结束，可能有失败的 key
transfer_tasks.clear()
self.request_queue.task_done()  # 单独更新队列计数，最后一层按整个队列等待
```

源码定位　`layerwise/pool_worker.py:1615–1624` · `layerwise/kv_transfer.py:646, 663, 727–730`

#### 3.2 最后一层提交可读对象

**判断其他请求能否命中，要看这个 key 是否提交成功。** 发送线程在组内最后一层调用 `batch_commit()`，Mooncake 将它映射为 `batch_put_session_end`。调度侧用 `batch_is_readable()` 查询。

```mermaid
stateDiagram-v2
    state "写入会话已开启" as Open
    state "逐层写入中" as Filling
    state "最后一层已写完" as Complete
    state "已发布，可供命中" as Ready
    state "撤销未完成的对象" as Revoked
    [*] --> Open : batch_put_start
    Open --> Filling : 写入 L0
    Filling --> Filling : 继续写后续层
    Filling --> Complete : L31 写完
    Complete --> Ready : batch_commit 成功
    Filling --> Revoked : 拷贝失败
    Complete --> Revoked : 提交失败
```

假设 L2 写 P1 失败，P0、P2 始终成功。本例关闭 `layerwise_offload`，即 `raise_on_transfer_failure=False`。

| 时点 | P0 与 P2 | P1 |
| --- | --- | --- |
| L2 写入返回后 | 保留，后续层继续写 | 尝试 `batch_revoke()`，移出待写集合 |
| L31 写入完成后 | 分别提交 | 跳过提交 |
| 新实例查同一前缀 | 连续命中 P0 的 4 个 token | 缺少 P1，不能把 P2 算入前缀 |

```python
# layerwise/kv_transfer.py · _handle_range_request()，仅展开单组正常返回路径
# results 为本层写入返回码，和 active_keys 一一对应。
failed_keys = [key for key, result in zip(active_keys, results, strict=True) if result < 0]
if failed_keys:
    self._revoke_range_keys(failed_keys)                  # 尝试撤销失败的写入会话
    self._active_put_keys.difference_update(failed_keys)  # 后续层不再写这些对象

# 单组下最后一层才提交。此处省略提交结果校验和异常处理。
if layer_id == self.final_layer_id:
    active_keys = [key for key in req_meta.keys if key in self._active_put_keys]
    if active_keys:
        commit_results = self.m_store.batch_commit(active_keys)  # 返回每个 key 的提交结果
```

源码定位　`layerwise/pool_worker.py:539, 994, 1606` · `layerwise/planes/block_key.py:116` · `vllm_ascend/attention/mla_v1.py:3822` · `ascend_store_connector.py:500` · `layerwise/kv_transfer.py:638, 674, 697, 732` · `backend/mooncake_backend.py:703, 728` · `vllm_ascend/attention/utils.py:730`

### 4. 最后一层如何结束读写会话

只看 L31。本例是最后一个 Prefill Chunk，REQ1 是 K1 的最后一个持有者。**读会话在 L31 使用 HBM 前就能结束，写会话要等最后一层写入后才能提交。**

```mermaid
sequenceDiagram
    participant G as 接收线程
    participant R as 模型线程
    participant T as 发送线程
    participant M as Mooncake
    G-->>R: L31 的 GET 结束，K1 已在 HBM
    R->>R: wait_for_layer_load 检查结果
    R->>M: 最后一个持有者释放 K1，batch_get_end
    R->>R: 从 HBM 读取历史 KV，计算 L31
    R->>T: 记录保存事件，入队 REQ2 的 L31
    R->>R: 等全部发送任务处理完成
    T->>T: 等待 L31 的设备事件
    T->>M: batch_copy_put 写入最后一层
    M-->>T: 返回各 key 的写入结果
    T->>M: batch_commit 提交有效 key
    M-->>T: 返回逐 key 提交结果
    T->>T: 处理结果，执行 task_done
    T-->>R: 发送队列未完成任务数归零
    R->>R: 清理完成事件，结束本轮逐层保存
```

| 收尾位置 | 等待条件 |
| --- | --- |
| `wait_for_layer_load()` 内的 `finish_sessions()` | 最后一个 Prefill Chunk 的各层 GET 结束后，请求释放读取引用。若还有其他持有者，K1 的读会话继续保留 |
| `save_kv_layer()` 内的 `_wait_for_final_layer_save()` | 默认等待所有发送任务处理完，包括已出队但仍在写的任务。即使 L31 没有 PUT，也要等前面各层 |
| forward 后的 `wait_for_save()` | 普通逐层路径已经提交过保存任务，这里不会再次写入 |

本例使用 `kv_both`，`save_kv_layer()` 负责推进 `current_layer`。支持延迟等待的配置可用 `VLLM_ASCEND_LW_DEFER_LAST_SAVE=1` 把最后的等待移到下一轮，本例关闭。

源码定位　`layerwise/pool_worker.py:928, 1667, 1846, 1853` · `layerwise/planes/block_key.py:89` · `ascend_store_connector.py:523`

### 5. 共享槽复用（可选）

上面的 `SharedBlockData` 只共享 CPU 上的映射表。若开启共享槽，`LayerwiseCachePlanner` 还会按模型布局和步长规划可供不同层轮流使用的 HBM 缓冲区。

假设 L3 要覆盖 L0 用过的槽。接收线程在 `_wait_for_reuse_saves()` 中先检查 ④，再检查 ③。这里复用的是 L0 的槽，所以两个数组都取下标 0。

| 顺序  | L3 要等什么                                    | 防止什么问题          |
| --- | ------------------------------------------ | --------------- |
| 1   | ④ L0 的 `layer_save_finished_events[0]` 已置位 | 发送线程仍在读取 L0 的数据 |
| 2   | ③ L0 的 `sync_save_events[0]` 已在设备流上完成      | NPU 仍在使用 L0 的数据 |

即使 L0 没有待写的 key，第一项直接置位后仍需检查第二项。满足复用条件后，若 L3 还带有 `load_gate`，接收线程再等待预取许可。

源码定位　`layerwise/cache_planner.py:92` · `layerwise/kv_transfer.py:985`

## 五、命中失效与失败处理

### 1. 为什么查到的 KV 仍可能读不到

Lookup 和 GET 是两次独立调用。ID 3 的本地引用能保住写入位置，无法保证外部 `K1` 直到 GET 时仍可读。即使之前命中，Worker 仍要检查加载结果。

以 REQ1 为例，查询返回 8 只说明当时找到了 B0、B1。若 K1 在查询后、实际取得数据前已不可用，仍要按加载结果处理。反过来看 REQ2，只有成功写回的块才有机会被后续请求复用。

| 观察到的信号 | 可以确定什么 | 还要检查什么 |
| --- | --- | --- |
| 查询返回 8 | 本次查到了可复用前缀 | B1 的 GET 最终是否成功 |
| Bulk 接收完成或 Layerwise 本层事件置位 | 对应接收任务结束 | 错误信息和无效块号 |
| Bulk 的 `save_batch.done` 置位 | 发送线程处理完这一批 | 每个 key 的 PUT 返回值 |
| Layerwise 一层 PUT 成功 | 当前层数据已写入 | 其余层和最终提交是否成功 |

### 2. 三条路径如何报告加载失败

假设 B1 最终没有加载成功。先看失败在哪个阶段被发现，再看 Scheduler 如何处理请求。

- **Bulk 同步 GET**　REQ1 可能已参与 forward。`update_from_output()` 识别受影响请求，跳过它的本轮正常输出处理。
- **Bulk 异步 GET**　REQ1 仍在等待。`finished_recving` 表示接收任务结束，可能同时带有失败信息。Scheduler 先处理无效块或失败请求，再处理完成通知。
- **Layerwise 逐层 GET**　若 `batch_get_start` 失败，清除失败条目并记录无效块。若 `batch_copy_get` 对 K1 返回负值，标记本机 ID 3 无效，后续层跳过该条目。`finally` 也会发送本层结束信号。线程异常由 `raise_if_failed()` 检查，普通单组的无效块还会反馈给 Scheduler。

源码定位　`layerwise/kv_transfer.py:974`

### 3. 终止请求或回退到有效前缀

以 REQ1 的 B1 加载失败为例。普通单组路径上报 `invalid_block_ids={3}`。Scheduler 根据请求块表 `[8, 3, …]` 找到 **ID 3 对应的逻辑下标 1**。

| `kv_load_failure_policy` | REQ1 的处理 |
| --- | --- |
| `fail`（当前版本默认） | 请求以 `FINISHED_ERROR` 结束。同步路径还会从前缀缓存中剔除无效块及依赖它的后续块。 |
| `recompute` | 本例保留 B0 的 4 个有效位置，从 B1 起重算。原来计划计算 5 个 token，现在需计算 `13 − 4 = 9` 个。 |

回退位置使用逻辑下标乘以块大小，即 `1 × 4 = 4`。若误用物理 ID 3，得到的 12 没有请求前缀上的含义。此处按普通单组模型说明，当前版本的 Ascend 对 Hybrid 模型限制了 `recompute`。

源码定位　`backend/mooncake_backend.py:646, 805` · `vllm/v1/core/sched/scheduler.py:2444, 2481, 4008` · `vllm/config/kv_transfer.py:117` · `vllm_ascend/platform.py:1553`

## 六、路径对照与源码自查

### 1. 三条加载路径的等待位置

| 观察点 | Bulk 同步 GET | Bulk 异步 GET | Layerwise |
| --- | --- | --- | --- |
| REQ1 本轮参与计算 | 是，算 5 个 | 否，先保留块 | 是，算 5 个 |
| 本轮计算总量 | 18 | 13 | 18 |
| 谁启动 GET | Runner 在 forward 前 | 普通路径在 post_forward 入队 | Attention 钩子触发预取 |
| 加载粒度 | 完整块 | 完整块 | 多个块在当前层的字节段 |
| 等待位置 | 当前 forward 之前 | 请求跨轮等待，其他请求可运行 | 每层读历史 KV 之前 |
| REQ2 何时提交 PUT | forward 后 | forward 后 | 每层 Attention 的保存钩子 |
| 何时确认后台保存结束 | 下一轮 Worker 入口 | 下一轮 Worker 入口 | 默认在最后一层等发送队列处理完 |
| 最容易混淆 | 命中后仍要 GET | 收到通知后仍要调度 | 当前层就绪与完整对象发布是两个时点 |

### 2. 按现象定位等待点

- 请求留在 `kv_holding_waiting` 时，查[异步加载的完成记录](#2.3%20Scheduler%20收到结果后恢复调度)。
- 下一轮 Worker 执行前停住时，查[上一批保存是否结束](#3.3%20下一轮执行前要等谁)。
- 模型卡在 `wait_for_layer_load()` 时，查[本层任务是否已提交](#2.1%20Attention%20触发预取窗口)和[本层完成信号](#2.3%20区分本层完成信号与预取%20Gate)。
- 接收线程取出预取任务后没有发起 GET 时，查[预取 Gate](#2.3%20区分本层完成信号与预取%20Gate)和[共享槽的复用依赖](#5.%20共享槽复用（可选）)。
- 逐层写入的对象还无法命中时，查[写入结果和最终提交](#3.2%20最后一层提交可读对象)。

### 3. Bulk 断点与单元测试

| 想确认的问题 | 建议断点 | REQ1 或 REQ2 的预期值 |
| --- | --- | --- |
| 查到多少，实际要拿多少 | `pool_scheduler.py:368` | REQ1 外部前缀 8，实际加载 4 |
| 谁决定写到 HBM 哪里 | `pool_scheduler.py:406` | REQ1 的 B1 对应 ID 3 |
| 没进 running 也能下发吗 | `pool_scheduler.py:762` | REQ1 在传输计划中 |
| 本轮在哪里发起 GET | `vllm/v1/worker/gpu/kv_connector.py:173` / `vllm/v1/worker/gpu/kv_connector.py:226` | 同步走前者，纯异步走后者 |
| HBM 写好了，谁还没收到通知 | `kv_transfer.py:1236` / `vllm/v1/core/sched/scheduler.py:3914` | 两端先后出现 REQ1 |
| 什么时候能正常计算 | `vllm/v1/core/sched/scheduler.py:3865` | 有效前缀 8，剩余 5 |
| PUT 是否成功 | `kv_transfer.py:808` | REQ2 首次成功后保存进度为 12 |
| 下一轮因何等待 | `pool_worker.py:972` | 检查 `save_batch.done` |

**Bulk 单元测试**

- 模拟异步接收完成（`vllm/tests/v1/core/test_scheduler.py:3976`） 展示请求在等待队列中、返回空计算结果、再收到 `finished_recving` 的顺序。
- 模拟异步 GET 失败（`vllm-ascend/tests/ut/distributed/ascend_store/test_pool_worker.py:2333`） 验证 Worker 会记录加载失败的本机块号。
- 提交 PUT 后不等队列清空（`vllm-ascend/tests/ut/distributed/ascend_store/test_pool_worker.py:2404`） 验证普通 HBM 路径保留批次标记，提交时不调用 `queue.join()`。

### 4. Layerwise 断点与单元测试

| 想确认的问题           | 建议断点                                                                                                                                        | 本例预期                        |
| ---------------- | ------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------- |
| 为什么没有走 Bulk 查询线程 | `layerwise/pool_scheduler.py:379` | 调度侧检查外部连续前缀 |
| forward 前准备了什么 | `layerwise/pool_worker.py:1584` | GET 看 REQ1，PUT 看 REQ2 |
| 层号和块号如何对应 | `layerwise/kv_transfer.py:416` | GET 配对 K1 和 ID 3 |
| 第一笔 GET 从哪里来 | `layerwise/pool_worker.py:1815` | L0 提交 L0、L1、L2，等 L0 |
| 为何取出 L1 后尚未拷贝 | `layerwise/kv_transfer.py:1007` | 检查 L0 钩子记录的 Gate |
| L2 是否写对了 HBM | `layerwise/kv_transfer.py:467` | K1 从对象偏移 160 读 80 B 到 30300 |
| PUT 是否可安全读 HBM | `layerwise/kv_transfer.py:646` | NPU 已执行到这层保存记录点 |
| 哪些 key 真正可读 | `layerwise/kv_transfer.py:680` | P0、P1、P2 分别检查提交结果 |

**Layerwise 单元测试**

- 跨层对象偏移　`vllm-ascend/tests/ut/distributed/ascend_store/test_mooncake_layerwise.py:108`
- 最后一层才提交　`vllm-ascend/tests/ut/distributed/ascend_store/test_mooncake_layerwise.py:145`
- 共享 key 的最后一个持有者释放会话　`vllm-ascend/tests/ut/distributed/ascend_store/test_mooncake_layerwise.py:365`
- Gate 切换时保留已提交任务的引用　`vllm-ascend/tests/ut/kv_transfer/test_attention_gates.py:63`

**回到最初的池化问题。** REQ1 从池里取回 K1，补上本机缺少的 4 个 token，模型只算剩下的 5 个。REQ2 则把前 12 个 token 的 KV 写成三个完整对象。以后另一台机器收到相同前缀，只要这些对象仍连续可读，就能沿相同的查询和加载路径复用它们。

[回到请求示例](#2.%20两个请求分别读写哪些块) · [调度与分发](#二、池化请求的调度与分发) · [Bulk](#三、Bulk%20整块传输) · [Layerwise](#四、Layerwise%20逐层传输) · [失败处理](#五、命中失效与失败处理)
