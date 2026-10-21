# ECSMem 在线对话接入

记录时间：2026-10-21，Asia/Shanghai。

## 本次范围

在现有 ECSMem 管理页新增独立在线对话入口。它复用 PilotDeck 的模型适配器和
ECSMem 结构化记忆模块，不启动第二个 Agent 网关，不改写原 PilotDeck 工具聊天。
本入口目前是纯文本对话，不提供工具调用、流式输出或跨对话的用户身份合并。

原有实验案例保持只作为工作副本；在线集合标记为 `Live`，每个集合对应独立对话。
同一对话关闭浏览器、重启服务后仍可继续；不同对话、用户、项目之间不共享记忆。

## 数据流

```text
用户消息 + 请求编号
  -> 持久化本轮消息、单对话写锁、幂等检查
  -> 从当前 SQLite 状态读取可用记忆
  -> 既有程序化查询规划、状态检索、执行器（包括实体画像派生）
  -> 最多 12 条召回候选 + 执行结果，注入上下文上限 16000 字符
  -> 模型生成回答（同时提供最多 4 轮近期对话）
  -> 持久化回答
  -> 模型抽取当前用户消息中的条件化事实
  -> JSON 校验、原文证据片段校验、既有事实归一化
  -> 新事实与本对话历史事实一起交给既有状态构建器
  -> 事务写入状态、历史、来源和本轮处理结果
  -> 管理列表、画像、关系图和演化链更新
```

每轮正常完成调用模型两次：回答一次，抽取一次。默认写入间隔为 1 轮。
服务端供应商适配器可能对网络错误重试，因此实际网络请求数不保证恰好为二。
抽取器额外获得前两轮上下文与最多 100 个已存条件，辅助指代和字段复用。
只有当前用户原话可作为新增证据，不把模型自己的回答自动视为用户事实。

模型抽取 JSON 中的主体、属性、范围、上下文、取值和证据进入现有
`normalizeStructuredMemoryFact` 与 `buildStructuredMemoryStates`。
来源编号和时间由服务端绑定，不接受模型伪造的来源编号。
程序校验证据是原文子串，但这并不等价于已经证明语义蕴含；抽取质量仍取决于模型。
查询规划仍采用现有程序实现，没有在本次添加模型规划器或向量检索。

## 人工修改与失败处理

- 人工修改的在线状态视为锁定覆盖，模型后续重建不会覆盖它；底层新事实仍保存。
- 修改条件后，原键与新键都受保护，避免旧状态在下一轮自动重建中重新出现。
- 人工覆盖值进入读取路径时，不带入修改前的模型历史值，避免执行器重新选回旧值。
- 停用状态不参与记忆检索。但它曾出现的消息可能仍位于近期对话中；停用不等价于删除历史或彻底遗忘。
- 本版不提供解除人工锁定的按钮，可以继续人工编辑，或新建独立对话。
- 回答失败和抽取失败分别记录；抽取失败保留回答，支持单独重试写入，不重复生成回答。
- 同一请求编号不会重复调用模型；同一对话同时只允许一轮处理，跨进程由 SQLite 唯一索引保护。
- 每个模型调用设 150 秒超时；运行租约为 10 分钟。服务中断后的过期租约会转为失败状态，不无限阻塞对话。
- 在线单条用户消息最多 6000 字符，每轮最多 30 条事实，每段对话最多 10000 条累积事实。
- SQLite 文件权限设为 0600；密钥仅从服务器配置读取，不返回前端、不写入消息或跟踪记录。

## 模型配置与启动

服务端变量：

| 参数 | 作用 |
| --- | --- |
| `ECSMEM_MODEL_CONFIG` | 已有 PilotDeck YAML 配置的绝对路径，读取其 `model` 部分 |
| `ECSMEM_CHAT_MODEL` | 回答模型 `provider/model`，默认配置中的 `memory.model` |
| `ECSMEM_EXTRACT_MODEL` | 抽取模型，默认与回答模型相同 |
| `ECSMEM_DB_PATH` | SQLite 路径，沿用之前管理端设置 |
| `ECSMEM_DEMO_PORT` | 演示端口，默认 5199 |

模型须在 YAML 的 `model.providers` 中声明。配置支持现有 `${ENV_VAR}` 凭据引用。
前端不能指定任意 API 地址或读取服务器路径。模型配置状态仅表示配置解析成功，
不是持续的网络健康检查；调用失败会记录在对应轮次。

当前部署使用已有 `tests/benchmark/configs/openai_gpt41_mini_memory.yaml`，
回答与抽取均为 `openai/gpt-4.1-mini`，端点为 `https://api.gptsapi.net`。
输出上限：回答 1024 tokens，抽取 2048 tokens；temperature=0，非流式。

在 `PilotDeck/ui` 下启动：

```bash
ECSMEM_MODEL_CONFIG=/home/wangbinrui/research_projects/agent_project/PilotDeck/tests/benchmark/configs/openai_gpt41_mini_memory.yaml npm run ecsmem:demo
```

在现有演示网页点击“新对话”。Windows SSH 端口转发仍使用 5199，无需修改。
普通 PilotDeck 服务启动时也可以传入同样的环境变量，入口仍位于 ECSMem 管理页，
而非原来的工具聊天窗口。生产服务默认数据库与独立 Demo 数据库仍是分开的。

## 文件与接口

- `ui/server/services/ecsmemModel.js`：复用模型运行时，服务端配置、抽取提示词。
- `ui/server/services/ecsmemChat.js`：在线写读编排、持久化、并发与幂等、失败恢复。
- `ui/src/components/memory/MemoryChat.tsx`：在线消息、写入状态、实际注入记录和重试。
- 新表：`live_chats`、`live_turns`、`live_facts`，与原 `collections/states/audits` 共用 SQLite。
- API：`GET /chat/config`、`POST /chat`、`GET/POST /chat/:id/turns`、`POST /chat/:id/retry`，
  均位于 `/api/ecsmem`，沿用用户与项目隔离。

## 验证结果

受控模型测试覆盖：抽取写入到下一轮注入、请求幂等、用户/项目隔离、
状态更新与历史保留、人工修改保护、停用排除、证据错误拒绝、只重试写入和并发拒绝。
浏览器测试使用独立临时数据库与测试模型，不修改演示数据、不调用外部 API。

真实 API 验证使用两条合成消息，没有上传实验数据：

| 轮次 | 输入 | 写入事实 | 召回状态 | 结果 |
| --- | --- | ---: | ---: | --- |
| 1 | My birthday is June 11. | 1 | 0 | 回答、抽取、入库成功 |
| 2 | What is the user's birthday? | 0 | 1 | 回答 June 11 |

这只是链路冒烟测试，不是性能评估，也不能单独证明回答依赖记忆而非近期对话。
受控测试另外直接断言实际注入上下文包含人工修改后的值、不包含旧值。

```bash
node --import tsx server/services/ecsmemChat.test.js
node --import tsx scripts/test-ecsmem-chat-ui.mjs
# 以下会真实调用模型，需显式配置并允许费用
ECSMEM_REAL_SMOKE=1 node --import tsx scripts/test-ecsmem-online.mjs
```

后续优先项：跨对话用户身份与 scope 生命周期、解锁人工覆盖、主 Agent 网关
记忆适配器，以及取消/后台任务管理。当前阶段不宣称这些已经实现。
