# 菜谱图 RAG：同一份图，换一种更窄的 Cypher

第九章把菜谱做成一张图，放在 Neo4j 里。食材、步骤、分类、难度都是节点，菜谱沿着有类型的边走过去。问「这道菜用什么」时，向量检索拿回来的是一段切碎的正文，图可以顺着 `REQUIRES` 把食材列出来。问「还有哪些菜用到其中几样」，就得再走一步。这种要顺着关系走的问题，才是图比纯向量多出来的部分。

这一节不换数据，节点和边还是 [nodes.csv](../../data/C9/cypher/nodes.csv) 和 [relationships.csv](../../data/C9/cypher/relationships.csv)。换的是图数据库：把同一张图写进 HydraDB，再用它能接受的 Cypher 回答几类菜谱问题。HydraDB 是一个把图存在对象存储上的图数据库，客户端走 Bolt，查询语言是 OpenCypher 的一个子集。

第九章的导入脚本用了全文索引和 APOC。这两样这里都没有。没有全文索引，就不能在库里搜菜名；这个子集里 `CONTAINS` 也会被直接拒绝。没有 APOC，就不能按 CSV 里的字符串现场造标签。节点 id 也不会自动生成，得自己给一个非负整数。这些限制把图 RAG 的管道拆开了：哪些步骤必须在图里做，哪些放在图外面更合适。

已经按第九章把 Neo4j 跑起来、问题又主要靠菜名全文或向量相似的话，继续用第九章那条链路更省事。这一节是拿同一份数据对照，不是把第九章换掉。

## 背景与动机

图在这条管道里只干一件事：从一个已经确定的点出发，沿着一种关系、一个方向，把边上的属性和对面节点的属性取出来。菜名对不对、这句话是在问食材还是在问步骤，放在 Python 里做。第九章的 `code/C9/rag_modules/graph_rag_retrieval.py` 会先把图上的实体读进缓存，再让模型把问题拆成图上的跳，那一步用到了 Neo4j 能返回整个节点、能数度数。这里没有这些能力，路由也不是模型判的，就是看问题里有没有「食材」「怎么做」这类词。说法一换，比如问「要买什么」而不是「用哪些食材」，就对不上，要么退回到整道菜的上下文，要么直接告诉你没找到。故意留得粗，是为了看见每一步在干什么。

读这一节之前，建议先看完第九章，再看 [Neo4j 简单应用](../Neo4J-Simple-Application/readme.md) 里对节点、关系和 Cypher 的介绍。下面默认这些词已经认识。

## 这张图里到底有什么

`nodeId` 已经是非负整数。咖喱炒蟹是 `201000001`，写进 HydraDB 时就用这个数当节点 `id`，不再另编一套。标签沿用 CSV 的 `labels`。`200000000` 这个点的名字是「菜谱」，它是概念节点，不是一道菜。按名字找菜时把它排除，不然问题里一带「菜谱」两个字就会命中它。代码里用 `id >= 201000000` 当作具体菜谱。

关系只有四种。编码和 [neo4j_import.cypher](../../data/C9/cypher/neo4j_import.cypher) 一致，不跟第二节正文那张表走。那张表把 `801000004` 和 `801000005` 写反了。CSV 里咖喱炒蟹的这两条边，一条连到「水产」，一条连到「四星」。

| 编码 | 类型 | 从哪到哪 |
| --- | --- | --- |
| 801000001 | REQUIRES | Recipe → Ingredient |
| 801000003 | CONTAINS_STEP | Recipe → CookingStep |
| 801000004 | BELONGS_TO | Recipe → RecipeCategory |
| 801000005 | DIFFICULTY_LEVEL | Recipe → DifficultyLevel |

![菜谱沿四种有向关系连出去](images/data-model.png)

`relationships.csv` 里的 `relationshipId` 长得像 `R_000001`。后面的数字可以转成整数，但它不是全局唯一的。很多菜的第一条用料边都叫 `R_000001`，这份文件里 6055 条关系，`relationshipId` 去重之后只剩 257 个。HydraDB 靠边上的 `id` 认出「是不是同一条边」，`MERGE` 也靠它。重复导入时如果这个 id 撞车，不同菜的边会搅在一起。所以边的 `id` 用 CSV 行号，从 1 排到 6055，原来的 `R_000001` 记在属性 `source_rel` 上。行号只在文件顺序不变时稳定。课程里的 CSV 不会重排，重复运行导入是安全的；自己调了行序，就先把这批节点删掉再导。

还有一件建模上的事，做两跳时会撞上。食材节点是按菜拆开的：每一行用料有自己的 `nodeId`，没有一个共用的「鸡蛋」节点。同名鸡蛋在图上是很多个点，没有任何一个食材节点被两道菜同时指向。因此「菜谱 → 食材节点 ← 另一道菜」只有在两边指向同一个点时才有结果。这份数据上这条两跳是空的。要回答「还有谁用了鸡蛋」，得比 `name`，不能指望结构自己把同名食材粘在一起。第九章在 Neo4j 里也是这样建的。

用量和单位写在 `REQUIRES` 边上（`amount`、`unit`），步骤顺序写在 `CONTAINS_STEP` 的 `step_order` 上。节点上那些空着的列不写。HydraDB 不接受值为 null 的参数，一批 `UNWIND` 里每一行又必须带齐语句要读的字段，所以导入时按「有哪些属性」分组，缺的列不出现在那条 `SET` 里。同义词那一列是一段 Python 字面量，这里没有解析，查找只认 `name`。CSV 里「陈皮排骨汤」有两个菜谱节点，按名字会得到两个 id，两个都查。

## 写进数据库

本地用官方镜像起一个节点。下面的命令来自 HydraDB README 的 Run with Docker，只多了一个环境变量。镜像默认会发送匿名用量报告，报告里没有查询语句、参数、标签或属性值；`GRAPH_USAGE_REPORT_ENABLED=false` 把报告关掉，说明见 [usage-report/README.md](https://github.com/hydra-db/hydradb/blob/main/crates/usage-report/README.md)。

```bash
mkdir -p .hydradb/store
printf '%s\n' 'local-development-token-32-bytes' > .hydradb/auth-token
chmod 600 .hydradb/auth-token

docker run -d --name hydradb \
  -p 127.0.0.1:7687:7687 -p 127.0.0.1:8443:8443 -p 127.0.0.1:9090:9090 \
  -v "$PWD/.hydradb/store:/data" \
  -v "$PWD/.hydradb/auth-token:/run/secrets/auth-token:ro" \
  -e CLOUD_PROVIDER=local -e LOCAL_PATH=/data \
  -e GRAPH_NAMESPACE=default -e GRAPH_ID=default \
  -e GRAPH_CELL_ID=cell-0 -e GRAPH_CELLS=cell-0 -e GRAPH_NODE_ID=node-0 \
  -e GRAPH_ADVERTISED_BOLT_ADDR=127.0.0.1:7687 \
  -e GRAPH_BOLT_NODE_ADDRESSES=node-0=127.0.0.1:7687 \
  -e GRAPH_AUTH_TOKEN_FILE=/run/secrets/auth-token -e GRAPH_ALLOW_PLAINTEXT=true \
  -e GRAPH_USAGE_REPORT_ENABLED=false \
  ghcr.io/hydra-db/hydradb:latest

curl -fsS http://127.0.0.1:9090/readyz && echo READY
```

镜像不写 `GRAPH_CYPHER_ENGINE` 时用的是实验性引擎。这一节的语句按文档里的 legacy 子集来写，因此也可以在启动参数里加上 `-e GRAPH_CYPHER_ENGINE=legacy` 再跑。`/readyz` 在 9090 上，就绪时状态码是 200，响应体是空的。

Linux 上容器以 uid `10001` 运行。启动日志里如果是 `Permission denied`，先把数据目录和 token 文件交给这个用户，不要改用 `--user`：

```bash
sudo chown -R 10001:10001 .hydradb/store .hydradb/auth-token
```

客户端用官方的 `neo4j` Python 驱动。用户名填任意非空字符串，密码是上面的 token。数据库名是 `default`，写成 `neo4j` 会得到 `DatabaseNotFound`。一次请求只放一条语句。写入在语句返回时已经落盘，`ROLLBACK` 撤不掉。

代码在 `Extra-chapter/HydraDB-Graph-RAG/code/`。我用的是 Python 3.12.3。依赖是 `neo4j`、`python-dotenv`，生成那一步才需要 `openai`。

```bash
cd Extra-chapter/HydraDB-Graph-RAG/code
python -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env
.venv/bin/python load_graph.py
```

导入分两段，顺序不要反。先把带标签和属性的节点 `MERGE` 进去，再写边。边如果先写，端点会被带出来，但那时还没有标签。中途失败的话，图里会留下一批没有标签的点，按标签去数就会偏少，而且不好找。标签先写完，任何时刻要么点还不存在，要么已经带上标签。

节点按 id 合并，别的属性放在后面的 `SET` 里。把名字写进 `MERGE` 的模式会被拒绝，模式表示「按什么认出这个点」，多写属性等于改了识别条件。

```cypher
UNWIND $rows AS row
MERGE (n {id: row.id})
SET n:Recipe, n.name = row.name, n.category = row.category
```

一批最多 1024 行，代码里按 1000 行切开。边用 `MATCH` 找到两端，再按边自己的 id 做 `MERGE`，然后 `SET` 用量或步骤序号。不带属性的 `UNWIND ... CREATE` 会按起点、终点、类型去重，写不上 `amount`。`MATCH` 之后再 `CREATE`，则每次运行都多一条边，后面的 `count` 会悄悄变大。又要带属性、又要能重复运行，就用 `MERGE ... SET`。

```cypher
UNWIND $rows AS row
MATCH (s:Recipe {id: row.src}), (d:Ingredient {id: row.dst})
MERGE (s)-[r:REQUIRES {id: row.rel_id}]->(d)
SET r.amount = row.amount, r.unit = row.unit, r.source_rel = row.source_rel
```

在 `ghcr.io/hydra-db/hydradb:latest`（镜像版本 0.6.0）上、不设置 `GRAPH_CYPHER_ENGINE` 时，`python load_graph.py` 打印的是：

```text
读入节点 5760 个，关系 6055 条。relationshipId 去重后 257 个，边 id 使用行号 1..6055。
写入完成，语句批次数 34。
节点：
  Recipe 323
  Ingredient 2906
  CookingStep 2514
  RecipeCategory 9
  DifficultyLevel 5
关系：
  REQUIRES 2905
  CONTAINS_STEP 2514
  BELONGS_TO 314
  DIFFICULTY_LEVEL 322
```

`Root`、`CookingMethod`、`CookingTool` 各有一个，导入时写了，上面没单独计数。紧接着再跑一次同样的命令，这些数字不变。`load_graph.py --reset` 会先按 CSV 里的节点 id 做 `DETACH DELETE`，再导入。测试里的在线用例也会这么删一次，跑的时候不要指到一份还想留着的图上。

## 查询

图这边的语句都很窄。调用方已经有了节点 id，或者一个要精确相等的名字。`RETURN` 只写 `变量.属性` 或聚合，并且起别名。不能 `RETURN *`，也不能把整个节点拿回来。`ORDER BY` 用别名、`节点.id` 或 `count(*)`。一条边一种类型、一个方向，无方向的 `--` 和 `REQUIRES|CONTAINS_STEP` 这种写法都会被拒绝。

下面每条都在 `code/graph_queries.py` 里。输出是默认引擎上 `python main.py` 打出来的，没有改过。

食材。用量在边上，不在食材节点上。节点上的 amount 是生成 CSV 时抄上去的，跟「这道菜用了多少」对应的是关系属性。

```cypher
MATCH (r:Recipe {id: $recipe_id})-[rel:REQUIRES]->(i:Ingredient)
RETURN i.name AS name, rel.amount AS amount, rel.unit AS unit
ORDER BY name
```

`python main.py "咖喱炒蟹用哪些食材？"`：

```text
问题：咖喱炒蟹用哪些食材？
处理方式：ingredients
菜谱：咖喱炒蟹（201000001）
name	amount	unit
咖喱块	15	g
大蒜	5	瓣
开水	300	ml
椰浆	100	ml
洋葱	200	g
生粉	5	g
青蟹	300	g
食用油	30	ml
鸡蛋	1	个
```

步骤要按 `step_order` 排。排序用的是投影出来的别名，所以先把 `rel.step_order` 写成 `step_order`。

```cypher
MATCH (r:Recipe {id: $recipe_id})-[rel:CONTAINS_STEP]->(s:CookingStep)
RETURN s.name AS step_name, s.description AS description, rel.step_order AS step_order
ORDER BY step_order
```

`python main.py "咖喱炒蟹怎么做"` 打出来的表是这 12 行，`step_order` 从 1.0 排到 12.0：

```text
step_name	description	step_order
步骤1	肉蟹掀盖后对半砍开，蟹钳用刀背轻轻拍裂，切口和蟹钳蘸一下生粉，不要太多。撒5g生粉到蟹盖中，盖住蟹黄，备用。	1.0
步骤2	洋葱切成洋葱碎，备用。	2.0
步骤3	大蒜切碎，备用。	3.0
步骤4	烧一壶开水，备用。	4.0
步骤5	起锅烧油，倒入约20ml食用油，等待10秒让油温升高。	5.0
步骤6	将螃蟹切口朝下，轻轻放入锅中，煎20秒，这一步主要是封住蟹黄、蟹肉。然后翻面，每面煎10秒。煎完将螃蟹取出备用。	6.0
步骤7	将螃蟹盖放入锅中，使用勺子舀起锅中热油泼到蟹盖中，煎封住蟹盖中的蟹黄，煎20秒后取出备用。	7.0
步骤8	不用刷锅，再倒入10ml食用油，大火让油温升高至轻微冒烟，将大蒜末、洋葱碎倒入，炒10秒钟。	8.0
步骤9	将咖喱块放入锅中炒化（10秒），放入煎好的螃蟹，翻炒均匀。	9.0
步骤10	倒入开水300ml，焖煮3分钟。	10.0
步骤11	焖煮完后，倒入椰浆和蛋清，关火，关火后不断翻炒，一直到酱汁变浓稠。	11.0
步骤12	出锅。	12.0
```

分类加难度是两条有向边，写在同一个 `MATCH` 里，用逗号分开。

```cypher
MATCH (r:Recipe)-[:BELONGS_TO]->(c:RecipeCategory),
      (r)-[:DIFFICULTY_LEVEL]->(d:DifficultyLevel)
WHERE c.name = $category AND d.name = $difficulty
RETURN r.id AS recipe_id, r.name AS name
ORDER BY name
```

`python main.py "四星难度的水产有哪些"` 这次返回 11 行。`ORDER BY name` 按字符编码排，咖喱炒蟹在小龙虾前面：

```text
recipe_id	name
201000001	咖喱炒蟹
201000160	小龙虾
201000040	水煮鱼
201000206	油焖大虾
201000223	烤鱼
201000290	糖醋鲤鱼
201000073	红烧鱼
201000100	红烧鱼头
201000127	红烧鲤鱼
201000337	葱油桂鱼
201000424	香煎翘嘴鱼
```

「和这道菜共用同一个食材节点」的两跳，每条边仍然有方向、有类型：

```cypher
MATCH (src:Recipe {id: $recipe_id})-[:REQUIRES]->(i:Ingredient),
      (other:Recipe)-[:REQUIRES]->(i)
WHERE other.id <> $recipe_id
RETURN other.id AS recipe_id, other.name AS recipe_name, i.name AS ingredient_name
ORDER BY recipe_name, ingredient_name
LIMIT 20
```

对咖喱炒蟹，这次一行都没有。食材节点不共用，结构上无路可走。问题还在，只是中间那个点选错了。把这道菜的食材名字取出来，再按名字去比其他边上的 `name`。`IN` 可以接一个列表参数，`CONTAINS` 不行。

```cypher
MATCH (other:Recipe)-[:REQUIRES]->(i:Ingredient)
WHERE i.name IN $names AND other.id <> $recipe_id
RETURN other.name AS recipe_name, i.name AS ingredient_name
ORDER BY recipe_name, ingredient_name
LIMIT 15
```

`python main.py "还有哪些菜和咖喱炒蟹用到同样的食材"` 先打印两跳，结果是「（没有行）」，再打印按名字对上的这 15 行：

```text
沿同一个食材节点的两跳：
（没有行）
按食材名字再查（最多 15 行）：
recipe_name	ingredient_name
中式馅饼	生粉
中式馅饼	鸡蛋
乡村啤酒鸭	大蒜
农家一碗香	鸡蛋
冬瓜酿肉	鸡蛋
冷吃兔	食用油
凉拌莴笋	食用油
凉拌豆腐	大蒜
凉拌金针菇	大蒜
凉皮	大蒜
凉粉	大蒜
勾芡香菇汤	开水
勾芡香菇汤	生粉
勾芡香菇汤	食用油
包菜炒鸡蛋粉丝	鸡蛋
```

食用油、鸡蛋、大蒜在很多菜里都有。按菜名编码排完再截断，这些行只说明「用过同名食材」。哪样算这道菜的特色，得在进 `IN` 之前自己把特别常见的名字拿掉，剩下的才接近「还用了青蟹或咖喱块」。

## 接到回答上

![问题先在 Python 里对名字，再进图](images/query-flow.png)

`main.py` 启动时把菜名、分类、难度从 CSV 读进内存。库里没有全文索引，语句里也不能写 `CONTAINS`，菜名就用这份 CSV 里现成的列。问题来了以后按名字长短去占位，「红烧鱼头」会占住那四个字，「红烧鱼」就不会再从里面切出来。对上 id 之后才把上面的语句发出去。

拼上下文就是把这些行写成一段文本：菜名、分类、难度、食材和用量、按序号排好的步骤。这一段才是交给模型的东西。模型不负责再去图里找，它只看着这段话回答，并且被告知缺的就说图里没有。

生成用的是和前面章节一样的 OpenAI 兼容接口。`.env` 里留空 `AIHUBMIX_API_KEY` 和 `MOONSHOT_API_KEY` 时，程序打印完上下文就停。第九章那份 `.env` 用的是 Moonshot，把 `LLM_BASE_URL` 设成 `https://api.moonshot.cn/v1` 即可。这次写文档时没有配密钥，所以上面的几次运行都停在「没有配置模型密钥」。没有编一条模型回答贴在这里。

和第九章相比，向量检索整段都不在这张图里。问「清淡一点的汤」这种话，图上没有相应的边，也没有向量可以排序。那种问题仍然该走第八章、第九章的向量索引。图适合的是：实体已经定了，剩下的是沿关系把事实取全，比如一道菜的用料和步骤，或者「四星 + 水产」这种几条边能交出来的集合。

## 少了哪些东西

跟 Neo4j 比，这里明确没有的是：全文索引、向量索引、APOC，以及一整段更宽的 Cypher。无方向匹配、一条边写多种类型、`CONTAINS`、`ENDS WITH`、`RETURN *`、把整个节点返回回来，都会在解析时被拒绝。`db.labels()` 也没有，所以脚本不会去问库里有哪些标签，标签列表写在代码里，和 CSV 对照。

绕开的办法就是上面那几步。动态标签用不上，就一种标签一条 `SET n:Recipe`。全文搜索用不上，名字在 Python 里对。两跳在数据模型上走不通，就退回按 `name` 精确比较，并且把这个退步说清楚，而不是换一种写法假装两跳有结果。边 id 不信任 CSV 里那个会重复的 `R_` 编号。

这些取舍在菜谱这种小图上说得通：数据就在本地 CSV 里，实体是封闭的菜名和分类，多跳只发生在已经认出的那道菜周围。数据如果是开放域的文章、实体边界模糊、还要靠语义相近来召回，缺全文和向量就会先伤在「找不到起点」上，图遍历根本没机会发生。那种情况 Neo4j 配合它的全文索引，或者继续用第九章的 Milvus，都比在这里硬查合适。

另外两个运行时碰到的点。单条 `MERGE (n {id: ...}) SET ...` 在 legacy 引擎上会被拒绝，提示 MERGE 后面不能再跟子句；导入用的 `UNWIND ... MERGE ... SET` 在默认引擎和 `GRAPH_CYPHER_ENGINE=legacy` 上都能执行。带上 `HYDRADB_URI` 再跑 `pytest`，legacy 上也是 7 个通过，`四星难度的水产有哪些` 的 11 行和上面这份相同。切到 legacy 刚重启时，`/readyz` 已经是 200，紧接着的删除返回过一次 `NotALeader`（信息里的 owner 仍是 `node-0`），等几秒再跑就通过了。默认引擎那次启动没有遇到这个情况。

检查查询文本和 CSV 映射不需要数据库：

```bash
cd Extra-chapter/HydraDB-Graph-RAG/code
pytest -q
```

设置了 `HYDRADB_URI` 之后，同一条命令会多跑一个在线用例：清空 CSV 里这些 id，导入两遍，核对计数不变，并核对咖喱炒蟹的食材集合和「两跳为空、四星水产里有咖喱炒蟹」。

## 参考资料

- 第九章：[图 RAG 架构](../../docs/chapter9/01_graph_rag_architecture.md)、[图数据建模](../../docs/chapter9/02_graph_data_modeling.md)。导入脚本和 CSV 在 `data/C9/cypher/`。
- [Neo4j 简单应用](../Neo4J-Simple-Application/readme.md)
- HydraDB：[README](https://github.com/hydra-db/hydradb/blob/main/README.md)、[USING-HYDRADB.md](https://github.com/hydra-db/hydradb/blob/main/USING-HYDRADB.md)、[cypher-compat.md](https://github.com/hydra-db/hydradb/blob/main/cypher-compat.md)、[用量报告](https://github.com/hydra-db/hydradb/blob/main/crates/usage-report/README.md)

这一节的代码和正文按仓库的 CC BY-NC-SA 4.0 使用。
