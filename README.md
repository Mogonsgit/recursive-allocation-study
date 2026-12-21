# Task decomposition and token allocation in recursive agents

**Artifact v1.0.0 · Anonymous review**

Each agent receives a token budget covering all model inputs and outputs in its tree. The crafting environment checks inventory after tool actions. The search environment uses a fixed local Wikipedia snapshot and scores answers in a separate conversation. To inspect the study without inference, run the following commands from the artifact root. Use new directories for each setup.

```bash
python -B review.py
python -B prepare.py check
# With NumPy 1.26.4 installed, use a fresh scratch directory outside this tree.
scratch=$(mktemp -d)
python -B prepare.py shared "$scratch"
python -B prepare.py tasks "$scratch"
python -B review.py "$scratch"
```

The first two checks use the Python standard library. They verify the SHA-256 inventory, syntax, prompt extracts and source snapshot. The optional check compares generated recipe hashes, instruction bytes, driver matrices, factor settings and question ordering against the supplied records. It uses no weights or network. A pass says nothing about empirical scores. The manifest excludes itself. Preserve file bytes, including line endings, when copying the artifact.

## Which runs enter the paper?

Each link opens a configuration index corresponding to the key in Appendix “Execution and paired analysis”. Its paths start at `spec/`. The actual drivers read the linked base settings and apply the specified model and condition choices at runtime. The original job arguments and revisions are in [commands.json](spec/commands.json). The archive's launcher paths there are historical identifiers. Use the local commands below.

|Paper comparison|Input and retained conditions|Records and analysis|
|---|---|---|
|Fixed decomposition, [R02-SUP-04](spec/R02-SUP-04.json)|U1, 160 recipes × S/P/E/A × Qwen3-8B/14B × 16,384/32,768. I1, dependency map, no perturbation. The base settings show 8B. The 14B block overrides both revisions.|128 development checks. 2,560 test cells including 320 reused. See [analysis](spec/SUP04/sup04_analysis.py) for 16 A–P/E and eight A–S tests.|
|Earlier block, [R01-SUP-02](spec/R01-SUP-02.json)|U1, indices 0001–0010 per stratum. Only I1 at 8B and 32,768 enters SUP-04.|320 of the 640 rows. Index 0001 accounts for 32 rolling checks included once. Sensitivity excludes these eight recipes from every condition, leaving 152 pairs.|
|First-round assignment, [R02-SUP-06](spec/R02-SUP-06.json)|U4, 14B, 16,384. I0 without dependency map. S-F plus P/E/A each free (F) or assigned at the root only (G).|56 development checks, 80 × 7 test cells. [14 tests](spec/SUP06/sup06_analysis.py). Historical 8B comparisons are separate.|
|Return and reserve, [R02-SUP-05](spec/R02-SUP-05.json)|U3, 14B, 32,768. I1 with dependency map. W selects weighting, R returns unused tokens, V reserves 20%. A zero bit selects equal shares, freezing or zero reserve, respectively.|64 development checks, 80 × 8 test cells. [Six single-removal tests and exploratory contrasts](spec/SUP05/sup05_analysis.py).|
|Open-book search, [R00-U2](spec/R00-U2.json)|FanOutQA, I0, 8B agent and 8B judge. The full formal job runs 4,500 episodes. Retain only S/P/E/A at 8,192, 16,384 and 32,768, including episodes without delegation.|250 × 4 × 3 answers. Exclude L and D from paper summaries. [Six A–P/E tests](spec/D1/budget_tree/analysis.py). Single-agent contrasts are descriptive.|
|Second judge, [R02-SUP-07](spec/R02-SUP-07.json)|Freeze the 1,000 high-cap answers above. Only the judge changes to 14B. Filter the matrix by `phase` to separate the 26 pilot checks.|One missing S score on question `c51b94d41576255d`. [Analysis](spec/SUP07/sup07_analysis.py) keeps 250 per method for bounds. The complete three-test family was unavailable.|

S is the single agent, P the shared pool, E equal shares and A workload weighting. For a fixed split even P and E pay for estimation. The controller reserves from the post-estimate balance. It distributes integer remainders by fractional share, then ID. Tracking a branch uses its **ever attained** quantity. The unfinished fraction averages branches within recipe, then recipes. Only final inventory determines success. Pair on the same item within model and cap. Use 10,000 paired bootstrap draws within the eight crafting strata or across all search questions, exact two-sided McNemar tests for binary outcomes, 100,000 paired sign exchanges for unfinished fractions and Holm correction within each family above. Analysis seed 20261130. The early U1/U3/U4 runs, SUP-01 reconstruction, SUP-03 interventions and auxiliary review instructions are retained for provenance. Their extra arms and perturbations do not enter these comparisons.

## Resource boundaries

* The Linux setup and numbered commands below build separate original and supplemental resource trees. For a source archive, create the local Git snapshots described below before running drivers. Keep Python assertions enabled. Do not merge same-named modules across snapshots.
* With the pinned public resources, the R00 tasks and the primary 14B SUP-05/06 designs have local entry points. `prepare.py prompts` stages the packaged I1 and I0 bytes at the paths required by the original drivers. It creates no historical predictions. Without earlier U4 logs, SUP-06's secondary historical audit will report missing evidence.
* Exact SUP-04 reuse requires the original SUP-02 manifest, config, prompt, run manifest, episodes, scores, calls, tool and budget events. SUP-07 needs the corrected question file and original U2 manifest, episodes, scores and judge outputs. These streams are **not bundled**. No public source for them was provided. The archive importer is optional for holders of those records. Do not substitute newly generated answers or disable the historical checks. The local matrix review above remains available without the archive.
* [Agent loop](spec/shared/budget_tree/runner.py), [inventory and split](spec/D1/budget_tree/data.py), [ledger](spec/shared/budget_tree/ledger.py), [retrieval and factual judge](spec/D1/budget_tree/fanout.py) and [root scaffolding](spec/SUP06/sup03.py) define the protocol. [I0](spec/prompts/I0.txt) and [I1](spec/prompts/I1.txt) are the tool text before the dynamic policy line. The QA messages are constructed from separately obtained questions, references and generated answers. Only synthetic message examples are redistributed here.
* This is a review copy. No new license is granted for project code, data or weights. Follow each upstream license. The FanOutQA normalizer retains its [MIT notice](spec/D1/reference/zhudotexe__fanoutqa/LICENSE) in both snapshots. Keep generated logs, local paths and the private judge mapping outside the review tree.

## 安装与逐项运行

本仓库提供 D1.1、S1.0 和 S2.0 实际使用的任务实现与分析入口。`spec/D1` 为 R00 平台，`spec/shared` 为补充实验依赖的平台。每个 `spec/SUPnn` 是对应提交的独立源目录，同名依赖随该提交冻结。不要跨目录拼装。`spec/source.csv` 记录实际运行提交、原文件与发布文件 SHA256。上游代码包为便于迁移，将 SUP-01 和 SUP-07 的固定资源根改由环境变量 BT_ROOT 读取，引用其副本的目录也作相同处理。公共工具 prepare.py 为发布辅助脚本。资源准备和代码检查不执行推理。

## 环境

在 Linux、Bash、Git 及 Python 3.10.18 下使用。Python 的 resource 模块仅在类 Unix 系统上可用。以下命令从解压根执行。原环境 PyTorch 2.6.0+cu124，BF16，单卡 8B 或双卡 14B，原平台为 RTX 3090 24 GiB。先提供兼容 CUDA 的驱动。将资源树放在仓库外。补充入口会读取 Git 版本，若从 ZIP 解压，请在独立的新源码目录建立本地提交，记录本次运行的真实版本。不要改写为原提交号。

```bash
set -e
python3.10 -m venv ../budget-env
source ../budget-env/bin/activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export SRC="$PWD"
export D1="$PWD/../budget-original"
export BT_ROOT="$PWD/../budget-supplement"
python prepare.py check
python prepare.py D1 "$D1"
python prepare.py shared "$BT_ROOT"
python prepare.py prompts "$BT_ROOT"
```

平台的 version() 要求真实 Git HEAD。克隆已有提交时保留它。若为 ZIP，仅在全新解压目录运行下面的 snapshot "$SRC"。两个新 code 目录也必须各有本地提交。以下身份只用于该次本地提交。不要将资源目录、模型、日志或输出加入源码仓库。

```bash
snapshot() (
  cd "$1" || exit 1
  git init -b main
  git -c core.autocrlf=false add -- .
  git -c user.name=Reviewer -c user.email=reviewer@example.invalid commit -m "Record local source snapshot"
)
# 仅独立 ZIP 解压且尚无提交时，取消下一行注释
# snapshot "$SRC"
snapshot "$D1/code"
snapshot "$BT_ROOT/code"
```

冻结后保持工作树稳定。`spec/env` 保留可移植的原依赖锁定记录，文件 0 表示 R00，数字 1、2、4–7 表示各 SUP 编号，未单独提供 SUP-03 环境锁，不能据此确认其全部依赖版本。使用 python -B 或上述环境变量避免字节码影响版本记录。

## 数据、模型和运行条件

```bash
python prepare.py tasks "$D1"
python prepare.py tasks "$BT_ROOT"
python -B review.py "$BT_ROOT"
R8=b968826d9c46dd6066d109eabc6255188de91218
R14=d2bb60f543670a542437324bd0da68c6071b7b4e
hf download Qwen/Qwen3-8B --revision "$R8" --local-dir "$D1/models/Qwen3-8B"
python prepare.py 8B "$D1"
mkdir -p "$BT_ROOT/models"
ln -s "$(realpath "$D1/models/Qwen3-8B")" "$BT_ROOT/models/Qwen3-8B"
hf download Qwen/Qwen3-14B --revision "$R14" --local-dir "$BT_ROOT/models/Qwen3-14B/revisions/$R14"
python prepare.py 14B "$BT_ROOT"
```

以 `spec/8B.json`、`14B.json` 固定校验，校验后按本地 mtime 写入资源记录。若只用 8B 可略去 14B。模型和语料按各自许可另取。合成生成器按 U1、U3、U4，开发/测试，深度 2/4、宽度 2/3、需求异质性 1/4 与四位序号生成固定配方，分别有 40/160、24/80、24/80 个 dev/test 实例。合法动作 get、craft、inventory；根物品库存达到 1 判成功。每次 craft 只生产一件，里程碑记录满足分支所需数量的历史时点。

FanOutQA 使用 `spec/D1/configs/design-D1.1.json` 的 fanoutqa.question_url 和 corpus.url。下载修订题库与 2023-09 英文无图 ZIM 到 `$D1/data/fanoutqa/`，文件名分别为 fanout-final-dev.json 和 wikipedia_en_all_nopic_2023-09.zim。可用以下命令读取配置中的地址并验证下载。仅在新的数据目录执行，需安装 curl。为 SUP-07 准备题库时，将通过校验的 JSON 同名放入 `$BT_ROOT/data/fanoutqa/`，已存在时核对内容，不覆盖原文件。

```bash
mkdir -p "$D1/data/fanoutqa"
python - "$D1" <<'PY'
import json, pathlib, subprocess, sys
root = pathlib.Path(sys.argv[1])
qa = json.loads((root / "code/configs/design-D1.1.json").read_text())["fanoutqa"]
for name, url in [(qa["development_filename"], qa["question_url"]), (qa["corpus"]["archive"], qa["corpus"]["url"])]:
    with (root / "data/fanoutqa" / name).open("xb") as f:
        subprocess.run(["curl", "-fL", url], stdout=f, check=True)
PY
python prepare.py fanout "$D1"
```

在单独终端以前台 `kiwix-serve --port=8888 "$D1/data/fanoutqa/wikipedia_en_all_nopic_2023-09.zim"` 提供本地服务（Kiwix Tools 3.8.2）。按叶数划三层，每层留出 20 道开发题，其余 250 道为 test。search_articles 返回前 10，read_article 仅允许本题检索候选，BM25+ 选至多四段。规范化器及上游 LICENSE 保存在两个平台的 reference/zhudotexe__fanoutqa。独立复核 agent 的外部服务实现未随源提供。其输入要求见 spec/prompts/independent-*.txt。

## 论文编号与执行入口

|全局编号|任务和条件|入口|配置|commit|
|---|---|---|---|---|
|R00-U1|U1 固定分解|budget_tree.experiment|[设置](spec/D1/configs/design-D1.1.json)|7bfe92e72fa9|
|R00-U2|U2 FanOutQA|budget_tree.experiment|[设置](spec/D1/configs/design-D1.1.json)|7bfe92e72fa9|
|R00-U3|U3 单项移除|budget_tree.experiment|[设置](spec/D1/configs/design-D1.1.json)|7bfe92e72fa9|
|R00-U4|U4 自主与扰动|budget_tree.experiment|[设置](spec/D1/configs/design-D1.1.json)|7bfe92e72fa9|
|R01-SUP-01|历史重建|SUP01/sup01.py|[设置](spec/SUP01/settings.json)|eb341b81161d|
|R01-SUP-02|U1 I0/I1|SUP02/sup02.py|[设置](spec/SUP02/settings.json)|b75cb2d35c57|
|R01-SUP-03|U4 首次根组|SUP03/sup03.py|[设置](spec/SUP03/settings.json)|d128028fb575|
|R02-SUP-04|U1 模型×预算|SUP04/sup04.py|[设置](spec/SUP04/settings.json)|8eae89e14c4f|
|R02-SUP-05|U3 W/R/V|SUP05/sup05.py|[设置](spec/SUP05/settings.json)|6f6afd5523aa|
|R02-SUP-06|U4 F/G|SUP06/sup06.py|[设置](spec/SUP06/settings.json)|4a376fb9db27|
|R02-SUP-07|U2 同答案复评|SUP07/sup07.py|[设置](spec/SUP07/settings.json)|6113a854ddab|

R00 使用 D1 下的 budget_tree.experiment，所有 SUP 入口相对 spec/。原作业参数在 [命令表](spec/commands.json)，其中 ${ROOT} 代替原资源树，包含当时调度包装层，仅供追溯。下文使用包内驱动。原调度包装层和历史运行目录不随包分发。集群请将每个独立生成块交由调度器分配设备，在已分配环境前台执行，继承 CUDA_VISIBLE_DEVICES。验证和正式分开提交，避免重复调度相同块。下列示例假定用户已有对应数据和卡。prepare、check、freeze、analyze 不生成模型答案。

### R00

```bash
cd "$D1/code"
python -m budget_tree.experiment run --unit U2 --phase formal --design D1.1 --worker-count 1 --worker-index 0 --attempt-id 1 --model-path "$D1/models/Qwen3-8B" --output-parent "$D1/formal/U2/runs"
cd "$SRC"
```

上例为论文的原始搜索作业，需要本地 Kiwix 服务。将 U2 及输出路径中的 U2 同时换为 U1/U3/U4 可执行对应实验。每单元使用一张卡。原 U1–3 启动后 U4 接替 U3。每题每配置一次，预算为 8192/16384/32768。S/L/D/P 共享池深度上限 0/1/3/6，E/A 深度 6，均分/难度加权，父级预留 20% 并回收子余额。U3 另含去预留、去回收、均分。U4 仅在中预算附加反序和权重扰动。预期每个独立运行目录包含 manifest.json、episodes.jsonl、scores.jsonl、calls.jsonl 和预算、工具、节点等事件，以及 summary.json。分析入口 `python -m budget_tree.experiment analyze --run-dir "$RUN_DIR"` 需在 D1/code 下执行并给出实际运行目录。

### 补充实验的历史依赖

SUP-01/02/03、SUP-04 的原样复用及 SUP-07 依赖历史数据。以下历史入口仅适用于已有相应记录的用户。SUP-05/06 的 14B 主矩阵可直接使用前面准备的合成题与 Prompt。可在新建的 shared 资源树运行 `python prepare.py history "$BT_ROOT" --archive "$ARCHIVE"`，ARCHIVE 指向累计《全量实验数据.zip》。工具只将原题、指定历史运行与复用所需文件还原到资源树。建议在全新 shared 树中先导入历史，再按需生成缺少的题。代码包不含历史结果、模型、私有服务或工作日志。本包没有该 ZIP，不能据此恢复原始观察值。SUP-02/03 分别读取原 U1/U4 的 manifest.json 和 episodes.jsonl。原 R00 完整 calls、tool_events、budget_events、node_results、delegation_events 和 protocol_events 未全部进入累计 ZIP，因此 SUP-01 从头重放及 SUP-06 旧 U4 的全调用核验还需原事件流。SUP-04 必须核对 history-audit.json 的 decision 为 reuse_320，若为 replace_all_320，生成范围已变化，复现原矩阵前须先排查依赖。

```bash
A="$BT_ROOT/reconstruction"
python spec/SUP01/sup01.py prepare --resource-root "$BT_ROOT" --output "$A/prepared"
python spec/SUP01/sup01.py execute --prepared "$A/prepared" --phase validation --output "$A/validation"
python spec/SUP01/sup01.py execute --prepared "$A/prepared" --phase formal --validation-reconstruction "$A/validation/reconstruction" --output "$A/formal"
```

SUP-01 是 CPU 任务，不加载模型，入口将 OMP 与 OpenBLAS 线程设为 1。输出 reconstruction 与 analysis。SUP-02/03 先用独立 dev 验证 16/14 条，再处理正式矩阵。SUP-02 原编排复用通过验证的同版 dev，正式单 worker；下例在新的独立目录准备 dev。SUP-03 按层交替验证和正式。正式矩阵包含相同身份的滚动验证格，不重复生成。

```bash
A="$BT_ROOT/supplement/S1.0/new/task_2_SUP-02/attempt-0001"
s2() { python spec/SUP02/sup02.py --resource-root "$BT_ROOT" "$@"; }
s2 prepare --attempt "$A"
s2 run --attempt "$A" --phase dev
s2 run --attempt "$A" --phase formal
s2 analyze --attempt "$A"
A="$BT_ROOT/supplement/S1.0/new/task_3_SUP-03/attempt-0001"
s3() { python spec/SUP03/sup03.py --resource-root "$BT_ROOT" "$@"; }
s3 prepare --attempt "$A"
s3 run --attempt "$A" --phase dev
for k in {0..7}; do
  s3 run --attempt "$A" --phase validation --stratum "$k"
  s3 run --attempt "$A" --phase formal --stratum "$k"
done
s3 analyze --attempt "$A"
```

### R02

SUP-04 从原 8B 高预算 I1 继承 320 条，其他条件新增 2240 条。四个 model/budget 块先全部完成 validation，再分别启动 formal。显式给定模型与预算，每个 run 命令在对应设备分配中单独执行，切换卡数时须在新会话恢复环境变量、函数和同一个 R。8B 须一张卡，14B 须两张，每张至少 19456 MiB 可用显存。选择 8B 或 14B 时调度器分配必须与该块匹配。

```bash
R="$BT_ROOT/supplement/S2.0/task_1_R02-SUP-04/new"
s4() { python spec/SUP04/sup04.py --resource-root "$BT_ROOT" "$@"; }
s4 prepare --run "$R"
s4 check --run "$R"
python -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))["decision"]=="reuse_320" else "Missing original block")' "$R/history-audit.json"
s4 run --run "$R" --phase validation --model 8B --budget 16384
s4 run --run "$R" --phase validation --model 8B --budget 32768
s4 run --run "$R" --phase validation --model 14B --budget 16384
s4 run --run "$R" --phase validation --model 14B --budget 32768
s4 run --run "$R" --phase formal --model 8B --budget 16384
s4 run --run "$R" --phase formal --model 8B --budget 32768
s4 run --run "$R" --phase formal --model 14B --budget 16384
s4 run --run "$R" --phase formal --model 14B --budget 32768
s4 analyze --run "$R"
```

SUP-05/06 固定 14B，预算默认分别为 32768 和 16384。两者独立运行，正式前各完成 64、56 条 dev。SUP-05 用三个二元开关 W 加权、R 回收、V 预留。SUP-06 比较根自由组织 F 与强制首次根组 G。

```bash
R="$BT_ROOT/supplement/S2.0/task_2_R02-SUP-05/new"
s5() { python spec/SUP05/sup05.py --resource-root "$BT_ROOT" "$@"; }
s5 prepare --run "$R"
s5 check --run "$R"
s5 run --run "$R" --phase validation
s5 run --run "$R" --phase formal
R="$BT_ROOT/supplement/S2.0/task_3_R02-SUP-06/new"
s6() { python spec/SUP06/sup06.py --resource-root "$BT_ROOT" "$@"; }
s6 prepare --run "$R"
s6 check --run "$R"
s6 run --run "$R" --phase validation
python spec/SUP06/sup06_job.py --resource-root "$BT_ROOT" --run "$R" --phase formal
```

SUP-04/05/06 在 `$R/attempt-0001/` 下分开记录 validation 与 formal，每个块含 manifest.json、episodes.jsonl、scores.jsonl 等。SUP-05/06 的 run 会自动分析该阶段。完整分析见 analysis 下新建目录里的 cells.json、prediction-score-identity.json 和 statistics.json。

SUP-07 使用原 U2 8B 的冻结答案，无需实时检索。先完成 13 题各两个 dev 候选的验证，再评价四方法原答案。每次最多 256 个新 token，解析失败只允许一次技术重试。仍无标签则保留空值；完整配对族依赖所有评价有效。

```bash
R="$BT_ROOT/supplement/S2.0/task_4_R02-SUP-07/new"
python spec/SUP07/sup07.py freeze --out "$R/frozen"
python spec/SUP07/sup07.py evaluate --frozen "$R/frozen" --phase validation --out "$R/dev"
python spec/SUP07/sup07.py evaluate --frozen "$R/frozen" --phase formal --out "$R/formal"
python spec/SUP07/sup07.py analyze --frozen "$R/frozen" --results "$R/formal" --out "$R/analysis"
```

检查 dev/summary.json 后才启动 formal。结果包括 formal/scores.jsonl、formal/summary.json、analysis/migrations.csv、analysis/method-summary.json 和 analysis/statistics.json。

## 规格与分析

[真实消息输入](spec/prompts/examples.json) 仅收录合成任务的实际消息样例。模板目录中 D1、shared 及 SUP 编号 JSON 直接提取源函数，含文件名和行号。按先 system 后 user 组织。系统消息给出工具及政策，用户 JSON 包含目标、配方、库存和可见依赖；开放书只给问题。固定分解估权另追加 fixed_children。自由组织由模型提出 children，每轮至多 3 个，深度优先串行。assistant 回应后追加 user 工具结果或子节点回传。每次至多 4 个动作。子目标描述超 512 token 拒绝，返回截至 512，笔记上限 2048。I1 在 I0 中插入明确的数量示例。完整构造和反馈以 runner.py、sup02.py、sup03.py、sup06.py 为准。裁判由 fanout.py 构造独立 system/user，含问题、参考和候选。末个独立 A–F 标签中 B/C/E 记阳性。未提供外部 agent 的内部系统提示。

推理 batch 1、贪心、关闭 thinking，8192 上下文，保留最初两条消息后删除最老完整轮次。运行器管理和执行上限均 512，配置中的 1024 不对应独立终答调用。可生成量还受剩余上下文和账户余额限制。所有节点实际输入加输出计费，裁判分账。目标达成、主动结束、额度或上下文耗尽时停止。合法失败保留，技术缺失不补零；源中没有统一的每次生成秒级超时，Kiwix 读取 60 秒超时。各任务独立目录，勿覆盖冻结输入或重置重试额度。合成题按层抽样，配对单位为题。分析种子 20261130；补充题内排列取任务前缀和题号的 SHA256，见各入口 matrix/ordered_matrix。各实验的细分规格和模型校验见 spec。analysis 目录的便携脚本另需外部写作数据（未附），有匹配的 records.jsonl 时可用，例如 `python analysis/R02-SUP-05.py --data "$DATA" --out statistics.json`。04、07 输出新目录，05、06 输出 JSON 文件。复核已有统计不需模型或网络。

本副本核对文件哈希、Python 语法、资源树初始化、任务与矩阵。未验证历史归位或完整 Linux 运行环境。没有加载权重、启动模型、重新评价或验证完整 GPU 运行。主程序仍执行历史身份与版本检查，不能在缺失历史数据时保证重建旧实验。


### 快照细节

SUP04/sup04_acquire.py 去掉原机器固定代理，下载工具使用本地网络环境。shared/budget_tree 中两个 supplement_sup*.py 是上游整树校验的一部分；实际补充任务应调用编号目录的 sup0N.py。SUP-01 的导表工具 analysis/R01-SUP-01.py 接受 --package-dir，要求该目录含 design/manifest.json、formal 下的诊断与审计、analysis 下的原表且 analysis/exported 尚不存在。只在新工作副本运行。R00 的合成任务可独立运行。复用历史部分时先核查对应样本哈希及原始事件是否齐全，不能把兼容性失败当作策略得分。数据集与模型未随代码再分发。各矩阵文件仅保留配置和样本选择，示例只保留必要模型输入。
