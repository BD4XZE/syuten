# syuten

`syuten` 是一个考研英语词义查询工具。输入一个英文单词，它会用内置真题例句判断每处用法最符合哪条中文释义，再按频次默认列出最高频的前5条释义，帮助你决定优先背诵哪些汉语意思。

- **结合真题复习**：用 `-s` 为每条结果显示一条例句。
- **连续查词**：交互模式只加载一次模型，之后可逐个输入单词。
- **编译期嵌入数据**：词典和真题语料随程序构建；模型权重单独下载或从本地加载。

[快速开始](#快速开始) · [命令行用法](#命令行用法) · [模型配置](#模型配置) · [Rust 和 Python 集成](#rust-和-python-集成) · [许可证](#许可证)

## 快速开始

以下命令以 Linux 为例。从源码构建前，请准备近期稳定版 [Rust 和 Cargo](https://rustup.rs/)、可运行 `nvcc --version` 的 [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads)，以及供 PyO3 构建时使用的 Python 3。当前依赖配置启用了 CUDA，构建时需要 Toolkit。若程序已成功启动，但无法初始化 CUDA 设备，推理会回退到 CPU。

首次查词默认从 Hugging Face 下载模型，权重约 **2.2 GB**。已有模型可直接[指定本地目录](#模型配置)。

```bash
git clone https://github.com/BD4XZE/syuten.git
cd syuten
cargo build --release --locked
./target/release/syuten abandon
```

`abandon` 的输出示例如下（节选，释义文字已简化）：

| Freq | Meaning |
| ---: | --- |
| 3 | 离弃；遗弃；抛弃 |
| 1 | 放弃想法或思路 |
| 1 | 中途放弃，中止活动、工作等 |

`Freq` 表示模型在多少条匹配例句中将该释义排在首位。同频释义的顺序可能变化。交互模式直接用原始例句打分，单次查词会在例句前加上查询词，因此两种模式的频次可能不同。

## 命令行用法

```bash
./target/release/syuten abandon -s   # 查词并显示例句
./target/release/syuten              # 进入交互模式，可以连续输入单词查询
./target/release/syuten --help       # 查看完整参数
```

- `-s` / `--sentences`：增加 `Egsentence` 列，每条结果随机抽取一条对应例句；交互模式也可使用。
- `-d` / `--detail`：预留参数，当前不会改变输出。
- 建议输入小写原形，如 `abandon`。查询要求词典中有对应词条，且真题语料中能检索到例句。
- 在 Linux 终端中，交互模式可用 `Ctrl+D` 或 `Ctrl+C` 退出。

## 模型配置

默认模型是 [`BAAI/bge-reranker-large`](https://huggingface.co/BAAI/bge-reranker-large)。首次使用时下载到 Hugging Face 默认缓存（Linux 通常为 `~/.cache/huggingface/hub`），后续查询会复用已缓存的文件。

如需离线运行，准备一个包含 `config.json`、`model.safetensors` 和 `tokenizer.json` 的目录：

```bash
SYUTEN_MODEL_DIR=/path/to/model-dir ./target/release/syuten abandon -s
```

设置 `SYUTEN_MODEL_DIR` 后会直接使用该目录。如果路径无效或模型文件缺失，程序会报错。当前版本使用 `hf-hub` 的默认客户端，`HF_HOME` 和 `HF_ENDPOINT` 不会改变本程序的缓存目录或下载端点。

## Rust 和 Python 集成

### Rust：为候选释义打分

把 `syuten` 加入项目的 `Cargo.toml`，并满足[构建要求](#快速开始)：

```toml
[dependencies]
syuten = { git = "https://github.com/BD4XZE/syuten.git" }
```

```rust
use syuten::{Reranker, model_source::resolve_model_dir, select_device};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let reranker = Reranker::new(resolve_model_dir()?, select_device())?;
    let meanings = ["放弃", "抛弃", "沉溺"];
    let scores = reranker.compute_scores("She decided to abandon the plan.", &meanings)?;
    for (meaning, score) in meanings.iter().zip(scores) {
        println!("{meaning}: {score}");
    }
    Ok(())
}
```

得分顺序与输入释义一致；单个「例句 + 释义」组合最多保留 512 个 token。词典和真题例句检索接口见 [`CandleStrTool`](src/candle_model.rs)。

### Python：批量导出 CSV

在 Linux 上，完成[构建](#快速开始)后，使用与构建时相同的 Python 解释器：

```bash
PYTHONPATH="$PWD/target/release${PYTHONPATH:+:$PYTHONPATH}" python3 - <<'PY'
import libsyuten

libsyuten.write_csv(["abandon"], "result.csv")
PY
```

`write_csv` 为每条匹配例句写入一行，依次记录查询词、释义在候选列表中的下标（从 0 开始）、中文释义、模型得分。文件以追加模式写入，无表头。离线运行时同样可以设置 `SYUTEN_MODEL_DIR`。

## 工作原理与数据

1. 从内置[词典](src/data/onnx_dict_extract.json)取出查询词的候选中文释义。
2. 在[真题语料](src/data/PEGG_restoration.csv)的词形还原列中匹配查询词，取回对应的原始例句。
3. 用 Candle 运行重排序模型，为每条「例句 + 候选释义」打分，保留每条例句的最高分释义。
4. 命令行按释义被选中的次数降序显示，最多展示五条。

因此，频次反映的是模型在内置语料上的判断，可用于安排复习优先级。

## 开发与反馈

- `cargo bench --locked` 运行[基准测试](benches/syuten.rs)，需要可加载的模型。
- `cargo deny check licenses` 按 [`deny.toml`](deny.toml) 检查依赖许可证，需要先安装 [`cargo-deny`](https://github.com/EmbarkStudios/cargo-deny)。
- 欢迎在 [GitHub Issues](https://github.com/BD4XZE/syuten/issues) 报告查词、构建或模型加载问题。请附上命令、错误输出和环境信息。

项目源于考研备考时遇到的多义词记忆问题。项目主要由作者独立完成，部分代码、注释和文档借助 AI 完成。

## 许可证

项目提供 [AGPL-3.0-only](LICENSE) 和商业授权两种选择。可以按 AGPL-3.0-only 的条款使用项目；如需在 AGPL 条款之外使用，请事先联系项目作者获取商业授权。
