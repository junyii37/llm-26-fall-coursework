# 期末实验报告材料

[英文实验结果稿](experimental-results.md) 包含主实验、逐题长度匹配对照、双向错误案例和局限。项目的[中期报告](../progress-2026-11-25/progress-report-Junyi-He.pdf)与[原始提案](../../projects/proposal-何俊懿-26210980043.pdf)也在同一仓库。

| 写作需要 | 材料 |
|---|---|
| 主表、分种子结果和置信区间 | [主实验配对比较](main_paired_results.json)、[主实验逐模型 CSV](main_runs.csv)、[长度匹配对照](length_matched_results.json) |
| 论文插图 | [准确率与训练 token 关系，PDF 矢量版](acc_vs_tokens.pdf) · [PNG 预览](acc_vs_tokens.png) |
| 解释错误、复查样例 | [错误类型、配对计数和固定抽样题号](error_audit.json)、[分析脚本](analyze_errors.py) |
| 获取原始预测与改写文本 | [实验数据压缩包](report-evidence.tar.gz)、[题面、原始长短解和参考答案](../data/) |
| 查实验设置和提示词 | [训练与评分代码](../fp/)、[服务器实际使用的 ROCm 脚本](../server/rocm_dec03/)、[长度匹配提示词和重试规则](../server/rocm_dec03/length-match-dec05-v2/rewrite_matched.py) |

## 在另一台电脑上复核

从 GitHub 克隆本仓库后，在仓库根目录执行以下命令。只需要 Python 3 和 tar。解压目录保留了分析脚本使用的相对路径。最后一条命令无输出且退出码为 0，表示重算的核查结果与报告记录逐字节一致。

```bash
cd workspace/final-project
record=experiment-record-2026-12-05
audit_dir=$(mktemp -d)
tar -xzf "$record/report-evidence.tar.gz" -C "$audit_dir"
python3 "$record/analyze_errors.py" "$audit_dir" data "$audit_dir/recomputed.json"
cmp "$record/error_audit.json" "$audit_dir/recomputed.json"
```

## 按题号查原文

压缩包包括基座与 24 个微调模型的开发集和测试集预测。每条预测有题号、参考答案、完整生成文本、生成长度、结束标记和评分。主评测在 3,072 tokens 处计分，复算时还需把超过该上限的回答计作截断。原始生成保留至 8,192 tokens。

- 主实验的预测在 `evaluation/eval/<模型>/{dev,test}.jsonl`。同目录树中的 `manifest.json` 和 `dev_limit_frozen.json` 记录训练配额及冻结上限的依据。
- 长度匹配实验的预测在 `length-match-dec05-v2/eval/<dev或test>/<public或matched>-s<种子>/<批次>.jsonl`。用测试题号可在两组中查到同题同种子的解答。
- 训练样例以 `train-xxxxx` 为键。仓库的 `data/problems.jsonl` 有原始长解和公开短解；包内 `main/data/rewrites.jsonl` 是第一组自由长度改写，`length-match-dec05-v2/data/sets/matched.jsonl` 是 4,051 条通过的长度匹配改写。后者的题号也定义了配对公开短解组。
- 包内两轮预试的 `pilot/` 与正式运行的 `length-match-dec05-v2/formal/` 记录逐题目标长度、每次尝试的长度和验收结果。`excluded.jsonl` 记录被排除的题。24 个 SFT 训练日志在各实验的 `outputs/runs/` 下，包含超参数、训练步数、实际 token 数、耗时和逐步损失。日志内的模型及输出路径已简化为名称。

这份归档面向报告写作、读样例和复算既有结果。重新生成预测所需的模型权重与 LoRA 检查点仍在服务器上。
