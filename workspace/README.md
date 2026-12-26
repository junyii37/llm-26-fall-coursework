# Public LLM coursework

This public repository contains junyii37’s work for Fudan University’s Fall 2026 NLP and LLMs course. The [final paper](final-project/final-report/final-report-junyii37.pdf), [code and results](final-project/README.md), and [reproduction guide](final-project/SUBMISSION.md) are available here. Formal submission takes place on eLearning.

## Coursework

The original assignment releases are in `assignments/`. The A1–A3 reports, results and ZIPs in `workspace/assignments/` are public copies. They use the GitHub handle in bylines, filenames and machine paths. The private eLearning submissions are separate.

To open the A3 workspace, run these commands from the repository root.

```bash
test -d workspace/assignments/a3-sft-rm-ppo || cp -R assignments/a3-sft-rm-ppo workspace/assignments/
cd workspace/assignments/a3-sft-rm-ppo
```

Follow the [A3 runtime guide](../assignments/a3-sft-rm-ppo/runtime.md) for the GPU on the machine you are using. Each assignment has its own setup instructions.

The [school A100 helpers](remote/a100/README.md) target a different environment.

## Working from two computers

Clone this repository on each computer using your GitHub account. Before working, run `git pull --ff-only`. Use a feature branch and a pull request for changes. Review staged files before publishing. Environments, caches and new model checkpoints are ignored by default.

To receive future releases, register the instructor repository once per clone:

```bash
git remote add upstream https://github.com/baojian/llm-26-fall.git
```

When the course publishes an update, run `git fetch upstream`, then integrate `upstream/main` on a feature branch. The `origin` remote points to this public coursework repository.
