# Private LLM coursework

Course releases are in `assignments/`. Personal solutions, results and submission archives for A1 and A2 are in `workspace/assignments/`. For A3, copy the starter into your workspace once, before editing. From the repository root:

```bash
test -d workspace/assignments/a3-sft-rm-ppo || cp -R assignments/a3-sft-rm-ppo workspace/assignments/
cd workspace/assignments/a3-sft-rm-ppo
```

Follow the [A3 runtime guide](../assignments/a3-sft-rm-ppo/runtime.md) for the GPU on the machine you are using. Each assignment has its own setup instructions.

The [final project](final-project/README.md) includes its prepared datasets, [progress report](final-project/progress-2026-11-25/progress-report-Junyi-He.pdf) and pilot results. On an NVIDIA server with a compatible driver, run `bash server/setup.sh` inside `workspace/final-project/` to prepare the environment. Model weights are downloaded on that machine. The [school A100 helpers](remote/a100/README.md) target the school cluster.

## Working from two computers

Clone the private repository on each computer using your own GitHub login. Before working, run `git pull --ff-only`. After working, commit the files you want to transfer and run `git push`. New assignment directories under `workspace/assignments/` are eligible for tracking. Environments, caches and new model checkpoints are ignored by default.

To receive future releases, register the instructor repository once per clone:

```bash
git remote add upstream https://github.com/baojian/llm-26-fall.git
```

When the course publishes an update, run `git fetch upstream`, then `git merge upstream/main` on your private main branch. Push coursework to `origin`, which points to your private repository.
