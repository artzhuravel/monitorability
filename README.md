# monitorability

Replicating Bergen et al., "Monitoring and Discovering Reward Hacking with Internal
Representations during LLM Evaluations" (Goodfire, arXiv 2609.19101) on Qwen3.8-27B.

- `harvest/`: activation harvesting on the synthetic contrasts (see `harvest/README.md`)
- `reward-hack-data/`: submodule, Goodfire's data release from Hugging Face (`Goodfire/reward-hack-data`, ~4.8 GB, needs git-lfs)
- the paper PDF (git-lfs)

Clone with `git clone --recurse-submodules`, or run `git submodule update --init` after cloning.
