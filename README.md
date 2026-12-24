## RMAP

This is the official implementation of "From Static to Dynamic: Towards Runtime Multi-Agent Topology Planning via Progressive Next Layer Prediction"

Our scheme is named as RMAP (Runtime Multi-Agent Topology Planning).

We will further fix the bugs, update the applications of RMAP in the future.

We refer to the <ins>GPTSwarm</ins> library to build our agentic graphs **src/** [https://github.com/metauto-ai/GPTSwarm](https://github.com/metauto-ai/GPTSwarm).


## Basic Environment
* `CUDA == 12.1`
* `Python == 3.10` 
* `PyTorch == 2.1.2+cu121`
* `Transformers == 4.36.2`
* `OpenAI == 1.65.2`

## You should add your API keys in .env
```python
OPENAI_API_KEY=""  # for OpenAI LLM beckend
BASE_URL="" # for URL
```

## Code Structure

```
RMAP/
├── rmap/
│   ├── emb/                     # The agent encoders and decoders for generation
│   ├── environment/             # The specific definations of agents
│   ├── generator/               # The data generator for supervised training
│   ├── llm/                     # The APIs to call LLMs
│   ├── lm/                      # The APIs to call embedding LMs
│   └── system/                  # The implementation of the multi-agent system
│   └── trainer/                 # The dataloaders and trainers 
│   └── utils/                   # Other needed functions or classes
├── main/                        # The codes for pre-processing datasets and running benchmark evaluations
├── evaluator/                   # The evaluators for various tasks
└── dataset/                     # The data of benchmark datasets
```

## Implementation  
For example:

MMLU: 
* `!python main/run_mmlu.py`

Asynchow: 
* `!python main/run_asynchow.py`

## News
* 🔥 **[2026/12/20]** Our work has been accepted by ICLR.