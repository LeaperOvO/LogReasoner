# LogReasoner: Empowering LLMs with Expert-like Coarse-to-Fine Reasoning for Log Analysis Tasks
This repository contains implementation for LogReasoner: Empowering LLMs with Expert-like Coarse-to-Fine Reasoning for Log Analysis Tasks.

Log analysis is crucial for monitoring system health and diagnosing failures in complex systems. Recent advances in large language models (LLMs) offer new opportunities for automated log analysis, leveraging their reasoning capabilities to perform tasks such as anomaly detection and failure prediction. 
However, general-purpose LLMs struggle to formulate structured reasoning workflows that align with expert cognition and deliver precise details of reasoning steps.
To address these challenges, we propose LogReasoner, a coarse-to-fine reasoning enhancement framework designed to enable LLMs to reason log analysis tasks like experts. 
LogReasoner consists of two stages: (1) coarse-grained enhancement, where high-level expert thoughts are constructed from collected troubleshooting flowcharts and existing tasks to enable LLMs to formulate structured reasoning workflows and (2) fine-grained enhancement, where we first fine-tune the LLM with task-specific stepwise solutions to enhance the LLM for instantiated reasoning, then employ the preference learning to calibrate the LLM’s reasoning details from its mistakes, further strengthen the LLM’s analytical granularity and correctness.
We evaluate LogReasoner on four distinct log analysis tasks using open-source LLMs such as Qwen-2.5 and Llama-3. Experimental results show that LogReasoner significantly outperforms existing LLMs, achieving state-of-the-art performance and demonstrating its effectiveness in enhancing the reasoning capabilities of LLMs for log analysis.

## Usage

### Requirements

- transformers
- numpy
- torch
- huggingface-hub
- tokenizers
- scikit-learn
- tqdm
- requests 
- vllm
```
pip install -r requirements.txt
```

#### Structure of Files
We give the detailed code for Adaptivelog as an example in the LDSM task.

```
AdaptiveLog
 |-- code_for_data_construction/	
 |    |-- build_dpo_data.py # used for build the dpo preference data
 |    |-- build_solution_instruction.py # used for build the sft instruction data
 |    |-- correction_with_gpt.py # correction with GPT-4o
 |    |-- get_thought.py # construction of high-level thought
 |-- data # 
 |    |-- enhance_data/ # raw data used for enhancing the reasoning
 |    |    |-- all_solutions/ # solutions-sft data used in the second stage
 |    |    |-- corrected_data/ # raw corrected data includion GPT-4o correction and Self correction
 |    |    |-- dpo_data / # DPO data used in the second stage
 |    |    |-- flowcharts / # examples of collected raw flowchart from documentation
 |    |    |-- high-level_thought/ # raw constructed high-level expert thought
 |    |-- evaluation/ # downstream task datasets used in LogReasoner, anomaly detection datasets are collected from LogHub
 |-- LLaMA-Factory-main/ # SFT and DPO implementation framework
 |-- inference_with_vllm.py # evaluate open-source LLM with the vllm
```

### Correct the erroneous reasoning with GPT-4o

```
python correction_with_gpt.py
```

### Build the high-level thought with GPT-4o

It requires the raw analytical processes, then run:

```
python get_thought.py
```

### Required open-source LLMs
In our code, we use open-source LLMs such as Llama3.1-Instruct-8B as the foundation LLMs, and you can use different open-source LLMs directly or download from [modelscope](https://www.modelscope.cn/models/LLM-Research) into your directory.

### Training for LogReasoner

We build LogReasoner based on [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory), please refer to [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) to install the required environment.

> [!IMPORTANT]
> Installation is mandatory.

```bash
git clone --depth 1 https://github.com/hiyouga/LLaMA-Factory.git
cd LLaMA-Factory
pip install -e ".[torch,metrics]"
```

Extra dependencies available: torch, torch-npu, metrics, deepspeed, liger-kernel, bitsandbytes, hqq, eetq, gptq, awq, aqlm, vllm, galore, badam, adam-mini, qwen, modelscope, openmind, quality

> [!TIP]
> Use `pip install --no-deps -e .` to resolve package conflicts.


You can refer to the examples and scripts of llama-factory to run SFT and DPO, for example:


```
WANDB_DISABLED=True llamafactory-cli train LLaMA-Factory-main/examples/llama3_lora_sft_ldsm_2.yaml
```


### Evaluate

To evaluate different open-source LLMs on the specific task , run:

```
python inference_with_vllm.py
```

Note: Please change the file path and task description in the prompt template.




## License
MIT License

## Acknowledgements

Our SFT and DPO implementations refer to [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory)

Our network device datasets are collected public supports [Huawei](https://support.huawei.com/enterprise/en/index.html) and [H3C](https://www.h3c.com/en/Support/Resource_Center/Technical_Documents/).

Anomaly Detection Datasets are collected from [LogPrompt](https://github.com/lunyiliu/LogPrompt/tree/main) and [LogHub](https://github.com/logpai/loghub)
