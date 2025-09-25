import json
import random
from typing import List, Dict, Any

from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score

# ================ Configuration Constants ================
MODEL_PATH = "llama_models/llama-reason-lora"
LORA_ADAPTER_PATH = "LLaMA-Factory/saves/reason/lora/llama-dpo"

INPUT_PATHS = [
    'input/alarm_hwswitch.json',
    'input/alarm_hwrouters.json'
]
OUTPUT_PATH = 'LLaMA-Factory/reason_enhance/output/rca.json'

SAMPLING_PARAMS = SamplingParams(
    temperature=0,
    top_p=0.9,
    top_k=50,
    max_tokens=2048
)

BATCH_SIZE = 48
MAX_SAMPLES = 500
RANDOM_SEED = 1

PROMPT_TEMPLATE = '''
What does the log indicate about the type of alert? Note: select one type from the following list: ['Event Trap', 'communicationsAlarm','qualityOfServiceAlarm','processingErrorAlarm','equipmentAlarm','environmentalAlarm']

Examples:
Input: ISIS/2/hwisisDatabaseOverload:IS-IS LSP at this node is overloaded start. (SysInstance=[hwisisSysInstance])
Output: communicationsAlarm.
Input: CPUDEFEND/4/hwCpcarDropPacketAlarm:Rate of packets to cpu exceeded the CPCAR limit in slot [SlotId]. (Protocol=[Protocol], PPS/CBS=[Cir]/[Cbs], ExceededPacketCount=[DropPacketNum])
Output: qualityOfServiceAlarm.
Input: CONFIGURATION/2/hwCfgBackupFailure:Configuration backup failed in the system. (reason=[cause])
Output: processingErrorAlarm. 

Requirements: 
1. Solve this task by decomposing the reasoning process into executable reasoning chains
2. Enclose step-by-step solution within <solutions> </solutions> tags
3. Enclose final answer within <answer> </answer> tags

Input Data:
    Input Log: {}
'''


# ================ Helper Functions ================
def read_json(file_path: str) -> List[Any]:
    """Read and parse JSON content from a file."""
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def save_json(data: Any, file_path: str) -> None:
    """Save data to a JSON file with proper formatting."""
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def process_outputs(outputs: List) -> List[str]:
    """Process and extract generated text from vLLM outputs."""
    results = []
    for output in outputs:
        generated_text = output.outputs[0].text
        results.append(generated_text)
        print(f"Generated text: {generated_text!r}")

    print("-" * 80 + "\n")
    return results


def create_conversation(log_input: str) -> List[Dict[str, str]]:
    """Create conversation format for model input."""
    return [
        {
            "role": "system",
            "content": "You are an expert in log analysis."
        },
        {
            "role": "user",
            "content": PROMPT_TEMPLATE.format(log_input)
        }
    ]


# ================ Main Execution ================
def main():
    # Initialize randomness
    random.seed(RANDOM_SEED)

    # Load and prepare test data
    test_data = []
    for path in INPUT_PATHS:
        test_data.extend(read_json(path))

    # Limit to max samples while maintaining randomness
    random.shuffle(test_data)
    test_data = test_data[:MAX_SAMPLES]
    print(f"Loaded {len(test_data)} samples for inference")

    # Prepare conversations and labels
    conversations = []
    labels = []
    metadata = []

    for item in test_data:
        conversations.append(create_conversation(item["input"]))
        labels.append(item["output"])
        metadata.append(item)

    # Initialize model
    llm = LLM(
        model=MODEL_PATH,
        enable_lora=True,
        tensor_parallel_size=1,
        trust_remote_code=True,
        max_model_len=2048
    )
    lora_request = LoRARequest("adapter", 1, LORA_ADAPTER_PATH)

    # Process in batches
    results = []
    for i in range(0, len(conversations), BATCH_SIZE):
        batch_conversations = conversations[i:i + BATCH_SIZE]
        batch_labels = labels[i:i + BATCH_SIZE]
        batch_metadata = metadata[i:i + BATCH_SIZE]

        print(f"Processing batch {i // BATCH_SIZE + 1}/{(len(conversations) - 1) // BATCH_SIZE + 1}")

        # Generate outputs
        outputs = llm.chat(
            batch_conversations,
            SAMPLING_PARAMS,
            use_tqdm=True,
            lora_request=lora_request
        )

        # Process and store results
        generated_texts = process_outputs(outputs)
        for j in range(len(generated_texts)):
            results.append({
                "label": batch_labels[j],
                "generated_text": generated_texts[j],
                "metadata": batch_metadata[j]
            })

    # Save results
    save_json(results, OUTPUT_PATH)
    print(f"Results saved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()