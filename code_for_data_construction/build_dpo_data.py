import json
from typing import List, Dict, Any

# Constants for file paths and template
INPUT_JSON_PATH = 'output/rca_4o_correct.json'
OUTPUT_JSON_PATH = 'dpo_data/dpo_rca.json'
PROMPT_TEMPLATE = '''What does the log indicate about the type of alert? Note: select one type from the following list: ['Event Trap', 'communicationsAlarm','qualityOfServiceAlarm','processingErrorAlarm','equipmentAlarm','environmentalAlarm']

Requirement: 
1. Please first think how to solve this task step-by-step then provide the user with the answer. 
2. The step-by-step solution and answer are enclosed within <solutions> </solutions> and <answer> </answer> tags respectively, 
i.e., <solutions> reasoning process here </solutions> 
<answer> answer here </answer>.

Input Data:
    Input Log: {}'''


def read_json(file_path: str) -> Any:
    """
    Load and parse JSON content from a file.

    Args:
        file_path: Path to the JSON file

    Returns:
        Parsed JSON content
    """
    with open(file_path, 'r', encoding='utf-8') as file:
        return json.load(file)


def save_json(data: Any, file_path: str) -> None:
    """
    Save data to a JSON file with proper formatting.

    Args:
        data: Data to be serialized
        file_path: Output file path
    """
    with open(file_path, 'w', encoding='utf-8') as file:
        json.dump(data, file, indent=2, ensure_ascii=False)


def create_message_entry(role: str, content: str) -> Dict[str, str]:
    """
    Create a standardized message entry for conversation data.

    Args:
        role: Role of the message sender ('human' or 'gpt')
        content: Message content

    Returns:
        Formatted message dictionary
    """
    return {"from": role, "value": content}


def transform_data(raw_data: List[Any]) -> List[Dict[str, Any]]:
    """
    Transform raw data into DPO training format.

    Args:
        raw_data: List of raw data entries

    Returns:
        List of formatted DPO training examples
    """
    formatted_data = []

    for entry in raw_data:
        # Unpack data elements
        log_entry, rejected_data, chosen_response = entry[1][0], entry[1][2], entry[2]

        # Create conversation components
        human_message = create_message_entry(
            "human",
            PROMPT_TEMPLATE.format(log_entry)
        )

        chosen_message = create_message_entry("gpt", chosen_response)
        rejected_message = create_message_entry("gpt", rejected_data)

        # Build complete example
        dpo_example = {
            "conversations": [human_message],
            "chosen": chosen_message,
            "rejected": rejected_message
        }

        formatted_data.append(dpo_example)

    return formatted_data


def main() -> None:
    """Main execution function for data transformation pipeline."""
    # Load and process data
    raw_data = read_json(INPUT_JSON_PATH)
    processed_data = transform_data(raw_data)

    # Save results
    save_json(processed_data, OUTPUT_JSON_PATH)
    print(f"Processed {len(processed_data)} entries. Output saved to {OUTPUT_JSON_PATH}")


if __name__ == "__main__":
    main()