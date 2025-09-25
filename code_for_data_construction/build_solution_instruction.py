import json
import re
from typing import List, Dict, Any

# Constants for file paths and templates
INPUT_JSON_PATH = 'data/failure_slm_2k_output.json'
OUTPUT_JSON_PATH = 'sft_data/failure_solutions_sft.json'

PROMPT_TEMPLATE = '''Determine whether the log indicates a warning, an error, or even a more serious fault. If yes, output True. If it is merely an informational/logging message (non-error), output False.

Requirement:
1. Please solve this task by decomposing the given task's reasoning process into executable reasoning chains then provides the user with the answer.
2. The step-by-step solution and answer are enclosed within <solutions> </solutions> and <answer> </answer> tags, respectively,
i.e., <solutions> reasoning process here </solutions>
<answer> answer here </answer>.

Input Data:
'''

INPUT_LOG_TEMPLATE = 'Input Log: {}'


def read_json(file_path: str) -> List[Any]:
    """
    Load and parse JSON content from a file.

    Args:
        file_path: Path to the JSON file

    Returns:
        Parsed JSON content as a list
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def save_json(data: Any, file_path: str) -> None:
    """
    Save data to a JSON file with proper formatting.

    Args:
        data: Data to be serialized
        file_path: Output file path
    """
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def is_valid_entry(question: str, answer: str) -> bool:
    """
    Validate if the question appears in the answer content after 'answer' keyword.

    Args:
        question: The original question text
        answer: The full answer text

    Returns:
        True if question is found in the relevant portion of answer, False otherwise
    """
    # Find the position of 'answer' in a case-insensitive manner
    answer_keyword_index = answer.lower().find('answer')
    if answer_keyword_index == -1:
        return False

    # Check if question appears after the 'answer' keyword
    answer_substring = answer[answer_keyword_index:].lower()
    return question.lower() in answer_substring


def transform_data(raw_data: List[Any]) -> List[Dict[str, str]]:
    """
    Transform raw data into SFT training format with validation.

    Args:
        raw_data: List of raw data entries

    Returns:
        List of validated and formatted training examples
    """
    valid_entries = []

    for entry in raw_data:
        # Validate data structure
        if len(entry) < 3 or not isinstance(entry[2], dict) or 'input' not in entry[2]:
            print(f"Skipping malformed entry: {entry}")
            continue

        question, answer, log_data = entry[0], entry[1], entry[2]
        log_input = log_data.get('input', '')

        if is_valid_entry(question, answer):
            # Create formatted training example
            training_example = {
                "instruction": PROMPT_TEMPLATE,
                "input": INPUT_LOG_TEMPLATE.format(log_input),
                "output": answer
            }
            valid_entries.append(training_example)
        else:
            # Print details for invalid entries
            print(f"Invalid entry detected:\nLog: {log_input}\nAnswer: {answer}\n")

    return valid_entries


def main() -> None:
    """Main execution function for data processing pipeline."""
    # Load and process data
    raw_data = read_json(INPUT_JSON_PATH)
    processed_data = transform_data(raw_data)

    # Save results
    save_json(processed_data, OUTPUT_JSON_PATH)
    print(f"Processed {len(processed_data)} valid entries. Output saved to {OUTPUT_JSON_PATH}")


if __name__ == "__main__":
    main()