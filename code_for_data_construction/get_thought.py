from tqdm import tqdm
import os
import time
import json
import requests

def read_json(file):
    with open(file, 'r+') as file:
        content = file.read()
    content = json.loads(content)
    return content


def save_json(data, file):
    dict_json = json.dumps(data, indent=1)
    with open(file, 'w+', newline='\n', encoding='utf-8', ) as file:
        file.write(dict_json)


def get_content(messages):
    headers = {
        "Authorization": "Bearer key",
        "Content-Type": "application/json",
    }
    a = requests.post('https://api.openai.com/v1/chat/completions', json={
        "model": "gpt-4o",
        "messages": messages,

        "temperature": 0.8,
        "stream": False,
    }, headers=headers)
    content = a.json()['choices'][0]['message']['content']
    return content


prompt = '''
You are a seasoned expert in log analysis and your task is to simulate how experts analyze logs by summarize the analytical processes into high-level reasoning strategy to guide operations personnel in solving similar tasks.
This high-level thought should clearly outline the core logic, key challenges, and strategies for solving similar log analysis problems effectively.

Requirements for the high-level thought:
    1. Goal-Oriented: The high-level thought should be designed with a problem-solving focus, ensuring it addresses the task objectives clearly and efficiently.
    2. Structured Output: 
    The high-level thought must include the following fields:
        Problem Overview: A brief summary of the task's core analytical objectives and typical scenarios.
        Key Challenges: A concise explanation of the core challenges and critical logic involved in solving the problem.
        High-level Reasoning Steps: 
            - Automatic decomposition of a task into a series of reasoning steps
            - Use concise language to express the core steps and decision points while avoiding redundant explanations or elaborations.
            - Ensure logical steps are clear, well-ordered, and reflect the core problem-solving path.
            - Focus each step on a single key action or decision, avoiding lengthy explanations.
    3. Generalizability and Scalability: The high-level thought should be adaptable and applicable to a wide range of similar problems.
    4. Generate the template in the following JSON format:
    {{
      "Problem Overview": "xxxx",
      "Key Challenges": "xxxx",
      "Reasoning Steps": [
        "1. xxxx",
        "2. xxxx",
        "... n. xxxx"
      ]
    }}

Description of Log Analysis Task:  {}
 
Raw analytical processes: {}
'''


def get_data_from_GPT(data, revise_num=10, wait_time=1):
    result = []
    cc = 0
    for i in range(cc, 400):
        first_question = prompt.format(data[i][0], data[i][1])
        msg = [{"role": "user", "content": first_question}]
        content = get_content(msg)
        # print(a.json()['choices'][0]['message']['content'])
        print(i, content)
        result.append([i, data[i][0], data[i][1], content])

        print('-*' * 20)
    save_json(result, "output/expert_4o_guidelines.json")

    return result


