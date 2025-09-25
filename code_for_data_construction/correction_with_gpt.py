from tqdm import tqdm
import os
import time
import json
import random
import requests

def read_json(file):
    with open(file, 'r+') as file:
        content = file.read()
    content = json.loads(content)
    return content

def save_json(data,file):
    dict_json = json.dumps(data,indent=1)
    with open(file, 'w+',newline='\n',encoding='utf-8',) as file:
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

prompt = '''As a professional expert in log analysis with a sharp analytical mind, your task is to evaluate and correct reasoning errors in [Previous Attempt] by carefully analyzing the provided [Input Data] and referring to the Ground-truth. Your main goal is to identify where the original reasoning went wrong, propose the correct solution using the exclusion method, and ensure the model learns to avoid similar mistakes in the future.

Requirement:
	1. Error Identification and Transition:
		- Begin by answering the [Input Data] step-by-step, following the reasoning of [Previous Attempt] until you encounter the first error. 
		- Upon identifying the first error, stop following the [Previous Attempt] and use one of the following transition phrases to naturally shift to a corrected line of reasoning:
			• But, wait, let’s pause and examine this more carefully.
			• Wait a second, let’s ensure this is right. Calculating carefully:
			• Hmm, I want to verify this calculation. Let’s go through it:
			• Wait, this doesn’t seem right. Let’s pause and consider this:
			• Let’s pause and consider what we know so far.
			• This didn’t seem right. Wait, let’s correct that.
			• Wait, something seems off. Let’s pause and consider what we know so far.
			• Let’s pause and consider if we’ve set up everything correctly.
			• Wait a second. Is everything correct? Let me double-check.
			• Wait, maybe there’s something wrong. Let’s pause and reconsider.
			• The result looks strange, is everything correct? Let me double-check.
			• Does this make sense? Let’s rethink this.
			• Could I have missed something? Let’s pause and consider what we know so far.
	2. Reflection and Error Correction:
		- After transitioning, reflect on the incorrect reasoning in [Previous Attempt].
		- Use the error as a hypothesis to test against the [Ground-truth] and apply the exclusion method to identify and propose the correct solution.
		- Ensure the reasoning process is clear, step-by-step, and grounded in the provided data.
		- The given reasoning steps should explicitly utilize the exclusion method to exclude error reasoning.
	3. Don’t mention [Previous Attempt] and Ground-truth explicitly. Your output should be as natural as a small language model’s realistic reasoning process, in which it discovers its own previous mistakes and corrects them to get the right answer. 
	4. Format the final answer to meet the [Raw Output Requirement].

Description of Log Analysis Task: 
    Determine whether the log indicates a warning, an error, or even a more serious fault. If yes, output True. If it is merely an informational/logging message (non-error), output False.
    For Example:
    Input: "MPLS_LSPM/[MASK]/BBRESUME: Main LSP of Tunnel resumes from backup LSP in Best-effort Backup.(TunnelId=[TunnelId], LocalLspId=[LocalLspId], IngressLsrId=[IngressLsrId], EgressLsrId=[EgressLsrId],ulTunnelAdminStatus=[ulTunnelAdminStatus],ulTunnelOperStatus=[ulTunnelOperStatus])",
    Output: "The severity level is Warning, indicating that some events or operations may lead to faults. Therefore, the output is True."
    Input: "MLD/[MASK]/ERR_VER_PKT_MLD: In the VPN instance, the received MLD Query packet is ignored because the MLD version of the packet is different from that configured on the interface. (InstanceName=[InstanceName], IfName=[IfName], IfAddr=[IfAddr], SrcAddr=[SrcAddr], RcvVersion=[RcvVersion], IfVersion=[IfVersion])",
    Output: "The severity level is Informational, indicating that it is not an error. Therefore, the output is False."
    Input: "SSH/[MASK]/IP_LOCKED: IP was locked. (IpAddress=[IpAddress], VpnName=[VpnName], Period=[Period] minutes)",
    Output: "The severity level is Warning, indicating that some events or operations may lead to faults. Therefore, the output is True."
    Input: "OPS/2/OPS_LOG_USERDEFINED_CRITICAL: [content] (user="[userName]", session=[sessionId])",
    Output: "The severity level is Critical, indicating that a fault needs to be analyzed and processed. Therefore, the output is True."

Raw Output Requirement: 
1. Please solve this task by decomposing the given task's reasoning process into executable reasoning chains then provides the user with the answer. 
2. The step-by-step solution and answer are enclosed within <solutions> </solutions> and <answer> </answer> tags, respectively, 
i.e., <solutions> reasoning process here </solutions> 
<answer> answer here </answer>.

[Input Data]:
	Input Log: {}
	Ground-truth: {}

[Previous Attempt]:
	{}

'''

def get_data_from_GPT(data, revise_num=10, wait_time=1):
    result = []
    cc = 0
    for i in range(cc, 10):
        first_question = prompt.format(data[i][0], data[i][1],data[i][2])
        msg = [{"role": "user", "content": first_question}]
        content = get_content(msg)
        print(i, content)
        result.append([i,data[i],content])

        print('-*' * 20)
        # time.sleep(wait_time)
        # if i != 0 and i % 200 == 0:
            # save_json(result, "output/failure_4o_correct_" + str(i) + ".json")
    # save_json(result, "output/failure_4o_correct.json")

    return result

def main():
    data = read_json('data/failure_slm_2k_output.json')
    select = []
    for item in data:
        if item[0].lower() not in item[1][item[1].lower().index('answer'):].lower():
            select.append([item[2]["input"],item[2]["output"],item[1]])
    print(len(select))

    get_data_from_chatGPT(select)

main()