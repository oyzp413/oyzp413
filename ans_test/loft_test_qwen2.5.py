from ollama import chat
import re
import time
#导入所需的包
import numpy as np
import json
with open('/home/oyzp/6G/domain/MIMO/MIMO_question_gen_domain.json', 'r', encoding='utf-8') as f:
    test_data = json.load(f)
instructions = [item['input'] for item in test_data]
true_outputs = [item['output'] for item in test_data]




predicted_outputs = []
for instruction in instructions[:]:
    messages = [
        {"role": "user", "content": "现在你要回答6G网络相关问题"+instruction},
    ]
    response = chat(
        model="qwen2.5:14b-instruct-fp16",
        messages=messages,
        # stream=True
    )
    print(response['message']['content'])
    predicted_outputs.append(response['message']['content'])


# 将结果保存到 ans.json 文件中
with open('/home/oyzp/6G/domain/MIMO/ans_qwen2.5.json', 'w', encoding='utf-8') as f:
    json.dump(predicted_outputs, f, ensure_ascii=False, indent=4)


