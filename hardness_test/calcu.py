import copy
import json
import numpy as np
from ollama import chat
import re
import time
with open('/home/oyzp/6G/hardness_test/test_if_cot.json', 'r', encoding='utf-8') as f:
    question = json.load(f)

with open('/home/oyzp/6G/hardness_test/ans.json', 'r', encoding='utf-8') as f:
    ans = json.load(f)

l=[]
for q in range(len(question)):
    if(question[q]['question_type'] == "多跳" and ans[q]['难度']=='1'):
        l.append(1)

    elif(question[q]['question_type']!="多跳" and ans[q]['难度']=='0'):
        l.append(1)
    else:
        l.append(0)

print(l)
print(np.mean(l))