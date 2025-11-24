import json
"""对比两次筛选后JSON文件的差异，判断LLM两次筛选结果是否一致。"""

with open('/home/oyzp/6G/test_datase/MIMO/question_fin.json', 'r', encoding='utf-8') as f:
    test_data = json.load(f)
with open('/home/oyzp/6G/test_datase/MIMO/question_fin_2.json', 'r', encoding='utf-8') as f:
    test_data_2 = json.load(f)

ans=0
all_test=[]
for item in test_data:
    all_test.append(item)
    if item in test_data_2:
        ans+=1
    else:
        print(f"Item does not exist: {item}")
for item in test_data_2:
    if item in all_test:
        pass
    else:
        all_test.append(item)
print(len(all_test))
print(ans/len(all_test))