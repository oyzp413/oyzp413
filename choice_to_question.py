import re
import json
import os

import re
import json
import os
# 定义指令变量（可根据需求修改）
instruction = "请回答给出的问题。"
# 设置文件路径（请替换为实际路径）
input_file = "/home/oyzp/taihz.txt"
output_file = "/home/oyzp/太赫兹问题答案对_带指令.json"

############################################3修改选择题为问答对


def process_questions(text, instruction):
    """处理文本中的选择题，转换为带指令的问题-答案对"""
    # 分割每道题
    questions = re.split(r'\n\d+\.', text)
    questions = [q for q in questions if q.strip()]
    flag=1
    qa_pairs = []
    for q in questions:
        # 提取问题
        match = re.search(r'^(.*?)\n([A-D].*?)\n推理链', q, re.DOTALL)
        if match:
            question = match.group(1).strip()
            options = match.group(2).strip()
            #print(f"提取的问题: {question}")  # 调试信息
            #print(f"提取的选项: {options}")  # 调试信息
            # 提取推理链和答案
            reasoning = re.search(r'推理链(.*?)(?=\n\d+\.|$)', q, re.DOTALL)
            if reasoning:
                reasoning_text = reasoning.group(1).strip()
                #print(f"提取的推理链: {reasoning_text}")  # 调试信息
                # 提取答案选项
                answer_match = re.search(r'(所以答案选|因此答案选) ([A-D])\。', reasoning_text)
                #answer_match = re.search(r'(所以答案选|答案是|因此答案选)\s*([A-D])\s*\。', reasoning_text)
                if answer_match:
                    flag+=1
                    answer_letter = answer_match.group(2)
                    #print(f"提取的答案选项: {answer_letter}")  # 调试信息
                    # 从选项中找到对应的答案文本
                    answer_options = options.split('\n')
                    answer_text = None
                    for option in answer_options:
                        if option.startswith(answer_letter + '. '):
                            answer_text = option[3:].strip()
                            break

                    # 结合推理链内容，生成更完整的答案
                    if answer_text:
                        # 提取推理链中的关键解释
                        key_explanation = re.sub(r'(所以答案选|因此答案选) [A-D]\。', '', reasoning_text).strip()
                        #print(key_explanation)  # 调试信息
                        full_answer = f"{answer_text}。{key_explanation}"
                        full_answer = re.sub(r'[。！？，,]$', '。', full_answer)
                        #print("ttt")
                        print(full_answer)
                        qa_pairs.append({
                            "指令": instruction,
                            "问题": question,
                            "答案": full_answer
                        })
        else:
            print(flag)

    print(flag)
    return qa_pairs


def save_to_json(qa_pairs, filename="太赫兹问题答案对_带指令.json"):
    """将带指令的问题-答案对保存为JSON文件"""
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(qa_pairs, f, ensure_ascii=False, indent=2)
    print(f"已保存到 {os.path.abspath(filename)}")
    return qa_pairs





# 读取文件
def read_document_from_txt(file_path):
    """从文本文件中读取内容"""
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            content = file.read()
        return content
    except Exception as e:
        print(f"读取文件失败: {e}")
        return None

document_content = read_document_from_txt(input_file)
if not document_content:
    print("未读取到文档内容，程序退出")


# 处理问题并保存为JSON
qa_pairs = process_questions(document_content, instruction)
save_to_json(qa_pairs)
"""
# 打印前2个问题答案对作为示例
for qa in qa_pairs[:2]:
    print(f"指令：{qa['指令']}")
    print(f"问题：{qa['问题']}")
    print(f"答案：{qa['答案']}")
    print("---")
"""



# 读取 JSON 文件
with open('太赫兹问题答案对_带指令.json', 'r', encoding='utf-8') as file:
    data = json.load(file)

# 查看字典数量
dictionary_count = len(data)
print(f"The JSON file contains {dictionary_count} dictionaries.")

