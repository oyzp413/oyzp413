from ollama import chat
import re
import time
# 导入所需的包
import numpy as np
import json
import fitz  # PyMuPDF的别名
import ast

#####################################生成问题
"""
def extract_text_simple(pdf_path):
    """"""
    doc = fitz.open(pdf_path)  # 打开PDF文件
    text = ""

    # 遍历所有页面
    for page_num in range(len(doc)):
        page = doc[page_num]
        # 使用get_text("text")提取纯文本
        page_text = page.get_text("text")
        text += page_text + "\n\n"  # 页面间添加空行分隔

    doc.close()  # 关闭文档
    return text
"""


def extract_text_simple(pdf_path):
    """
    提取 PDF 文本，去除页眉和页脚
    """
    doc = fitz.open(pdf_path)  # 打开PDF文件
    text = ""

    # 遍历所有页面
    for page_num in range(len(doc)):
        page = doc[page_num]
        # 获取页面尺寸
        page_height = page.rect.height
        # 提取页面中的文本块
        blocks = page.get_text("blocks")
        for block in blocks:
            x0, y0, x1, y1, _, _, _ = block
            # 过滤掉位于顶部和底部的文本块（页眉和页脚）
            if y0 > 50 and y1 < page_height - 50:  # 调整阈值以适应具体需求
                text += block[4]

        text += "\n\n"  # 页面间添加空行分隔

    doc.close()  # 关闭文档
    return text


# 使用示例

pdf_path = "/home/oyzp/6G/6_超大规模MIMO技术研究报告（第二版）.pdf"
text = extract_text_simple(pdf_path)
text = text.replace("IMT-2030(6G)推进组", "").replace("IMT-2030(6G) Promotion Group", "")
text = text[text.find("多天线技术被引入"):]  # 截取从“第一章”开始的内容
text = "第一章 部署场景\n" + text
# print(text[:3000])  # 打印前500个字符
# 使用正则表达式提取每一章内容
import re

chapters = re.split(r"第[一二三四五六七八九十]+章", text)
# print(chapters)
# chapters = ["第" + chapter for chapter in chapters if chapter.strip()]  # 添加章节标题并去除空内容
# chapters = [f"第{chapter}章" for chapter in chapters[1:] if chapter.strip()]
chapters = [f"第{i + 1}章 {chapter.strip()}" for i, chapter in enumerate(chapters[1:]) if chapter.strip()]
print("yes")

keywords = []
with open("/home/oyzp/6G/train_dataset/MIMO/MIMO_words.json", "r", encoding="utf-8") as f:
    data = f.read()
    chapters_keywords = json.loads("[" + data.rstrip(",\n") + "]")  # 解析JSON数据  # 解析JSON数据
    for chapter in chapters_keywords:
        for key, value in chapter.items():
            keywords.append(value)

with open('/home/oyzp/6G/test_datase/MIMO/cot_question_base.json', 'r', encoding='utf-8') as f:
    test_data = json.load(f)
instructions = [item['input'] for item in test_data]
true_outputs = [item['output'] for item in test_data]
ch = [item['chapter'] for item in test_data]

for i in range(0, len(instructions)):
    print(i)
    question = "问题:" + instructions[i] + "答案:" + true_outputs[i]
    print(question)
    print(keywords[ch[i] - 1])

    response = chat(

        model="qwen3:14b-fp16",
        messages=[
            {"role": "user", "content": f"""
    ###正确性判断分析任务：
    以下是大规模MIMO相关的技术文档（完整粘贴文档内容）和一个问答对。请严格按照以下要求判断该问答对是否出错：
    仅以提供的技术文档为唯一依据，不调用任何外部知识、行业常识或主观推测，完全基于文档明确表述的定义、原理、数据、结论等内容进行核对。分别核查该问答对的 “问题” 和 “答案” 两部分：
    问题：若可从文档知识中得出，问题本身存在事实性错误（如概念错误、参数错误），则判定为 “问题出错”；若无错误，则判定为 “问题无误”。
    答案：若答案与文档核心信息完全一致、无矛盾，且能准确回应问题，则判定为 “答案正确”；若答案与文档信息冲突、曲解原文、遗漏关键要点，或无法匹配问题核心诉求（且与文档内容无关），则判定为 “答案出错”。
    输出：对该问答对，若 “问题出错” 或 “答案出错”，则整体判定为 “问答对出错”，输出0；若两者均无误，则整体判定为 “问答对无误”，输出1，按照下文给出的格式输出。
    

    **问答对**：{question}

    **问答对基于的文章内容**：{chapters[ch[i] - 1]} 


    **JSON格式输出举例**：
        ***问答对无误示例***：
        {{
            "Correctness": 1
        }},
        
        ***问答对出错示例***：
        {{
            "Correctness": 0
        }},
    
    ***注意：对于每个题目，只需要输出一个JSON对象，不要生成多个JSON对象，不要添加额外说明或文本。
    """}],
        # stream=True

    )
    print(response['message']['content'])

    qa_pairs = []
    """
    matches = re.findall(r'\{\s*"input":\s*"(.*?)",\s*"output":\s*"(.*?)"\s*\}', response['message']['content'], re.DOTALL)
    for match in matches:
        qa_pairs.append({"input": match[0], "output": match[1]})
        print("匹配成功")
    """
    matches = re.findall(r'\{\s*"Correctness":\s*(\d+)\s*\}', response['message']['content'], re.DOTALL)

        # qa_pairs.append({"input": match[0], "output": match[1], "word": match[2]})
    if matches[-1] == '1':
        qa_pairs.append(test_data[i])

    print("匹配成功")
    # Save to question_gen.json
    with open("/home/oyzp/6G/test_datase/MIMO/question_fin_2.json", "r+", encoding="utf-8") as f:
        try:
            existing_data = json.load(f)  # 读取现有内容
        except json.JSONDecodeError:
            existing_data = []  # 如果文件为空或格式错误，初始化为空列表

        existing_data.extend(qa_pairs)  # 将新生成的内容追加到现有内容

        f.seek(0)  # 将文件指针移到开头
        json.dump(existing_data, f, ensure_ascii=False, indent=4)  # 写入更新后的内容
        f.truncate()  # 清除多余内容