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

for i in range(0,len(instructions)):
    print(i)
    question="问题:"+instructions[i]+"答案:"+true_outputs[i]
    print(question)
    print(keywords[ch[i]-1])

    response = chat(

            model="qwen3:14b-fp16",
            messages=[
                {"role": "user", "content": f"""
    ###技术文档分析任务：
    依据给出的文本段中的知识和下面给出的单跳问答对来合成一道多跳类复杂问答对,请严格按照以下步骤进行合成，必须按照顺序执行每一步：
    第1步. 在已有的问答对的基础上，对该问题进行扩展和深化，确保问题涵盖多个关键词，需要多步推理才能得出答案。其中，题目的内容必须从文章知识中得出，且至少融合两个关键词。其中，涵盖的关键词只能是下面给出的关键词,不得引入外部知识，
    第2步. 按照指定格式输出题目。
    ###合成题目的要求：
    1. 最终的问答对聚焦于文本段对应的所有关键词,需基于给出的单跳问答对进行深化，可以涉及单跳问答对没有涉及的关键词知识点，但这些多出来的关键词必须来自下面给出的关键词。
    2. 答案准确、完整，可以从文章知识中得出，不得引入外部知识，但需要通过多步推理得到。
    3. 答案需体现逻辑推导的完整链条，避免单跳提问或并列罗列知识点。例如：参考逻辑链模板：场景需求→双技术协同（如“[场景需求]下，[技术A]需结合[技术B]如何实现目标？”）。另一个参考模版：技术原理→场景适配	“[技术 D] 的核心原理是 [原理 Y]，结合 [6G 场景 E] 的 [关键挑战 Z]，说明该技术如何适配场景需求？”。
    4. 问答对包含"input"（问题）和"output"（答案）以及"word"(关键词)字段，其中关键词字段包含该问答对所依据的所有关键词（必须是下面所给出的关键词），多个关键词之间用逗号分隔。
    5. 题目和答案的内容不能包括“文中”，“本文”，“上述”，“如图”等词语，也不能提到文章中的章节标题和图表，题目和答案必须是独立的完整内容。
    6. 禁止合成单跳提问（如：6G 空天地一体化架构包含哪三大子系统？）和并列提问（如：无人机基站的作用是什么？自适应抗干扰编码技术能解决什么问题？）。
    7. 禁止合成的问题 “单跳伪装多跳”：例如，不能合成类似“超大规模MIMO如何通过天线数量影响系统容量，同时又如何制约能量效率？”的问题（因为这些问题仍为 “是什么 + 是什么”，无推导）。
    
    **关键词**：{", ".join(keywords[ch[i]-1])} 
    
    **单跳问答对**：{question}
    
    **问答对基于的文章内容**：{chapters[ch[i]-1]} 


    **JSON格式输出**：
    [
        {{
            "input": "问题1",
            "output": "答案1"
            "word": "关键词1,关键词2,..."
        }},
        {{
            "input": "问题2",
            "output": "答案2"
            "word": "关键词1,关键词2,..."
        }},
        # ... 更多问答对
    ]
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
    matches = re.findall(r'\{\s*"input":\s*"(.*?)",\s*"output":\s*"(.*?)",\s*"word":\s*"(.*?)"\s*\}',
                         response['message']['content'], re.DOTALL)
    for match in matches:
        # qa_pairs.append({"input": match[0], "output": match[1], "word": match[2]})
        qa_pairs.append({"input": match[0], "output": match[1], "word": match[2]})
        print("匹配成功")
    # Save to question_gen.json
    with open("/home/oyzp/6G/test_datase/MIMO/cot_question_2step.json", "r+", encoding="utf-8") as f:
        try:
            existing_data = json.load(f)  # 读取现有内容
        except json.JSONDecodeError:
            existing_data = []  # 如果文件为空或格式错误，初始化为空列表

        existing_data.extend(qa_pairs)  # 将新生成的内容追加到现有内容

        f.seek(0)  # 将文件指针移到开头
        json.dump(existing_data, f, ensure_ascii=False, indent=4)  # 写入更新后的内容
        f.truncate()  # 清除多余内容