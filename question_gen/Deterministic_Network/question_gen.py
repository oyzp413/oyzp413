from ollama import chat
import re
import time
#导入所需的包
import numpy as np
import json
import fitz  # PyMuPDF的别名
import ast
import pdfplumber
from docx import Document
#################################################提取pdf内容，生成关键词

doc_path = "/home/oyzp/6G/莫老师/书稿/第3章_6G接入网确定性技术_1107.docx"
type_prompts = {
    "事实": "请生成若干基于事实的问答对，问题应能直接从文本中找到答案，包括定义、原理、参数、步骤等。",
    "概念": "请生成若干个概念性问答对，问题应聚焦于解释核心概念、术语、理论等，答案应提供深入理解。",
    "多跳": """
            请生成若干多跳推理的问答对，问题应需要结合文本中的多个信息点进行推理，答案应体现综合分析能力。
            问题需串联至少2个关键词知识点，且问题需体现“知识点1→知识点2→目标”的推导关系。答案则需要准确、
            完整，可以从文章知识中得出，不得引入外部知识，但需要通过多步推理得到。同时，答案需体现逻辑推导的完整链条，避免单跳提问或并列罗列知识点。参考逻辑链模板：场景需求→双技术协同（如“[场景需求]下，[技术A]需结合[技术B]如何实现目标？”）。另一个参考模版：技术原理→场景适配	“[技术 D] 的核心原理是 [原理 Y]，结合 [6G 场景 E] 的 [关键挑战 Z]，说明该技术如何适配场景需求？”
            请注意：禁止合成单跳提问（如：6G 空天地一体化架构包含哪三大子系统？）和并列提问（如：无人机基站的作用是什么？自适应抗干扰编码技术能解决什么问题？）。
            同时，禁止合成的问题 “单跳伪装多跳”：例如，不能合成类似“超大规模MIMO如何通过天线数量影响系统容量，同时又如何制约能量效率？”的问题（因为这些问题仍为 “是什么 + 是什么”，无推导）。 
    """,
}

def extract_tables(doc_path):
    # 读取Word文档
    doc = Document(doc_path)
    # 获取文档中的所有表格
    tables = doc.tables
    # 提取第一个表格
    table = tables[1]
    print(len(tables))
    # 遍历表格的每一行
    for row in table.rows:
       row_data = []
       # 遍历行中的每一个单元格
       for cell in row.cells:
           # 获取单元格中的文本
           row_data.append(cell.text)
       # 打印每一行的数据
       print(row_data)
def extract_text_simple(doc_path):
    """
      提取 docx 文档中的文本并分段
      """
    # 打开文档
    doc = Document(doc_path)

    # 存储所有段落的文本
    paragraphs = []

    # 遍历文档中的所有段落
    for para in doc.paragraphs:
        text = para.text.strip()  # 去除段落前后的空白字符
        if text:  # 仅保留非空段落
            paragraphs.append(text)


    # 存储所有段落的文本
    text = ""

    # 遍历文档中的所有段落
    for para in doc.paragraphs:
        paragraph = para.text.strip()  # 去除段落前后的空白字符
        if paragraph:  # 仅保留非空段落
            text += paragraph + "\n"  # 将段落拼接为字符串，并添加换行符

    return text


# 示例用法

text = extract_text_simple(doc_path)
text = re.sub(r"\[.*?\]", "", text)
chapters = re.split(r"(?=\b\d+\.\d+\.\d+\b)", text)
chapters = [chapter.strip() for chapter in chapters if chapter.strip()]
print(chapters[5])
print(len(chapters))

# 打印分段后的内容
#print((text))


for i in range(0, len(chapters)):
    print(i)
    if(len(chapters[i])<50):
        continue
    for key in type_prompts:
        #    print(type_prompts[key])
        response = chat(

            model="qwen3:14b-fp16",
            messages=[
                {"role": "user", "content": f"""
    ### 技术文档分析任务：依据文本段中的知识合成1条问答对,请确保按照以下步骤合成：
    1. 从文本段中提取若干知识实体作为关键词，提取到的知识实体必须是文本段中的核心内容。
    2. 根据提取到的关键词，生成若干问答对，问题和答案必须紧密围绕关键词展开。
    ### 合成问答对内容要求：
    1. 问题聚焦于文本段中提取出的关键词。
    2. 答案准确、完整，直接来自文本内容。
    3. 每个问答对包含"input"（问题）和"output"（答案）以及"word"(关键词)字段，其中关键词字段包含该问答对所依据的所有关键词（必须是之前提取出的关键词），多个关键词之间用逗号分隔。
    4. 问答对可以有内容重复，但总体必须具有多样性
    5. 题目和答案的内容不能包括“文中”，“本文”，“文档指出”，“结合文档内容”，“上述”，“如图”等词语，也不能提到文章中的章节标题和图表，同时，题目不能包含文章中所引用的文献，题目和答案必须是独立的完整内容
    6. 合成的问答对需要符合文章中的核心知识点内容。
    7. 如果给出的文章内容无法生成符合要求的问答对，请直接返回空的JSON数组：[]，例如只包含参考文献和贡献者等内容的段落。
    8. 必须满足下面的任务特定要求。
    9. 合成的问题数量不能超过1条。
    **文章内容**：{chapters[i]}  

    **任务特定要求**：{type_prompts[key]}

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
            qa_pairs.append(
                {"input": match[0], "output": match[1], "question_type": key,"word":match[2], "chapter": i + 1,
                 "tech": "确定性网络"})
            print("匹配成功")
        # Save to question_gen.json
        with open("/home/oyzp/6G/test_datase/Deterministic_Network/DN_question_gen.json", "r+", encoding="utf-8") as f:
            try:
                existing_data = json.load(f)  # 读取现有内容
            except json.JSONDecodeError:
                existing_data = []  # 如果文件为空或格式错误，初始化为空列表

            existing_data.extend(qa_pairs)  # 将新生成的内容追加到现有内容

            f.seek(0)  # 将文件指针移到开头
            json.dump(existing_data, f, ensure_ascii=False, indent=4)  # 写入更新后的内容
            f.truncate()  # 清除多余内容
