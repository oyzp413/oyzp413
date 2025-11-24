from ollama import chat
import re
import time
#导入所需的包
import numpy as np
import json
import fitz  # PyMuPDF的别名
import ast
import pdfplumber
#################################################提取pdf内容，生成关键词

pdf_path = "/home/oyzp/6G/6_超大规模MIMO技术研究报告（第二版）.pdf"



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

text = extract_text_simple(pdf_path)
text = text.replace("IMT-2030(6G)推进组", "").replace("IMT-2030(6G) Promotion Group", "")
text = text[text.find("多天线技术被引入"):]  # 截取从“第一章”开始的内容
text = "第一章 部署场景\n"+text
#print(text[:3000])  # 打印前500个字符
# 使用正则表达式提取每一章内容
import re
chapters = re.split(r"第[一二三四五六七八九十]+章", text)
#print(chapters)
#chapters = ["第" + chapter for chapter in chapters if chapter.strip()]  # 添加章节标题并去除空内容
#chapters = [f"第{chapter}章" for chapter in chapters[1:] if chapter.strip()]
chapters = [f"第{i+1}章 {chapter.strip()}" for i, chapter in enumerate(chapters[1:]) if chapter.strip()]
print("yes")

#print(chapters[2])  # 打印前三章内容




response = chat(
    model="deepseek-r1:latest",
    messages=[
        {"role": "user", "content": f"""
        技术文档：{chapters[2]}
        请分析以上技术文档并回答以下问题：农业植保类应用（如农药喷洒）的无人机高度覆盖需求是多少米？农田信息测绘的无人机高度覆盖需求又是多少米？\n
                  
                 """}],
    # stream=True
)

print(response['message']['content'])




for i in range(len(chapters)):
    response = chat(
            model="qwen3:14b-fp16",
            messages=[
                {"role": "user", "content":f"""请从以下技术文档章节中提取若干个最重要的知识点作为关键词，这些关键词应能概括章节的核心内容，如果文档的重要知识点没有到达15个，请不要强行添加知识点。\n
                章节内容：{chapters[i]}  # 限制长度以避免超出上下文窗口
                输出格式：
                以JSON数组形式输出关键词，例如：
                ["关键词1", "关键词2", "关键词3"]
                
                 """}],
            #stream=True
        )

    #print(response['message']['content'])
    keywords = re.search(r"\[.*?\]", response['message']['content'], re.DOTALL)
    if keywords:
        keywords_list = ast.literal_eval(keywords.group(0))  # 将字符串转换为列表
        with open("/home/oyzp/6G/train_dataset/MIMO_words2.json", "a", encoding="utf-8") as f:
            json.dump({f"Chapter {i + 1}": keywords_list}, f, ensure_ascii=False, indent=4)
            f.write(",\n")
