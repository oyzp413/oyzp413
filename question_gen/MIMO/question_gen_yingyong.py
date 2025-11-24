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
type_prompts = {

    "应用": """
    你现在的任务是依据一份关于MIMO技术相关知识的文档，生成一系列贴合现实生活应用的问题以及解决方法，可以与日常生活、商场运营、公共服务等多种场景相关。问题的类型包括：网络规划、网络优化、网络维护、资源编排。
    在生成问题前，我会为你详细阐述这份报告的核心要点，包括 MIMO 技术的原理、关键技术点、适用场景等内容。
二、问题生成要求
问题场景举例：
日常生活场景举例：
家庭网络环境：考虑一个拥有 5 台手机、3 台电脑、2 台智能电视和若干智能家居设备（如智能音箱、智能灯泡等）的家庭，这些设备同时连接家中的 WiFi 网络，可能出现网络卡顿、信号不稳定等情况。
移动出行场景：在一辆行驶中的地铁内，众多乘客同时使用手机进行视频播放、网络游戏、即时通讯等操作，导致网络速度变慢、延迟增加。
商业运营场景举例：
商场覆盖：一座大型商场，内部有上千家店铺，每天接待数万名顾客。商场需要为顾客和商家提供稳定、高速的无线网络，以满足顾客移动支付、线上购物，以及商家数据传输、智能店铺管理等需求。
办公区域：一个大型写字楼，入驻了多家企业，每个企业内部都有大量办公设备联网，如电脑、打印机、服务器等，同时员工还会使用手机等移动设备连接办公网络，可能面临网络拥堵、信息安全等问题。
公共服务场景举例：
医院通信：医院内，医生和护士需要实时通过移动设备查看患者病历、传输医疗影像资料，同时病人及家属也会在病房使用网络进行娱乐、与外界沟通等。在这种场景下，网络的稳定性和数据传输的安全性至关重要。
交通枢纽：如机场、火车站，大量旅客在候机 / 车过程中会使用网络，且部分场所还需支持智能安检设备、信息发布系统等的稳定运行，对网络的覆盖范围和承载能力要求极高。

三、合成问题与答案要求
问题内容要求：
结合报告技术：每个问题都要紧密关联报告中提到的 MIMO 技术相关内容，例如 MIMO 的多天线技术如何提升信号强度和传输速率、空间复用技术怎样在有限频谱资源下增加数据传输量、波束赋形技术如何精准地将信号发送到目标设备等。
明确任务类型：每个问题属于一个任务类型（网络规划、网络优化、网络维护、资源编排），并确保问题内容符合该任务类型的特点和需求，例如如果一个任务为网络编排任务，则其必须被分类为网络编排任务，不能被分类为其他任务。
明确问题核心：问题要清晰地指出在特定场景下，由于某些因素导致的具体问题，例如在家庭网络中，多设备同时连接导致网络拥堵，询问如何运用MIMO技术解决这一问题，需要明确问题的规划约束条件、预期规划目标，给出具体的设备规模、网络信息、覆盖大小等具体条件。
具有现实意义：生成的问题应该是在现实生活中真实存在且有解决需求的，对于每个问题，构造的问题场景的各项数据描述必须详细，如商场的大小、医院的大小和注意事项、电脑的台数等等。
答案内容要求：
针对问题解决：答案需针对所提出的问题，详细说明运用MIMO技术的具体解决方法,给出的MIMO技术解决方案也必须列出详细的解决方案数据。
技术原理阐述：在说明解决方法时，要简要阐述所运用的 MIMO 技术原理，让提问者理解为什么这种方法能够解决问题。
可操作性说明：答案中的解决方法应具备一定的可操作性，例如如果涉及到设备调整或参数设置，要大致说明如何进行这些操作。

四、输出格式
以如下格式输出问题与答案：
[
{
"domain":"网络规划",
"input": "问题 1（按照上述要求，详细描述问题场景和问题内容）",
"output": "答案 1（详细阐述解决问题的方法，包括技术原理和可操作性说明）"
},
{
"domain":"网络优化"
"input": "问题 2",
"output": "答案 2"
},
// 更多问答对依此格式添加
]
输出举例:"domain":"网络优化"
"input": "问题 2",
"output": "答案 2"
    """
}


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

print(keywords)  # 打印所有章节的关键词
print(len(chapters[3]))
for i in range(0, len(keywords)):
    print(i)
    for key in type_prompts:
        #    print(type_prompts[key])
        response = chat(

            model="qwen3:14b-fp16",
            messages=[
                {"role": "user", "content": f"""
    ### 技术文档分析任务：依据文本段中的知识合成问答对,请确保：
    1. 问题聚焦于文本段对应的所有关键词。
    2. 答案准确、完整，直接来自文本内容。
    3. 每个问答对包含"input"（问题）和"output"（答案）以及"domain"（任务类型）字段。
    4. 问答对可以有内容重复，但总体必须具有多样性
    5. 题目和答案的内容不能包括“文中”，“本文”，“上述”，“如图”等词语，也不能提到文章中的章节标题和图表，题目和答案必须是独立的完整内容

    **关键词**：{", ".join(keywords[i])}

    **文章内容**：{chapters[i]}  

    **要求**：{type_prompts[key]}

    **JSON格式输出**：
    [
        {{
            "domain":"问题类型",
            "input": "问题1",
            "output": "答案1"
           
        }},
        {{
            "domain":"问题类型",
            "input": "问题2",
            "output": "答案2"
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
        matches = re.findall(r'\{\s*"domain":\s*"(.*?)",\s*"input":\s*"(.*?)",\s*"output":\s*"(.*?)"\s*\}',
                             response['message']['content'], re.DOTALL)
        for match in matches:
            # qa_pairs.append({"input": match[0], "output": match[1], "word": match[2]})
            #qa_pairs.append({"input": match[0], "output": match[1], "word": match[2], "question_type": key})
            qa_pairs.append({"instruction":"请回答下面的问题","domain": match[0], "input": match[1], "output": match[2],"chapter": i+1,"tech":"大规模MIM0"})
            print("匹配成功")
        # Save to question_gen.json
        with open("/home/oyzp/6G/question_gen_yingyong.py", "r+", encoding="utf-8") as f:
            try:
                existing_data = json.load(f)  # 读取现有内容
            except json.JSONDecodeError:
                existing_data = []  # 如果文件为空或格式错误，初始化为空列表

            existing_data.extend(qa_pairs)  # 将新生成的内容追加到现有内容

            f.seek(0)  # 将文件指针移到开头
            json.dump(existing_data, f, ensure_ascii=False, indent=4)  # 写入更新后的内容
            f.truncate()  # 清除多余内容