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

doc_path = "/home/oyzp/6G/莫老师/书稿/第1章_6G确定性网络概述.docx"
type_prompts = {
    "应用": """
    你现在的任务是依据一份关于 6G 确定性网络相关知识的文档，生成一系列贴合现实生活应用的问题以及解决方法，可与日常生活、商场运营、公共服务等多种场景相关，问题类型限定为网络规划、网络优化、网络维护、资源编排四类。
在生成问题前，请详细分析这份报告的核心要点，从文档中提取出包括 6G 确定性网络的核心特征（如时延确定性、高可靠性、泛在覆盖、智能调度等）、关键技术（例如TSN/DetNet 协议、网络切片、时间同步、显式路由、冗余机制等）、性能指标（例如微秒级时延、99.99999% 可靠性、厘米级定位等）及适用场景（例如工业控制、智能交通、远程医疗、公共服务等）。
二、问题生成要求
问题场景举例
日常生活场景举例：
智慧社区：某大型智慧社区占地 80 万平方米，包含 50 栋居民楼、3 个商业街区域，入住居民 2 万人，每户配备智能门锁、智能家电、安防摄像头等 10 + 物联网设备，同时社区内有无人配送车、智能垃圾分类站等设施，需实现设备间低时延通信和数据安全传输，可能面临多设备接入拥堵、关键指令传输延迟等问题。
家庭远程办公 / 教育：一个家庭中有 3 人同时进行远程办公（视频会议、大型文件传输），2 名学生在线上课（4K 高清直播、互动答题），同时运行智能扫地机器人、智能冰箱等 5 台智能家居设备，现有网络出现视频卡顿、文件传输中断、指令响应延迟等情况。
商业运营场景举例：
大型商场：一座建筑面积 15 万平方米的购物中心，包含 200 家商铺、5 个餐饮区域、3 个娱乐场馆，日均客流量 5 万人次。商铺需支持智能收银、库存实时同步、电子价签更新，顾客需使用移动支付、AR 导航、线上排队等服务，同时商场部署了 100 + 安防摄像头、50 台智能导购机器人，面临高并发接入、不同业务 QoS 需求差异大、室内信号覆盖不均等问题。
连锁超市：某连锁超市全国有 500 家门店，每家门店面积 1000 平方米，配备 20 台智能收银机、30 个智能货架传感器、10 台冷链监控设备，需实现门店与总部的实时数据同步（库存、销售数据），同时支持顾客自助结账、线上订单即时配送调度，面临跨区域数据传输延迟、设备兼容性差、网络故障影响运营等问题。
公共服务场景举例：
城市交通枢纽：某综合交通枢纽包含高铁站、长途客运站、地铁站，总建筑面积 20 万平方米，日均人流量 10 万人次。枢纽内需支持智能安检设备、实时信息发布屏、导航指引系统稳定运行，同时满足旅客高清视频观看、移动支付、网约车调度等需求，还需实现车辆与调度中心的低时延通信，面临覆盖范围广、移动性强、业务类型复杂等挑战。
社区医院：一家社区医院建筑面积 5000 平方米，设有门诊、急诊、输液室、远程诊疗室，配备 10 台医疗影像设备、20 台移动护理终端、5 套远程会诊系统，医生需实时调取患者病历、传输影像资料，急诊场景需支持远程急救指导，同时患者及家属需使用网络沟通、娱乐，面临医疗数据传输安全要求高、关键业务时延敏感、网络稳定性要求严格等问题。
三、合成问题与答案要求
问题内容要求
结合报告技术：每个问题需紧密关联 6G 确定性网络的核心技术，如网络切片、TSN/DetNet 协议、时间同步、显式路由、冗余机制、边缘计算集成等。
明确任务类型：每个问题归属唯一任务类型（网络规划、网络优化、网络维护、资源编排），内容需贴合该类型核心需求（如网络规划侧重前期部署设计，网络优化侧重现有问题改进，网络维护侧重故障处理与保障，资源编排侧重动态资源分配）。
明确问题核心：清晰说明特定场景下的具体约束条件（如区域面积、设备数量、业务类型）、存在的问题（如时延过高、可靠性不足、覆盖不均）及预期目标（如时延降至 100 微秒内、可靠性达 99.999%），数据描述需详细具体。
具有现实意义：问题需基于真实场景需求，反映 6G 确定性网络在实际应用中的核心痛点，避免虚构无实际价值的场景。
答案内容要求
针对问题解决：围绕 6G 确定性网络关键技术，给出具体可落地的解决方案，包含详细参数（如网络切片数量、时延控制目标、设备部署位置等）。
技术原理阐述：简要说明解决方案所依托的 6G 确定性技术原理，如网络切片如何实现业务隔离、TSN 协议如何保障时间同步等，让提问者理解技术适配性。
可操作性说明：明确解决方案的实施步骤或关键操作要点，如设备部署方案、参数配置方向、管理平台搭建等，确保具备实际落地可行性。
四、输出格式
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
print(chapters[4])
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
    ### 技术文档分析任务：依据文本段中的知识合成若干问答对,请确保按照以下步骤合成：
    1. 从文本段中提取若干知识实体作为关键词，提取到的知识实体必须是文本段中的核心内容。
    2. 根据提取到的关键词，生成若干问答对，问题和答案必须紧密围绕关键词展开。
    ### 合成问答对内容要求：
    1. 问题聚焦于文本段中提取出的关键词。
    2. 答案准确、完整，直接来自文本内容。
    3. 每个问答对包含"input"（问题）和"output"（答案）以及"word"(关键词)字段，其中关键词字段包含该问答对所依据的所有关键词（必须是之前提取出的关键词），多个关键词之间用逗号分隔。
    4. 问答对可以有内容重复，但总体必须具有多样性
    5. 题目和答案的内容不能包括“文中”，“本文”，“文档指出”，“结合文档内容”，“上述”，“如图”等词语，也不能提到文章中的章节标题和图表，同时，题目不能包含文章中所引用的文献，题目和答案必须是独立的完整内容
    6. 合成的问答对需要概括文章中的核心知识点内容。
    7. 如果给出的文章内容无法生成符合要求的问答对，请直接返回空的JSON数组：[]，例如只包含参考文献和贡献者等内容的段落。
    8. 合成的问题必须满足下面的任务特定要求。
    **文章内容**：{chapters[i]}  

    **任务特定要求**：{type_prompts[key]}

    **JSON格式输出**：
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
            qa_pairs.append(
                {"input": match[0], "output": match[1], "question_type": key,"domain":match[2], "chapter": i + 1,
                 "tech": "确定性网络"})
            print("匹配成功")
        # Save to question_gen.json
        with open("/home/oyzp/6G/train_dataset/Deterministic_Network/DN_question_gen_domain.json", "r+", encoding="utf-8") as f:
            try:
                existing_data = json.load(f)  # 读取现有内容
            except json.JSONDecodeError:
                existing_data = []  # 如果文件为空或格式错误，初始化为空列表

            existing_data.extend(qa_pairs)  # 将新生成的内容追加到现有内容

            f.seek(0)  # 将文件指针移到开头
            json.dump(existing_data, f, ensure_ascii=False, indent=4)  # 写入更新后的内容
            f.truncate()  # 清除多余内容
