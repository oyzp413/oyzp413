import copy
import json
import numpy as np
from ollama import chat
import re
import time
#导入所需的包

with open('/home/oyzp/6G/hardness_test/test_if_cot.json', 'r', encoding='utf-8') as f:
    question = json.load(f)


prompt="""
请基于 6G 领域知识，判断给定题目是否属于 “困难”类型问题，给定的题目一共只具有“困难”、“不困难”两种类型。困难问题的核心定义为：需通过 “逻辑推导、信息串联、因果关联” 等认知操作才能解答，而非仅依赖单个知识点的直接回忆或复述。
困难题目至少符合以下3个特点之一，且必须要经过逻辑推导才能得出答案，而非直接根据知识得出答案，请根据这四个特点进行分析，禁止仅凭主观感受判断：
1.深度理解类：需对单个核心知识点进行 “原理拆解、边界分析或局限性探讨”，而非仅回忆定义。例如 “说明超大规模 MIMO 技术在高频段应用时，波束赋形为何会面临‘路径损耗加剧’的问题”（单跳，但需理解技术原理与环境的关联）。
2.多维度关联类：需串联2个及以上独立知识点（多跳），通过逻辑推导、因果关联或协同分析作答。例如 “结合 6G 车联网的低时延需求与边缘计算的算力特性，说明两者如何协同支撑自动驾驶场景”（多跳，需跨技术 - 场景维度关联）。
4.对比分析类：需对 2 个及以上相似技术、标准或方案进行 “差异点拆解、适用场景区分或性能优劣对比”，而非仅单独描述各技术。例如 “对比 6G 中‘太赫兹通信’与‘可见光通信’在传输速率、覆盖范围与抗干扰能力上的核心差异，说明各自的适用场景”（单跳或多跳，需对比维度分析）。
请通过以下三个步骤进行判断，且必须顺序执行：
第一步：通读题目，提取题目考查的 “核心知识点” 与 “提问方式”（如 “原理拆解”“关联分析”“场景落地”“对比”）。
第二步：对照上述 “困难题目3类核心特征”，判断题目是否符合其中任一特征，若不符合则判定为 “非困难类型”（基础记忆类），同时判断题目是否需要通过逻辑推导来完成，如果不需要，则判定为“非困难类型”。
第三步：根据格式输出结果，输出0代表不困难，输出1代表困难。
**JSON格式输出**：
    [
        {{
            "input": "题目内容1",
            "output": "0"
           
        }},
        {{
            "input": "题目内容2",
            "output": "1"
        }},
        # ... 更多问答对
    ]
"""

for ques in range(32,len(question)):

    response = chat(
        model="qwen3:14b-fp16",
        messages=[
            {"role": "user", "content":prompt+ "题目:\n问题:"+question[ques]["input"]+"\n"+"答案:"+question[ques]["output"]+"\n"}],
        #stream=True
    )

    print(response['message']['content'])

    qa_pairs = []
    """
    matches = re.findall(r'\{\s*"input":\s*"(.*?)",\s*"output":\s*"(.*?)"\s*\}', response['message']['content'], re.DOTALL)
    for match in matches:
        qa_pairs.append({"input": match[0], "output": match[1]})
        print("匹配成功")
    """
    matches = re.findall(r'\{\s*"input":\s*"(.*?)",\s*"output":\s*"(.*?)"\s*\}',
                         response['message']['content'], re.DOTALL)
    for match in matches:
        # qa_pairs.append({"input": match[0], "output": match[1], "word": match[2]})
        # qa_pairs.append({"input": match[0], "output": match[1], "word": match[2], "question_type": key})
        qa_pairs.append({ "题目": match[0], "难度": match[1]})
        print("匹配成功")
    # Save to question_gen.json
        with open('/home/oyzp/6G/hardness_test/ans.json', 'r+', encoding='utf-8') as f:
            try:
                existing_points = json.load(f)  # 读取现有内容
            except json.JSONDecodeError:
                existing_points = []  # 如果文件为空或格式错误，初始化为空列表
            existing_points.extend(qa_pairs)  # 将新生成的内容追加到现有内容  # 将新生成的内容追加到现有内容
            f.seek(0)  # 将文件指针移到开头
            json.dump(existing_points, f, ensure_ascii=False, indent=2)  # 写入更新后的内容
            f.truncate()  # 清除多余内容

