from ollama import chat
import re
import time
start_time=time.time()
#导入所需的包
import numpy as np

import json
####################################不同表达形式生成问答对


with open('/home/oyzp/6G/dataset2/question_gen_3.json', 'r', encoding='utf-8') as file:
    data = json.load(file)
for item in data:
    prompt = """
    请根据以下问题答案对生成5条问题答案对，其中问题和答案的描述方式不同，但内容和含义相同，如果问题或答案中包含重要的数字信息（如二值神经网络（BNN）模型的主要优势是：计算复杂度降为传统CNN的20%），则生成十对含义和该问答对相同的问答对，输出格式为：
    question:{问题}
    answer:{答案}
    问题答案对如下；
    """
    prompt += f"""
    "question": "{item['input']}",
    "answer": "{item['output']}"
    """
    print(prompt)
    response = chat(
        model="qwen3:14b-fp16",
        messages=[
            {"role": "user", "content":prompt}],
        #stream=True
    )
    i=1
    #for chunk in response:
    #    i+=1
    #    print(chunk['message']['content'],end='',flush=True)
    print(response)
    # 假设 response['message']['content'] 包含生成的10条问题答案对
    data = response['message']['content']

    text="""
    <think>\n好的，用户让我根据提供的问答对生成10条新的问题答案对，要求问题和答案案的内容。原问题问的是太赫兹频段的天然优势，答案提到超大带宽，同时指出绕射能力强、传输损耗低和抗干扰性好不是其优势，甚至提到路径损耗严重。\n\n接下来，我需要确保新生成的问题和答案保超高数据速率，毫米级精度感知，以及排除其他选项的原因。\n\n我需要考虑不同的问题角度，比如问“太赫兹频段的主要优势是什么？”或者“为什么太赫兹频段适合高速数据传输？”答案部分可能需要调整息呈现的顺序。例如，原答案先讲带宽，再讲应用，然后排除其他因素。新答案可以先讲应用，再讲带宽，或者先指出其他因素不是优势，再强调带宽。\n\n同时，要检查每个答案是否准确，确保没有错误\n\n可能还需要考虑用户可能的深层需求，比如他们可能在准备考试或做研究，需要多种表述方式来加深理解。因此，生成多样化的问答对有助于不同学习方式的人掌握知识点。\n\n最后，确保输出格式正kdown，保持简洁。检查是否有重复的问题或答案，确保10条都是独特的。\n</think>\n\nquestion: 太赫兹频段的核心优势体现在哪些方面？\nanswer: 其核心优势在于0.1-10THz的超宽频谱范围，可支撑什么太赫兹频段被寄予厚望？\nanswer: 因其0.1-10THz的超大带宽特性，可实现数据速率突破和高精度感知。需澄清的是，该频段实际存在严重传输损耗，抗干扰能力也非其优势。\n\nquestion: 太赫兹射能力和抗干扰性并非其优势。\n\nquestion: 什么特性使太赫兹频段具有应用潜力？\nanswer: 0.1-10THz的超大带宽使其具备实现超高数据速率和毫米级感知的能力。需要说明的是，该频段实际存在严超宽频谱带，可支撑高速通信和高精度感知。需注意，该频段存在显著路径损耗，绕射能力和抗干扰性并非其优势。\n\nquestion: 为何太赫兹频段被视为通信新方向？\nanswer: 因其0.1-10THz的超大带信潜力源于什么？\nanswer: 源于0.1-10THz的超宽频谱范围，可实现超高数据速率和精密感知。需注意，该频段存在显著路径损耗，绕射能力和抗干扰性并非其优势。\n\nquestion: 太赫兹频段的主要技也非其优势。\n\nquestion: 什么特性让太赫兹频段具备通信价值？\nanswer: 0.1-10THz的超宽频谱带使其具备实现超高数据速率和毫米级感知的潜力。需注意，该频段实际存在显著路径损耗，抗干扰性频段为何被关注通信领域？\nanswer: 因其0.1-10THz的超大带宽特性，可实现数据速率突破和精密感知。但需澄清，该频段存在严重传输损耗，抗干扰能力也非其优势。', images=None, tool_calls=None)
    成
    """
    ## 匹配问题-答案对的正则表达式
    pattern = r"question:\s*(.*?)\s*answer:\s*(.*?)(?=\s*question:|\s*$)"
    pairs = re.findall(pattern, data, re.DOTALL)

    # 清理数据并构建字典列表
    qa_pairs = []
    for i, (q, a) in enumerate(pairs, 1):
        # 移除多余空格和换行符
        q_clean = re.sub(r'\s+', ' ', q).strip()
        a_clean = re.sub(r'\s+', ' ', a).strip()

        # 构建字典
        qa_pairs.append({
            "instruction": "请回答下面的问题",
            "input": q_clean,
            "output": a_clean
        })

        # 读取现有的 gen_data.json 文件内容
    try:
        with open('/home/oyzp/6G/dataset2/question_extend_3.json', 'r', encoding='utf-8') as f:
            existing_data = json.load(f)
    except FileNotFoundError:
        existing_data = []

        # 将新的数据追加到现有数据中
    existing_data.extend(qa_pairs)

        # 保存更新后的数据到 gen_data.json 文件
    with open('/home/oyzp/6G/dataset2/question_extend_3.json', 'w', encoding='utf-8') as f:
        json.dump(existing_data, f, ensure_ascii=False, indent=2)
    print(f"成功将数据追加到 gen_data.json，当前总条数：{len(existing_data)}")