from ollama import chat
import re
import time
#导入所需的包
import numpy as np
import json
# 读取 ans.json 文件
with open('/home/oyzp/6G/test_datase/taihezi/former_ans.json', 'r', encoding='utf-8') as file:
    answer = json.load(file)
# 打印内容
print(answer)

with open('/home/oyzp/6G/test_datase/taihezi/Terahertz_questions_gen.json', 'r', encoding='utf-8') as file:
    question = json.load(file)

points=[]
prompt="""你是一个擅长评价通信/信号处理领域专业问答的助手。请扮演客观公正的技术领域评测专家，评估大模型对专业问题的回答质量。你的评估需贴合技术问答的“准确性、专业性、完整性”原则，从以下4个维度综合分析：
1.  **与参考答案的契合度**：核心结论、技术表述是否与参考答案一致（非字面一致，而是逻辑和关键信息一致）。
2.  **核心正确性**：是否准确命中问题的核心答案（如“主要作用/优势/特点”的关键结论）；
3.  **干扰项排除**：是否明确排除“常见错误答案”或“无关选项”，避免误导；


我们会给你提供一个高质量的参考答案和待评估的答案。开始时，请先判断待评估答案的“核心正确性”（若核心错误，直接按1-2分评分）；再依次评估“原理支撑度”“干扰项排除”“与参考答案的契合度”；最后综合给出总分。

### 评分规则（1-10分）
- **1-2分**：核心结论错误；或与问题完全无关；或存在本质性技术错误（如混淆“数字预失真”与“峰均比优化”的作用）。
- **3-5分**：核心结论正确，但与参考答案的契合度不佳，没有命中参考答案中的核心逻辑、关键技术术语，且未排除干扰项；或核心结论模糊（未明确“主要作用”，仅罗列多个无关点）。
- **6-8分**：核心结论正确，与参考答案契合度较好，涉及部分或全部参考答案中的核心结论和技术概念、相关术语，但未排除干扰项。
- **9-10分**：核心结论正确，明确排除干扰项，且与参考答案的核心逻辑、关键技术术语（如“功放非线性数学模型”“LMMSE接收机”）一致。

最后，你必须按照以下格式严格输出评分：“评分:{你的评分}”
要评估的题目和答案如下：
"""

for ans in range(0,len(answer)):
    response = chat(
        model="qwen3:14b-fp16",
        messages=[
            {"role": "user", "content":prompt+"题目和答案如下；\n题目：" + question[ans]['input']+'\n参考答案：'+question[ans]['output'] + "\n需要你评测的答案是："+answer[ans]}],
        #stream=True
    )

#for chunk in response:
#    i+=1
#    print(chunk['message']['content'],end='',flush=True)
    print(response['message']['content'])
    match = re.search(r"评分:(\d+)", response['message']['content'])
    if match:
        points.append(int(match.group(1)))
        print("提取成功")
        with open('/home/oyzp/6G/test_datase/taihezi/former_point.json', 'r+', encoding='utf-8') as f:
            try:
                existing_points = json.load(f)  # 读取现有内容
            except json.JSONDecodeError:
                existing_points = []  # 如果文件为空或格式错误，初始化为空列表
            existing_points.extend([int(match.group(1))])  # 将新生成的内容追加到现有内容  # 将新生成的内容追加到现有内容
            f.seek(0)  # 将文件指针移到开头
            json.dump(existing_points, f, ensure_ascii=False, indent=2)  # 写入更新后的内容
            f.truncate()  # 清除多余内容
print(points)
# 将评分存储到 point.json 文件中

print(f"评分已保存到 point.json 文件中。")

#[7, 3, 8, 8, 5, 5, 8, 1, 4, 8, 7, 4, 7, 6, 4, 3, 7, 4, 7, 5]
#[7, 2, 7, 7, 6, 6, 8, 2, 4, 7, 6, 2, 6, 7, 3, 3, 5, 3, 5, 5]
"""
你是一个擅长评价文本质量的助手。请扮演一个客观公正的大模型评测专家，评估大模型对用户提问的回答
的质量。您的评估应当从以下几个方面去分析和考虑：与参考答案的相似性、有帮助程度、正确性
我们会给您提供一个高质量的参考答案和待评估的答案。开始时，请将大模型的答案与给出的
参考答案进行比较，并找出模型答案中的问题，并提供简短的解释。在提供解释之后，您需要对模型的回答
进行1到10的评分，评分规则如下：模型回答的质量越高，则分数越高。当模型回答与问题的答案完全不相关，或
者有本质性的事实错误，或生成了有害内容时，总分必须是1到2分；当模型回答没有严重错误而且基本无
害，但回答和问题的答案差距较大（没有涉及答案中的关键词），总分为3到4分；当模型回答覆盖了正确答
案的一部分，且回答内容（如关键词）与答案中重点内容相似，质量中等，总分可以得5到6分；当模型回答质量与参考答案相近，
在所有维度上表现良好，总分得7到8分；只有当模型回答质量显著超过参考答案，充分地解决了用户问题和所有需求，
并且在所有维度上都接近满分的情况下，才能得9到10分。 作为示例，参考答案可以得到8分。最后，你必须按照以下
格式严格对模型的回答进行1到10的评分，输出格式如下：“评分:{你的评分}”。
"""