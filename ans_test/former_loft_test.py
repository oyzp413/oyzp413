from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
from peft import PeftModel
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import json
mode_path = '/home/nccl_share/nlp_share/Llama_models/Llama-3.1-8B-Instruct'
####################################未微调模型答案生成
with open('/home/oyzp/6G/test_datase/Deterministic_Network/DN_question_gen.json', 'r', encoding='utf-8') as f:
    test_data = json.load(f)
instructions = [item['input'] for item in test_data]
true_outputs = [item['output'] for item in test_data]

# 加载tokenizer
tokenizer = AutoTokenizer.from_pretrained(mode_path, trust_remote_code=True)

# 加载模型
model = AutoModelForCausalLM.from_pretrained(mode_path, device_map="auto",torch_dtype=torch.bfloat16, trust_remote_code=True).eval()

prompt = "你是谁？"

messages = [
        {"role": "system", "content": "请回答下面的问题"},
        {"role": "user", "content": prompt}
]

input_ids = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
model_inputs = tokenizer([input_ids], return_tensors="pt").to('cuda')
generated_ids = model.generate(model_inputs.input_ids,max_new_tokens=512)
generated_ids = [
    output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
]
response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
print(response)
##循环测试
predicted_outputs = []
for instruction in instructions[:]:
    messages = [
        #{"role": "system", "content": "现在你要回答6G网络相关问题,回答要简洁明了，不要超过一句话"},
        {"role": "system", "content": "请回答下面的问题"},
        {"role": "user", "content": instruction}
    ]
    input_ids = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    model_inputs = tokenizer([input_ids], return_tensors="pt").to('cuda')
    generated_ids = model.generate(model_inputs.input_ids, max_new_tokens=512)
    generated_ids = [
        output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
    ]
    response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
    print(response)

    predicted_outputs.append(response)


# 将结果保存到 ans.json 文件中
with open('/home/oyzp/6G/test_datase/Deterministic_Network/ans/DN_ans_former.json', 'w', encoding='utf-8') as f:
    json.dump(predicted_outputs, f, ensure_ascii=False, indent=4)