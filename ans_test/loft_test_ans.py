from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
from peft import PeftModel
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import json
mode_path = '/home/nccl_share/nlp_share/Llama_models/Llama-3.1-8B-Instruct'
lora_path = '/home/oyzp/output/DN/peft_by_6G_train_dataset_Deterministic_Network_DN_question_gen.json/checkpoint-610' # 这里改称你的 lora 输出对应 checkpoint 地址
with open('/home/oyzp/6G/test_datase/Deterministic_Network/DN_question_gen.json', 'r', encoding='utf-8') as f:
    test_data = json.load(f)
instructions = [item['input'] for item in test_data]
true_outputs = [item['output'] for item in test_data]
##############################################3微调后模型答案生成
# 加载tokenizer
tokenizer = AutoTokenizer.from_pretrained(mode_path, trust_remote_code=True)

# 加载模型
model = AutoModelForCausalLM.from_pretrained(mode_path, device_map="auto",torch_dtype=torch.bfloat16, trust_remote_code=True).eval()

# 加载lora权重
model = PeftModel.from_pretrained(model, model_id=lora_path)

prompt = "你是谁？"

messages = [
        #{"role": "system", "content": "现在你要回答6G网络相关问题"},
        {"role": "system", "content": "请回答下面的问题"},
        {"role": "user", "content": prompt}
]

input_ids = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
print(input_ids)
model_inputs = tokenizer([input_ids], return_tensors="pt").to('cuda')
print(model_inputs)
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
        #{"role": "system", "content": "现在你要回答6G网络相关问题"},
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
with open('/home/oyzp/6G/test_datase/Deterministic_Network/ans/DN_ans.json', 'w', encoding='utf-8') as f:
    json.dump(predicted_outputs, f, ensure_ascii=False, indent=4)


"""

model_name = "/ssd_2t_1/nlp_share/models/Llama-3.1-8B-Instruct" # 用你的模型的地址
model = AutoModelForCausalLM.from_pretrained(model_name, device_map="auto",trust_remote_code=True,torch_dtype=torch.bfloat16)
tokenizer = AutoTokenizer.from_pretrained(model_name)

text = ("问：能否介绍一下yoshiki？\n答：")


input_ids = tokenizer(text, return_tensors="pt").input_ids.cuda()
#model_inputs = tokenizer(text, return_tensors="pt").to("cuda")
ans = model.generate(
            input_ids=input_ids,
            #model_kwargs={"torch_dtype": torch.bfloat16}
            max_new_tokens=50
        )
generated_text = tokenizer.decode(ans[0], skip_special_tokens=True)
print(generated_text)

prompt = "请简单介绍一下如何登录荆棘鸟论坛"
messages = [
    {"role": "system", "content": "你是一个了解各种知识的助手"},
    {"role": "user", "content": prompt}
]

text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

model_inputs = tokenizer([text], return_tensors="pt").to('cuda')

generated_ids = model.generate(
    model_inputs.input_ids,
    max_new_tokens=512,
    do_sample=True,
    top_p=0.9,
    temperature=0.5,
    repetition_penalty=1.1,
    #eos_token_id=tokenizer.encode('<|eot_id|>')[0],
)
generated_ids = [
    output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
]

response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]

print(response)
"""