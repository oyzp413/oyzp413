import json
path="/home/oyzp/6G/train_dataset/Deterministic_Network/DN_question_gen.json"
# Load the JSON file
with open(path, 'r', encoding='utf-8') as file:
    data = json.load(file)

from collections import OrderedDict

# Add the "instruction" field to each entry
for i, entry in enumerate(data):
    data[i] = OrderedDict([("instruction", "请回答下面的问题"), *entry.items()])

# Save the updated JSON back to the file
with open(path, 'w', encoding='utf-8') as file:
    json.dump(data, file, ensure_ascii=False, indent=4)