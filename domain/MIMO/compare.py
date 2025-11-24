import copy
import json
import numpy as np
from networkx.algorithms.operators.unary import reverse
from scipy.stats import ttest_rel
from scipy.stats import wilcoxon
with open('/home/oyzp/6G/domain/MIMO/qwen2.5_point.json', 'r', encoding='utf-8') as f:
    former_point_data = json.load(f)

with open('/home/oyzp/6G/domain/MIMO/point_words.json', 'r', encoding='utf-8') as f:
    point_data = json.load(f)


point_data=point_data[:]
former_point_data=former_point_data[:]
point=0
former_point=0
#计算平均值差距
min_len=min(len(former_point_data),len(point_data))
print(f"微调前模型平均分为{np.mean(former_point_data)}")
print(f"微调后模型平均分为{np.mean(point_data)}")

#计算两个文件的标准差
print(f"微调前模型分数的标准差为: {np.std(former_point_data)}")
print(f"微调后模型分数的标准差为: {np.std(point_data)}")


# 计算配对样本 t 检验
t_stat, p_value = ttest_rel(point_data[:min_len], former_point_data[:min_len])

print(f"配对样本 t 检验的 t 值为: {t_stat}")
print(f"配对样本 t 检验的 p 值为: {p_value}")

#计算变好题目的比例
delta_scores = [point_data[i] - former_point_data[i] for i in range(min_len)]
delta_positive = sum(1 for delta in delta_scores if delta > 0)
delta_zero = sum(1 for delta in delta_scores if delta == 0)
delta_negative = sum(1 for delta in delta_scores if delta < 0)

total = len(delta_scores)
print(f"Delta > 0（变好）的题目数量及占比: {delta_positive} ({delta_positive / total * 100:.2f}%)")
print(f"Delta = 0（不变）的题目数量及占比: {delta_zero} ({delta_zero / total * 100:.2f}%)")
print(f"Delta < 0（变差）的题目数量及占比: {delta_negative} ({delta_negative / total * 100:.2f}%)")



# 计算 Wilcoxon Signed-Rank Test
stat, p_value = wilcoxon(point_data[:min_len], former_point_data[:min_len])

print(f"Wilcoxon Signed-Rank Test 的统计量为: {stat}")
print(f"Wilcoxon Signed-Rank Test 的 p 值为: {p_value}")

#绘制差值散点图片
import matplotlib.pyplot as plt

# 绘制散点图
plt.figure(figsize=(10, 6))
colors = ['green' if d > 0 else 'red' if d < 0 else 'gray' for d in delta_scores]
plt.scatter(range(min_len), delta_scores, alpha=0.7, c=colors, label='Score Difference')

# 添加参考线
plt.axhline(0, color='red', linestyle='--', linewidth=1, label='Zero Difference')

# 设置标题和标签
#plt.title('Score Differences Before and After Fine-Tuning', fontsize=14)
plt.title('Score Differences Between qwen2.5:16b and Model After Fine-Tuning', fontsize=14)
plt.xlabel('Sample Index', fontsize=12)
plt.ylabel('Score Difference', fontsize=12)
plt.legend()
plt.grid(alpha=0.3)

# 显示图形
plt.savefig('/home/oyzp/6G/domain/MIMO/finetune_delta_scatter.png')


#绘制箱线图
# 绘制箱线图
plt.figure(figsize=(10, 6))
#plt.boxplot([former_point_data, point_data], tick_labels=['Before Fine-Tuning', 'After Fine-Tuning'], patch_artist=True)
plt.boxplot([former_point_data, point_data], tick_labels=['qwen2.5:16b', 'After Fine-Tuning'], patch_artist=True)
# 设置标题和标签
#plt.title('Score Distribution Before and After Fine-Tuning', fontsize=14)
plt.title('Score Differences Between qwen2.5:16b and Model After Fine-Tuning', fontsize=14)
plt.ylabel('Scores', fontsize=12)

# 显示图形
plt.savefig('/home/oyzp/6G/domain/MIMO/finetune_boxplot.png')


#结合直方图与核密度图

import seaborn as sns
# 绘制直方图和核密度图
plt.figure(figsize=(10, 6))

# 微调前得分
#sns.histplot(former_point_data, kde=True, color='blue', label='Before Fine-Tuning', stat='density', alpha=0.6)
sns.histplot(former_point_data, kde=True, color='blue', label='qwen2.5:16b', stat='density', alpha=0.6)
# 微调后得分
sns.histplot(point_data, kde=True, color='orange', label='After Fine-Tuning', stat='density', alpha=0.6)

# 设置标题和标签
#plt.title('Probability Distribution of Scores Before and After Fine-Tuning', fontsize=14)\
plt.title('Probability Distribution of Scores Between qwen2.5:16b and Model After Fine-Tuning', fontsize=14)
plt.xlabel('Scores', fontsize=12)
plt.ylabel('Density', fontsize=12)
plt.legend()
plt.grid(alpha=0.3)

# 显示图形
plt.savefig('/home/oyzp/6G/domain/MIMO/finetune_hist_kde.png')