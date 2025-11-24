import fitz  # PyMuPDF
from tqdm import tqdm
import ollama
import numpy as np
import faiss

def load_pdf(pdf_path):
    doc = fitz.open(pdf_path)
    pages = []
    for i, page in tqdm(enumerate(doc), total=doc.page_count):
        text = page.get_text()
        pages.append({"page": i, "text": text})
    return pages

pages = load_pdf("/home/oyzp/6G/6_超大规模MIMO技术研究报告（第二版）.pdf")

def split_text(text, chunk_size=300):
    # 简单按字符数切分，可用更智能的分句/分段
    return [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]

def encode(text):
    return ollama.embeddings(model='bge-m3:latest', prompt=text)['embedding']

chunks = []
for page in pages:
    for chunk in split_text(page["text"]):
        if len(chunk.strip()) > 50:  # 过滤过短片段
            chunks.append({"page": page["page"], "text": chunk})
print(f"Total chunks: {len(chunks)}")

chunk_embeddings = np.load("/home/oyzp/6G/RAG/chunk_embeddings.npy")

# 建立faiss索引
faiss.normalize_L2(chunk_embeddings)
faiss_index = faiss.index_factory(chunk_embeddings.shape[1], "Flat", faiss.METRIC_INNER_PRODUCT)
faiss_index.add(chunk_embeddings)

question = "导频污染对系统容量有何影响？"
print(question)

    # 将问题编码
question_embedding = encode(question)

    # 检索到最相关的top1分段
question_embedding = np.array([question_embedding])
question_embedding = question_embedding.astype('float32')
faiss.normalize_L2(question_embedding)
_, index_matrix = faiss_index.search(question_embedding, k=3)

print (f"Top 1 relevant chunk index: {chunks[index_matrix[0][0]]}")

