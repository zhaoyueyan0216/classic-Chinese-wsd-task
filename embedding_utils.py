import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel
from typing import List

# 古汉语BERT编码器
class GuWenBERTEncoder:
    def __init__(self, model_name="/mimer/NOBACKUP/groups/cik_data/yueyan/testfrozen_pipeline/llm_cache/models--ethanyt--guwenbert-base/snapshots/eff0d4a5196d7bf7b8be746c5c6437e89d8b9061", batch_size=64):
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            local_files_only=True,
            use_fast=False
        )
        self.model = AutoModel.from_pretrained(
            model_name,
            local_files_only=True
        )
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"   🧠 使用设备: {self.device}")
        print(f"   📦 批处理大小: {batch_size}")
        if torch.cuda.is_available():
            print(f"   🚀 GPU加速: 可用 ({torch.cuda.get_device_name(0)})")
            print(f"   📊 GPU内存: {torch.cuda.memory_allocated()/1024/1024:.2f} MB 已分配")
        self.model.to(self.device)
        self.model.eval()
        self.batch_size = batch_size
    @torch.no_grad()
    def encode(self, texts: List[str]) -> np.ndarray:
        """使用批处理方式对文本进行编码，提高处理速度"""
        embeddings = []
        
        # 将文本分批次处理
        for i in range(0, len(texts), self.batch_size):
            batch_texts = texts[i:i+self.batch_size]
            
            # 对批次文本进行tokenize
            inputs = self.tokenizer(
                batch_texts,
                return_tensors="pt",
                truncation=True,
                max_length=512,
                padding=True,  # 批次内填充到相同长度
            )
            
            # 将输入移到设备上
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # 前向传播获取输出
            outputs = self.model(**inputs)
            
            # 提取CLS向量（句首标记的向量表示）
            cls_vecs = outputs.last_hidden_state[:, 0, :]
            
            # 将结果移回CPU并转换为numpy数组
            embeddings.append(cls_vecs.cpu().numpy())
        
        # 合并所有批次的结果
        return np.vstack(embeddings)

# 初始化全局编码器实例
print("\n🔧 初始化古汉语BERT编码器...")
guwen_encoder = GuWenBERTEncoder()
print("✅ 古汉语BERT编码器初始化完成！")

def get_embedding(text, max_length=128):
    """
    获取文本的古汉语BERT嵌入向量
    
    Args:
        text (str): 输入文本
        max_length (int): 最大序列长度
        
    Returns:
        np.ndarray: 文本的嵌入向量，如果处理失败则返回全零向量
    """
    try:
        # 使用古汉语BERT编码器获取嵌入
        embedding = guwen_encoder.encode([text])[0]
        
        # 归一化向量
        embedding = embedding / np.linalg.norm(embedding)
        
        return embedding
    except Exception as e:
        print(f"[Embedding计算] 处理句子时出错: {text[:20]}... | 错误: {str(e)}")
        # 返回全零向量作为fallback
        return np.zeros(768)

def cosine_similarity(vec1, vec2):
    """
    计算两个向量的余弦相似度
    
    Args:
        vec1 (np.ndarray): 第一个向量
        vec2 (np.ndarray): 第二个向量
        
    Returns:
        float: 余弦相似度值
    """
    if vec1 is None or vec2 is None:
        return 0.0
    
    # 确保向量是一维的
    vec1 = np.array(vec1).flatten()
    vec2 = np.array(vec2).flatten()
    
    # 计算点积
    dot_product = np.dot(vec1, vec2)
    
    # 计算向量的范数
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    
    # 防止除以零
    if norm1 == 0 or norm2 == 0:
        return 0.0
    
    # 计算余弦相似度
    similarity = dot_product / (norm1 * norm2)
    
    # 确保返回标量值 - 使用.item()获取numpy标量的Python内置类型，然后转换为float
    if hasattr(similarity, 'item'):
        return float(similarity.item())
    return float(similarity)
