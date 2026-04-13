import json
import os
import re
from collections import defaultdict, Counter
import math
from embedding_utils import get_embedding, cosine_similarity


def char_tokenize(text):
    """
    字级切分：只保留汉字，按字切分
    
    Args:
        text (str): 输入文本
        
    Returns:
        list: 汉字列表
    """
    # 只保留汉字
    chinese_chars = re.findall(r'[\u4e00-\u9fa5]', text)
    return chinese_chars


class BM25:
    """
    BM25算法实现
    """
    def __init__(self, corpus, k1=1.5, b=0.75):
        """
        初始化BM25
        
        Args:
            corpus (list): 语料库，每个元素是一个句子
            k1 (float): BM25参数
            b (float): BM25参数
        """
        self.corpus = corpus
        self.k1 = k1
        self.b = b
        self.avg_doc_len = sum(len(char_tokenize(doc)) for doc in corpus) / len(corpus)
        self.doc_freqs = []
        self.idf = {}
        self.doc_len = []
        
        # 计算文档频率和逆文档频率
        self._calculate_doc_freqs()
        self._calculate_idf()
    
    def _calculate_doc_freqs(self):
        """
        计算文档频率
        """
        for doc in self.corpus:
            tokens = char_tokenize(doc)
            self.doc_len.append(len(tokens))
            freq = Counter(tokens)
            self.doc_freqs.append(freq)
    
    def _calculate_idf(self):
        """
        计算逆文档频率
        """
        total_docs = len(self.corpus)
        for doc in self.corpus:
            tokens = set(char_tokenize(doc))
            for token in tokens:
                if token not in self.idf:
                    doc_count = sum(1 for freq in self.doc_freqs if token in freq)
                    self.idf[token] = math.log((total_docs - doc_count + 0.5) / (doc_count + 0.5) + 1.0)
    
    def score(self, query, doc_idx):
        """
        计算查询与文档的BM25分数
        
        Args:
            query (str): 查询文本
            doc_idx (int): 文档索引
            
        Returns:
            float: BM25分数
        """
        score = 0.0
        tokens = char_tokenize(query)
        doc_freq = self.doc_freqs[doc_idx]
        doc_len = self.doc_len[doc_idx]
        
        for token in tokens:
            if token in doc_freq:
                tf = doc_freq[token]
                idf_val = self.idf.get(token, 0.0)
                score += idf_val * (tf * (self.k1 + 1)) / (tf + self.k1 * (1 - self.b + self.b * doc_len / self.avg_doc_len))
        
        return score
    
    def rank(self, query, top_k=10):
        """
        对语料库中的文档进行排序
        
        Args:
            query (str): 查询文本
            top_k (int): 返回前k个文档
            
        Returns:
            list: 排序后的文档索引和分数
        """
        scores = []
        for i in range(len(self.corpus)):
            score = self.score(query, i)
            scores.append((i, score))
        
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]


def bm25_filter(corpus, query, top_k=5000):
    """
    使用BM25对语料库进行过滤
    
    Args:
        corpus (list): 语料库
        query (str): 查询文本
        top_k (int): 返回前k个句子
        
    Returns:
        list: 排序后的句子列表
    """
    if not corpus:
        return []
    
    print(f"[BM25过滤] 开始BM25排序，语料库大小: {len(corpus)}")
    bm25 = BM25(corpus)
    ranked_indices = bm25.rank(query, top_k=top_k)
    
    # 获取排序后的句子
    ranked_sentences = [corpus[idx] for idx, score in ranked_indices]
    print(f"[BM25过滤] BM25排序完成，返回前 {len(ranked_sentences)} 个句子")
    
    return ranked_sentences


def load_corpus_from_folder(folder_path):
    """
    从文件夹中加载语料库
    
    Args:
        folder_path (str): 语料库文件夹路径
        
    Returns:
        list: 句子列表
    """
    sentences = []
    processed_files = 0
    total_files = 0
    
    # 计算总文件数
    for root, dirs, files in os.walk(folder_path):
        total_files += len([f for f in files if f.endswith(".txt")])
    
    print(f"[语料库加载] 开始加载文件夹 {folder_path} 中的文本文件")
    print(f"[语料库加载] 预计处理 {total_files} 个文本文件")
    
    # 遍历文件夹中的所有文件
    for root, dirs, files in os.walk(folder_path):
        for file in files:
            if file.endswith(".txt"):
                processed_files += 1
                file_path = os.path.join(root, file)
                try:
                    with open(file_path, "r", encoding="utf-8") as f:
                        content = f.read()
                        
                        # 使用正则表达式分句
                        # 中文句子通常以句号、问号、感叹号结尾
                        content = content.replace("\n", " ")
                        content = content.replace("\r", " ")
                        # 合并多个空格
                        content = re.sub(r"\s+", " ", content)
                        # 分句
                        file_sentences = re.split(r"([。！？；])", content)
                        
                        # 重新组合句子和标点
                        combined_sentences = []
                        for i in range(0, len(file_sentences) - 1, 2):
                            sentence = file_sentences[i] + file_sentences[i+1]
                            if sentence.strip():
                                combined_sentences.append(sentence.strip())
                        
                        sentences.extend(combined_sentences)
                        if processed_files % 10 == 0:
                            print(f"[语料库加载] 已处理 {processed_files}/{total_files} 个文件，累计加载 {len(sentences)} 个句子")
                except UnicodeDecodeError:
                    # 如果utf-8解码失败，尝试使用gbk
                    try:
                        with open(file_path, "r", encoding="gbk") as f:
                            content = f.read()
                            content = content.replace("\n", " ")
                            content = content.replace("\r", " ")
                            content = re.sub(r"\s+", " ", content)
                            file_sentences = re.split(r"([。！？；])", content)
                            
                            combined_sentences = []
                            for i in range(0, len(file_sentences) - 1, 2):
                                sentence = file_sentences[i] + file_sentences[i+1]
                                if sentence.strip():
                                    combined_sentences.append(sentence.strip())
                            
                            sentences.extend(combined_sentences)
                            if processed_files % 10 == 0:
                                print(f"[语料库加载] 已处理 {processed_files}/{total_files} 个文件，累计加载 {len(sentences)} 个句子")
                    except Exception as e:
                        print(f"[语料库加载错误] 读取文件 {file_path} 时出错：{e}")
                except Exception as e:
                    print(f"[语料库加载错误] 读取文件 {file_path} 时出错：{e}")
    
    print(f"[语料库加载完成] 共处理 {processed_files} 个文件，加载了 {len(sentences)} 个句子")
    return sentences


def precompute_sentence_embeddings(sentences, target_word=None, sense_gloss=None):
    """
    预计算句子的embedding
    
    Args:
        sentences (list): 句子列表
        target_word (str, optional): 目标词，用于过滤句子
        sense_gloss (str, optional): 义项解释，用于BM25排序
        
    Returns:
        tuple: (filtered_sentences, sentence_embeddings)，过滤后的句子列表和对应的embedding列表
    """
    print(f"\n[Embedding预计算] 开始预计算句子embedding")
    
    # 过滤包含目标词的句子
    if target_word:
        filtered_sentences = [s for s in sentences if target_word in s]
        print(f"[Embedding预计算] 目标词: {target_word}，过滤后句子数: {len(filtered_sentences)}")
    else:
        filtered_sentences = sentences
        print(f"[Embedding预计算] 处理所有句子，总数: {len(filtered_sentences)}")
    
    if not filtered_sentences:
        print(f"[Embedding预计算] 没有找到符合条件的句子")
        return [], []
    
    # 使用BM25排序，取前5000个句子
    if sense_gloss and len(filtered_sentences) > 5000:
        print(f"[Embedding预计算] 使用BM25排序，取前5000个句子")
        filtered_sentences = bm25_filter(filtered_sentences, sense_gloss, top_k=5000)
    
    # 预计算embedding - 使用批处理提高效率
    sentence_embeddings = []
    batch_size = 32  # 设置批处理大小
    num_batches = len(filtered_sentences) // batch_size + (1 if len(filtered_sentences) % batch_size > 0 else 0)
    
    for batch_idx in range(num_batches):
        start_idx = batch_idx * batch_size
        end_idx = start_idx + batch_size
        batch_sents = filtered_sentences[start_idx:end_idx]
        
        for sent in batch_sents:
            emb = get_embedding(sent)
            sentence_embeddings.append(emb)
        
        # 更新进度
        processed_count = end_idx if end_idx <= len(filtered_sentences) else len(filtered_sentences)
        if processed_count % 1000 == 0 or processed_count == len(filtered_sentences):
            print(f"[Embedding预计算] 已处理 {processed_count}/{len(filtered_sentences)} 个句子")
    
    print(f"[Embedding预计算] 完成，共预计算 {len(sentence_embeddings)} 个句子的embedding")
    return filtered_sentences, sentence_embeddings


def retrieve_supporting_sentences(sense_gloss, target_word, historical_corpus=None, 
                                  preloaded_corpus=None, sentence_embeddings=None, 
                                  top_k=5, threshold=0.5):
    """
    检索与给定义项相关的支持句
    
    Args:
        sense_gloss (str): 义项的解释
        target_word (str): 目标词
        historical_corpus (str, optional): 历史语料库（可以是JSON文件或文件夹路径）
        preloaded_corpus (list, optional): 预加载的语料库句子列表
        sentence_embeddings (list, optional): 预计算的句子embedding列表
        top_k (int): 返回前k个支持句
        threshold (float): 相似度阈值
        
    Returns:
        list: 支持句列表，每个元素包含sentence和similarity
    """
    print(f"\n[支持句检索] 开始检索支持句")
    print(f"[支持句检索] 目标词: {target_word}")
    print(f"[支持句检索] 义项解释: {sense_gloss}")
    print(f"[支持句检索] 检索参数: top_k={top_k}, threshold={threshold}")
    
    # 加载或使用预加载的语料库
    if preloaded_corpus:
        print(f"[支持句检索] 使用预加载的语料库，共 {len(preloaded_corpus)} 个句子")
        sentences = preloaded_corpus
    elif os.path.isfile(historical_corpus) and historical_corpus.endswith(".json"):
        print(f"[支持句检索] 从JSON文件加载语料库")
        with open(historical_corpus, "r", encoding="utf-8") as f:
            corpus_data = json.load(f)
        sentences = corpus_data.get("RECORDS", [])
        # 确保sentences是句子列表
        if sentences and isinstance(sentences[0], dict):
            sentences = [s["txt"] for s in sentences if "txt" in s]
    elif os.path.isdir(historical_corpus):
        # 从文件夹加载语料库
        print(f"[支持句检索] 从文件夹加载语料库")
        sentences = load_corpus_from_folder(historical_corpus)
    else:
        raise ValueError(f"historical_corpus必须是JSON文件或文件夹路径，当前是：{historical_corpus}")
    
    print(f"[支持句检索] 语料库总句子数: {len(sentences)}")
    
    # 过滤包含目标词的句子
    filtered_sentences = [s for s in sentences if target_word in s]
    print(f"[支持句检索] 包含目标词的句子数: {len(filtered_sentences)}")
    
    if not filtered_sentences:
        print(f"[支持句检索] 没有找到包含目标词 '{target_word}' 的句子")
        return []
    
    # 使用BM25排序，取前5000个句子
    if len(filtered_sentences) > 5000:
        print(f"[支持句检索] 使用BM25排序，取前5000个句子")
        filtered_sentences = bm25_filter(filtered_sentences, sense_gloss, top_k=5000)
    
    # 构建义项的嵌入
    print(f"[支持句检索] 开始计算义项嵌入")
    sense_text = f"{sense_gloss}"
    sense_embedding = get_embedding(sense_text)
    print(f"[支持句检索] 义项嵌入计算完成，向量维度: {len(sense_embedding)}")
    
    # 计算每个句子与义项的相似度
    print(f"[支持句检索] 开始计算相似度")
    similarities = []
    
    # 实时计算embedding（只对BM25筛选后的句子计算）
    print(f"[支持句检索] 实时计算 {len(filtered_sentences)} 个句子的embedding和相似度")
    for i, sent in enumerate(filtered_sentences):
        if i % 100 == 0 and i > 0:
            print(f"[支持句检索] 已处理 {i}/{len(filtered_sentences)} 个句子")
        
        sent_embedding = get_embedding(sent)
        sim = cosine_similarity(sense_embedding, sent_embedding)
        
        if sim >= threshold:
            similarities.append((sent, sim))
    
    print(f"[支持句检索] 相似度计算完成，找到 {len(similarities)} 个相似度大于阈值 {threshold} 的句子")
    
    # 按相似度排序并返回前k个
    similarities.sort(key=lambda x: x[1], reverse=True)
    top_similarities = similarities[:top_k]
    
    print(f"[支持句检索] 返回前 {len(top_similarities)} 个支持句")
    for i, (sent, sim) in enumerate(top_similarities):
        print(f"[支持句检索] Top-{i+1} (相似度: {sim:.4f}): {sent[:50]}...")
    
    return [
        {"sentence": sent, "similarity": sim}
        for sent, sim in top_similarities
    ]