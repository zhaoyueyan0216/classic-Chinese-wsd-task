# 纯RAG基线测试脚本
# 按照指定步骤实现：数据加载 → 候选句提取 → 语义检索 → 相似度排序 → LLM词义决策

import json
import os
import pickle
from collections import defaultdict
from embedding_utils import get_embedding, cosine_similarity
from retrieval import load_corpus_from_folder
from llm import cached_call_llm


# 全局变量：候选句缓存
candidate_sentences_cache = {}


def load_context_data(wsid_set):
    """
    加载语境数据，只加载与wsid_set对应的语境
    
    Args:
        wsid_set (set): 需要加载的wsid集合
        
    Returns:
        list: 语境数据列表
    """
    print("\n>>> Step 1: 数据加载与预处理")
    print("1.1 加载语境数据")
    
    with open("data/testcontext.json", "r", encoding="utf-8") as f:
        all_contexts = json.load(f)["RECORDS"]
    
    # 只加载与wsid_set对应的语境
    contexts = []
    for ctx in all_contexts:
        if str(ctx["wsid"]) in wsid_set:
            contexts.append(ctx)
    
    print(f"✅ 加载完成，共 {len(contexts)} 个语境（只处理与testsense.json对应的wsid）")
    return contexts


def load_sense_data():
    """
    加载词义数据
    
    Returns:
        tuple: (senses, wsid_to_sense, word_to_senses, wsid_set)
    """
    print("1.2 加载词义数据")
    
    with open("data/testsense.json", "r", encoding="utf-8") as f:
        senses = json.load(f)["RECORDS"]
    
    # 构建wsid到sense的映射
    wsid_to_sense = {}
    # 构建wsid集合
    wsid_set = set()
    # 构建word到senses的映射
    word_to_senses = defaultdict(list)
    
    for sense in senses:
        wsid = str(sense["wsid"])
        wsid_set.add(wsid)
        wsid_to_sense[wsid] = sense
        word = sense["word"]
        word_to_senses[word].append(sense)
    
    print(f"✅ 加载完成，共 {len(senses)} 个义项，{len(wsid_set)} 个wsid")
    return senses, wsid_to_sense, word_to_senses, wsid_set


def load_corpus():
    """
    加载语料库
    
    Returns:
        list: 语料库句子列表
    """
    print("1.3 加载语料库")
    
    corpus = load_corpus_from_folder("retrieval_corpus")
    print(f"✅ 加载完成，共 {len(corpus)} 个句子")
    return corpus


def filter_candidate_sentences(corpus, target_word, max_candidates=10000):
    """
    从语料库中筛选包含目标词的句子
    
    Args:
        corpus (list): 语料库句子列表
        target_word (str): 目标词
        max_candidates (int): 最大候选句数量
        
    Returns:
        list: 包含目标词的句子列表
    """
    print(f"\n>>> Step 2: 候选句提取")
    print(f"2.1 目标词识别: {target_word}")
    
    # 检查缓存中是否已有该目标词的候选句
    if target_word in candidate_sentences_cache:
        print(f"2.2 候选句筛选: 从缓存中获取包含目标词的句子")
        candidate_sentences = candidate_sentences_cache[target_word]
        print(f"2.3 元数据提取: 提取句子的来源、时代等元数据")
        return candidate_sentences
    
    # 筛选包含目标词的句子
    candidate_sentences = []
    count = 0
    
    for item in corpus:
        if count >= max_candidates:
            break
            
        if isinstance(item, dict) and "sentence" in item:
            sentence = item["sentence"]
            if target_word in sentence:
                # 提取元数据
                metadata = {
                    "sentence": sentence,
                    "source": item.get("source", "未知"),
                    "age": item.get("age", "未知"),
                    "article": item.get("article", "未知")
                }
                candidate_sentences.append(metadata)
                count += 1
        elif isinstance(item, str):
            if target_word in item:
                metadata = {
                    "sentence": item,
                    "source": "未知",
                    "age": "未知",
                    "article": "未知"
                }
                candidate_sentences.append(metadata)
                count += 1
    
    # 缓存候选句
    candidate_sentences_cache[target_word] = candidate_sentences
    
    print(f"2.2 候选句筛选: 找到 {len(candidate_sentences)} 个包含目标词的句子（最大限制: {max_candidates}）")
    print(f"2.3 元数据提取: 提取句子的来源、时代等元数据")
    
    return candidate_sentences


def semantic_retrieval(context_text, candidate_sentences, target_word, embedding_cache, top_k=10):
    """
    语义检索（粗排序）
    
    Args:
        context_text (str): 当前语境文本
        candidate_sentences (list): 候选句列表
        target_word (str): 目标词
        embedding_cache (dict): 词嵌入缓存
        top_k (int): 返回前k个结果
        
    Returns:
        list: 排序后的候选句列表
    """
    print("\n>>> Step 3: 语义检索（粗排序）")
    
    # 1. 文本编码
    print("3.1 文本编码: 使用GuWenBERT对查询进行编码")
    query_embedding = get_embedding(context_text)
    
    # 2. 相似度计算
    print("3.2 相似度计算: 计算查询与每个候选句的余弦相似度")
    
    # 检查是否有缓存的embedding
    word_cache = embedding_cache.get(target_word, {})
    cached_sentences = word_cache.get("filtered_sentences", [])
    cached_embeddings = word_cache.get("embeddings", [])
    
    similarities = []
    
    if cached_sentences and cached_embeddings and len(cached_sentences) == len(cached_embeddings):
        print("✅ 使用缓存的embedding进行相似度计算")
        # 构建句子到embedding的映射
        sentence_embedding_map = {}
        for sent, emb in zip(cached_sentences, cached_embeddings):
            if isinstance(sent, dict) and "sentence" in sent:
                sentence_embedding_map[sent["sentence"]] = emb
            elif isinstance(sent, str):
                sentence_embedding_map[sent] = emb
        
        # 计算相似度
        for sent in candidate_sentences:
            sentence_text = sent["sentence"]
            if sentence_text in sentence_embedding_map:
                # 使用缓存的embedding
                sent_embedding = sentence_embedding_map[sentence_text]
            else:
                # 缓存中没有，实时计算
                sent_embedding = get_embedding(sentence_text)
            
            sim = cosine_similarity(query_embedding, sent_embedding)
            similarities.append((sent, sim))
    else:
        print("⚠️  没有可用的缓存embedding，使用实时计算")
        # 实时计算每个候选句的embedding
        for sent in candidate_sentences:
            sent_embedding = get_embedding(sent["sentence"])
            sim = cosine_similarity(query_embedding, sent_embedding)
            similarities.append((sent, sim))
    
    # 3. 排序
    print(f"3.3 排序: 根据相似度对候选句进行排序，选择Top-{top_k}结果")
    similarities.sort(key=lambda x: x[1], reverse=True)
    top_results = similarities[:top_k]
    
    # 打印结果
    print(f"\nTop-{top_k} 相似句子:")
    for i, (sent, sim) in enumerate(top_results):
        print(f"  {i+1}. 相似度: {sim:.4f} | 来源: {sent['source']} | 句子: {sent['sentence'][:100]}...")
    
    return top_results


def llm_sense_disambiguation(context_text, candidate_senses, top_results, target_word):
    """
    LLM词义决策
    
    Args:
        context_text (str): 当前语境文本
        candidate_senses (list): 候选义项列表
        top_results (list): 语义检索的Top结果
        target_word (str): 目标词
        
    Returns:
        dict: LLM的词义判断结果
    """
    print("\n>>> Step 4: LLM词义决策")
    
    # 1. 构造提示
    print("4.1 提示构造: 构造包含当前语境、候选义项和历史证据的提示")
    
    # 构建义项块
    sense_block = "\n".join(
        f"[{i+1}] wsid={s['wsid']}：{s['newgloss']}"
        for i, s in enumerate(candidate_senses)
    )
    
    # 构建历史证据块
    evidence_block = "\n".join(
        f"[{i+1}] 相似度: {sim:.4f} | 来源: {sent['source']} | 句子: {sent['sentence'][:100]}..."
        for i, (sent, sim) in enumerate(top_results[:5])  # 只使用前5个结果作为证据
    )
    
    prompt = f"""
    你正在执行【古汉语词义消歧任务】。
    
    【目标句子】
    {context_text}
    
    【候选义项】
    {sense_block}
    
    【历史证据（相似句子）】
    {evidence_block}
    
    请完成以下任务：
    1. 从上述义项中选出【最有可能的 1 个义项】；
    2. 基于当前语境和相似句子证据进行判断；
    3. 给出简要理由。
    
    【输出格式（严格 JSON）】
    {{
      "top_senses": [
        {{
          "wsid": "...",
          "reason": "..."
        }}
      ]
    }}
    """
    
    # 2. LLM调用
    print("4.2 LLM调用: 调用大语言模型进行词义判断")
    try:
        result = cached_call_llm(
            prompt=prompt,
            cache_tag=f"sense_disambiguation_{target_word}"
        )
        
        # 3. 响应解析
        print("4.3 响应解析: 解析LLM的响应，获取预测的词义")
        import json
        parsed_result = json.loads(result)
        return parsed_result
    except Exception as e:
        print(f"⚠️  LLM调用失败: {e}")
        # 返回默认结果
        return {
            "top_senses": [
                {
                    "wsid": candidate_senses[0]['wsid'] if candidate_senses else "unknown",
                    "reason": "LLM调用失败，使用默认结果"
                }
            ]
        }


def load_embedding_cache():
    """
    加载guwen_embedding_cache.pkl缓存
    
    Returns:
        dict: 词嵌入缓存字典
    """
    print("\n>>> 加载embedding缓存")
    
    cache_file = "guwen_embedding_cache.pkl"
    word_embedding_cache = {}
    
    if os.path.exists(cache_file):
        try:
            with open(cache_file, 'rb') as f:
                word_embedding_cache = pickle.load(f)
            print(f"✅ 成功加载embedding缓存，包含 {len(word_embedding_cache)} 个词的预计算embedding")
        except Exception as e:
            print(f"⚠️  加载embedding缓存失败：{e}")
            word_embedding_cache = {}
    else:
        print(f"⚠️  缓存文件 {cache_file} 不存在")
    
    return word_embedding_cache


def run_pure_rag_system():
    """
    运行纯RAG系统
    """
    print("=" * 120)
    print("古汉语词义消歧系统 - 纯RAG实现")
    print("=" * 120)
    
    # 加载词义数据，获取wsid集合
    senses, wsid_to_sense, word_to_senses, wsid_set = load_sense_data()
    
    # 加载语境数据，只加载与wsid_set对应的语境
    contexts = load_context_data(wsid_set)
    
    # 加载语料库
    corpus = load_corpus()
    
    # 加载embedding缓存
    embedding_cache = load_embedding_cache()
    
    # 处理每个语境
    total_contexts = len(contexts)
    for i, context in enumerate(contexts):
        print(f"\n\n=== 处理语境 {i+1}/{total_contexts} ===")
        print(f"语境: {context['txt']}")
        print(f"Gold wsid: {context['wsid']}")
        
        # 提取目标词
        wsid = str(context["wsid"])
        sense = wsid_to_sense.get(wsid)
        if not sense:
            print("⚠️  找不到对应的sense，跳过")
            continue
        
        target_word = sense.get("word", "未知")
        print(f"目标词: {target_word}")
        
        # 筛选候选句
        candidate_sentences = filter_candidate_sentences(corpus, target_word, max_candidates=10000)
        
        if not candidate_sentences:
            print("⚠️  没有找到包含目标词的候选句，跳过")
            continue
        
        # 语义检索
        top_results = semantic_retrieval(context['txt'], candidate_sentences, target_word, embedding_cache, top_k=10)
        
        # 获取该词的所有候选义项
        candidate_senses = word_to_senses.get(target_word, [])
        if candidate_senses:
            # LLM词义决策
            llm_result = llm_sense_disambiguation(context['txt'], candidate_senses, top_results, target_word)
            
            # 打印LLM判断结果
            print("\nLLM词义判断结果:")
            for s in llm_result.get("top_senses", []):
                print(f"  - wsid={s['wsid']} | 理由: {s['reason']}")
        
        print("\n>>> 语义检索和LLM决策完成")
    
    print(f"\n\n" + "=" * 120)
    print("纯RAG系统测试完成")
    print("=" * 120)


if __name__ == "__main__":
    run_pure_rag_system()
