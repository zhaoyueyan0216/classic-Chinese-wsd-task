# 测试脚本：验证古汉语词义消歧系统的完整流程

import json
from collections import defaultdict
from embedding_utils import get_embedding, cosine_similarity
from retrieval import retrieve_supporting_sentences
from prototype import build_prototype
from schema import build_usage_schema
from decision import decide_sense
from llm import call_llm


def load_test_data():
    """
    加载测试数据
    
    Returns:
        tuple: (contexts, senses, wsid_to_context, wsid_to_sense, word_to_senses, preloaded_corpus)
    """
    # 加载测试上下文
    with open("data/testcontext.json", "r", encoding="utf-8") as f:
        contexts = json.load(f)["RECORDS"]
    
    # 加载测试义项
    with open("data/testsense.json", "r", encoding="utf-8") as f:
        senses = json.load(f)["RECORDS"]
    
    # 构建wsid到context的映射
    wsid_to_context = {}
    for ctx in contexts:
        wsid = str(ctx["wsid"])
        wsid_to_context[wsid] = ctx
    
    # 构建wsid到sense的映射
    wsid_to_sense = {}
    for sense in senses:
        wsid = str(sense["wsid"])
        wsid_to_sense[wsid] = sense
    
    # 构建word到senses的映射
    word_to_senses = defaultdict(list)
    for sense in senses:
        word = sense["word"]
        word_to_senses[word].append(sense)
    
    # 预加载语料库
    print("\n>>> 预加载语料库")
    from retrieval import load_corpus_from_folder
    preloaded_corpus = load_corpus_from_folder("retrieval_corpus")
    print(f">>> 语料库预加载完成，共 {len(preloaded_corpus)} 个句子")
    
    return contexts, senses, wsid_to_context, wsid_to_sense, word_to_senses, preloaded_corpus


def llm_generate_topk_senses(text, candidate_senses, k=2):
    """
    使用LLM生成Top-k义项
    
    Args:
        text (str): 当前上下文文本
        candidate_senses (list): 候选义项列表
        k (int): 返回的义项数量
        
    Returns:
        list: Top-k义项列表
    """
    # 构建提示词
    sense_block = "\n".join(
        f"[{i+1}] wsid={s['wsid']}：{s['newgloss']}"
        for i, s in enumerate(candidate_senses)
    )
    
    prompt = f"""
    你正在执行【古汉语词义消歧任务】。
    
    【目标句子】
    {text}
    
    【候选义项】
    {sense_block}
    
    请完成以下任务：
    1. 从上述义项中选出【最有可能的 {k} 个义项】；
    2. 不要求最终判断，只要求“在当前语境下说得通”；
    3. 每个义项给出一句简要理由。
    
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
    
    # 调用LLM
    response = call_llm(prompt)
    
    # 移除markdown代码块标记（如果存在）
    if response.startswith('```json'):
        response = response[7:]
    if response.endswith('```'):
        response = response[:-3]
    # 移除可能的前后空格和换行符
    response = response.strip()
    
    # 解析JSON
    result = json.loads(response)
    
    # 提取Top-k义项
    wsids = {str(item["wsid"]) for item in result["top_senses"]}
    return [s for s in candidate_senses if str(s["wsid"]) in wsids]


def run_test():
    """
    运行完整的测试流程
    """
    print("=" * 90)
    print("古汉语词义消歧系统测试")
    print("=" * 90)
    
    # 加载测试数据
    contexts, senses, wsid_to_context, wsid_to_sense, word_to_senses, preloaded_corpus = load_test_data()
    
    # 使用所有义项进行测试
    print(f"加载了 {len(contexts)} 个测试上下文（使用所有词）")
    print(f"加载了 {len(senses)} 个义项（使用所有词）")
    print(f"加载了 {len(word_to_senses)} 个目标词（使用所有词）")
    
    correct = 0
    total = 0
    
    # 为每个目标词预计算embedding（使用缓存机制）
    print("\n>>> 为每个目标词预计算embedding")
    import os
    import pickle
    
    # 检查是否存在预保存的embedding缓存
    cache_file = "guwen_embedding_cache.pkl"
    word_embedding_cache = {}
    
    # 如果缓存文件存在，尝试加载
    if os.path.exists(cache_file):
        try:
            with open(cache_file, 'rb') as f:
                word_embedding_cache = pickle.load(f)
            print(f"✅ 成功加载embedding缓存，包含 {len(word_embedding_cache)} 个词的预计算embedding")
        except Exception as e:
            print(f"⚠️  加载embedding缓存失败：{e}，将重新构建缓存")
            word_embedding_cache = {}
    
    # 为每个词预计算embedding（如果还没有缓存）
    for word in word_to_senses:
        # 检查该词是否已经在缓存中，且缓存内容有效
        if (word in word_embedding_cache and 
            "filtered_sentences" in word_embedding_cache[word] and 
            "embeddings" in word_embedding_cache[word] and 
            word_embedding_cache[word]["filtered_sentences"] and 
            word_embedding_cache[word]["embeddings"] and 
            len(word_embedding_cache[word]["filtered_sentences"]) == len(word_embedding_cache[word]["embeddings"])):
            print(f"\n>>> 目标词：{word} 的embedding已存在于缓存中，直接使用")
            continue
        
        print(f"\n>>> 处理目标词：{word}")
        from retrieval import precompute_sentence_embeddings
        
        try:
            filtered_sents, embeddings = precompute_sentence_embeddings(
                preloaded_corpus,
                target_word=word
            )
            
            # 确保过滤后的句子数和embedding数一致
            if len(filtered_sents) == len(embeddings):
                # 将新计算的embedding添加到缓存
                word_embedding_cache[word] = {
                    "filtered_sentences": filtered_sents,
                    "embeddings": embeddings
                }
                print(f"✅ 成功预计算目标词 '{word}' 的embedding")
            else:
                print(f"⚠️  预计算失败：句子数({len(filtered_sents)})与embedding数({len(embeddings)})不一致")
        except Exception as e:
            print(f"⚠️  处理目标词 '{word}' 时出错：{e}")
            # 为出错的词添加空缓存，避免下次重复计算
            if word not in word_embedding_cache:
                word_embedding_cache[word] = {
                    "filtered_sentences": [],
                    "embeddings": []
                }
    
    # 保存更新后的缓存到文件
    try:
        with open(cache_file, 'wb') as f:
            pickle.dump(word_embedding_cache, f)
        print(f"✅ 成功保存embedding缓存到 {cache_file}，包含 {len(word_embedding_cache)} 个词")
    except Exception as e:
        print(f"⚠️  保存embedding缓存失败：{e}")
    
    # 遍历所有义项，找到对应的context进行测试
    for i, sense in enumerate(senses):
        wsid = str(sense["wsid"])
        word = sense["word"]
        
        # 测试所有目标词
        # if word != "嗄":
        #     continue
        
        # 找到对应的context
        context = wsid_to_context.get(wsid)
        if not context:
            continue  # 没有对应的context，跳过
        
        total += 1
        print(f"\n\n=== 测试义项 {i+1}/{len(senses)} ===")
        
        text = context["txt"]
        gold_wsid = wsid
        
        print(f"目标词：{word}")
        print(f"上下文：{text}")
        print(f"Gold wsid: {gold_wsid}")
        print(f"Gold sense: {sense['newgloss']}")
        
        # 获取该词的所有候选义项
        candidate_senses = word_to_senses.get(word, [])
        if not candidate_senses:
            print(f"警告：无法找到word={word}的候选义项，跳过该测试")
            continue
        
        print(f"候选义项数量：{len(candidate_senses)}")
        for s in candidate_senses:
            print(f"  - wsid={s['wsid']} | gloss={s['newgloss']}")
        
        # 步骤1：LLM生成Top-2义项
        print("\n>>> 步骤1：LLM生成Top-2义项")
        try:
            top2_senses = llm_generate_topk_senses(text, candidate_senses, k=2)
            print(f"生成的Top-2义项：")
            for s in top2_senses:
                print(f"  - wsid={s['wsid']} | gloss={s['newgloss']}")
        except Exception as e:
            print(f"生成Top-2义项时出错：{e}")
            continue
        
        if len(top2_senses) < 2:
            print("警告：生成的Top-2义项数量不足，使用备选策略")
            # 备选策略：如果LLM生成了1个义项，从候选义项中再选择1个作为补充
            if len(top2_senses) == 1:
                # 从候选义项中选择一个不在top2_senses中的义项
                remaining_senses = [s for s in candidate_senses if s['wsid'] != top2_senses[0]['wsid']]
                if remaining_senses:
                    # 添加第一个剩余义项
                    top2_senses.append(remaining_senses[0])
                    print("补充了一个义项，继续测试")
                    for s in top2_senses:
                        print(f"  - wsid={s['wsid']} | gloss={s['newgloss']}")
                else:
                    print("无法补充义项，跳过该测试")
                    continue
            else:
                # LLM没有生成任何义项，使用前2个候选义项
                if len(candidate_senses) >= 2:
                    top2_senses = candidate_senses[:2]
                    print("使用前2个候选义项，继续测试")
                    for s in top2_senses:
                        print(f"  - wsid={s['wsid']} | gloss={s['newgloss']}")
                else:
                    print("候选义项数量不足，跳过该测试")
                    continue
        
        # 步骤2：构建历史证据
        print("\n>>> 步骤2：构建历史证据")
        context_emb = get_embedding(text)
        sense_evidence = []
        
        # 获取当前词的预计算embedding
        word_cache = word_embedding_cache.get(word, {})
        filtered_sents = word_cache.get("filtered_sentences", [])
        embeddings = word_cache.get("embeddings", [])
        
        for sense in top2_senses:
            print(f"\n--- 处理义项 wsid={sense['wsid']} ---")
            
            # 检索支持句
            try:
                support_sents = retrieve_supporting_sentences(
                    sense_gloss=sense["newgloss"],
                    target_word=word,
                    preloaded_corpus=preloaded_corpus,
                    sentence_embeddings=embeddings if filtered_sents else None,
                    top_k=3,  # 减少数量以加快测试速度
                    threshold=0.5
                )
                print(f"检索到 {len(support_sents)} 条支持句")
                
                # 如果没有检索到支持句，跳过该义项
                if not support_sents:
                    sense_evidence.append({
                        "wsid": sense["wsid"],
                        "prototype": None,
                        "schema": None,
                        "sim": 0.0
                    })
                    continue
                
                # 构建prototype向量
                sent_texts = [s["sentence"] for s in support_sents]
                # 使用已经获取的embedding，避免重复计算
                sent_embs = [get_embedding(s) for s in sent_texts]
                prototype_vector = build_prototype(sent_embs)
                
                # 计算与上下文的相似度
                sim = cosine_similarity(context_emb, prototype_vector)
                print(f"Prototype与上下文的相似度：{sim:.4f}")
                
                # 生成usage schema
                schema = build_usage_schema(sent_texts, target_word=word)
                print(f"生成的Usage Schema：{schema}")
                
                # 构建包含历史证据原文的prototype字典
                prototype = {
                    "vector": prototype_vector,
                    "examples": sent_texts,  # 历史例句
                    "definition": sense["newgloss"],  # 义项定义
                    "explanation": f"从{len(sent_texts)}个历史例句中构建的原型"
                }
                
                sense_evidence.append({
                    "wsid": sense["wsid"],
                    "prototype": prototype,
                    "schema": schema,
                    "sim": sim
                })
                
            except Exception as e:
                print(f"处理义项时出错：{e}")
                sense_evidence.append({
                    "wsid": sense["wsid"],
                    "prototype": None,
                    "schema": None,
                    "sim": 0.0
                })
                continue
        
        # 步骤3：最终裁决
        print("\n>>> 步骤3：最终裁决")
        try:
            final_decision = decide_sense(
                context_text=text,
                sense_A=sense_evidence[0],
                sense_B=sense_evidence[1]
            )
            
            print(f"最终预测：wsid={final_decision['prediction']}")
            print(f"是否排除另一个义项：{final_decision['exclude_other']}")
            print(f"裁决理由：{final_decision['reason']}")
            
            # 验证预测结果
            if str(final_decision['prediction']) == gold_wsid:
                print("✅ 预测正确")
                correct += 1
            else:
                print(f"❌ 预测错误，正确答案是：{gold_wsid}")
                
        except Exception as e:
            print(f"最终裁决时出错：{e}")
            continue
    
    # 输出测试结果
    print(f"\n\n" + "=" * 90)
    print(f"测试完成：{correct}/{total} = {correct/total:.3f}")
    print("=" * 90)


if __name__ == "__main__":
    run_test()