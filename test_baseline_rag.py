# 测试脚本：使用最简单的RAG方法实现古汉语词义消歧（作为baseline）

import json
from collections import defaultdict
from embedding_utils import get_embedding, cosine_similarity
from llm import call_llm, cached_call_llm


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


def retrieve_top_supporting_sentences(context_text, target_word, filtered_sentences=None, sentence_embeddings=None, top_k=10):
    """
    检索与上下文最相似的包含目标词的句子
    
    Args:
        context_text (str): 目标上下文文本
        target_word (str): 目标词
        filtered_sentences (list): 包含目标词的句子列表（从缓存中获取）
        sentence_embeddings (list): 预计算的句子embedding列表（从缓存中获取）
        top_k (int): 返回前k个最相似的句子
        
    Returns:
        list: 最相似的句子列表
    """
    print(f"\n[RAG检索] 开始检索包含目标词 '{target_word}' 的支持句")
    print(f"[RAG检索] 目标上下文: {context_text}")
    print(f"[RAG检索] 检索前 {top_k} 个最相似的句子")
    
    # 检查是否使用缓存的句子和embedding
    if filtered_sentences and sentence_embeddings and len(filtered_sentences) == len(sentence_embeddings):
        print(f"[RAG检索] 使用缓存的句子和embedding，共 {len(filtered_sentences)} 个包含目标词的句子")
    else:
        print("[RAG检索] 未找到有效的缓存数据，返回空列表")
        return []
    
    if not filtered_sentences:
        print("[RAG检索] 未找到包含目标词的句子，返回空列表")
        return []
    
    # 计算上下文的embedding
    context_emb = get_embedding(context_text)
    
    # 计算每个句子与上下文的相似度
    print(f"[RAG检索] 计算每个句子与上下文的相似度")
    similarities = []
    
    for sent, sent_emb in zip(filtered_sentences, sentence_embeddings):
        sim = cosine_similarity(context_emb, sent_emb)
        similarities.append((sent, sim))
    
    # 按相似度排序并返回前k个
    similarities.sort(key=lambda x: x[1], reverse=True)
    top_similarities = similarities[:top_k]
    
    print(f"[RAG检索] 返回前 {len(top_similarities)} 个最相似的句子")
    for i, (sent, sim) in enumerate(top_similarities):
        print(f"[RAG检索] Top-{i+1} (相似度: {sim:.4f}): {sent[:50]}...")
    
    return [
        {"sentence": sent, "similarity": sim}
        for sent, sim in top_similarities
    ]


def run_baseline_rag_test():
    """
    运行最简单的RAG方法测试
    """
    print("=" * 90)
    print("古汉语词义消歧系统测试 - 最简单的RAG方法（baseline）")
    print("=" * 90)
    
    # 加载测试数据
    contexts, all_senses, wsid_to_context, wsid_to_sense, all_word_to_senses, preloaded_corpus = load_test_data()
    
    # 直接使用所有的义项进行测试
    sampled_senses = all_senses
    
    # 提取需要测试的目标词集合
    test_words = set()
    for sense in sampled_senses:
        test_words.add(sense["word"])
    
    # 构建测试用的word_to_senses映射（只为测试词构建）
    test_word_to_senses = {}
    for word in test_words:
        test_word_to_senses[word] = all_word_to_senses[word]
    
    # 输出测试信息
    print(f"加载了 {len(contexts)} 个测试上下文")
    print(f"使用所有 {len(sampled_senses)} 个义项进行测试")
    print(f"实际需要测试的目标词数量：{len(test_words)}")
    
    correct = 0
    total = 0
    
    # 用于存储测试结果，后续导出到Excel
    test_results = []
    
    # 为每个测试词预计算embedding（使用缓存机制）
    print("\n>>> 为每个测试词预计算embedding")
    import os
    import pickle
    
    # 检查是否存在预保存的embedding缓存（优先使用现有的guwen_embedding_cache.pkl）
    cache_file = "guwen_embedding_cache.pkl"
    word_embedding_cache = {}
    
    # 如果缓存文件存在，尝试加载
    if os.path.exists(cache_file):
        try:
            with open(cache_file, 'rb') as f:
                word_embedding_cache = pickle.load(f)
            print(f"✅ 成功加载guwen_embedding_cache.pkl，包含 {len(word_embedding_cache)} 个词的预计算embedding")
        except Exception as e:
            print(f"⚠️  加载guwen_embedding_cache.pkl失败：{e}，将重新构建缓存")
            word_embedding_cache = {}
    else:
        print(f"⚠️  缓存文件 {cache_file} 不存在，将重新构建缓存")
    
    # 为每个测试词预计算embedding（如果还没有缓存）
    for word in test_words:
        # 检查该词是否已经在缓存中，且缓存内容有效
        if (word in word_embedding_cache and 
            "filtered_sentences" in word_embedding_cache[word] and 
            "embeddings" in word_embedding_cache[word] and 
            word_embedding_cache[word]["filtered_sentences"] and 
            word_embedding_cache[word]["embeddings"] and 
            len(word_embedding_cache[word]["filtered_sentences"]) == len(word_embedding_cache[word]["embeddings"])):
            print(f"\n>>> 测试词：{word} 的embedding已存在于缓存中，直接使用")
            continue
        
        print(f"\n>>> 处理测试词：{word}")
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
                print(f"✅ 成功预计算测试词 '{word}' 的embedding")
            else:
                print(f"⚠️  预计算失败：句子数({len(filtered_sents)})与embedding数({len(embeddings)})不一致")
        except Exception as e:
            print(f"⚠️  处理测试词 '{word}' 时出错：{e}")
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
    
    # 遍历抽样的义项，找到对应的context进行测试
    for i, sense in enumerate(sampled_senses):
        wsid = str(sense["wsid"])
        word = sense["word"]
        
        # 找到对应的context
        context = wsid_to_context.get(wsid)
        if not context:
            continue  # 没有对应的context，跳过
        
        total += 1
        print(f"\n\n=== 测试义项 {i+1}/{len(sampled_senses)} ===")
        
        text = context["txt"]
        gold_wsid = wsid
        
        print(f"目标词：{word}")
        print(f"上下文：{text}")
        print(f"Gold wsid: {gold_wsid}")
        print(f"Gold sense: {sense['newgloss']}")
        
        # 获取该词的所有候选义项（从测试词集合中获取）
        candidate_senses = test_word_to_senses.get(word, [])
        if not candidate_senses:
            print(f"警告：无法找到word={word}的候选义项，跳过该测试")
            continue
        
        print(f"候选义项数量：{len(candidate_senses)}")
        for s in candidate_senses:
            print(f"  - wsid={s['wsid']} | gloss={s['newgloss']}")
        
        # 步骤1：使用最简单的RAG方法检索支持句
        print("\n>>> 步骤1：使用最简单的RAG方法检索支持句")
        try:
            # 获取当前词的预计算embedding
            word_cache = word_embedding_cache.get(word, {})
            filtered_sents = word_cache.get("filtered_sentences", [])
            embeddings = word_cache.get("embeddings", [])
            
            # 检索与上下文最相似的包含目标词的前10个句子
            supporting_sentences = retrieve_top_supporting_sentences(
                text, word, 
                filtered_sentences=filtered_sents,
                sentence_embeddings=embeddings,
                top_k=10
            )
        except Exception as e:
            print(f"检索支持句时出错：{e}")
            continue
        
        # 步骤2：基于支持句和候选义项进行最终裁决
        print("\n>>> 步骤2：基于支持句和候选义项进行最终裁决")
        try:
            # 构建证据块
            evidence_block = ""
            evidence_block += f"\n【目标上下文】\n{text}\n"
            evidence_block += f"\n【候选义项】\n"
            for i, sense in enumerate(candidate_senses):
                evidence_block += f"[{i+1}] wsid={sense['wsid']}：{sense['newgloss']}\n"
            evidence_block += f"\n【支持句】\n"
            for i, sent_info in enumerate(supporting_sentences):
                sent = sent_info["sentence"]
                sim = sent_info["similarity"]
                evidence_block += f"[{i+1}] (相似度: {sim:.4f})：{sent}\n"
            
            # 构建最终裁决的提示词
            final_prompt = f"""
            你正在执行【古汉语词义消歧任务】。
            
            {evidence_block}
            
            请你：
            1. 仔细阅读目标上下文和候选义项
            2. 参考支持句中的用法
            3. 从候选义项中选出最符合目标上下文的义项
            4. 给出自然语言理由
            
            输出严格JSON：
            {{
                "prediction": "wsid",
                "reason": "..."
            }}
            """
            
            # 使用缓存调用LLM进行最终裁决
            cache_tag = f"rag_baseline|word={word}|context={text[:50]}"
            response = cached_call_llm(final_prompt, cache_tag=cache_tag)
            
            # 移除markdown代码块标记（如果存在）
            if response.startswith('```json'):
                response = response[7:]
            if response.endswith('```'):
                response = response[:-3]
            # 移除可能的前后空格和换行符
            response = response.strip()
            
            # 解析JSON
            final_decision = json.loads(response)
            
            print(f"最终预测：wsid={final_decision['prediction']}")
            print(f"裁决理由：{final_decision['reason']}")
            
            # 验证预测结果
            is_correct = str(final_decision['prediction']) == gold_wsid
            if is_correct:
                print("✅ 预测正确")
                correct += 1
            else:
                print(f"❌ 预测错误，正确答案是：{gold_wsid}")
            
            # 收集测试结果
            test_results.append({
                '目标词': word,
                '上下文': text,
                'Gold wsid': gold_wsid,
                'Gold sense': sense['newgloss'],
                '预测 wsid': final_decision['prediction'],
                '预测结果': '正确' if is_correct else '错误',
                '裁决理由': final_decision['reason'],
                '候选义项数量': len(candidate_senses),
                '支持句数量': len(supporting_sentences)
            })
            
        except Exception as e:
            print(f"最终裁决时出错：{e}")
            # 收集错误结果
            test_results.append({
                '目标词': word,
                '上下文': text,
                'Gold wsid': gold_wsid,
                'Gold sense': sense['newgloss'],
                '预测 wsid': '错误',
                '预测结果': '错误',
                '裁决理由': f'错误：{str(e)}',
                '候选义项数量': len(candidate_senses),
                '支持句数量': len(supporting_sentences)
            })
            continue
    
    # 导出测试结果到Excel
    print("\n>>> 导出测试结果到Excel")
    try:
        import pandas as pd
        from datetime import datetime
        
        # 创建DataFrame
        df = pd.DataFrame(test_results)
        
        # 添加统计信息行
        if total > 0:
            accuracy = correct / total
        else:
            accuracy = 0.0
        
        # 生成带时间戳的文件名
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # 创建统计信息字典
        stats_row = {
            '目标词': '统计信息',
            '上下文': '',
            'Gold wsid': '',
            'Gold sense': '',
            '预测 wsid': '',
            '预测结果': '',
            '裁决理由': '',
            '候选义项数量': total,
            '支持句数量': correct
        }
        
        # 添加统计信息行到DataFrame
        stats_df = pd.DataFrame([stats_row])
        df = pd.concat([df, stats_df], ignore_index=True)
        
        # 导出到Excel
        excel_file = f'rag_baseline_results_{timestamp}.xlsx'
        df.to_excel(excel_file, index=False, engine='openpyxl')
        print(f"✅ 成功导出测试结果到 {excel_file}")
        print(f"导出了 {len(test_results)} 条测试记录")
        print(f"添加了统计信息行：测试用例数量={total}，正确预测数量={correct}，准确率={accuracy:.3f}")
        
    except Exception as e:
        print(f"⚠️  导出Excel失败：{e}")
        # 尝试导出为CSV
        try:
            import pandas as pd
            from datetime import datetime
            
            # 确保timestamp有定义
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            
            # 创建DataFrame
            df = pd.DataFrame(test_results)
            
            # 添加统计信息行
            if total > 0:
                accuracy = correct / total
            else:
                accuracy = 0.0
            
            # 创建统计信息字典
            stats_row = {
                '目标词': '统计信息',
                '上下文': '',
                'Gold wsid': '',
                'Gold sense': '',
                '预测 wsid': '',
                '预测结果': '',
                '裁决理由': '',
                '候选义项数量': total,
                '支持句数量': correct
            }
            
            # 添加统计信息行到DataFrame
            stats_df = pd.DataFrame([stats_row])
            df = pd.concat([df, stats_df], ignore_index=True)
            
            # 导出到CSV
            csv_file = f'rag_baseline_results_{timestamp}.csv'
            df.to_csv(csv_file, index=False, encoding='utf-8-sig')
            print(f"✅ 成功导出测试结果到 {csv_file}")
        except Exception as e:
            print(f"⚠️  导出CSV也失败：{e}")
    
    # 输出测试结果
    print(f"\n\n{"=" * 90}")
    print(f"测试完成：{correct}/{total} = {correct/total:.3f}")
    print("=" * 90)


if __name__ == "__main__":
    run_baseline_rag_test()
