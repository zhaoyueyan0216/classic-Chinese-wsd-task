# 消融实验脚本2：使用context直接检索（不使用义项信息）

import json
from collections import defaultdict
from embedding_utils import get_embedding, cosine_similarity
from prototype import build_prototype
from schema import build_usage_schema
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


def retrieve_supporting_sentences_by_context(context_text, target_word, preloaded_corpus, sentence_embeddings=None, top_k=10, threshold=0.5):
    """
    使用context直接检索支持句（不使用义项信息）
    
    Args:
        context_text (str): 上下文文本
        target_word (str): 目标词
        preloaded_corpus (list): 预加载的语料库句子列表
        sentence_embeddings (list, optional): 预计算的句子embedding列表
        top_k (int): 返回前k个支持句
        threshold (float): 相似度阈值
        
    Returns:
        list: 支持句列表，每个元素包含sentence和similarity
    """
    print(f"\n[上下文直接检索] 开始检索支持句")
    print(f"[上下文直接检索] 目标词: {target_word}")
    print(f"[上下文直接检索] 检索参数: top_k={top_k}, threshold={threshold}")
    
    # 过滤包含目标词的句子
    filtered_sentences = [s for s in preloaded_corpus if target_word in s]
    print(f"[上下文直接检索] 包含目标词的句子数: {len(filtered_sentences)}")
    
    if not filtered_sentences:
        print(f"[上下文直接检索] 没有找到包含目标词 '{target_word}' 的句子")
        return []
    
    # 构建上下文的嵌入
    print(f"[上下文直接检索] 开始计算上下文嵌入")
    context_embedding = get_embedding(context_text)
    print(f"[上下文直接检索] 上下文嵌入计算完成，向量维度: {len(context_embedding)}")
    
    # 计算每个句子与上下文的相似度
    print(f"[上下文直接检索] 开始计算相似度")
    similarities = []
    
    if sentence_embeddings and len(sentence_embeddings) == len(filtered_sentences):
        # 使用预计算的embedding
        print(f"[上下文直接检索] 使用预计算的embedding，直接计算相似度")
        for i, (sent, emb) in enumerate(zip(filtered_sentences, sentence_embeddings)):
            sim = cosine_similarity(context_embedding, emb)
            if sim >= threshold:
                similarities.append((sent, sim))
    else:
        # 实时计算embedding
        print(f"[上下文直接检索] 实时计算 {len(filtered_sentences)} 个句子的embedding和相似度")
        for i, sent in enumerate(filtered_sentences):
            if i % 100 == 0 and i > 0:
                print(f"[上下文直接检索] 已处理 {i}/{len(filtered_sentences)} 个句子")
            
            sent_embedding = get_embedding(sent)
            sim = cosine_similarity(context_embedding, sent_embedding)
            
            if sim >= threshold:
                similarities.append((sent, sim))
    
    print(f"[上下文直接检索] 相似度计算完成，找到 {len(similarities)} 个相似度大于阈值 {threshold} 的句子")
    
    # 按相似度排序并返回前k个
    similarities.sort(key=lambda x: x[1], reverse=True)
    top_similarities = similarities[:top_k]
    
    print(f"[上下文直接检索] 返回前 {len(top_similarities)} 个支持句")
    for i, (sent, sim) in enumerate(top_similarities):
        print(f"[上下文直接检索] Top-{i+1} (相似度: {sim:.4f}): {sent[:50]}...")
    
    return [
        {"sentence": sent, "similarity": sim}
        for sent, sim in top_similarities
    ]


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
    # 三次判断并取并集
    all_wsids = set()
    
    for i in range(3):
        print(f"[LLM判断 #{i+1} - 模型: deepseek-v3.2-exp]")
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
        2. 不要求最终判断，只要求"在当前语境下说得通"；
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
        response = call_llm(prompt, seed=42 + i)
        
        # 移除markdown代码块标记（如果存在）
        if response.startswith('```json'):
            response = response[7:]
        if response.endswith('```'):
            response = response[:-3]
        # 移除可能的前后空格和换行符
        response = response.strip()
        
        try:
            # 解析JSON
            result = json.loads(response)
            # 提取Top-k义项的wsid
            for item in result.get("top_senses", []):
                all_wsids.add(str(item["wsid"]))
            print(f"[LLM判断 #{i+1}] 成功提取 {len(result.get('top_senses', []))} 个义项")
        except Exception as e:
            print(f"[LLM判断 #{i+1}] 解析响应失败: {e}")
            continue
    
    print(f"[三次判断结果] 并集大小: {len(all_wsids)}")
    # 转换为义项列表
    union_senses = [s for s in candidate_senses if str(s["wsid"]) in all_wsids]
    return union_senses


def run_ablation_test():
    """
    运行消融实验：使用context直接检索（不使用义项信息）
    """
    print("=" * 90)
    print("古汉语词义消歧系统消融实验 - 使用context直接检索")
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
    
    # 检查是否存在预保存的embedding缓存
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
        
        # 步骤1：LLM生成Top-2义项（三次判断取并集）
        print("\n>>> 步骤1：LLM生成Top-2义项（三次判断取并集）")
        try:
            top2_senses = llm_generate_topk_senses(text, candidate_senses, k=2)
            print(f"三次判断并集结果：")
            for s in top2_senses:
                print(f"  - wsid={s['wsid']} | gloss={s['newgloss']}")
        except Exception as e:
            print(f"生成Top-2义项时出错：{e}")
            continue
        
        if len(top2_senses) < 1:
            print("警告：生成的Top-2义项数量不足，使用备选策略")
            # 备选策略：使用前2个候选义项
            if len(candidate_senses) >= 1:
                top2_senses = candidate_senses[:2]
                print("使用前2个候选义项，继续测试")
                for s in top2_senses:
                    print(f"  - wsid={s['wsid']} | gloss={s['newgloss']}")
            else:
                print("候选义项数量不足，跳过该测试")
                continue
        
        # 步骤2：构建历史证据（使用context直接检索）
        print("\n>>> 步骤2：构建历史证据（使用context直接检索）")
        context_emb = get_embedding(text)
        sense_evidence_list = []
        
        # 获取当前词的预计算embedding
        word_cache = word_embedding_cache.get(word, {})
        filtered_sents = word_cache.get("filtered_sentences", [])
        embeddings = word_cache.get("embeddings", [])
        
        # 使用context直接检索支持句
        try:
            support_sents = retrieve_supporting_sentences_by_context(
                context_text=text,
                target_word=word,
                preloaded_corpus=preloaded_corpus,
                sentence_embeddings=embeddings if filtered_sents else None,
                top_k=10,
                threshold=0.5
            )
            print(f"检索到 {len(support_sents)} 条支持句")
            
            # 为每个候选义项构建相同的证据（因为使用的是同一个context检索）
            for sense in top2_senses:
                print(f"\n--- 处理义项 wsid={sense['wsid']} ---")
                
                # 构建prototype向量
                sent_texts = [s["sentence"] for s in support_sents]
                sent_embs = [get_embedding(s) for s in sent_texts]
                prototype_vector = build_prototype(sent_embs)
                
                # 计算与上下文的相似度
                sim = cosine_similarity(context_emb, prototype_vector) if sent_embs else 0.0
                print(f"Prototype与上下文的相似度：{sim:.4f}")
                
                # 生成usage schema
                schema = build_usage_schema(sent_texts, target_word=word)
                print(f"生成的Usage Schema：{schema}")
                
                # 构建包含历史证据原文的prototype字典
                sense_evidence_list.append({
                    "wsid": sense["wsid"],
                    "gloss": sense["newgloss"],
                    "prototype_vector": prototype_vector,
                    "schema_summary": schema,
                    "supporting_sentences": support_sents,
                    "similarity": sim
                })
                
        except Exception as e:
            print(f"处理义项时出错：{e}")
            # 即使出错，也为每个候选义项添加基本信息
            for sense in top2_senses:
                sense_evidence_list.append({
                    "wsid": sense["wsid"],
                    "gloss": sense["newgloss"],
                    "prototype_vector": None,
                    "schema_summary": "",
                    "supporting_sentences": [],
                    "similarity": 0.0
                })
            continue
        
        # 步骤3：最终裁决交给LLM
        print("\n>>> 步骤3：最终裁决（由LLM基于所有证据做出）")
        try:
            # 构建证据块
            evidence_block = ""
            for i, evidence in enumerate(sense_evidence_list):
                evidence_block += f"\n【候选义项 {i+1}】"
                evidence_block += f"\nwsid: {evidence['wsid']}"
                evidence_block += f"\n义项定义: {evidence['gloss']}"
                evidence_block += f"\n与上下文相似度: {evidence['similarity']:.4f}"
                evidence_block += f"\nUsage Schema: {evidence['schema_summary']}"
                if evidence['supporting_sentences']:
                    evidence_block += f"\n支持句:"
                    for j, sent in enumerate(evidence['supporting_sentences'][:2]):  # 只显示前2条支持句
                        evidence_block += f"\n  {j+1}. {sent['sentence']}"
                else:
                    evidence_block += "\n支持句: 无"
                evidence_block += "\n"
            
            # 构建最终裁决的提示词
            final_prompt = f"""
            你是古汉语词义判断专家。
            
            目标句子：
            {text}
            
            候选义项及历史证据：
            {evidence_block}
            
            请你：
            1. 判断每个候选义项是否合理；
            2. 排除明显不合理的义项；
            3. 在候选中选出最合适的义项；
            4. 给出自然语言理由。
            
            输出严格JSON：
            {{
                "prediction": "wsid",
                "excluded": ["wsid", ...],
                "reason": "..."
            }}
            """
            
            # 调用LLM进行最终裁决
            response = call_llm(final_prompt)
            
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
            print(f"排除的义项：{final_decision.get('excluded', [])}")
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
                '排除的义项': final_decision.get('excluded', []),
                '裁决理由': final_decision['reason'],
                '候选义项数量': len(candidate_senses),
                'LLM生成的Top-2义项数量': len(top2_senses),
                'LLM生成的Top-1义项': top2_senses[0]['wsid'] if len(top2_senses) > 0 else ''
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
                '排除的义项': [],
                '裁决理由': f'错误：{str(e)}',
                '候选义项数量': len(candidate_senses),
                'LLM生成的Top-2义项数量': len(top2_senses),
                'LLM生成的Top-1义项': top2_senses[0]['wsid'] if len(top2_senses) > 0 else ''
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
            '排除的义项': '',
            '裁决理由': '',
            '候选义项数量': total,
            'LLM生成的Top-2义项数量': correct,
            'LLM生成的Top-1义项': f'{accuracy:.3f}'
        }
        
        # 添加统计信息行到DataFrame
        stats_df = pd.DataFrame([stats_row])
        df = pd.concat([df, stats_df], ignore_index=True)
        
        # 导出到Excel
        excel_file = f'ablation_context_results_{timestamp}.xlsx'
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
                '排除的义项': '',
                '裁决理由': '',
                '候选义项数量': total,
                'LLM生成的Top-2义项数量': correct,
                'LLM生成的Top-1义项': f'{accuracy:.3f}'
            }
            
            # 添加统计信息行到DataFrame
            stats_df = pd.DataFrame([stats_row])
            df = pd.concat([df, stats_df], ignore_index=True)
            
            # 导出到CSV
            csv_file = f'ablation_context_results_{timestamp}.csv'
            df.to_csv(csv_file, index=False, encoding='utf-8-sig')
            print(f"✅ 成功导出测试结果到 {csv_file}")
        except Exception as e:
            print(f"⚠️  导出CSV也失败：{e}")
    
    # 输出测试结果
    print(f"\n\n{"=" * 90}")
    print(f"测试完成：{correct}/{total} = {correct/total:.3f}")
    print("=" * 90)


if __name__ == "__main__":
    run_ablation_test()
