# 消融实验脚本4：Schema-only 和 Sent-only（验证“不同证据类型的效果”）

import json
from collections import defaultdict
from embedding_utils import get_embedding, cosine_similarity
from pseudo_retrieval import get_supporting_sentences_with_pseudo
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
    运行消融实验：Schema-only 和 Sent-only（验证“不同证据类型的效果”）
    """
    print("=" * 90)
    print("古汉语词义消歧系统消融实验 - Schema-only 和 Sent-only")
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
    
    # 评估指标
    correct_schema_only = 0  # Schema-only的正确数
    correct_sent_only = 0     # Sent-only的正确数
    total = 0                 # 总测试数
    top2_recall_count = 0     # gold在Top2中的数量
    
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
        
        # 检查gold是否在Top2中
        gold_in_top2 = gold_wsid in [str(s["wsid"]) for s in top2_senses]
        if gold_in_top2:
            top2_recall_count += 1
        print(f"Gold是否在Top2中：{'是' if gold_in_top2 else '否'}")
        
        # 获取当前词的预计算embedding
        word_cache = word_embedding_cache.get(word, {})
        filtered_sents = word_cache.get("filtered_sentences", [])
        embeddings = word_cache.get("embeddings", [])
        
        # 为每个候选义项构建证据
        print("\n>>> 步骤2：为每个候选义项构建证据")
        evidence_list = []
        
        for sense in candidate_senses:
            print(f"\n--- 处理义项 wsid={sense['wsid']} ---")
            
            # 使用伪古文生成检索支持句
            try:
                support_sents = get_supporting_sentences_with_pseudo(
                    sense_gloss=sense["newgloss"],
                    target_word=word,
                    wsid=sense["wsid"],
                    filtered_sentences=filtered_sents,
                    sentence_embeddings=embeddings if filtered_sents else None,
                    top_k=10,
                    threshold=0.5
                )
                print(f"检索到 {len(support_sents)} 条支持句")
                
                # 构建prototype向量
                sent_texts = [s["sentence"] for s in support_sents]
                sent_embs = [get_embedding(s) for s in sent_texts]
                prototype_vector = build_prototype(sent_embs)
                
                # 计算与上下文的相似度
                context_emb = get_embedding(text)
                sim = cosine_similarity(context_emb, prototype_vector) if sent_embs else 0.0
                print(f"Prototype与上下文的相似度：{sim:.4f}")
                
                # 生成usage schema
                schema = build_usage_schema(sent_texts, target_word=word)
                print(f"生成的Usage Schema：{schema}")
                
                # 构建包含历史证据原文的prototype字典
                evidence_list.append({
                    "wsid": sense["wsid"],
                    "gloss": sense["newgloss"],
                    "prototype_vector": prototype_vector,
                    "schema_summary": schema,
                    "supporting_sentences": support_sents,
                    "similarity": sim
                })
                
            except Exception as e:
                print(f"处理义项时出错：{e}")
                # 即使出错，也添加该义项的基本信息
                evidence_list.append({
                    "wsid": sense["wsid"],
                    "gloss": sense["newgloss"],
                    "prototype_vector": None,
                    "schema_summary": "",
                    "supporting_sentences": [],
                    "similarity": 0.0
                })
                continue
        
        # 版本1：Schema-only（只使用schema + sent，不提供相似度分数）
        print("\n>>> 版本1：Schema-only（只使用schema + sent，不提供相似度分数）")
        try:
            # 构建Schema-only的证据块
            schema_only_evidence_block = ""
            for i, evidence in enumerate(evidence_list):
                schema_only_evidence_block += f"\n【候选义项 {i+1}】"
                schema_only_evidence_block += f"\nwsid: {evidence['wsid']}"
                schema_only_evidence_block += f"\n义项定义: {evidence['gloss']}"
                schema_only_evidence_block += f"\nUsage Schema: {evidence['schema_summary']}"
                if evidence['supporting_sentences']:
                    schema_only_evidence_block += f"\n支持句:"
                    for j, sent in enumerate(evidence['supporting_sentences'][:2]):  # 只显示前2条支持句
                        schema_only_evidence_block += f"\n  {j+1}. {sent['sentence']}"
                else:
                    schema_only_evidence_block += "\n支持句: 无"
                schema_only_evidence_block += "\n"
            
            # 构建Schema-only的提示词
            schema_only_prompt = f"""
            你正在执行【古汉语词义消歧任务】。
            
            目标句子：
            {text}
            
            候选义项及证据：
            {schema_only_evidence_block}
            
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
            
            # 调用LLM进行Schema-only裁决
            response = call_llm(schema_only_prompt)
            
            # 移除markdown代码块标记（如果存在）
            if response.startswith('```json'):
                response = response[7:]
            if response.endswith('```'):
                response = response[:-3]
            # 移除可能的前后空格和换行符
            response = response.strip()
            
            # 解析JSON
            final_decision_schema_only = json.loads(response)
            
            print(f"最终预测（Schema-only）：wsid={final_decision_schema_only['prediction']}")
            print(f"排除的义项：{final_decision_schema_only.get('excluded', [])}")
            print(f"裁决理由：{final_decision_schema_only['reason']}")
            
            # 验证预测结果
            is_correct_schema = str(final_decision_schema_only['prediction']) == gold_wsid
            if is_correct_schema:
                print("✅ 预测正确（Schema-only）")
                correct_schema_only += 1
            else:
                print(f"❌ 预测错误（Schema-only），正确答案是：{gold_wsid}")
            
        except Exception as e:
            print(f"Schema-only裁决时出错：{e}")
            is_correct_schema = False
            final_decision_schema_only = {"prediction": "错误", "reason": f"错误：{str(e)}"}
        
        # 版本2：Sent-only（只使用支持句，不提供相似度分数和schema）
        print("\n>>> 版本2：Sent-only（只使用支持句，不提供相似度分数和schema）")
        try:
            # 构建Sent-only的证据块
            sent_only_evidence_block = ""
            for i, evidence in enumerate(evidence_list):
                sent_only_evidence_block += f"\n【候选义项 {i+1}】"
                sent_only_evidence_block += f"\nwsid: {evidence['wsid']}"
                sent_only_evidence_block += f"\n义项定义: {evidence['gloss']}"
                if evidence['supporting_sentences']:
                    sent_only_evidence_block += f"\n支持句:"
                    for j, sent in enumerate(evidence['supporting_sentences'][:5]):  # 显示前5条支持句
                        sent_only_evidence_block += f"\n  {j+1}. {sent['sentence']}"
                else:
                    sent_only_evidence_block += "\n支持句: 无"
                sent_only_evidence_block += "\n"
            
            # 构建Sent-only的提示词
            sent_only_prompt = f"""
            你正在执行【古汉语词义消歧任务】。
            
            目标句子：
            {text}
            
            候选义项及支持句：
            {sent_only_evidence_block}
            
            请你：
            1. 根据支持句判断每个候选义项是否合理；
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
            
            # 调用LLM进行Sent-only裁决
            response = call_llm(sent_only_prompt)
            
            # 移除markdown代码块标记（如果存在）
            if response.startswith('```json'):
                response = response[7:]
            if response.endswith('```'):
                response = response[:-3]
            # 移除可能的前后空格和换行符
            response = response.strip()
            
            # 解析JSON
            final_decision_sent_only = json.loads(response)
            
            print(f"最终预测（Sent-only）：wsid={final_decision_sent_only['prediction']}")
            print(f"排除的义项：{final_decision_sent_only.get('excluded', [])}")
            print(f"裁决理由：{final_decision_sent_only['reason']}")
            
            # 验证预测结果
            is_correct_sent = str(final_decision_sent_only['prediction']) == gold_wsid
            if is_correct_sent:
                print("✅ 预测正确（Sent-only）")
                correct_sent_only += 1
            else:
                print(f"❌ 预测错误（Sent-only），正确答案是：{gold_wsid}")
            
        except Exception as e:
            print(f"Sent-only裁决时出错：{e}")
            is_correct_sent = False
            final_decision_sent_only = {"prediction": "错误", "reason": f"错误：{str(e)}"}
        
        # 收集测试结果
        test_results.append({
            '目标词': word,
            '上下文': text,
            'Gold wsid': gold_wsid,
            'Gold sense': sense['newgloss'],
            '预测 wsid (Schema-only)': final_decision_schema_only['prediction'],
            '预测结果 (Schema-only)': '正确' if is_correct_schema else '错误',
            '预测 wsid (Sent-only)': final_decision_sent_only['prediction'],
            '预测结果 (Sent-only)': '正确' if is_correct_sent else '错误',
            'Gold是否在Top2中': '是' if gold_in_top2 else '否',
            '候选义项数量': len(candidate_senses),
            'Top2义项数量': len(top2_senses),
            'Top2义项': ', '.join([str(s["wsid"]) for s in top2_senses])
        })
    
    # 计算评估指标
    if total > 0:
        accuracy_schema_only = correct_schema_only / total
        accuracy_sent_only = correct_sent_only / total
        top2_recall = top2_recall_count / total
    else:
        accuracy_schema_only = 0.0
        accuracy_sent_only = 0.0
        top2_recall = 0.0
    
    # 导出测试结果到Excel
    print("\n>>> 导出测试结果到Excel")
    try:
        import pandas as pd
        from datetime import datetime
        
        # 创建DataFrame
        df = pd.DataFrame(test_results)
        
        # 生成带时间戳的文件名
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # 创建统计信息字典
        stats_row = {
            '目标词': '统计信息',
            '上下文': '',
            'Gold wsid': '',
            'Gold sense': '',
            '预测 wsid (Schema-only)': '',
            '预测结果 (Schema-only)': '',
            '预测 wsid (Sent-only)': '',
            '预测结果 (Sent-only)': '',
            'Gold是否在Top2中': '',
            '候选义项数量': total,
            'Top2义项数量': correct_schema_only,
            'Top2义项': f'Schema-only准确率: {accuracy_schema_only:.3f}'
        }
        
        stats_row2 = {
            '目标词': '统计信息',
            '上下文': '',
            'Gold wsid': '',
            'Gold sense': '',
            '预测 wsid (Schema-only)': '',
            '预测结果 (Schema-only)': '',
            '预测 wsid (Sent-only)': '',
            '预测结果 (Sent-only)': '',
            'Gold是否在Top2中': '',
            '候选义项数量': correct_sent_only,
            'Top2义项数量': top2_recall_count,
            'Top2义项': f'Sent-only准确率: {accuracy_sent_only:.3f}'
        }
        
        stats_row3 = {
            '目标词': '统计信息',
            '上下文': '',
            'Gold wsid': '',
            'Gold sense': '',
            '预测 wsid (Schema-only)': '',
            '预测结果 (Schema-only)': '',
            '预测 wsid (Sent-only)': '',
            '预测结果 (Sent-only)': '',
            'Gold是否在Top2中': '',
            '候选义项数量': top2_recall_count,
            'Top2义项数量': 0,
            'Top2义项': f'Top2 Recall@2: {top2_recall:.3f}'
        }
        
        # 添加统计信息行到DataFrame
        stats_df = pd.DataFrame([stats_row, stats_row2, stats_row3])
        df = pd.concat([df, stats_df], ignore_index=True)
        
        # 导出到Excel
        excel_file = f'ablation_schema_sent_results_{timestamp}.xlsx'
        df.to_excel(excel_file, index=False, engine='openpyxl')
        print(f"✅ 成功导出测试结果到 {excel_file}")
        print(f"导出了 {len(test_results)} 条测试记录")
        print(f"统计信息：")
        print(f"  测试用例数量: {total}")
        print(f"  Schema-only准确率: {accuracy_schema_only:.3f} ({correct_schema_only}/{total})")
        print(f"  Sent-only准确率: {accuracy_sent_only:.3f} ({correct_sent_only}/{total})")
        print(f"  Top2 Recall@2: {top2_recall:.3f} ({top2_recall_count}/{total})")
        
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
            
            # 创建统计信息字典
            stats_row = {
                '目标词': '统计信息',
                '上下文': '',
                'Gold wsid': '',
                'Gold sense': '',
                '预测 wsid (Schema-only)': '',
                '预测结果 (Schema-only)': '',
                '预测 wsid (Sent-only)': '',
                '预测结果 (Sent-only)': '',
                'Gold是否在Top2中': '',
                '候选义项数量': total,
                'Top2义项数量': correct_schema_only,
                'Top2义项': f'Schema-only准确率: {accuracy_schema_only:.3f}'
            }
            
            stats_row2 = {
                '目标词': '统计信息',
                '上下文': '',
                'Gold wsid': '',
                'Gold sense': '',
                '预测 wsid (Schema-only)': '',
                '预测结果 (Schema-only)': '',
                '预测 wsid (Sent-only)': '',
                '预测结果 (Sent-only)': '',
                'Gold是否在Top2中': '',
                '候选义项数量': correct_sent_only,
                'Top2义项数量': top2_recall_count,
                'Top2义项': f'Sent-only准确率: {accuracy_sent_only:.3f}'
            }
            
            stats_row3 = {
                '目标词': '统计信息',
                '上下文': '',
                'Gold wsid': '',
                'Gold sense': '',
                '预测 wsid (Schema-only)': '',
                '预测结果 (Schema-only)': '',
                '预测 wsid (Sent-only)': '',
                '预测结果 (Sent-only)': '',
                'Gold是否在Top2中': '',
                '候选义项数量': top2_recall_count,
                'Top2义项数量': 0,
                'Top2义项': f'Top2 Recall@2: {top2_recall:.3f}'
            }
            
            # 添加统计信息行到DataFrame
            stats_df = pd.DataFrame([stats_row, stats_row2, stats_row3])
            df = pd.concat([df, stats_df], ignore_index=True)
            
            # 导出到CSV
            csv_file = f'ablation_schema_sent_results_{timestamp}.csv'
            df.to_csv(csv_file, index=False, encoding='utf-8-sig')
            print(f"✅ 成功导出测试结果到 {csv_file}")
        except Exception as e:
            print(f"⚠️  导出CSV也失败：{e}")
    
    # 输出测试结果
    print(f"\n\n{"=" * 90}")
    print(f"测试完成：")
    print(f"  测试用例数量: {total}")
    print(f"  Schema-only准确率: {accuracy_schema_only:.3f} ({correct_schema_only}/{total})")
    print(f"  Sent-only准确率: {accuracy_sent_only:.3f} ({correct_sent_only}/{total})")
    print(f"  Top2 Recall@2: {top2_recall:.3f} ({top2_recall_count}/{total})")
    print("=" * 90)


if __name__ == "__main__":
    run_ablation_test()
