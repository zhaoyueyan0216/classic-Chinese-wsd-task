# 测试脚本：使用伪古文生成验证古汉语词义消歧系统的完整流程

import json
from collections import defaultdict
from embedding_utils import get_embedding, cosine_similarity
from pseudo_retrieval import get_supporting_sentences_with_pseudo_bm25, get_supporting_sentences_without_pseudo_bm25
from prototype import build_prototype
from schema import build_usage_schema
from decision import decide_sense
from llm import call_llm, cached_call_llm


# 基础配置
BASE_CONFIG = {
    "use_top2_filter": True,
    "use_pseudo_query": True,
    "use_bm25": True,
    "use_rerank": True,
    "use_schema": True,
    "use_similarity": True,
    "use_supporting_sentences": True,
    "final_decision_with_llm": True,
    "use_final_cache": False
}

# 不同实验配置
CONFIGS = {
    # Full配置
    "full": BASE_CONFIG.copy(),
    
    # Ablation 1: 不使用Top-2过滤
    "ablation_no_top2": BASE_CONFIG.copy(),
    
    # Ablation 2: 只使用Top-2
    "ablation_top2_only": BASE_CONFIG.copy(),
    
    # Ablation 3: 无历史证据
    "ablation_no_history": BASE_CONFIG.copy(),
    
    # Ablation 4: 不使用伪古文
    "ablation_no_pseudo": BASE_CONFIG.copy(),
    
    # Ablation 5: 不使用Schema
    "ablation_no_schema": BASE_CONFIG.copy(),
    
    # Ablation 6: 不使用相似度
    "ablation_no_similarity": BASE_CONFIG.copy()
}

# 设置Ablation配置
CONFIGS["ablation_no_top2"]["use_top2_filter"] = False
CONFIGS["ablation_no_top2"]["use_final_cache"] = False
CONFIGS["ablation_top2_only"]["use_supporting_sentences"] = False
CONFIGS["ablation_top2_only"]["use_schema"] = False
CONFIGS["ablation_top2_only"]["use_similarity"] = False
CONFIGS["ablation_top2_only"]["use_final_cache"] = False
CONFIGS["ablation_no_history"]["use_supporting_sentences"] = False
CONFIGS["ablation_no_history"]["use_schema"] = False
CONFIGS["ablation_no_history"]["use_similarity"] = False
CONFIGS["ablation_no_history"]["use_final_cache"] = False
CONFIGS["ablation_no_pseudo"]["use_pseudo_query"] = False
CONFIGS["ablation_no_pseudo"]["use_final_cache"] = False
CONFIGS["ablation_no_schema"]["use_schema"] = False
CONFIGS["ablation_no_schema"]["use_final_cache"] = False
CONFIGS["ablation_no_similarity"]["use_similarity"] = False
CONFIGS["ablation_no_similarity"]["use_final_cache"] = False


def load_test_data():
    """
    加载测试数据
    
    Returns:
        tuple: (contexts, senses, wsid_to_context, wsid_to_sense, word_to_senses, preloaded_corpus)
    """
    # 加载测试上下文
    with open("data/character/character_contexts_merged_genres_sample.json", "r", encoding="utf-8") as f:
        contexts = json.load(f)
    
    # 加载测试义项
    with open("data/character/character_senses.json", "r", encoding="utf-8") as f:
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
    
    # 由于使用 Pyserini BM25 检索，不再需要预加载语料库
    preloaded_corpus = []
    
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
        
        # 从候选义项中提取目标词
        target_word = candidate_senses[0]['word'] if candidate_senses else "unknown"
        # 使用缓存调用LLM
        cache_tag = f"topk|word={target_word}|run={i}"
        response = cached_call_llm(prompt, cache_tag=cache_tag, seed=42 + i)
        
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


def process_batch(batch_id, batch_senses, wsid_to_context, wsid_to_sense, test_word_to_senses, sense_embedding_cache, preloaded_corpus, config=None):
    """
    处理一批测试用例
    
    Args:
        batch_id (int): 批次ID
        batch_senses (list): 批次中的义项列表
        wsid_to_context (dict): wsid到context的映射
        wsid_to_sense (dict): wsid到sense的映射
        test_word_to_senses (dict): 测试词到义项的映射
        sense_embedding_cache (dict): 义项嵌入缓存
        preloaded_corpus (list): 预加载的语料库
        config (dict): 配置选项
        
    Returns:
        tuple: (correct, total, test_results)
    """
    # 使用默认配置
    if config is None:
        config = BASE_CONFIG
    correct = 0
    total = 0
    test_results = []
    
    print(f"\n\n=== 开始处理批次 {batch_id+1}，共 {len(batch_senses)} 个测试用例 ===")
    
    for i, sense in enumerate(batch_senses):
        wsid = str(sense["wsid"])
        word = sense["word"]
        
        # 找到对应的context
        context = wsid_to_context.get(wsid)
        if not context:
            continue  # 没有对应的context，跳过
        
        total += 1
        print(f"\n\n--- 测试义项 {i+1}/{len(batch_senses)} (批次 {batch_id+1}) ---")
        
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
        
        if config["use_top2_filter"]:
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
        else:
            # 不使用Top-2过滤，使用所有候选义项
            top2_senses = candidate_senses
            print(f"不使用Top-2过滤，使用全部 {len(top2_senses)} 个候选义项")
        
        # 步骤2：构建历史证据（使用伪古文生成 + Pyserini BM25召回 + embedding重排）
        print("\n>>> 步骤2：构建历史证据")
        context_emb = get_embedding(text)
        sense_evidence_list = []
        
        for sense in top2_senses:
            sense_wsid = str(sense["wsid"])
            sense_gloss = sense["newgloss"]
            print(f"\n--- 处理义项 wsid={sense_wsid} ---")
            
            # 初始化证据
            prototype_vector = None
            schema_summary = ""
            supporting_sentences = []
            similarity = 0.0
            
            if config["use_supporting_sentences"]:
                # 使用伪古文生成 + Pyserini BM25召回 + embedding重排检索支持句
                try:
                    # 定义索引目录
                    index_dir = r"/mimer/NOBACKUP/groups/cik_data/yueyan/testfrozen_pipeline/bm25_index_zh"
                    
                    if config["use_pseudo_query"]:
                        # 使用伪古文生成
                        support_sents = get_supporting_sentences_with_pseudo_bm25(
                            sense_gloss=sense_gloss,
                            target_word=word,
                            index_dir=index_dir,
                            wsid=sense_wsid,
                            bm25_top_k=200,
                            final_top_k=10,  # 增加数量以获取更多支持句
                            threshold=0.5
                        )
                    else:
                        # 不使用伪古文生成，直接使用原始义项gloss
                        support_sents = get_supporting_sentences_without_pseudo_bm25(
                            sense_gloss=sense_gloss,
                            target_word=word,
                            index_dir=index_dir,
                            wsid=sense_wsid,
                            bm25_top_k=200,
                            final_top_k=10,  # 增加数量以获取更多支持句
                            threshold=0.5
                        )
                    print(f"检索到 {len(support_sents)} 条支持句")
                    supporting_sentences = support_sents
                    
                    # 构建prototype向量
                    sent_texts = [s["sentence"] for s in support_sents]
                    sent_embs = [get_embedding(s) for s in sent_texts]
                    
                    if sent_embs:
                        prototype_vector = build_prototype(sent_embs)
                        
                        # 计算与上下文的相似度
                        if config["use_similarity"]:
                            sim = cosine_similarity(context_emb, prototype_vector)
                            similarity = sim
                            print(f"Prototype与上下文的相似度：{sim:.4f}")
                    
                    # 生成usage schema
                    if config["use_schema"]:
                        schema = build_usage_schema(sent_texts, target_word=word)
                        schema_summary = schema
                        print(f"生成的Usage Schema：{schema}")
                    
                except Exception as e:
                    print(f"处理义项时出错：{e}")
            else:
                print("不使用支持句")
            
            # 构建包含历史证据原文的prototype字典
            sense_evidence_list.append({
                "wsid": sense_wsid,
                "gloss": sense_gloss,
                "prototype_vector": prototype_vector,
                "schema_summary": schema_summary,
                "supporting_sentences": supporting_sentences,
                "similarity": similarity
            })
        
        # 步骤3：最终裁决
        print("\n>>> 步骤3：最终裁决")
        
        if config["final_decision_with_llm"]:
            try:
                # 构建证据块
                evidence_block = ""
                for i, evidence in enumerate(sense_evidence_list):
                    evidence_block += f"\n【候选义项 {i+1}】"
                    evidence_block += f"\nwsid: {evidence['wsid']}"
                    evidence_block += f"\n义项定义: {evidence['gloss']}"
                    if config["use_similarity"]:
                        evidence_block += f"\n与上下文相似度: {evidence['similarity']:.4f}"
                    if config["use_schema"]:
                        evidence_block += f"\nUsage Schema: {evidence['schema_summary']}"
                    if config["use_supporting_sentences"] and evidence['supporting_sentences']:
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
                
                # 使用缓存调用LLM进行最终裁决
                if config.get("use_final_cache", True):
                    # 改进缓存tag，包含配置信息以避免不同消融实验串缓存
                    config_signature = "|".join([f"{k}={v}" for k, v in sorted(config.items()) if k != "use_final_cache"])
                    cache_tag = f"final|config={config_signature}|word={word}|context={text[:50]}"
                    response = cached_call_llm(final_prompt, cache_tag=cache_tag)
                else:
                    # 不使用缓存，直接调用LLM
                    print("[最终裁决] 不使用缓存，直接调用LLM")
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
        else:
            # 不使用LLM进行最终裁决，使用相似度最高的义项
            print("不使用LLM进行最终裁决，使用相似度最高的义项")
            if sense_evidence_list:
                # 按相似度排序
                sorted_evidence = sorted(sense_evidence_list, key=lambda x: x['similarity'], reverse=True)
                best_evidence = sorted_evidence[0]
                predicted_wsid = best_evidence['wsid']
                
                print(f"最终预测：wsid={predicted_wsid}（相似度最高）")
                
                # 验证预测结果
                is_correct = str(predicted_wsid) == gold_wsid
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
                    '预测 wsid': predicted_wsid,
                    '预测结果': '正确' if is_correct else '错误',
                    '排除的义项': [],
                    '裁决理由': f'使用相似度最高的义项，相似度: {best_evidence["similarity"]:.4f}',
                    '候选义项数量': len(candidate_senses),
                    'LLM生成的Top-2义项数量': len(top2_senses),
                    'LLM生成的Top-1义项': top2_senses[0]['wsid'] if len(top2_senses) > 0 else ''
                })
            else:
                print("没有候选义项，跳过该测试")
                continue
    
    print(f"\n=== 批次 {batch_id+1} 处理完成 ===")
    print(f"批次 {batch_id+1} 结果：{correct}/{total} = {correct/total:.3f}")
    
    return correct, total, test_results

def run_test(config_name="full"):
    """
    运行完整的测试流程
    
    Args:
        config_name (str): 配置名称，可选值：full, ablation_no_top2, ablation_top2_only, ablation_no_history, ablation_no_pseudo, ablation_no_schema, ablation_no_similarity
    """
    # 获取配置
    config = CONFIGS.get(config_name, BASE_CONFIG)
    
    print("=" * 90)
    print(f"古汉语词义消歧系统测试 - 使用伪古文生成")
    print(f"配置：{config_name}")
    print("=" * 90)
    
    # 打印配置详情
    print("配置详情：")
    for key, value in config.items():
        print(f"  {key}: {value}")
    print("=" * 90)
    
    # 加载测试数据
    contexts, all_senses, wsid_to_context, wsid_to_sense, all_word_to_senses, preloaded_corpus = load_test_data()
    
    # 只使用1000个上下文中对应的义项进行测试
    sampled_senses = []
    context_wsids = set()
    for ctx in contexts:
        wsid = str(ctx["wsid"])
        context_wsids.add(wsid)
        sense = wsid_to_sense.get(wsid)
        if sense:
            sampled_senses.append(sense)
    
    # 处理全部测试用例
    print(f"处理全部测试用例：共 {len(sampled_senses)} 个")
    
    # 提取需要测试的目标词集合（从所有上下文中提取）
    test_words = set()
    for sense in sampled_senses:
        test_words.add(sense["word"])
    
    # 将测试词排序，确保每次运行顺序一致
    sorted_test_words = sorted(test_words)
    
    # 构建测试用的word_to_senses映射（只为测试词构建）
    test_word_to_senses = {}
    for word in sorted_test_words:
        test_word_to_senses[word] = all_word_to_senses[word]
    
    # 输出测试信息
    print(f"加载了 {len(contexts)} 个测试上下文")
    print(f"使用 {len(sampled_senses)} 个义项进行测试")
    print(f"实际需要测试的目标词数量：{len(sorted_test_words)}（已排序）")
    print(f"排序后的测试词：{sorted_test_words}")
    
    # 初始化空的sense_embedding_cache，保持函数签名一致
    sense_embedding_cache = {}
    
    # 批量处理：将1000个测试用例分成10批，每批100个
    batch_size = 100
    batches = []
    for i in range(0, len(sampled_senses), batch_size):
        batches.append(sampled_senses[i:i+batch_size])
    
    print(f"\n>>> 开始批量处理，共 {len(batches)} 批，每批 {batch_size} 个测试用例")
    
    # 串行处理批次
    total_correct = 0
    total_total = 0
    all_test_results = []
    
    for batch_id, batch_senses in enumerate(batches):
        try:
            correct, total, test_results = process_batch(
                batch_id,
                batch_senses,
                wsid_to_context,
                wsid_to_sense,
                test_word_to_senses,
                sense_embedding_cache,
                preloaded_corpus,
                config=config
            )
            total_correct += correct
            total_total += total
            all_test_results.extend(test_results)
            print(f"\n=== 批次 {batch_id+1} 完成，累计结果：{total_correct}/{total_total} = {total_correct/total_total:.3f} ===")
        except Exception as e:
            print(f"批次 {batch_id+1} 处理失败：{e}")
    
    # 导出测试结果到Excel
    print("\n>>> 导出测试结果到Excel")
    try:
        import pandas as pd
        from datetime import datetime
        
        # 创建DataFrame
        df = pd.DataFrame(all_test_results)
        
        # 添加统计信息行
        if total_total > 0:
            accuracy = total_correct / total_total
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
            '候选义项数量': total_total,
            'LLM生成的Top-2义项数量': total_correct,
            'LLM生成的Top-1义项': f'{accuracy:.3f}'
        }
        
        # 添加统计信息行到DataFrame（使用pd.concat代替已废弃的append方法）
        stats_df = pd.DataFrame([stats_row])
        df = pd.concat([df, stats_df], ignore_index=True)
        
        # 导出到Excel
        excel_file = f'pseudo_test_results_{config_name}_{timestamp}.xlsx'
        df.to_excel(excel_file, index=False, engine='openpyxl')
        print(f"✅ 成功导出测试结果到 {excel_file}")
        print(f"导出了 {len(all_test_results)} 条测试记录")
        print(f"添加了统计信息行：测试用例数量={total_total}，正确预测数量={total_correct}，准确率={accuracy:.3f}")
        
    except Exception as e:
        print(f"⚠️  导出Excel失败：{e}")
        # 尝试导出为CSV
        try:
            import pandas as pd
            from datetime import datetime
            
            # 确保timestamp有定义
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            
            # 创建DataFrame
            df = pd.DataFrame(all_test_results)
            
            # 添加统计信息行
            if total_total > 0:
                accuracy = total_correct / total_total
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
                '候选义项数量': total_total,
                'LLM生成的Top-2义项数量': total_correct,
                'LLM生成的Top-1义项': f'{accuracy:.3f}'
            }
            
            # 添加统计信息行到DataFrame
            stats_df = pd.DataFrame([stats_row])
            df = pd.concat([df, stats_df], ignore_index=True)
            
            # 导出到CSV
            csv_file = f'pseudo_test_results_{config_name}_{timestamp}.csv'
            df.to_csv(csv_file, index=False, encoding='utf-8-sig')
            print(f"✅ 成功导出测试结果到 {csv_file}")
        except Exception as e:
            print(f"⚠️  导出CSV也失败：{e}")
    
    # 输出测试结果
    print(f"\n\n{'=' * 90}")
    print(f"测试完成：{total_correct}/{total_total} = {total_correct/total_total:.3f}")
    print("=" * 90)


if __name__ == "__main__":
    import sys
    
    # 解析命令行参数
    if len(sys.argv) > 1:
        config_name = sys.argv[1]
        if config_name not in CONFIGS:
            print(f"错误：配置名称 '{config_name}' 不存在")
            print(f"可用的配置名称：{list(CONFIGS.keys())}")
            sys.exit(1)
        run_test(config_name)
    else:
        # 默认运行full配置
        run_test()