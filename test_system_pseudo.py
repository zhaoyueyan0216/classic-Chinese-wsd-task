# 测试脚本：使用伪古文生成验证古汉语词义消歧系统的完整流程

import json
from collections import defaultdict
from embedding_utils import get_embedding, cosine_similarity
from pseudo_retrieval import retrieve_supporting_sentences_with_pseudo, get_supporting_sentences_with_pseudo
from prototype import build_prototype
from schema import build_usage_schema
from decision import decide_sense
from llm import call_llm, cached_call_llm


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


import concurrent.futures

def process_batch(batch_id, batch_senses, wsid_to_context, wsid_to_sense, test_word_to_senses, word_embedding_cache, preloaded_corpus):
    """
    处理一批测试用例

    Args:
        batch_id (int): 批次ID
        batch_senses (list): 批次中的义项列表
        wsid_to_context (dict): wsid到context的映射
        wsid_to_sense (dict): wsid到sense的映射
        test_word_to_senses (dict): 测试词到义项的映射
        word_embedding_cache (dict): 词嵌入缓存
        preloaded_corpus (list): 预加载的语料库
    Returns:
        tuple: (correct, total, test_results)
    """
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

        # 步骤2：构建历史证据（使用伪古文生成）
        print("\n>>> 步骤2：构建历史证据（使用伪古文生成）")
        context_emb = get_embedding(text)
        sense_evidence_list = []

        # 获取当前词的预计算embedding
        word_cache = word_embedding_cache.get(word, {})
        filtered_sents = word_cache.get("filtered_sentences", [])
        embeddings = word_cache.get("embeddings", [])

        for sense in top2_senses:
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
            evidence_block = ""
            for i, evidence in enumerate(sense_evidence_list):
                evidence_block += f"\n【候选义项 {i+1}】"
                evidence_block += f"\nwsid: {evidence['wsid']}"
                evidence_block += f"\n义项定义: {evidence['gloss']}"
                evidence_block += f"\n与上下文相似度: {evidence['similarity']:.4f}"
                evidence_block += f"\nUsage Schema: {evidence['schema_summary']}"
                if evidence['supporting_sentences']:
                    evidence_block += f"\n支持句:"
                    for j, sent in enumerate(evidence['supporting_sentences'][:2]):
                        evidence_block += f"\n  {j+1}. {sent['sentence']}"
                else:
                    evidence_block += "\n支持句: 无"
                evidence_block += "\n"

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

            cache_tag = f"final|word={word}|context={text[:50]}"
            response = cached_call_llm(final_prompt, cache_tag=cache_tag)

            if response.startswith('```json'):
                response = response[7:]
            if response.endswith('```'):
                response = response[:-3]
            response = response.strip()

            final_decision = json.loads(response)

            print(f"最终预测：wsid={final_decision['prediction']}")
            print(f"排除的义项：{final_decision.get('excluded', [])}")
            print(f"裁决理由：{final_decision['reason']}")

            is_correct = str(final_decision['prediction']) == gold_wsid
            if is_correct:
                print("✅ 预测正确")
                correct += 1
            else:
                print(f"❌ 预测错误，正确答案是：{gold_wsid}")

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

    print(f"\n=== 批次 {batch_id+1} 处理完成 ===")
    print(f"批次 {batch_id+1} 结果：{correct}/{total} = {correct/total:.3f}")

    return correct, total, test_results


def run_test():
    """
    运行完整的测试流程
    """
    print("=" * 90)
    print("古汉语词义消歧系统测试 - 使用伪古文生成")
    print("=" * 90)

    contexts, all_senses, wsid_to_context, wsid_to_sense, all_word_to_senses, preloaded_corpus = load_test_data()

    # 全量使用上下文中对应的义项进行测试
    sampled_senses = []
    context_wsids = set()
    for ctx in contexts:
        wsid = str(ctx["wsid"])
        context_wsids.add(wsid)
        sense = wsid_to_sense.get(wsid)
        if sense:
            sampled_senses.append(sense)

    print(f"全量处理测试用例，共 {len(sampled_senses)} 个")

    # 提取需要测试的目标词集合
    test_words = set()
    for sense in sampled_senses:
        test_words.add(sense["word"])

    # 将测试词排序，确保每次运行顺序一致
    sorted_test_words = sorted(test_words)

    # 构建测试用的word_to_senses映射（只为测试词构建）
    test_word_to_senses = {}
    for word in sorted_test_words:
        test_word_to_senses[word] = all_word_to_senses[word]

    print(f"加载了 {len(contexts)} 个测试上下文")
    print(f"使用 {len(sampled_senses)} 个义项进行全量测试")
    print(f"实际需要测试的目标词数量：{len(sorted_test_words)}")
    print(f"排序后的测试词：{sorted_test_words}")

    print("\n>>> 为每个测试词预计算embedding")
    import os
    import pickle

    cache_file = "guwen_embedding_cache.pkl"
    word_embedding_cache = {}

    if os.path.exists(cache_file):
        try:
            with open(cache_file, 'rb') as f:
                word_embedding_cache = pickle.load(f)
            print(f"✅ 成功加载guwen_embedding_cache.pkl，包含 {len(word_embedding_cache)} 个词的预计算embedding")
        except Exception as e:
            print(f"⚠️  加载guwen_embedding_cache.pkl失败：{e}，将重新构建缓存")
            word_embedding_cache = {}
    else:
        test_cache_file = "test_embedding_cache.pkl"
        if os.path.exists(test_cache_file):
            try:
                with open(test_cache_file, 'rb') as f:
                    word_embedding_cache = pickle.load(f)
                print(f"✅ 成功加载test_embedding_cache.pkl，包含 {len(word_embedding_cache)} 个词的预计算embedding")
            except Exception as e:
                print(f"⚠️  加载test_embedding_cache.pkl失败：{e}，将重新构建缓存")
                word_embedding_cache = {}

    for word in sorted_test_words:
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

            if len(filtered_sents) == len(embeddings):
                word_embedding_cache[word] = {
                    "filtered_sentences": filtered_sents,
                    "embeddings": embeddings
                }
                print(f"✅ 成功预计算测试词 '{word}' 的embedding")

                try:
                    with open(cache_file, 'wb') as f:
                        pickle.dump(word_embedding_cache, f)
                    print(f"✅ 成功保存测试词 '{word}' 的embedding到缓存文件")
                except Exception as e:
                    print(f"⚠️  保存测试词 '{word}' 的embedding失败：{e}")
            else:
                print(f"⚠️  预计算失败：句子数({len(filtered_sents)})与embedding数({len(embeddings)})不一致")
        except Exception as e:
            print(f"⚠️  处理测试词 '{word}' 时出错：{e}")
            if word not in word_embedding_cache:
                word_embedding_cache[word] = {
                    "filtered_sentences": [],
                    "embeddings": []
                }
                try:
                    with open(cache_file, 'wb') as f:
                        pickle.dump(word_embedding_cache, f)
                    print(f"✅ 成功保存测试词 '{word}' 的空缓存到文件")
                except Exception as e:
                    print(f"⚠️  保存测试词 '{word}' 的空缓存失败：{e}")

    try:
        with open(cache_file, 'wb') as f:
            pickle.dump(word_embedding_cache, f)
        print(f"✅ 成功保存所有embedding缓存到 {cache_file}，包含 {len(word_embedding_cache)} 个词")
    except Exception as e:
        print(f"⚠️  保存embedding缓存失败：{e}")

    # 批量处理：全量测试
    batch_size = 100
    batches = []
    for i in range(0, len(sampled_senses), batch_size):
        batches.append(sampled_senses[i:i+batch_size])

    print(f"\n>>> 开始批量处理，共 {len(batches)} 批，每批 {batch_size} 个测试用例")

    total_correct = 0
    total_total = 0
    all_test_results = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
        future_to_batch = {}
        for batch_id, batch_senses in enumerate(batches):
            future = executor.submit(
                process_batch,
                batch_id,
                batch_senses,
                wsid_to_context,
                wsid_to_sense,
                test_word_to_senses,
                word_embedding_cache,
                preloaded_corpus
            )
            future_to_batch[future] = batch_id

        for future in concurrent.futures.as_completed(future_to_batch):
            batch_id = future_to_batch[future]
            try:
                correct, total, test_results = future.result()
                total_correct += correct
                total_total += total
                all_test_results.extend(test_results)
                print(f"\n=== 批次 {batch_id+1} 完成，累计结果：{total_correct}/{total_total} = {total_correct/total_total:.3f} ===")
            except Exception as e:
                print(f"批次 {batch_id+1} 处理失败：{e}")

    print("\n>>> 导出测试结果到Excel")
    try:
        import pandas as pd
        from datetime import datetime

        df = pd.DataFrame(all_test_results)

        if total_total > 0:
            accuracy = total_correct / total_total
        else:
            accuracy = 0.0

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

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

        stats_df = pd.DataFrame([stats_row])
        df = pd.concat([df, stats_df], ignore_index=True)

        excel_file = f'pseudo_test_results_{timestamp}.xlsx'
        df.to_excel(excel_file, index=False, engine='openpyxl')
        print(f"✅ 成功导出测试结果到 {excel_file}")
        print(f"导出了 {len(all_test_results)} 条测试记录")
        print(f"添加了统计信息行：测试用例数量={total_total}，正确预测数量={total_correct}，准确率={accuracy:.3f}")

    except Exception as e:
        print(f"⚠️  导出Excel失败：{e}")
        try:
            import pandas as pd
            from datetime import datetime

            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            df = pd.DataFrame(all_test_results)

            if total_total > 0:
                accuracy = total_correct / total_total
            else:
                accuracy = 0.0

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

            stats_df = pd.DataFrame([stats_row])
            df = pd.concat([df, stats_df], ignore_index=True)

            csv_file = f'pseudo_test_results_{timestamp}.csv'
            df.to_csv(csv_file, index=False, encoding='utf-8-sig')
            print(f"✅ 成功导出测试结果到 {csv_file}")
        except Exception as e:
            print(f"⚠️  导出CSV也失败：{e}")

    print(f"测试完成：{total_correct}/{total_total} = {total_correct/total_total:.3f}")


if __name__ == "__main__":
    run_test()
