# 只测试第一个词 - "偶" (wsid: 504414) - 使用 ChatGLM 模型

import json
from collections import defaultdict
from embedding_utils import get_embedding, cosine_similarity
from pseudo_retrieval_local_chatglm import get_supporting_sentences_with_pseudo_bm25
from prototype import build_prototype
from schema import build_usage_schema
from decision import decide_sense
from llm_local_chatglm import call_local_llm, cached_call_local_llm


def load_test_data():
    """
    加载测试数据，只保留第一个词
    """
    # 加载测试上下文
    with open("data/character/character_contexts_merged_genres_sample.json", "r", encoding="utf-8") as f:
        contexts = json.load(f)
    
    # 加载测试义项
    with open("data/character/character_senses.json", "r", encoding="utf-8") as f:
        senses = json.load(f)["RECORDS"]
    
    # 只保留第一个词
    first_context = contexts[0]
    first_wsid = str(first_context["wsid"])
    
    print(f"=" * 80)
    print(f"只测试第一个词 - 使用 ChatGLM 模型")
    print(f"=" * 80)
    print(f"上下文: {first_context['txt']}")
    print(f"wsid: {first_wsid}")
    print()
    
    # 构建wsid到context的映射
    wsid_to_context = {}
    wsid_to_context[first_wsid] = first_context
    
    # 构建wsid到sense的映射
    wsid_to_sense = {}
    for sense in senses:
        wsid = str(sense["wsid"])
        wsid_to_sense[wsid] = sense
    
    # 构建word到senses的映射
    word_to_senses = defaultdict(list)
    target_word = None
    for sense in senses:
        word = sense["word"]
        word_to_senses[word].append(sense)
        if str(sense["wsid"]) == first_wsid:
            target_word = word
    
    # 只保留目标词的候选义项
    test_word_to_senses = {}
    if target_word:
        test_word_to_senses[target_word] = word_to_senses[target_word]
    
    print(f"目标词: {target_word}")
    print(f"候选义项数量: {len(test_word_to_senses.get(target_word, []))}")
    if target_word:
        for s in test_word_to_senses[target_word]:
            print(f"  - wsid={s['wsid']} | gloss={s['newgloss']}")
    
    # 由于使用 Pyserini BM25 检索，不再需要预加载语料库
    preloaded_corpus = []
    
    return [first_context], senses, wsid_to_context, wsid_to_sense, test_word_to_senses, preloaded_corpus


def llm_generate_topk_senses(text, candidate_senses, k=2):
    """
    使用本地 ChatGLM 模型生成Top-k义项
    """
    all_wsids = set()
    
    for i in range(3):
        print(f"[本地LLM判断 #{i+1} - 模型: ChatGLM2-6B]")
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
        
        target_word = candidate_senses[0]['word'] if candidate_senses else "unknown"
        cache_tag = f"topk_chatglm|word={target_word}|run={i}"
        response = cached_call_local_llm(prompt, cache_tag=cache_tag, seed=42 + i)
        
        if response.startswith('```json'):
            response = response[7:]
        if response.endswith('```'):
            response = response[:-3]
        response = response.strip()
        
        try:
            result = json.loads(response)
            for item in result.get("top_senses", []):
                all_wsids.add(str(item["wsid"]))
            print(f"[本地LLM判断 #{i+1}] 成功提取 {len(result.get('top_senses', []))} 个义项")
        except Exception as e:
            print(f"[本地LLM判断 #{i+1}] 解析响应失败: {e}")
            continue
    
    print(f"[三次判断结果] 并集大小: {len(all_wsids)}")
    union_senses = [s for s in candidate_senses if str(s["wsid"]) in all_wsids]
    return union_senses


def run_test():
    """
    运行测试
    """
    print("=" * 80)
    print("古汉语词义消歧系统测试 - 只测试第一个词（ChatGLM 模型）")
    print("=" * 80)
    print()
    
    # 加载测试数据
    contexts, all_senses, wsid_to_context, wsid_to_sense, test_word_to_senses, preloaded_corpus = load_test_data()
    
    if not contexts:
        print("没有找到测试数据")
        return
    
    # 只处理第一个测试用例
    context = contexts[0]
    wsid = str(context["wsid"])
    text = context["txt"]
    gold_wsid = wsid
    sense = wsid_to_sense.get(wsid)
    
    if not sense:
        print("没有找到对应的义项")
        return
    
    word = sense["word"]
    gold_gloss = sense["newgloss"]
    
    print(f"\n\n--- 测试义项 ---")
    print(f"目标词：{word}")
    print(f"上下文：{text}")
    print(f"Gold wsid: {gold_wsid}")
    print(f"Gold sense: {gold_gloss}")
    
    # 获取候选义项
    candidate_senses = test_word_to_senses.get(word, [])
    if not candidate_senses:
        print(f"警告：无法找到word={word}的候选义项")
        return
    
    # 步骤1：本地LLM生成Top-2义项
    print("\n>>> 步骤1：本地LLM生成Top-2义项（三次判断取并集）")
    try:
        top2_senses = llm_generate_topk_senses(text, candidate_senses, k=2)
        print(f"三次判断并集结果：")
        for s in top2_senses:
            print(f"  - wsid={s['wsid']} | gloss={s['newgloss']}")
    except Exception as e:
        print(f"生成Top-2义项时出错：{e}")
        return
    
    if len(top2_senses) < 1:
        print("警告：生成的Top-2义项数量不足")
        if len(candidate_senses) >= 1:
            top2_senses = candidate_senses[:2]
            print("使用前2个候选义项，继续测试")
        else:
            print("候选义项数量不足")
            return
    
    # 步骤2：构建历史证据
    print("\n>>> 步骤2：构建历史证据（使用伪古文生成 + Pyserini BM25召回 + embedding重排）")
    context_emb = get_embedding(text)
    sense_evidence_list = []
    
    for sense in top2_senses:
        sense_wsid = str(sense["wsid"])
        sense_gloss = sense["newgloss"]
        print(f"\n--- 处理义项 wsid={sense_wsid} ---")
        
        try:
            # 根据环境选择索引目录
            import os
            if os.path.exists(r"C:\Users\zyy397894\Desktop\ancient chinese\testbm25pipeline - Copy\bm25_index_zh"):
                index_dir = r"C:\Users\zyy397894\Desktop\ancient chinese\testbm25pipeline - Copy\bm25_index_zh"
            elif os.path.exists(r"/mimer/NOBACKUP/groups/cik_data/yueyan/testfrozen_pipeline/bm25_index_zh"):
                index_dir = r"/mimer/NOBACKUP/groups/cik_data/yueyan/testfrozen_pipeline/bm25_index_zh"
            else:
                print("警告：找不到BM25索引目录")
                continue
            
            support_sents = get_supporting_sentences_with_pseudo_bm25(
                sense_gloss=sense_gloss,
                target_word=word,
                index_dir=index_dir,
                wsid=sense_wsid,
                bm25_top_k=200,
                final_top_k=10,
                threshold=0.5
            )
            print(f"检索到 {len(support_sents)} 条支持句")
            
            sent_texts = [s["sentence"] for s in support_sents]
            sent_embs = [get_embedding(s) for s in sent_texts]
            prototype_vector = build_prototype(sent_embs)
            sim = cosine_similarity(context_emb, prototype_vector) if sent_embs else 0.0
            print(f"Prototype与上下文的相似度：{sim:.4f}")
            
            schema = build_usage_schema(sent_texts, target_word=word)
            print(f"生成的Usage Schema：{schema}")
            
            sense_evidence_list.append({
                "wsid": sense_wsid,
                "gloss": sense_gloss,
                "prototype_vector": prototype_vector,
                "schema_summary": schema,
                "supporting_sentences": support_sents,
                "similarity": sim
            })
            
        except Exception as e:
            print(f"处理义项时出错：{e}")
            sense_evidence_list.append({
                "wsid": sense_wsid,
                "gloss": sense_gloss,
                "prototype_vector": None,
                "schema_summary": "",
                "supporting_sentences": [],
                "similarity": 0.0
            })
            continue
    
    # 步骤3：最终裁决
    print("\n>>> 步骤3：最终裁决（由本地LLM基于所有证据做出）")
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
        
        cache_tag = f"final_chatglm|word={word}|context={text[:50]}"
        response = cached_call_local_llm(final_prompt, cache_tag=cache_tag)
        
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
        else:
            print(f"❌ 预测错误，正确答案是：{gold_wsid}")
        
    except Exception as e:
        print(f"最终裁决时出错：{e}")
        import traceback
        traceback.print_exc()
        return
    
    print(f"\n\n{'=' * 80}")
    print(f"测试完成")
    print("=" * 80)


if __name__ == "__main__":
    run_test()
