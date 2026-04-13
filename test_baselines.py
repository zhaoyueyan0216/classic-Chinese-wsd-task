# 测试baseline方法的脚本

import json
import sys
import os
from collections import defaultdict
from baselines import BASELINE_METHODS, get_baseline_method
from embedding_utils import get_embedding
from retrieval import retrieve_supporting_sentences
from prototype import build_prototype
from schema import build_usage_schema


def load_test_data():
    """
    加载测试数据（使用testcontext.json和testsense.json，与test_system保持一致）
    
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


def load_test_data_from_excel(excel_file):
    """
    从Excel文件中加载测试数据
    
    Args:
        excel_file (str): Excel文件路径
    
    Returns:
        list: 测试数据列表
    """
    import pandas as pd
    
    try:
        # 读取Excel文件
        df = pd.read_excel(excel_file)
        print(f"成功从Excel文件 {excel_file} 中加载了 {len(df)} 条测试数据")
        
        # 转换为测试数据列表
        test_data = []
        for _, row in df.iterrows():
            test_data.append({
                'word': row['目标词'],
                'context': row['上下文'],
                'gold_wsid': str(row['Gold wsid']),
                'gold_sense': row['Gold sense']
            })
        
        return test_data
    except Exception as e:
        print(f"从Excel文件加载测试数据失败：{e}")
        return []


def test_baseline_method(baseline_name, baseline_method):
    """
    测试指定的baseline方法
    
    Args:
        baseline_name (str): baseline方法名称
        baseline_method (function): baseline方法函数
    """
    print(f"\n\n{'-' * 90}")
    print(f"测试baseline方法: {baseline_name}")
    print(f"{'-' * 90}")
    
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
    
    # 检查是否为pure_llm基线方法
    is_pure_llm = baseline_name == "pure_llm"
    
    # 为每个测试词预计算embedding（如果不是pure_llm方法）
    word_embedding_cache = {}
    if not is_pure_llm:
        print("\n>>> 为每个测试词预计算embedding")
        
        # 检查是否存在预保存的embedding缓存（使用guwen前缀，与test_system保持一致）
        import pickle
        cache_file = "guwen_embedding_cache.pkl"
        
        # 如果缓存文件存在，尝试加载
        if os.path.exists(cache_file):
            try:
                with open(cache_file, 'rb') as f:
                    word_embedding_cache = pickle.load(f)
                print(f"✅ 成功加载embedding缓存，包含 {len(word_embedding_cache)} 个词的预计算embedding")
            except Exception as e:
                print(f"⚠️  加载embedding缓存失败：{e}，将重新构建缓存")
                word_embedding_cache = {}
        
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
    
    # 用于存储测试结果，后续导出到Excel
    test_results = []
    
    # 使用默认的抽样义项进行测试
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
        
        # 对于pure_llm方法，直接调用基线方法
        if is_pure_llm:
            # 使用baseline方法做出最终裁决
            print(f"\n>>> 最终裁决（{baseline_name}）")
            try:
                # 对于pure_llm方法，传递所有候选义项
                final_decision = baseline_method(
                    context_text=text,
                    all_senses=candidate_senses
                )
                
                print(f"最终预测：wsid={final_decision['prediction']}")
                print(f"是否排除另一个义项：{final_decision['exclude_other']}")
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
                    '候选义项数量': len(candidate_senses)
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
                    '候选义项数量': len(candidate_senses)
                })
                continue
            
            # 跳过后续的历史证据构建和裁决步骤
            continue
        
        # 对于非pure_llm方法，使用前两个义项作为测试
        top2_senses = candidate_senses[:2]
        
        print(f"\n>>> 选择的Top-2义项：")
        for s in top2_senses:
            print(f"  - wsid={s['wsid']} | gloss={s['newgloss']}")
        
        # 构建历史证据
        print(f"\n>>> 构建历史证据")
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
                        "sim": 0.0,
                        "available_sents": []
                    })
                    continue
                
                # 构建prototype向量
                sent_texts = [s["sentence"] for s in support_sents]
                sent_embs = [get_embedding(s) for s in sent_texts]
                prototype = build_prototype(sent_embs)
                
                # 生成usage schema
                schema = build_usage_schema(sent_texts, target_word=word)
                
                sense_evidence.append({
                    "wsid": sense["wsid"],
                    "prototype": prototype,
                    "schema": schema,
                    "sim": 0.0,  # 这个值在baseline中可能不会使用
                    "available_sents": support_sents  # 用于frequency baseline
                })
                
            except Exception as e:
                print(f"处理义项时出错：{e}")
                sense_evidence.append({
                    "wsid": sense["wsid"],
                    "prototype": None,
                    "schema": None,
                    "sim": 0.0,
                    "available_sents": []
                })
                continue
        
        if len(sense_evidence) < 2:
            print("警告：构建的义项证据不足，跳过该测试")
            continue
        
        # 使用baseline方法做出最终裁决
        print(f"\n>>> 最终裁决（{baseline_name}）")
        try:
            if is_pure_llm:
                # 对于pure_llm方法，传递所有候选义项
                final_decision = baseline_method(
                    context_text=text,
                    all_senses=candidate_senses
                )
            else:
                # 对于其他方法，传递前两个义项
                final_decision = baseline_method(
                    context_text=text,
                    sense_A=sense_evidence[0],
                    sense_B=sense_evidence[1]
                )
            
            print(f"最终预测：wsid={final_decision['prediction']}")
            print(f"是否排除另一个义项：{final_decision['exclude_other']}")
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
                '候选义项数量': len(candidate_senses)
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
                '候选义项数量': len(candidate_senses)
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
        }
        
        # 添加正确预测数量和准确率
        stats_row['预测 wsid'] = correct
        stats_row['预测结果'] = f'{accuracy:.3f}'
        
        # 添加统计信息行到DataFrame（使用pd.concat代替已废弃的append方法）
        stats_df = pd.DataFrame([stats_row])
        df = pd.concat([df, stats_df], ignore_index=True)
        
        # 导出到Excel
        excel_file = f'baseline_{baseline_name}_results_{timestamp}.xlsx'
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
            
            # 添加统计信息行到CSV
            if total > 0:
                accuracy = correct / total
            else:
                accuracy = 0.0
            
            stats_row = {
                '目标词': '统计信息',
                '上下文': '',
                'Gold wsid': '',
                'Gold sense': '',
                '预测 wsid': '',
                '预测结果': '',
                '裁决理由': '',
                '候选义项数量': total,
            }
            
            # 添加正确预测数量和准确率
            stats_row['预测 wsid'] = correct
            stats_row['预测结果'] = f'{accuracy:.3f}'
            
            # 添加统计信息行到DataFrame（使用pd.concat代替已废弃的append方法）
            stats_df = pd.DataFrame([stats_row])
            df = pd.concat([df, stats_df], ignore_index=True)
            
            # 导出到CSV
            csv_file = f'baseline_{baseline_name}_results_{timestamp}.csv'
            df.to_csv(csv_file, index=False, encoding='utf-8-sig')
            print(f"✅ 成功导出测试结果到 {csv_file}")
            print(f"添加了统计信息行：测试用例数量={total}，正确预测数量={correct}，准确率={accuracy:.3f}")
        except Exception as e:
            print(f"⚠️  导出CSV也失败：{e}")
    
    # 输出测试结果
    print(f"\n\n{'=' * 90}")
    print(f"baseline方法: {baseline_name} 测试结果")
    print(f"{'=' * 90}")
    print(f"测试用例数量: {total}")
    print(f"正确预测数量: {correct}")
    print(f"准确率: {correct/total:.3f}")
    print(f"{'=' * 90}")
    
    return correct, total


def main():
    """
    主函数，测试所有或指定的baseline方法
    """
    print("古汉语词义消歧系统baseline方法测试")
    
    # 解析命令行参数
    import argparse
    parser = argparse.ArgumentParser(description='测试baseline方法')
    parser.add_argument('--method', type=str, help='指定要测试的baseline方法名称，如"llm_only"')
    args = parser.parse_args()
    
    # 测试所有或指定的baseline方法
    results = {}
    if args.method:
        # 只测试指定的baseline方法
        if args.method in BASELINE_METHODS:
            print(f"仅测试指定的baseline方法: {args.method}")
            baseline_name = args.method
            baseline_method = BASELINE_METHODS[baseline_name]
            correct, total = test_baseline_method(baseline_name, baseline_method)
            results[baseline_name] = {"correct": correct, "total": total, "accuracy": correct/total if total > 0 else 0.0}
        else:
            print(f"错误：未找到名为 '{args.method}' 的baseline方法")
            print(f"可用的baseline方法: {list(BASELINE_METHODS.keys())}")
            return
    else:
        # 测试所有baseline方法
        print("测试所有baseline方法")
        for baseline_name, baseline_method in BASELINE_METHODS.items():
            correct, total = test_baseline_method(baseline_name, baseline_method)
            results[baseline_name] = {"correct": correct, "total": total, "accuracy": correct/total if total > 0 else 0.0}
    
    # 输出所有baseline方法的比较结果
    print(f"\n\n{'=' * 90}")
    print("所有baseline方法比较结果")
    print(f"{'=' * 90}")
    print(f"{'方法名称':<20} {'正确数量':<10} {'总数量':<8} {'准确率':<10}")
    print(f"{'-' * 48}")
    for baseline_name, result in results.items():
        print(f"{baseline_name:<20} {result['correct']:<10} {result['total']:<8} {result['accuracy']:.3f}")
    print(f"{'=' * 48}")


if __name__ == "__main__":
    main()
