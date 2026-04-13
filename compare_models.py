#!/usr/bin/env python3
# 比较 full 模型和消融模型的性能，并分析“消融对、全模型错”的样本

import json
import pandas as pd
from datetime import datetime
from test_system_pseudo_ranking import run_test, load_test_data


def run_model(config_name, sample_size=100):
    """
    运行指定配置的模型，并返回测试结果
    
    Args:
        config_name (str): 配置名称
        sample_size (int): 测试样本数量
        
    Returns:
        list: 测试结果列表
    """
    print(f"\n{'='*80}")
    print(f"运行 {config_name} 配置")
    print(f"{'='*80}")
    
    # 加载测试数据
    contexts, all_senses, wsid_to_context, wsid_to_sense, all_word_to_senses, preloaded_corpus = load_test_data()
    
    # 只使用前100个上下文中对应的义项进行测试
    sampled_senses = []
    context_wsids = set()
    for i, ctx in enumerate(contexts):
        if i >= sample_size:
            break
        wsid = str(ctx["wsid"])
        context_wsids.add(wsid)
        sense = wsid_to_sense.get(wsid)
        if sense:
            sampled_senses.append(sense)
    
    print(f"使用 {len(sampled_senses)} 个样本进行测试")
    
    # 运行测试
    # 注意：这里需要修改 run_test 函数，让它返回测试结果
    # 由于 run_test 函数目前没有返回值，我们需要先运行它，然后读取生成的结果文件
    
    # 运行测试
    import subprocess
    import os
    
    # 运行测试命令
    cmd = f"python test_system_pseudo_ranking.py {config_name}"
    print(f"执行命令: {cmd}")
    subprocess.run(cmd, shell=True)
    
    # 查找生成的结果文件
    result_files = []
    for file in os.listdir('.'):
        if file.startswith(f'pseudo_test_results_{config_name}_') and file.endswith('.xlsx'):
            result_files.append(file)
    
    if not result_files:
        # 尝试查找 CSV 文件
        for file in os.listdir('.'):
            if file.startswith(f'pseudo_test_results_{config_name}_') and file.endswith('.csv'):
                result_files.append(file)
    
    if not result_files:
        print(f"未找到 {config_name} 配置的测试结果文件")
        return []
    
    # 按修改时间排序，取最新的文件
    result_files.sort(key=lambda x: os.path.getmtime(x), reverse=True)
    latest_file = result_files[0]
    print(f"读取结果文件: {latest_file}")
    
    # 读取结果文件
    if latest_file.endswith('.xlsx'):
        df = pd.read_excel(latest_file)
    else:
        df = pd.read_csv(latest_file)
    
    # 转换为字典列表
    results = df.to_dict('records')
    
    # 过滤掉统计信息行
    results = [r for r in results if r.get('目标词') != '统计信息']
    
    print(f"成功读取 {len(results)} 条测试结果")
    return results


def compare_models():
    """
    比较 full 模型和消融模型的性能
    """
    # 运行 full 模型
    full_results = run_model('full', 100)
    
    # 运行 ablation_no_pseudo 模型
    ablation_no_pseudo_results = run_model('ablation_no_pseudo', 100)
    
    # 运行 ablation_no_history 模型
    ablation_no_history_results = run_model('ablation_no_history', 100)
    
    if not full_results or not ablation_no_pseudo_results or not ablation_no_history_results:
        print("无法获取测试结果，退出")
        return
    
    # 确保所有结果集的长度相同
    min_length = min(len(full_results), len(ablation_no_pseudo_results), len(ablation_no_history_results))
    full_results = full_results[:min_length]
    ablation_no_pseudo_results = ablation_no_pseudo_results[:min_length]
    ablation_no_history_results = ablation_no_history_results[:min_length]
    
    print(f"\n{'='*80}")
    print(f"比较结果（共 {min_length} 个样本）")
    print(f"{'='*80}")
    
    # 统计结果
    total_samples = min_length
    full_correct = sum(1 for r in full_results if r.get('预测结果') == '正确')
    pseudo_correct = sum(1 for r in ablation_no_pseudo_results if r.get('预测结果') == '正确')
    history_correct = sum(1 for r in ablation_no_history_results if r.get('预测结果') == '正确')
    
    print(f"Full 模型准确率: {full_correct}/{total_samples} = {full_correct/total_samples:.3f}")
    print(f"Ablation No Pseudo 模型准确率: {pseudo_correct}/{total_samples} = {pseudo_correct/total_samples:.3f}")
    print(f"Ablation No History 模型准确率: {history_correct}/{total_samples} = {history_correct/total_samples:.3f}")
    
    # 找出“消融对、全模型错”的样本
    print(f"\n{'='*80}")
    print("分析消融对、全模型错的样本")
    print(f"{'='*80}")
    
    # 分析 ablation_no_pseudo
    print("\n=== Ablation No Pseudo vs Full ===")
    pseudo_correct_full_incorrect = []
    
    for i, (full_result, pseudo_result) in enumerate(zip(full_results, ablation_no_pseudo_results)):
        # 确保是同一个样本
        if full_result.get('目标词') != pseudo_result.get('目标词') or \
           full_result.get('上下文') != pseudo_result.get('上下文'):
            continue
        
        full_correct_flag = full_result.get('预测结果') == '正确'
        pseudo_correct_flag = pseudo_result.get('预测结果') == '正确'
        
        if pseudo_correct_flag and not full_correct_flag:
            sample = {
                'index': i,
                '目标词': full_result.get('目标词'),
                '上下文': full_result.get('上下文'),
                'Gold wsid': full_result.get('Gold wsid'),
                'Gold sense': full_result.get('Gold sense'),
                'Full 预测 wsid': full_result.get('预测 wsid'),
                'Full 预测结果': full_result.get('预测结果'),
                'Ablation 预测 wsid': pseudo_result.get('预测 wsid'),
                'Ablation 预测结果': pseudo_result.get('预测结果'),
                # 排序信息
                'Full Gold排名V1': full_result.get('Gold排名V1'),
                'Full Gold@1V1': full_result.get('Gold@1V1'),
                'Full Gold排名V2': full_result.get('Gold排名V2'),
                'Full Gold@1V2': full_result.get('Gold@1V2'),
                'Full Gold排名V3': full_result.get('Gold排名V3'),
                'Full Gold@1V3': full_result.get('Gold@1V3'),
                'Full Gold排名V4': full_result.get('Gold排名V4'),
                'Full Gold@1V4': full_result.get('Gold@1V4'),
                'Ablation Gold排名V1': pseudo_result.get('Gold排名V1'),
                'Ablation Gold@1V1': pseudo_result.get('Gold@1V1'),
                'Ablation Gold排名V2': pseudo_result.get('Gold排名V2'),
                'Ablation Gold@1V2': pseudo_result.get('Gold@1V2'),
                'Ablation Gold排名V3': pseudo_result.get('Gold排名V3'),
                'Ablation Gold@1V3': pseudo_result.get('Gold@1V3'),
                'Ablation Gold排名V4': pseudo_result.get('Gold排名V4'),
                'Ablation Gold@1V4': pseudo_result.get('Gold@1V4')
            }
            pseudo_correct_full_incorrect.append(sample)
    
    print(f"Ablation No Pseudo 对、Full 错的样本数量: {len(pseudo_correct_full_incorrect)}")
    
    # 分析 ablation_no_history
    print("\n=== Ablation No History vs Full ===")
    history_correct_full_incorrect = []
    
    for i, (full_result, history_result) in enumerate(zip(full_results, ablation_no_history_results)):
        # 确保是同一个样本
        if full_result.get('目标词') != history_result.get('目标词') or \
           full_result.get('上下文') != history_result.get('上下文'):
            continue
        
        full_correct_flag = full_result.get('预测结果') == '正确'
        history_correct_flag = history_result.get('预测结果') == '正确'
        
        if history_correct_flag and not full_correct_flag:
            sample = {
                'index': i,
                '目标词': full_result.get('目标词'),
                '上下文': full_result.get('上下文'),
                'Gold wsid': full_result.get('Gold wsid'),
                'Gold sense': full_result.get('Gold sense'),
                'Full 预测 wsid': full_result.get('预测 wsid'),
                'Full 预测结果': full_result.get('预测结果'),
                'Ablation 预测 wsid': history_result.get('预测 wsid'),
                'Ablation 预测结果': history_result.get('预测结果'),
                # 排序信息
                'Full Gold排名V1': full_result.get('Gold排名V1'),
                'Full Gold@1V1': full_result.get('Gold@1V1'),
                'Full Gold排名V2': full_result.get('Gold排名V2'),
                'Full Gold@1V2': full_result.get('Gold@1V2'),
                'Full Gold排名V3': full_result.get('Gold排名V3'),
                'Full Gold@1V3': full_result.get('Gold@1V3'),
                'Full Gold排名V4': full_result.get('Gold排名V4'),
                'Full Gold@1V4': full_result.get('Gold@1V4'),
                'Ablation Gold排名V1': history_result.get('Gold排名V1'),
                'Ablation Gold@1V1': history_result.get('Gold@1V1'),
                'Ablation Gold排名V2': history_result.get('Gold排名V2'),
                'Ablation Gold@1V2': history_result.get('Gold@1V2'),
                'Ablation Gold排名V3': history_result.get('Gold排名V3'),
                'Ablation Gold@1V3': history_result.get('Gold@1V3'),
                'Ablation Gold排名V4': history_result.get('Gold排名V4'),
                'Ablation Gold@1V4': history_result.get('Gold@1V4')
            }
            history_correct_full_incorrect.append(sample)
    
    print(f"Ablation No History 对、Full 错的样本数量: {len(history_correct_full_incorrect)}")
    
    # 导出结果
    if pseudo_correct_full_incorrect:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_file = f'ablation_no_pseudo_correct_full_incorrect_{timestamp}.xlsx'
        
        df = pd.DataFrame(pseudo_correct_full_incorrect)
        df.to_excel(output_file, index=False)
        
        print(f"成功导出 {len(pseudo_correct_full_incorrect)} 个 Ablation No Pseudo 对、Full 错的样本到 {output_file}")
    
    if history_correct_full_incorrect:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_file = f'ablation_no_history_correct_full_incorrect_{timestamp}.xlsx'
        
        df = pd.DataFrame(history_correct_full_incorrect)
        df.to_excel(output_file, index=False)
        
        print(f"成功导出 {len(history_correct_full_incorrect)} 个 Ablation No History 对、Full 错的样本到 {output_file}")
    
    # 分析排序位置变化
    print("\n=== 排序位置变化分析 ===")
    
    # 分析 ablation_no_pseudo
    if pseudo_correct_full_incorrect:
        print("\n--- Ablation No Pseudo vs Full ---")
        for sample in pseudo_correct_full_incorrect[:3]:  # 只分析前3个样本
            print(f"\n样本 {sample['index']}: 目标词 = {sample['目标词']}")
            print(f"上下文: {sample['上下文']}")
            print(f"Gold wsid: {sample['Gold wsid']} | Gold sense: {sample['Gold sense']}")
            print(f"Full 预测: {sample['Full 预测 wsid']} | 结果: {sample['Full 预测结果']}")
            print(f"Ablation No Pseudo 预测: {sample['Ablation 预测 wsid']} | 结果: {sample['Ablation 预测结果']}")
            
            # 分析排序位置
            print("排序位置变化:")
            for rank_type in ['V1', 'V2', 'V3', 'V4']:
                full_rank = sample.get(f'Full Gold排名{rank_type}')
                ablation_rank = sample.get(f'Ablation Gold排名{rank_type}')
                
                if full_rank and ablation_rank:
                    rank_diff = full_rank - ablation_rank
                    if rank_diff > 0:
                        print(f"  {rank_type}: Full={full_rank} → Ablation={ablation_rank} (↑ 提升{rank_diff}位)")
                    elif rank_diff < 0:
                        print(f"  {rank_type}: Full={full_rank} → Ablation={ablation_rank} (↓ 下降{abs(rank_diff)}位)")
                    else:
                        print(f"  {rank_type}: Full={full_rank} → Ablation={ablation_rank} (→ 无变化)")
    
    # 分析 ablation_no_history
    if history_correct_full_incorrect:
        print("\n--- Ablation No History vs Full ---")
        for sample in history_correct_full_incorrect[:3]:  # 只分析前3个样本
            print(f"\n样本 {sample['index']}: 目标词 = {sample['目标词']}")
            print(f"上下文: {sample['上下文']}")
            print(f"Gold wsid: {sample['Gold wsid']} | Gold sense: {sample['Gold sense']}")
            print(f"Full 预测: {sample['Full 预测 wsid']} | 结果: {sample['Full 预测结果']}")
            print(f"Ablation No History 预测: {sample['Ablation 预测 wsid']} | 结果: {sample['Ablation 预测结果']}")
            
            # 分析排序位置
            print("排序位置变化:")
            for rank_type in ['V1', 'V2', 'V3', 'V4']:
                full_rank = sample.get(f'Full Gold排名{rank_type}')
                ablation_rank = sample.get(f'Ablation Gold排名{rank_type}')
                
                if full_rank and ablation_rank:
                    rank_diff = full_rank - ablation_rank
                    if rank_diff > 0:
                        print(f"  {rank_type}: Full={full_rank} → Ablation={ablation_rank} (↑ 提升{rank_diff}位)")
                    elif rank_diff < 0:
                        print(f"  {rank_type}: Full={full_rank} → Ablation={ablation_rank} (↓ 下降{abs(rank_diff)}位)")
                    else:
                        print(f"  {rank_type}: Full={full_rank} → Ablation={ablation_rank} (→ 无变化)")
    
    if not pseudo_correct_full_incorrect and not history_correct_full_incorrect:
        print("没有找到消融对、全模型错的样本")


if __name__ == "__main__":
    compare_models()
