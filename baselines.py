# 古汉语词义消歧系统的baseline方法

import random
import numpy as np
from embedding_utils import get_embedding, cosine_similarity
from decision import evaluate_schema_match


def random_baseline(context_text, sense_A, sense_B):
    """
    随机选择一个义项作为baseline
    
    Args:
        context_text (str): 当前上下文文本
        sense_A (dict): 第一个义项的证据
        sense_B (dict): 第二个义项的证据
        
    Returns:
        dict: 最终裁决结果
    """
    # 随机选择义项
    winner = sense_A if random.random() > 0.5 else sense_B
    loser = sense_B if winner == sense_A else sense_A
    
    return {
        "prediction": winner['wsid'],
        "exclude_other": True,
        "reason": f"随机选择了{winner['wsid']}",
        "detailed_reason": f"随机baseline: 从两个义项中随机选择了{winner['wsid']}",
        "scores": {
            "sense_A": {
                "prototype_sim": 0.0,
                "schema_score": 0.0,
                "final_score": 0.5
            },
            "sense_B": {
                "prototype_sim": 0.0,
                "schema_score": 0.0,
                "final_score": 0.5
            }
        }
    }


def first_sense_baseline(context_text, sense_A, sense_B):
    """
    总是选择第一个义项作为baseline
    
    Args:
        context_text (str): 当前上下文文本
        sense_A (dict): 第一个义项的证据
        sense_B (dict): 第二个义项的证据
        
    Returns:
        dict: 最终裁决结果
    """
    return {
        "prediction": sense_A['wsid'],
        "exclude_other": True,
        "reason": "总是选择第一个义项",
        "detailed_reason": "First Sense Baseline: 总是选择第一个义项作为预测结果",
        "scores": {
            "sense_A": {
                "prototype_sim": 0.0,
                "schema_score": 0.0,
                "final_score": 1.0
            },
            "sense_B": {
                "prototype_sim": 0.0,
                "schema_score": 0.0,
                "final_score": 0.0
            }
        }
    }


def prototype_only_baseline(context_text, sense_A, sense_B):
    """
    仅使用原型向量相似度作为baseline
    
    Args:
        context_text (str): 当前上下文文本
        sense_A (dict): 第一个义项的证据
        sense_B (dict): 第二个义项的证据
        
    Returns:
        dict: 最终裁决结果
    """
    # 获取当前上下文的嵌入向量
    context_emb = get_embedding(context_text)
    
    # 确保上下文嵌入是一维数组
    if hasattr(context_emb, 'ndim') and context_emb.ndim > 1:
        context_emb = context_emb.flatten()
    
    # 比较prototype向量相似度
    prototype_A = sense_A['prototype']
    if prototype_A is not None:
        if hasattr(prototype_A, 'ndim') and prototype_A.ndim > 1:
            prototype_A = prototype_A.flatten()
        sim_A = float(cosine_similarity(prototype_A, context_emb))
    else:
        sim_A = 0.0
    
    prototype_B = sense_B['prototype']
    if prototype_B is not None:
        if hasattr(prototype_B, 'ndim') and prototype_B.ndim > 1:
            prototype_B = prototype_B.flatten()
        sim_B = float(cosine_similarity(prototype_B, context_emb))
    else:
        sim_B = 0.0
    
    # 做出裁决
    if sim_A > sim_B:
        winner = sense_A
        loser = sense_B
        reason = f"仅使用原型相似度，义项A的相似度({sim_A:.4f})高于义项B({sim_B:.4f})"
    elif sim_B > sim_A:
        winner = sense_B
        loser = sense_A
        reason = f"仅使用原型相似度，义项B的相似度({sim_B:.4f})高于义项A({sim_A:.4f})"
    else:
        winner = sense_A
        loser = sense_B
        reason = "原型相似度相同，选择第一个义项"
    
    return {
        "prediction": winner['wsid'],
        "exclude_other": True,
        "reason": reason,
        "detailed_reason": f"Prototype Only Baseline: 仅使用原型向量相似度进行裁决\n" + \
                          f"义项A相似度: {sim_A:.4f}\n" + \
                          f"义项B相似度: {sim_B:.4f}",
        "scores": {
            "sense_A": {
                "prototype_sim": sim_A,
                "schema_score": 0.0,
                "final_score": sim_A
            },
            "sense_B": {
                "prototype_sim": sim_B,
                "schema_score": 0.0,
                "final_score": sim_B
            }
        }
    }


def schema_only_baseline(context_text, sense_A, sense_B):
    """
    仅使用schema匹配度作为baseline
    
    Args:
        context_text (str): 当前上下文文本
        sense_A (dict): 第一个义项的证据
        sense_B (dict): 第二个义项的证据
        
    Returns:
        dict: 最终裁决结果
    """
    # 比较schema匹配度
    schema_score_A = float(evaluate_schema_match(sense_A['schema'], context_text))
    schema_score_B = float(evaluate_schema_match(sense_B['schema'], context_text))
    
    # 做出裁决
    if schema_score_A > schema_score_B:
        winner = sense_A
        loser = sense_B
        reason = f"仅使用schema匹配度，义项A的得分({schema_score_A:.4f})高于义项B({schema_score_B:.4f})"
    elif schema_score_B > schema_score_A:
        winner = sense_B
        loser = sense_A
        reason = f"仅使用schema匹配度，义项B的得分({schema_score_B:.4f})高于义项A({schema_score_A:.4f})"
    else:
        winner = sense_A
        loser = sense_B
        reason = "schema得分相同，选择第一个义项"
    
    return {
        "prediction": winner['wsid'],
        "exclude_other": True,
        "reason": reason,
        "detailed_reason": f"Schema Only Baseline: 仅使用schema匹配度进行裁决\n" + \
                          f"义项A schema得分: {schema_score_A:.4f}\n" + \
                          f"义项B schema得分: {schema_score_B:.4f}",
        "scores": {
            "sense_A": {
                "prototype_sim": 0.0,
                "schema_score": schema_score_A,
                "final_score": schema_score_A
            },
            "sense_B": {
                "prototype_sim": 0.0,
                "schema_score": schema_score_B,
                "final_score": schema_score_B
            }
        }
    }


def frequency_baseline(context_text, sense_A, sense_B):
    """
    使用支持句的频率作为baseline（需要从sense中获取支持句数量）
    
    Args:
        context_text (str): 当前上下文文本
        sense_A (dict): 第一个义项的证据
        sense_B (dict): 第二个义项的证据
        
    Returns:
        dict: 最终裁决结果
    """
    # 计算支持句数量（如果available_sents字段存在）
    # 注意：这个baseline假设sense字典中包含available_sents字段
    # 如果没有，就退化为随机选择
    freq_A = len(sense_A.get('available_sents', [])) if 'available_sents' in sense_A else 0
    freq_B = len(sense_B.get('available_sents', [])) if 'available_sents' in sense_B else 0
    
    # 如果没有频率信息，退化为随机选择
    if freq_A == 0 and freq_B == 0:
        return random_baseline(context_text, sense_A, sense_B)
    
    # 做出裁决
    if freq_A > freq_B:
        winner = sense_A
        loser = sense_B
        reason = f"使用支持句频率，义项A的支持句数量({freq_A})多于义项B({freq_B})"
    elif freq_B > freq_A:
        winner = sense_B
        loser = sense_A
        reason = f"使用支持句频率，义项B的支持句数量({freq_B})多于义项A({freq_A})"
    else:
        winner = sense_A if random.random() > 0.5 else sense_B
        loser = sense_B if winner == sense_A else sense_A
        reason = "支持句数量相同，随机选择"
    
    return {
        "prediction": winner['wsid'],
        "exclude_other": True,
        "reason": reason,
        "detailed_reason": f"Frequency Baseline: 使用支持句数量进行裁决\n" + \
                          f"义项A支持句数量: {freq_A}\n" + \
                          f"义项B支持句数量: {freq_B}",
        "scores": {
            "sense_A": {
                "prototype_sim": 0.0,
                "schema_score": 0.0,
                "final_score": freq_A
            },
            "sense_B": {
                "prototype_sim": 0.0,
                "schema_score": 0.0,
                "final_score": freq_B
            }
        }
    }


def llm_only_baseline(context_text, sense_A, sense_B):
    """
    仅使用LLM基于当前语境进行判断，不使用任何历史证据
    
    Args:
        context_text (str): 当前上下文文本
        sense_A (dict): 第一个义项的证据
        sense_B (dict): 第二个义项的证据
        
    Returns:
        dict: 最终裁决结果
    """
    import json
    from llm import call_llm
    
    # 构建提示词，只包含当前上下文和两个义项
    prompt = f"""
    你正在执行【古汉语词义消歧任务】。
    
    【目标句子】
    {context_text}
    
    【候选义项】
    [1] wsid={sense_A['wsid']}：{sense_A.get('newgloss', '无解释')}
    [2] wsid={sense_B['wsid']}：{sense_B.get('newgloss', '无解释')}
    
    请完成以下任务：
    1. 从上述义项中选出【最有可能的1个义项】；
    2. 仅基于当前语境进行判断，不考虑其他任何历史证据；
    3. 给出简要理由。
    
    【输出格式（严格 JSON）】
    {{"top_senses": [{{"wsid": "...", "reason": "..."}}]}}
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
    
    # 获取LLM选择的义项
    selected_wsid = str(result['top_senses'][0]['wsid'])
    reason = result['top_senses'][0]['reason']
    
    # 确定获胜义项
    winner = sense_A if str(sense_A['wsid']) == selected_wsid else sense_B
    loser = sense_B if winner == sense_A else sense_A
    
    return {
        "prediction": winner['wsid'],
        "exclude_other": True,
        "reason": f"LLM仅基于当前语境选择了{winner['wsid']}: {reason}",
        "detailed_reason": f"LLM Only Baseline: 仅使用LLM基于当前语境进行裁决\n" + \
                          f"LLM选择理由: {reason}",
        "scores": {
            "sense_A": {
                "prototype_sim": 0.0,
                "schema_score": 0.0,
                "final_score": 1.0 if winner == sense_A else 0.0
            },
            "sense_B": {
                "prototype_sim": 0.0,
                "schema_score": 0.0,
                "final_score": 1.0 if winner == sense_B else 0.0
            }
        }
    }


def pure_llm_sense_selection_baseline(context_text, all_senses):
    """
    纯LLM义项选择基线
    核心思想：直接把所有候选义项的定义一次性给LLM，让LLM从所有义项中选择最适合的
    
    Args:
        context_text (str): 当前上下文文本
        all_senses (list): 所有候选义项的列表
        
    Returns:
        dict: 最终裁决结果
    """
    import json
    from llm import call_llm
    
    # 构建提示词，包含当前上下文和所有候选义项
    sense_block = "\n".join(
        f"[{i+1}] wsid={s['wsid']}：{s.get('newgloss', '无解释')}"
        for i, s in enumerate(all_senses)
    )
    
    prompt = f"""
    你正在执行【古汉语词义消歧任务】。
    
    【目标句子】
    {context_text}
    
    【候选义项】
    {sense_block}
    
    请完成以下任务：
    1. 从上述义项中选出【最有可能的1个义项】；
    2. 仅基于当前语境和义项定义进行判断，不考虑其他任何历史证据；
    3. 给出详细理由，说明为什么选择这个义项而不是其他义项。
    
    【输出格式（严格 JSON）】
    {{"selected_sense": {{"wsid": "...", "reason": "..."}}}}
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
    try:
        result = json.loads(response)
        selected_wsid = str(result['selected_sense']['wsid'])
        reason = result['selected_sense']['reason']
    except Exception as e:
        # 解析失败，默认选择第一个义项
        selected_wsid = str(all_senses[0]['wsid'])
        reason = f"LLM返回格式错误，默认选择第一个义项: {str(e)}"
    
    # 确定获胜义项
    winner = None
    for sense in all_senses:
        if str(sense['wsid']) == selected_wsid:
            winner = sense
            break
    if not winner:
        winner = all_senses[0]
    
    # 构建分数字典
    scores = {}
    for sense in all_senses:
        scores[sense['wsid']] = {
            "final_score": 1.0 if str(sense['wsid']) == selected_wsid else 0.0
        }
    
    return {
        "prediction": winner['wsid'],
        "exclude_other": True,
        "reason": f"纯LLM选择了{winner['wsid']}: {reason}",
        "detailed_reason": f"Pure LLM Sense Selection Baseline: 仅使用LLM从所有候选义项中进行裁决\n" + 
                          f"LLM选择理由: {reason}",
        "scores": scores
    }


# 创建一个baseline方法字典，方便调用
BASELINE_METHODS = {
    "random": random_baseline,
    "first_sense": first_sense_baseline,
    "prototype_only": prototype_only_baseline,
    "schema_only": schema_only_baseline,
    "frequency": frequency_baseline,
    "llm_only": llm_only_baseline,
    "pure_llm": pure_llm_sense_selection_baseline
}


def get_baseline_method(method_name):
    """
    获取指定名称的baseline方法
    
    Args:
        method_name (str): baseline方法名称
        
    Returns:
        function: baseline方法函数
    """
    if method_name in BASELINE_METHODS:
        return BASELINE_METHODS[method_name]
    else:
        raise ValueError(f"未知的baseline方法: {method_name}。可用方法: {list(BASELINE_METHODS.keys())}")
