# run_test.py
# 完整测试流程：Top-2 假设 → 历史证据 → prototype + schema → 排除式裁决

import json
from collections import defaultdict

from embedding_utils import get_embedding, cosine_similarity
from retrieval import retrieve_supporting_sentences
from prototype import build_prototype
from schema import build_usage_schema
from decision import decide_sense
from baselines import llm_direct_baseline
from llm import call_llm   # 你自己的 LLM 接口


# ======================
# 数据加载
# ======================

def load_contexts(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)["RECORDS"]


def load_senses(path):
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)["RECORDS"]

    senses_by_word = defaultdict(list)
    for s in raw:
        senses_by_word[s["word"]].append(s)

    return senses_by_word


# ======================
# Step 1：LLM 生成 Top-2 假设
# ======================

TOPK_PROMPT = """
你正在执行【古汉语词义消歧任务】。

【目标句子】
{context}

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

def llm_generate_topk_senses(context_text, candidate_senses, k=2):
    sense_block = "\n".join(
        f"[{i+1}] wsid={s['wsid']}：{s['newgloss']}"
        for i, s in enumerate(candidate_senses)
    )

    prompt = TOPK_PROMPT.format(
        context=context_text,
        sense_block=sense_block,
        k=k
    )

    response = call_llm(prompt)
    result = json.loads(response)

    wsids = {str(item["wsid"]) for item in result["top_senses"]}
    return [s for s in candidate_senses if str(s["wsid"]) in wsids]


# ======================
# 主流程
# ======================

def main():
    contexts = load_contexts("data/testcontext.json")
    senses_by_word = load_senses("data/testsense.json")

    correct = 0
    total = 0

    print(f"Loaded {len(contexts)} contexts")

    for ctx in contexts:
        total += 1

        text = ctx["txt"]
        gold_wsid = str(ctx["wsid"])
        target_word = ctx.get("target_word")

        if target_word is None:
            raise ValueError("context 中必须包含 target_word 字段")

        candidate_senses = senses_by_word[target_word]

        print("\n" + "=" * 90)
        print(f"[Context {total}] 目标字：{target_word}")
        print("文本：", text)
        print("Gold wsid:", gold_wsid)

        # ---------- Baseline ----------
        baseline_pred = llm_direct_baseline(text, candidate_senses)
        print("Baseline prediction:", baseline_pred)

        # ---------- Step 1：Top-2 假设 ----------
        top2_senses = llm_generate_topk_senses(text, candidate_senses, k=2)

        print("\nTop-2 初步假设：")
        for s in top2_senses:
            print(f"  wsid={s['wsid']} | gloss={s['newgloss']}")

        context_emb = get_embedding(text)
        sense_evidence = []

        # ---------- Step 2：历史证据构建 ----------
        for sense in top2_senses:
            print(f"\n--- 处理义项 wsid={sense['wsid']} ---")

            support_sents = retrieve_supporting_sentences(
                sense_gloss=sense["newgloss"],
                target_word=target_word,
                historical_corpus="data/historical_corpus.json",
                top_k=10,
                threshold=0.6
            )

            print(f"检索到 {len(support_sents)} 条支持句")

            if not support_sents:
                sense_evidence.append({
                    "wsid": sense["wsid"],
                    "prototype": None,
                    "schema": None,
                    "sim": 0.0
                })
                continue

            sent_texts = [s["sentence"] for s in support_sents]
            sent_embs = [get_embedding(s) for s in sent_texts]

            prototype = build_prototype(sent_embs)
            sim = cosine_similarity(context_emb, prototype)
            schema = build_usage_schema(sent_texts)

            print("相似度:", round(sim, 4))
            print("Usage Schema:", schema)

            sense_evidence.append({
                "wsid": sense["wsid"],
                "prototype": prototype,
                "schema": schema,
                "sim": sim
            })

        # ---------- Step 3：排除式裁决 ----------
        final = decide_sense(
            context_text=text,
            sense_A=sense_evidence[0],
            sense_B=sense_evidence[1]
        )

        pred_wsid = str(final["prediction"])
        print("\n>>> 最终裁决：")
        print(final)

        if pred_wsid == gold_wsid:
            correct += 1
            print("✅ 正确")
        else:
            print("❌ 错误")

    print("\n" + "=" * 90)
    print(f"Accuracy: {correct}/{total} = {correct / total:.3f}")


if __name__ == "__main__":
    main()
