# 简化版纯RAG测试脚本
# 添加错误处理和详细日志

import json
import os
import pickle
import traceback
from collections import defaultdict

print("=== 开始测试纯RAG系统 ===")

# 测试导入
print("\n1. 测试导入模块...")
try:
    from embedding_utils import get_embedding, cosine_similarity
    print("✅ 成功导入embedding_utils")
except Exception as e:
    print(f"❌ 导入embedding_utils失败: {e}")
    print(traceback.format_exc())
    exit(1)

try:
    from retrieval import load_corpus_from_folder
    print("✅ 成功导入retrieval")
except Exception as e:
    print(f"❌ 导入retrieval失败: {e}")
    print(traceback.format_exc())
    exit(1)

# 测试加载缓存
print("\n2. 测试加载embedding缓存...")
try:
    cache_file = "guwen_embedding_cache.pkl"
    if os.path.exists(cache_file):
        with open(cache_file, 'rb') as f:
            embedding_cache = pickle.load(f)
        print(f"✅ 成功加载缓存，包含 {len(embedding_cache)} 个词的预计算embedding")
    else:
        print(f"❌ 缓存文件 {cache_file} 不存在")
        exit(1)
except Exception as e:
    print(f"❌ 加载缓存失败: {e}")
    print(traceback.format_exc())
    exit(1)

# 测试加载数据
print("\n3. 测试加载数据...")
try:
    # 加载语境数据
    with open("data/testcontext.json", "r", encoding="utf-8") as f:
        contexts = json.load(f)["RECORDS"]
    print(f"✅ 成功加载语境数据，共 {len(contexts)} 个语境")
    
    # 加载词义数据
    with open("data/testsense.json", "r", encoding="utf-8") as f:
        senses = json.load(f)["RECORDS"]
    print(f"✅ 成功加载词义数据，共 {len(senses)} 个义项")
    
    # 构建wsid到sense的映射
    wsid_to_sense = {}
    for sense in senses:
        wsid = str(sense["wsid"])
        wsid_to_sense[wsid] = sense
    print(f"✅ 成功构建wsid到sense的映射")
except Exception as e:
    print(f"❌ 加载数据失败: {e}")
    print(traceback.format_exc())
    exit(1)

# 测试加载语料库
print("\n4. 测试加载语料库...")
try:
    corpus = load_corpus_from_folder("retrieval_corpus")
    print(f"✅ 成功加载语料库，共 {len(corpus)} 个句子")
except Exception as e:
    print(f"❌ 加载语料库失败: {e}")
    print(traceback.format_exc())
    exit(1)

# 测试处理单个语境
print("\n5. 测试处理单个语境...")
try:
    if contexts:
        context = contexts[0]
        print(f"语境: {context['txt']}")
        print(f"Gold wsid: {context['wsid']}")
        
        # 提取目标词
        wsid = str(context["wsid"])
        sense = wsid_to_sense.get(wsid)
        if sense:
            target_word = sense.get("word", "未知")
            print(f"目标词: {target_word}")
            
            # 测试缓存中是否有该词的embedding
            if target_word in embedding_cache:
                word_cache = embedding_cache[target_word]
                if "filtered_sentences" in word_cache and "embeddings" in word_cache:
                    print(f"✅ 缓存中包含该词的embedding，共 {len(word_cache['filtered_sentences'])} 个句子")
                else:
                    print("❌ 缓存中该词的embedding格式不正确")
            else:
                print("❌ 缓存中不包含该词的embedding")
        else:
            print("❌ 找不到对应的sense")
    else:
        print("❌ 没有语境数据")
except Exception as e:
    print(f"❌ 处理语境失败: {e}")
    print(traceback.format_exc())
    exit(1)

print("\n=== 测试完成 ===")
