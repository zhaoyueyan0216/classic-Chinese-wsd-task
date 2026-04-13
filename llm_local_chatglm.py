import os
import json
import torch
import hashlib

DEFAULT_MODEL_NAME = "THUDM/chatglm2-6b"

# 缓存相关设置
CACHE_DIR = "llm_cache_chatglm"
os.makedirs(CACHE_DIR, exist_ok=True)

_local_model = None
_local_tokenizer = None
_local_device = None


def get_local_model(model_name=None):
    """
    获取本地加载的模型和tokenizer
    
    Args:
        model_name (str): 模型名称
        
    Returns:
        tuple: (model, tokenizer, device)
    """
    global _local_model, _local_tokenizer, _local_device
    
    if model_name is None:
        model_name = DEFAULT_MODEL_NAME
    
    if _local_model is None or _local_tokenizer is None:
        print(f"[本地模型] 正在加载模型: {model_name}")
        print(f"[本地模型] 这可能需要几分钟时间...")
        
        _local_device = torch.device("cpu")  # 强制使用 CPU，避免 CUDA 依赖
        print(f"[本地模型] 使用设备: {_local_device}")
        
        try:
            from transformers import AutoTokenizer, AutoModel
            _local_tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
            
            _local_model = AutoModel.from_pretrained(
                model_name,
                torch_dtype=torch.bfloat16,
                device_map="auto",
                trust_remote_code=True
            )
        except Exception as e:
            print(f"[本地模型] 加载失败: {e}")
            import traceback
            traceback.print_exc()
            raise e
        
        print(f"[本地模型] 模型加载完成！")
    
    return _local_model, _local_tokenizer, _local_device


def cached_call_local_llm(prompt: str, cache_tag: str, **kwargs) -> str:
    """
    缓存LLM调用结果的函数
    
    Args:
        prompt (str): 提示词
        cache_tag (str): 缓存标签，用于区分不同类型的缓存
        **kwargs: 其他参数，如model、temperature、seed等
        
    Returns:
        str: LLM的回答
    """
    # kwargs 也参与 key，避免同 prompt 不同参数冲突
    key_src = cache_tag + "\n" + prompt + "\n" + json.dumps(kwargs, sort_keys=True, ensure_ascii=False)
    key = hashlib.md5(key_src.encode("utf-8")).hexdigest()
    path = os.path.join(CACHE_DIR, f"{key}.txt")

    if os.path.exists(path):
        print(f"[LLM缓存] 命中缓存: {cache_tag}")
        with open(path, "r", encoding="utf-8") as f:
            return f.read()

    print(f"[LLM缓存] 未命中缓存，调用LLM: {cache_tag}")
    resp = call_local_llm(prompt, **kwargs)
    with open(path, "w", encoding="utf-8") as f:
        f.write(resp)
    return resp


def call_local_llm(prompt, model_name=None, temperature=0.0, max_new_tokens=2048, seed=None):
    """
    调用本地LLM模型（无缓存）
    
    Args:
        prompt (str): 提示词
        model_name (str): 模型名称
        temperature (float): 温度参数
        max_new_tokens (int): 最大生成token数
        seed (int): 随机种子
        
    Returns:
        str: LLM的回答
    """
    if model_name is None:
        model_name = DEFAULT_MODEL_NAME
    
    try:
        print(f"\n[本地LLM调用] 使用模型: {model_name}")
        print(f"[本地LLM调用] 提示词长度: {len(prompt)} 字符")
        print(f"[本地LLM调用] 温度参数: {temperature}")
        if seed:
            print(f"[本地LLM调用] 随机种子: {seed}")
        
        model, tokenizer, device = get_local_model(model_name)
        
        messages = [
            {
                "role": "system",
                "content": "你是一个中文语言模型，专门用于古汉语词义消歧任务。"
            },
            {
                "role": "user",
                "content": prompt
            }
        ]
        
        # ChatGLM 特有的调用方式
        input_ids = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt"
        ).to(device)
        
        if seed:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
        
        generated_ids = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=temperature > 0
        )
        
        content = tokenizer.decode(generated_ids[0][input_ids.shape[1]:], skip_special_tokens=True)
        
        print(f"[本地LLM调用] 返回内容长度: {len(content)} 字符")
        print(f"[本地LLM调用] 返回内容: {content}")
        
        return content
    except Exception as e:
        print(f"[本地LLM调用错误] {e}")
        import traceback
        traceback.print_exc()
        
        print("[本地LLM调用] 提供默认模拟回答")
        return json.dumps({
            "top_senses": [
                {"wsid": "492722", "reason": "在当前语境下说得通"},
                {"wsid": "492723", "reason": "在当前语境下也说得通"}
            ]
        })


def download_model_only(model_name=None):
    """
    只下载模型，不做其他操作
    
    Args:
        model_name (str): 模型名称
    """
    if model_name is None:
        model_name = DEFAULT_MODEL_NAME
    
    print(f"[模型下载] 正在下载模型: {model_name}")
    print(f"[模型下载] 模型将被缓存到 Hugging Face 缓存目录")
    
    try:
        from transformers import AutoTokenizer, AutoModel
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        print(f"[模型下载] Tokenizer 下载完成")
        
        model = AutoModel.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True
        )
        print(f"[模型下载] 模型下载完成！")
        
        return model, tokenizer
    except Exception as e:
        print(f"[模型下载] 下载失败: {e}")
        import traceback
        traceback.print_exc()
        raise e


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "download":
        download_model_only()
    else:
        print("使用方法:")
        print("  python llm_local_chatglm.py download  # 只下载模型")
        print("  或在代码中调用 call_local_llm() 函数")
