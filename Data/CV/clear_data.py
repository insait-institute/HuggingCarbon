import json
import pandas as pd
import re



df = pd.read_csv("huggingface_all_models_SDK_5w.csv")
df["downloads_num"] = pd.to_numeric(df["downloads"], errors="coerce")
df_keep100 = df[df["downloads_num"] >= 100].drop(columns=["downloads_num"])
df_keep1000 = df[df["downloads_num"] >= 1000].drop(columns=["downloads_num"])
print("原始条数：", len(df))
print("100保留条数：", len(df_keep100))
print("1000保留条数：", len(df_keep1000))

def clear(df_keep, suf):
    quant_rx = re.compile(r"(\b\d+\s*bit\b|\bint\s*[3486]\b|\bawq\b|\bgptq\b|\bptq\b|\bnf4\b|\bfp8\b|\bfp4\b|\bbnb[-_ ]?\d+\s*bit\b|\bq\d+(?:[_-]\w+)?\b)", re.IGNORECASE)
    chat_instruct_rx = re.compile(r"(?:^|[-_])(chat|instruct)(?:$|[-_])", re.IGNORECASE)
    num_unit_tail = r"(?:\d+(?:[kKmMbB]|k\-?tok|m\-?tok|b\-?tok)?)"
    date_tail     = r"(?:\d{8}|\d{6,7}|\d{4})"
    version_tail  = r"(?:v\d+(?:\.\d+)*)"
    counter_tail  = r"(?:epoch\d+|step\d+|iter\d+|r\d+|rev\d+)"
    method_tail   = r"(?:rl|rlhf|sft|dpo|orpo|ppo)"
    method_plus_num_tail = rf"(?:{method_tail})(?:[-_]{num_unit_tail})?"
    ckpt_tail_rx = re.compile(
        rf"(?i)(?:[-_](?:{method_plus_num_tail}|{num_unit_tail}|{version_tail}|{date_tail}|{counter_tail}))(?:[-_].*)?$"
    )
    lora_sft_rx = re.compile(r"(?:^|[-_])(lora|sft)(?:$|[-_])", re.IGNORECASE)

    ban_keywords = ["unsloth", "GGUF", '4bit', '8bit',]
    ban_keywords += ['xiangxinai/Xiangxin-2XL-Chat-1048k-Chinese-Llama3-70B']
    ban_keywords += ['Qwen/Qwen2.5-Math-RM-72B']

    mask_quant = df_keep["modelId"].str.contains(quant_rx, na=False)
    mask_chat = df_keep["modelId"].str.contains(chat_instruct_rx, na=False)
    mask_ckpt = df_keep["modelId"].str.contains(ckpt_tail_rx, na=False)
    mask_lora = df_keep["modelId"].str.contains(lora_sft_rx, na=False)
    mask_key = df_keep["modelId"].str.contains("|".join(ban_keywords), case=False, na=False)

    mask_all = mask_quant | mask_chat | mask_ckpt | mask_lora | mask_key

    df_clean = df_keep[~mask_all].copy()
    print(f'{suf}: {len(df_clean)}')



clear(df_keep100, '100剔除后')
clear(df_keep1000, '1000剔除后')
