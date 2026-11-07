#!/usr/bin/env python3
"""
chat.py - LLM-MedLM1 local terminal inference chat.

Copyright (c) 2026 Shounak Shelke. All rights reserved.
Developed with ❤️ by Shounak Shelke.
"""
import argparse
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

def main():
    parser=argparse.ArgumentParser(description="LLM-MedLM1 local terminal chat")
    parser.add_argument("--model",default="./models/LLM-MedLM1-HF")
    parser.add_argument("--max-new-tokens",type=int,default=256)
    args=parser.parse_args()

    tokenizer=AutoTokenizer.from_pretrained(args.model)
    model=AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype="auto", device_map="auto"
    )
    print("LLM-MedLM1 terminal chat. Type /exit to quit.")
    history=[]
    while True:
        user=input("\nYou: ").strip()
        if user.lower() in {"/exit","/quit"}: break
        messages=history+[{"role":"user","content":user}]
        prompt=tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs=tokenizer(prompt,return_tensors="pt").to(model.device)
        with torch.no_grad():
            out=model.generate(**inputs,max_new_tokens=args.max_new_tokens,
                               do_sample=False,pad_token_id=tokenizer.eos_token_id)
        new=out[0][inputs["input_ids"].shape[1]:]
        answer=tokenizer.decode(new,skip_special_tokens=True)
        print("\nLLM-MedLM1:",answer)
        history=messages+[{"role":"assistant","content":answer}]

if __name__=="__main__":
    main()
