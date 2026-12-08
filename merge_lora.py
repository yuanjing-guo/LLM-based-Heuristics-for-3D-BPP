"""Merge a local Qwen adapter into its full-precision base weights on CPU."""
import argparse
import os


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default=os.environ.get("LORA_BASE_MODEL", "models/Qwen2.5-7B-Instruct"))
    parser.add_argument("--adapter", default="lora_out/adapter_v1")
    parser.add_argument("--output", default="models/Qwen2.5-7B-Instruct-lora-merged")
    args = parser.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base = AutoModelForCausalLM.from_pretrained(
        args.base, local_files_only=True, torch_dtype=torch.float16,
        device_map={"": "cpu"}, low_cpu_mem_usage=True)
    model = PeftModel.from_pretrained(base, args.adapter, local_files_only=True)
    model.merge_and_unload(safe_merge=True).save_pretrained(args.output, safe_serialization=True)
    AutoTokenizer.from_pretrained(args.adapter, local_files_only=True).save_pretrained(args.output)


if __name__ == "__main__":
    main()
