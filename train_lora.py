"""Train an optional 4-bit Qwen adapter on local instruction/input/output JSONL."""
import argparse
import os


def encode_example(tokenizer, row, max_length=2048):
    user = row["instruction"] + "\n" + row["input"]
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": user}], tokenize=True, add_generation_prompt=True)
    target = tokenizer.encode(row["output"], add_special_tokens=False) + [tokenizer.eos_token_id]
    if len(prompt) + len(target) > max_length:
        raise ValueError("Training sample exceeds max_length. Avoid partial Python targets.")
    return {"input_ids": prompt + target, "labels": [-100] * len(prompt) + target}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default=os.environ.get("LORA_BASE_MODEL", "models/Qwen2.5-7B-Instruct"))
    parser.add_argument("--data", default="data/lora_sft/train.jsonl")
    parser.add_argument("--output", default="lora_out/adapter_v1")
    parser.add_argument("--epochs", type=int, default=1)
    args = parser.parse_args()

    import torch
    from datasets import load_dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                              DataCollatorForSeq2Seq, Trainer, TrainingArguments, set_seed)

    if not torch.cuda.is_available():
        parser.error("4-bit training requires CUDA and requirements-lora.txt")
    set_seed(42)
    data = load_dataset("json", data_files=args.data, split="train")
    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    samples = data.map(lambda row: encode_example(tokenizer, row), remove_columns=data.column_names)
    model = AutoModelForCausalLM.from_pretrained(
        args.base, local_files_only=True, device_map={"": torch.cuda.current_device()},
        torch_dtype=torch.float16, quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4"))
    model.config.use_cache = False
    model = get_peft_model(prepare_model_for_kbit_training(model), LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "v_proj"]))
    training = TrainingArguments(
        output_dir=args.output, per_device_train_batch_size=1, gradient_accumulation_steps=min(4, len(data)),
        learning_rate=2e-4, num_train_epochs=args.epochs, logging_steps=1, save_strategy="epoch",
        save_total_limit=2, fp16=True, report_to=[])
    trainer = Trainer(model=model, args=training, train_dataset=samples,
                      data_collator=DataCollatorForSeq2Seq(tokenizer, label_pad_token_id=-100))
    trainer.train()
    model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)


if __name__ == "__main__":
    main()
