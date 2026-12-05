import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

MODEL_ID = "Qwen/Qwen2.5-Coder-3B-Instruct"
ADAPTER_DIR = "./robotics-lora"
SYSTEM_PROMPT = (
    "You are an embedded robotics and firmware debugging assistant. "
    "Diagnose hardware/register root causes, provide clean C++ fixes, and give actionable tuning steps."
)

UNSEEN_BUG = (
    "MCU: STM32F411. Hardware: Quadrature wheel encoder wired to 16-bit TIM3 in hardware "
    "encoder interface mode, sampled every 10 ms to compute wheel velocity. Symptom: Velocity "
    "readings are smooth for ~40 seconds of straight driving, then suddenly spike to a massive "
    "negative number for a single control tick, causing the PID controller to slam the brakes."
)


def ask(model, tokenizer, bug_report: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": bug_report},
    ]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=400,
            do_sample=False,  # greedy decoding for fair apples-to-apples comparison
            pad_token_id=tokenizer.eos_token_id,
        )
    new_tokens = out[0, inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


if __name__ == "__main__":
    tokenizer = AutoTokenizer.from_pretrained(ADAPTER_DIR)

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        device_map={"": 0},
        use_kernels=False,
        local_files_only=True,
    )

    # Attach your trained LoRA adapter onto the 4-bit base model
    model = PeftModel.from_pretrained(base_model, ADAPTER_DIR)
    model.eval()

    print("================ BASE MODEL (ADAPTER DISABLED) ================")
    with model.disable_adapter():
        print(ask(model, tokenizer, UNSEEN_BUG))

    print("\n================ FINE-TUNED MODEL (QLoRA ACTIVE) ================")
    print(ask(model, tokenizer, UNSEEN_BUG))