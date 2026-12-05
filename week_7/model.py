import torch
from transformers import AutoModelForCausalLM, BitsAndBytesConfig,AutoTokenizer
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
import json
from torch.utils.data import Dataset,DataLoader
from torch.nn.utils.rnn import pad_sequence


MODEL_ID = "Qwen/Qwen2.5-Coder-3B-Instruct"
SYSTEM_PROMPT = (
    "You are an embedded robotics and firmware debugging assistant. "
    "Diagnose hardware/register root causes, provide clean C++ fixes, and give actionable tuning steps."
)


def create_model():
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        device_map={"": 0},
        use_kernels=False
    )

    model = prepare_model_for_kbit_training(model)
    model.config.use_cache=False

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)

    model.print_trainable_parameters()
    print(f"VRAM used: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")

    return model

class RoboticsDebugDataset(Dataset):
    def __init__(self, jsonl_path: str, tokenizer, max_len: int = 1024):
        self.samples = []
        with open(jsonl_path, encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                self.samples.append(self._tokenize_and_mask(row["instruction"], row["output"], tokenizer, max_len))

    def _tokenize_and_mask(self, instruction: str, output: str, tokenizer, max_len: int):
        prefix = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": instruction}]
        full = prefix + [{"role": "assistant", "content": output}]

        prompt_ids = tokenizer.apply_chat_template(prefix, tokenize=True, add_generation_prompt=True)["input_ids"]

        full_ids = tokenizer.apply_chat_template(full, tokenize=True, add_generation_prompt=False)["input_ids"][:max_len]

        if len(full_ids) >= 2 and full_ids[-2] == tokenizer.eos_token_id:
            full_ids = full_ids[:-1]

        input_ids = torch.tensor(full_ids, dtype=torch.long)
        labels = input_ids.clone()
        labels[:len(prompt_ids)] = -100
        return {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids), "labels": labels}

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def make_collate_fn(pad_token_id: int):
    def collate_fn(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        return {
            "input_ids": pad_sequence(
                [s["input_ids"] for s in batch], batch_first=True, padding_value=pad_token_id
            ),
            "attention_mask": pad_sequence(
                [s["attention_mask"] for s in batch], batch_first=True, padding_value=0
            ),
            "labels": pad_sequence(
                [s["labels"] for s in batch], batch_first=True, padding_value=-100
            ),
        }
    return collate_fn

def train():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    dataset = RoboticsDebugDataset("robotics_debug.jsonl", tokenizer)
    loader = DataLoader(dataset, batch_size=1, shuffle=True, collate_fn=make_collate_fn(tokenizer.pad_token_id))

    model=create_model()
    trainable_params=[p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params,lr=2e-4,weight_decay=0.01)

    grad_accum_steps = 4
    num_epochs =4  
    model.train()

    for epoch in range(num_epochs):
        optimizer.zero_grad()
        total_loss = 0.0

        for step, batch in enumerate(loader):
            batch = {k: v.to("cuda") for k, v in batch.items()}

            # TODO 3: Inside torch.amp.autocast("cuda", dtype=torch.bfloat16):
            # - Forward pass: outputs = model(**batch)
            # - Scale loss by grad_accum_steps and call .backward()
            # - Every `grad_accum_steps` (or on the final step of the epoch):
            #   clip grad norm to 1.0, call optimizer.step(), and optimizer.zero_grad()

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                outputs=model(**batch)
                loss=outputs.loss/grad_accum_steps

            loss.backward()
            total_loss += outputs.loss.item()

            if (step + 1) % grad_accum_steps == 0 or (step + 1) == len(loader):
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad()
        print(f"Epoch {epoch + 1:02d}/{num_epochs:02d} | Avg Loss: {total_loss / len(loader):.4f}")

    model.save_pretrained("./robotics-lora")
    tokenizer.save_pretrained("./robotics-lora")
    print("Saved fine-tuned adapter to ./robotics-lora")


if __name__ == "__main__":
    train()