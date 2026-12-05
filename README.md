# Self-Learning AI

A personal, hands-on journey through the basics of machine learning, deep learning, computer vision, sequence modeling, and transformers—from scratch with NumPy, scikit-learn, and PyTorch.

> **Status:** This covers the basics I've learned so far. Going forward, I'm hoping to learn more by building projects—and I may come back to this repo later to explore Vision-Language Models (VLMs).

---

## Weekly Progress

### Week 1 — Classical Machine Learning & Foundations
- **Linear & Softmax Regression from Scratch:** Implemented linear regression ([`linear_regression.py`](week_1/linear_regression.py)) and multi-class softmax regression with gradient descent ([`softmax_regression.py`](week_1/softmax_regression.py)) using NumPy.
- **Decision Trees:** Explored classification on the Iris dataset with Graphviz tree visualization ([`decision_tree.py`](week_1/decision_tree.py)) and regression trees ([`decision_tree_regression.py`](week_1/decision_tree_regression.py)).
- **End-to-End ML Pipeline:** Built a breast cancer classification pipeline with `StandardScaler`, `PCA`, `RandomizedSearchCV`, and evaluation via classification reports, confusion matrices, and ROC curves ([`breast_cancer_detection.ipynb`](week_1/build/breast_cancer_detection.ipynb)).

### Week 2 — PyTorch Fundamentals & Neural Networks
- **Autograd & Linear Regression:** Explored PyTorch's automatic differentiation ([`autograd_.ipynb`](week_2/autograd_.ipynb)) and implemented linear regression in PyTorch on the California Housing dataset ([`lin_reg_torch.ipynb`](week_2/lin_reg_torch.ipynb)).
- **Multi-Layer Perceptrons (MLPs):** Built and trained an MLP with `DataLoader` and `TensorDataset` for California Housing regression ([`mlp.ipynb`](week_2/mlp.ipynb)).
- **Image Classification:** Trained a neural network classifier on FashionMNIST using `torchvision` and `torchvision.transforms.v2` ([`image_classification.ipynb`](week_2/image_classification.ipynb)).

### Week 3 — Convolutional Neural Networks & Transfer Learning
- **CNNs from Scratch:** Built and trained a Convolutional Neural Network on FashionMNIST ([`cnn.ipynb`](week_3/cnn.ipynb)).
- **Transfer Learning:** Fine-tuned pretrained `torchvision` models on the Oxford-IIIT Pet dataset ([`trasnfer_learning.ipynb`](week_3/trasnfer_learning.ipynb)) and tested inference on custom pet images.

### Week 4 — Recurrent Neural Networks & Sequence Modeling
- **Character-Level Shakespeare Generation:** Built a character-level language model using RNNs in PyTorch trained on Shakespeare's works ([`rnn_shakespeare.ipynb`](week_4/rnn_shakespeare.ipynb)), including text downloading, vocabulary encoding/decoding, dataset windowing, and text generation.

### Week 5 — Attention, Transformers & MiniGPT
- **Attention & Transformer Architecture:** Implemented `TransformerEmbedding`, `SingleHeadAttention`, `MultiHeadAttention`, and `TransformerBlock` from scratch and tested them on Shakespeare ([`attention_and_transformer.ipynb`](week_5/attention_and_transformer.ipynb)).
- **Data Pipeline for TinyStories:** Wrote a tokenization and memory-mapped binary dataset pipeline (`MemmapDataset`) using the GPT-2 tokenizer (`openai-community/gpt2`) and `roneneldan/TinyStories` ([`prepare_data.py`](week_5/prepare_data.py)).
- **MiniGPT Training:** Assembled a ~30M-parameter decoder-only transformer (`MiniGPT`) with weight tying, `bfloat16` mixed precision, cosine LR warmup/decay, and gradient accumulation to train and generate stories on TinyStories ([`mini_gpt.ipynb`](week_5/mini_gpt.ipynb)).

### Week 6 — Parameter-Efficient Fine-Tuning (LoRA & QLoRA)
- **LoRA from Scratch & QLoRA:** Studied LoRA and QLoRA for memory-efficient fine-tuning, and implemented `LoRALinear` (including `merge`/`unmerge` weight folding), `inject_lora`, and `print_trainable_parameters` in PyTorch ([`lora.ipynb`](week_6/lora.ipynb)).

### Week 7 — QLoRA Fine-Tuning on Custom Domain Data
- **Custom Robotics Debugging Dataset:** Built an instruction/output dataset of embedded robotics and firmware debugging cases ([`build_dataset.py`](week_7/build_dataset.py), [`robotics_debug.jsonl`](week_7/robotics_debug.jsonl)).
- **QLoRA Fine-Tuning (`Qwen2.5-Coder-3B-Instruct`):** Loaded `Qwen/Qwen2.5-Coder-3B-Instruct` in 4-bit NF4 quantization with `bitsandbytes`, attached `peft` LoRA adapters across attention and MLP projections, and trained with chat-template tokenization and prompt-token loss masking ([`model.py`](week_7/model.py)).
- **Adapter Evaluation:** Compared base model vs. fine-tuned `robotics-lora` adapter responses on an unseen STM32 quadrature encoder bug report ([`test.py`](week_7/test.py)).

---

## Setup

1. Create and activate a virtual environment, then install dependencies:
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. *(Optional, for Week 5 TinyStories)* Download and tokenize the dataset:
   ```bash
   cd week_5
   python prepare_data.py
   ```

> **Note:** Datasets (`datasets/`, `dataset/`, `data/`, `*.bin`) and model checkpoints (`*.pt`, `*.pth`) are excluded via `.gitignore`.