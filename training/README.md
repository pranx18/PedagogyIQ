# Local Qwen LoRA training for PedagogyIQ

This folder contains a small starter dataset for the ten lesson methods and a local supervised fine-tuning workflow. It uses LoRA on `Qwen/Qwen2.5-0.5B-Instruct`; no hosted LLM API is used.

## Dataset limitation

`style_sft.jsonl` has 23 starter examples. `build_style_sft_v2.py` adds 30 reviewed examples (three per method) and writes a 53-example experimental file, `style_sft_v2.jsonl`, without replacing the original. This is still a small dataset and is not enough to establish reliable style behavior. Add more varied, source-grounded examples and review every answer before relying on the adapter. The model can still invent unsupported claims; LoRA does not replace RAG.

## Install

Use Python 3.10 through 3.12. Local CPU training is supported, but is slow and requires at least 5.5 GiB of currently available system RAM for this 0.5B model. A CUDA GPU speeds training considerably. Install standard LoRA dependencies:

```powershell
cd training
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

QLoRA is optional and needs a supported CUDA setup plus `requirements-qlora.txt`.

## Base model and train

The script pins the Instruct base to Hugging Face commit `2b01de6d1108f9b2b5e46a726aa678a359b6c03b`. The checkpoint lives at `training/models/qwen2.5-0.5b-instruct`; Ollama's quantized `qwen2.5:0.5b-instruct` is for app inference. They are the same model family, but training uses the full precision HF weights.

```powershell
ollama pull qwen2.5:0.5b-instruct
.\.venv\Scripts\hf.exe download Qwen/Qwen2.5-0.5B-Instruct --revision 2b01de6d1108f9b2b5e46a726aa678a359b6c03b --local-dir .\models\qwen2.5-0.5b-instruct
.\.venv\Scripts\python.exe train_lora.py --allow-cpu
```

The model is pinned and stored locally, so training does not need a model download after preparation. The training script requires explicit `--allow-cpu` if CUDA is unavailable. It uses 384 token sequences by default to limit CPU memory use. The run manifest records the base revision, dataset hash, hyperparameters, and runtime details.

To reproduce the expanded v2 run while preserving the first adapter:

```powershell
.\.venv\Scripts\python.exe build_style_sft_v2.py
.\.venv\Scripts\python.exe train_lora.py --allow-cpu --data .\style_sft_v2.jsonl --output .\output\qwen2.5-0.5b-style-lora-v2 --max-length 384
.\.venv\Scripts\python.exe merge_lora.py --adapter .\output\qwen2.5-0.5b-style-lora-v2 --output .\output\qwen2.5-0.5b-style-merged-v2
ollama create pedagogyiq-qwen25-0.5b-style-v2 -f .\Modelfile.v2
```

`evaluation/style_heldout.jsonl` contains ten topics not used in the training file. Run the base, v1, and v2 models through the same backend prompt builder and save their generations with:

```powershell
.\.venv\Scripts\python.exe evaluate_styles.py
```

Review `evaluation/results_v2.jsonl` manually for topic accuracy, source support and citations, and each method's required structure before switching the app model. Training loss alone is not a quality check.

## Merge and import to Ollama

After training, merge the adapter into its exact base checkpoint:

```powershell
.\.venv\Scripts\python.exe merge_lora.py
```

Create a `Modelfile` containing the absolute path to `training/output/qwen2.5-0.5b-style-merged`:

```text
FROM C:/absolute/path/to/qwen2.5-0.5b-style-merged
PARAMETER temperature 0.3
```

Import and try the merged model:

```powershell
ollama create pedagogyiq-qwen25-0.5b-style -f .\Modelfile
ollama run pedagogyiq-qwen25-0.5b-style
```

Only after checking lessons across all methods should you set `OLLAMA_MODEL` in `backend/lesson_generation.py` and the model default in `backend/llm_service.py` to `pedagogyiq-qwen25-0.5b-style`.

## Quality and repeatability

The script masks prompt tokens so loss is applied only to assistant responses. Evaluate on held-out topics and source material for every method before relying on the adapter. The current dataset is small and likely to overfit.
