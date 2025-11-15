# Quick Start: Fine-tuning LLaVA-NeXT-Video on OVIS

This is a quick start guide for fine-tuning LLaVA-NeXT-Video-7B on the OVIS dataset for occluded video instance segmentation.

## Prerequisites

1. **Hardware Requirements:**
   - **Recommended**: GPU with 24GB VRAM (for full fine-tuning) or 16GB VRAM (for LoRA)
   - **Low-memory systems** (4-8GB VRAM): See [Low Memory Training Guide](docs/OVIS_LowMemory_Training.md)
   - **No GPU?**: Use cloud services (Google Colab, Kaggle) or CPU training (very slow)
   - Multiple GPUs recommended for faster training

2. **Software Setup:**
   ```bash
   # Install LLaVA dependencies
   pip install -e ".[train]"
   pip install flash-attn --no-build-isolation
   ```

3. **Download OVIS Dataset:**
   - Visit [OVIS website](https://songbai.site/ovis/) and download:
     - Training frames (JPG format, ~12.7GB)
     - Training annotations (JSON format)
   - Extract frames to: `./playground/data/ovis/train/`
   - Place annotations at: `./playground/data/ovis/annotations_train.json`

## Quick Start (3 Steps)

### Step 1: Convert OVIS Dataset

```bash
python scripts/convert_ovis_to_llava.py \
    --annotation_path ./playground/data/ovis/annotations_train.json \
    --frames_dir ./playground/data/ovis/train \
    --output_path ./playground/data/ovis/ovis_llava_format.json \
    --num_frames 8
```

This converts OVIS annotations to LLaVA training format.

### Step 2: Fine-tune the Model

**Option A: Full Fine-tuning (requires ~24GB VRAM)**
```bash
bash scripts/finetune_ovis.sh
```

**Option B: LoRA Fine-tuning with 4-bit Quantization (requires ~6-8GB VRAM)**

For HP Envy laptops and similar low-memory systems, use the optimized script:
```bash
bash scripts/finetune_ovis_low_memory.sh
```

Or use the standard LoRA approach (requires ~16GB VRAM):
```bash
python -m llava.train.train_ovis \
    --model_name_or_path llava-hf/LLaVA-NeXT-Video-7B-hf \
    --version v1 \
    --data_path ./playground/data/ovis/ovis_llava_format.json \
    --image_folder ./playground/data/ovis/train \
    --vision_tower openai/clip-vit-large-patch14-336 \
    --mm_vision_select_layer -2 \
    --mm_use_im_start_end False \
    --mm_use_im_patch_token False \
    --mm_projector_type mlp2x_gelu \
    --mm_patch_merge_type flat \
    --image_aspect_ratio pad \
    --group_by_modality_length True \
    --bf16 True \
    --output_dir ./checkpoints/llava-next-video-7b-ovis-lora \
    --num_train_epochs 3 \
    --per_device_train_batch_size 2 \
    --gradient_accumulation_steps 8 \
    --learning_rate 2e-5 \
    --weight_decay 0. \
    --warmup_ratio 0.03 \
    --lr_scheduler_type cosine \
    --model_max_length 2048 \
    --gradient_checkpointing True \
    --dataloader_num_workers 4 \
    --lazy_preprocess True \
    --num_frames 8 \
    --lora_enable True \
    --lora_r 128 \
    --lora_alpha 256 \
    --lora_dropout 0.05 \
    --save_strategy steps \
    --save_steps 500 \
    --save_total_limit 3 \
    --logging_steps 1
```

### Step 3: Evaluate the Model

```bash
python llava/eval/eval_ovis.py \
    --model_path ./checkpoints/llava-next-video-7b-ovis \
    --annotation_path ./playground/data/ovis/ovis_llava_format_val.json \
    --frames_dir ./playground/data/ovis/train \
    --output_path ./results/ovis_evaluation.json \
    --num_frames 8
```

## Directory Structure

After setup, your directory structure should look like:

```
.
├── playground/
│   └── data/
│       └── ovis/
│           ├── train/              # Video frames
│           │   ├── video_1/
│           │   │   ├── frame_000000.jpg
│           │   │   └── ...
│           │   └── ...
│           ├── annotations_train.json
│           └── ovis_llava_format.json
├── checkpoints/
│   └── llava-next-video-7b-ovis/   # Fine-tuned model
└── results/
    └── ovis_evaluation.json         # Evaluation results
```

## Common Issues and Solutions

### Out of Memory (OOM)

**For low-memory systems (HP Envy, etc.):**
1. **Use 4-bit quantization + LoRA** (see [Low Memory Guide](docs/OVIS_LowMemory_Training.md))
2. **Use cloud training** (Google Colab or Kaggle - free GPU access)
3. **Reduce parameters:**
   - Set `--per_device_train_batch_size 1`
   - Increase `--gradient_accumulation_steps` to 16-32
   - Reduce `--num_frames` to 2-4
   - Reduce `--model_max_length` to 512-1024
   - Use `--bits 4` for 4-bit quantization

**For systems with more memory:**
- Use LoRA fine-tuning or reduce batch size
- Set `--per_device_train_batch_size 1`
- Increase `--gradient_accumulation_steps` to maintain effective batch size
- Reduce `--num_frames` to 4 or 6

### Slow Training

**Solution:** 
- Use multiple GPUs with DeepSpeed
- Increase `--dataloader_num_workers` (e.g., to 8)
- Ensure data is on fast storage

### Frame Not Found Errors

**Solution:**
- Verify frame paths in converted JSON match actual file locations
- Check that `--image_folder` points to the correct directory
- Ensure frames are named correctly (e.g., `frame_000000.jpg`)

## Next Steps

1. **Experiment with hyperparameters:**
   - Adjust `--num_frames` for longer temporal context
   - Tune `--learning_rate` (try 1e-5 to 5e-5)
   - Modify `--num_train_epochs` based on convergence

2. **Evaluate on validation set:**
   - Convert validation annotations similarly
   - Run evaluation script
   - Compute metrics (mAP, IoU, etc.)

3. **Inference:**
   - Load fine-tuned model
   - Process new videos
   - Generate instance segmentation predictions

## Resources

- **Full Documentation:** See [docs/OVIS_FineTuning.md](docs/OVIS_FineTuning.md)
- **Low Memory Training:** See [docs/OVIS_LowMemory_Training.md](docs/OVIS_LowMemory_Training.md) for HP Envy and similar laptops
- **OVIS Dataset:** [https://songbai.site/ovis/](https://songbai.site/ovis/)
- **OVIS Paper:** [https://arxiv.org/pdf/2102.01558](https://arxiv.org/pdf/2102.01558)
- **LLaVA-NeXT-Video Model:** [https://huggingface.co/llava-hf/LLaVA-NeXT-Video-7B-hf](https://huggingface.co/llava-hf/LLaVA-NeXT-Video-7B-hf)
- **Cloud Training:** [Google Colab](https://colab.research.google.com/) | [Kaggle](https://www.kaggle.com/code)

## Citation

If you use this fine-tuning setup, please cite:

```bibtex
@article{qi2022occluded,
  title={Occluded Video Instance Segmentation: A Benchmark},
  author={Jiyang Qi and Yan Gao and Yao Hu and Xinggang Wang and Xiaoyu Liu and Xiang Bai and Serge Belongie and Alan Yuille and Philip Torr and Song Bai},
  journal={International Journal of Computer Vision},
  year={2022},
}
```

