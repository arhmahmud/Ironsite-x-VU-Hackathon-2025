# Fine-tuning Guide for HP Envy Laptops

This guide is specifically tailored for HP Envy laptops and similar consumer hardware with limited GPU memory (typically 4-8GB VRAM).

## Quick Solution: Use Cloud Training (Recommended)

The easiest solution is to use **Google Colab** or **Kaggle** which provide free GPU access:

### Google Colab (Free T4 GPU - 16GB VRAM)

1. **Upload your code to Google Drive**
2. **Open Google Colab**: [https://colab.research.google.com/](https://colab.research.google.com/)
3. **Create a new notebook** and run:

```python
# Install dependencies
!pip install -e ".[train]" --quiet
!pip install bitsandbytes accelerate --quiet

# Mount Google Drive
from google.colab import drive
drive.mount('/content/drive')

# Navigate to your code
import os
os.chdir('/content/drive/MyDrive/LLaVA')

# Convert dataset (if not already done)
!python scripts/convert_ovis_to_llava.py \
    --annotation_path ./playground/data/ovis/annotations_train.json \
    --frames_dir ./playground/data/ovis/train \
    --output_path ./playground/data/ovis/ovis_llava_format.json \
    --num_frames 8

# Fine-tune with 4-bit quantization
!python -m llava.train.train_ovis \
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
    --output_dir ./checkpoints/llava-next-video-7b-ovis \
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
    --bits 4 \
    --double_quant True \
    --quant_type nf4 \
    --save_strategy steps \
    --save_steps 500 \
    --save_total_limit 3 \
    --logging_steps 1
```

**Advantages:**
- ✅ Free GPU (T4 with 16GB VRAM)
- ✅ Faster than local training
- ✅ No hardware limitations
- ✅ Can run overnight

**Limitations:**
- ⚠️ Session timeout after 90 minutes of inactivity
- ⚠️ Limited compute units per day
- ⚠️ Need to re-upload data if disconnected

## Option 2: Local Training with 4-bit Quantization

If you want to train locally on your HP Envy laptop:

### Step 1: Install Additional Dependencies

```bash
pip install bitsandbytes accelerate
```

### Step 2: Use the Low-Memory Script

```bash
bash scripts/finetune_ovis_low_memory.sh
```

This script is optimized for 4-8GB VRAM with:
- 4-bit quantization (`--bits 4`)
- LoRA fine-tuning (`--lora_enable True`)
- Batch size of 1 (`--per_device_train_batch_size 1`)
- Large gradient accumulation (`--gradient_accumulation_steps 16`)
- Reduced frames (`--num_frames 4`)
- Shorter context (`--model_max_length 1024`)

### Step 3: Monitor Memory Usage

While training, monitor GPU memory:

**Windows (PowerShell):**
```powershell
# If you have NVIDIA GPU
nvidia-smi

# Or use Python to check
python -c "import torch; print(f'GPU Available: {torch.cuda.is_available()}'); print(f'GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB' if torch.cuda.is_available() else 'No GPU')"
```

### Expected Performance

- **Training Speed**: ~2-4 hours per epoch (for 1000 samples)
- **Memory Usage**: ~6-8GB VRAM
- **CPU Usage**: High (data loading and preprocessing)

## Option 3: CPU Training (Very Slow)

If you don't have a compatible GPU or run out of VRAM:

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
    --output_dir ./checkpoints/llava-next-video-7b-ovis-cpu \
    --num_train_epochs 1 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 32 \
    --learning_rate 1e-5 \
    --weight_decay 0. \
    --warmup_ratio 0.03 \
    --lr_scheduler_type cosine \
    --model_max_length 512 \
    --gradient_checkpointing True \
    --dataloader_num_workers 1 \
    --lazy_preprocess True \
    --num_frames 2 \
    --lora_enable True \
    --lora_r 32 \
    --lora_alpha 64 \
    --lora_dropout 0.05 \
    --bits 8 \
    --no_cuda \
    --save_strategy steps \
    --save_steps 100 \
    --save_total_limit 1 \
    --logging_steps 10
```

**Warning**: CPU training is **10-50x slower**. Expect 24-48 hours per epoch.

## Troubleshooting

### "CUDA out of memory" Error

1. **Reduce batch size further:**
   ```bash
   --per_device_train_batch_size 1
   --gradient_accumulation_steps 32
   ```

2. **Reduce frames:**
   ```bash
   --num_frames 2
   ```

3. **Reduce context length:**
   ```bash
   --model_max_length 512
   ```

4. **Close other applications** using GPU memory

5. **Use 8-bit instead of 4-bit:**
   ```bash
   --bits 8
   ```

### "No CUDA devices found" Error

Your laptop might not have a compatible GPU. Options:
1. Use CPU training (add `--no_cuda`)
2. Use cloud training (Google Colab/Kaggle)
3. Check if you have integrated graphics that can be used

### Training is Too Slow

- **Use cloud training** (Google Colab is fastest)
- **Reduce dataset size** for testing (`--max_samples 100` in converter)
- **Train fewer epochs** (`--num_train_epochs 1`)

## Recommended Approach for HP Envy

**Best Option**: Use **Google Colab** for training
- Free GPU access
- Faster than local training
- No hardware limitations
- Can save checkpoints to Google Drive

**Alternative**: Local training with 4-bit quantization
- Use `scripts/finetune_ovis_low_memory.sh`
- Monitor memory usage
- Be patient (2-4 hours per epoch)

## Quick Command Reference

**Convert dataset:**
```bash
python scripts/convert_ovis_to_llava.py \
    --annotation_path ./playground/data/ovis/annotations_train.json \
    --frames_dir ./playground/data/ovis/train \
    --output_path ./playground/data/ovis/ovis_llava_format.json \
    --num_frames 4 \
    --max_samples 500  # Start with smaller dataset for testing
```

**Train locally (low memory):**
```bash
bash scripts/finetune_ovis_low_memory.sh
```

**Train on Google Colab:**
- Upload code to Google Drive
- Open Colab notebook
- Run the commands from the Colab section above

## Additional Resources

- **Full Low Memory Guide**: [docs/OVIS_LowMemory_Training.md](docs/OVIS_LowMemory_Training.md)
- **Quick Start Guide**: [OVIS_QUICKSTART.md](OVIS_QUICKSTART.md)
- **Google Colab**: [https://colab.research.google.com/](https://colab.research.google.com/)
- **Kaggle**: [https://www.kaggle.com/code](https://www.kaggle.com/code)

