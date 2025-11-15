# OVIS Fine-tuning Implementation Summary

This document summarizes the implementation for fine-tuning LLaVA-NeXT-Video-7B on the OVIS dataset.

## Overview

The implementation provides a complete pipeline to fine-tune the LLaVA-NeXT-Video model on the OVIS (Occluded Video Instance Segmentation) dataset. The solution includes:

1. **Dataset conversion** from OVIS format to LLaVA format
2. **Video-aware training** that handles multiple frames per sample
3. **Fine-tuning scripts** with support for full fine-tuning and LoRA
4. **Evaluation tools** for assessing model performance

## Files Created

### 1. Dataset Conversion
- **`scripts/convert_ovis_to_llava.py`**
  - Converts OVIS JSON annotations to LLaVA training format
  - Handles video frame sampling
  - Creates instruction-response pairs for training

### 2. Training Infrastructure
- **`llava/train/train_ovis.py`**
  - Custom training script for video data
  - Extends base LLaVA training with video frame support
  - Handles multiple frames per sample
  - Supports both full fine-tuning and LoRA

### 3. Training Scripts
- **`scripts/finetune_ovis.sh`**
  - Shell script for easy fine-tuning
  - Configurable hyperparameters
  - Ready-to-use training command

### 4. Evaluation
- **`llava/eval/eval_ovis.py`**
  - Evaluation script for fine-tuned models
  - Processes validation videos
  - Generates predictions and saves results

### 5. Documentation
- **`docs/OVIS_FineTuning.md`**
  - Comprehensive fine-tuning guide
  - Detailed parameter explanations
  - Troubleshooting section

- **`OVIS_QUICKSTART.md`**
  - Quick start guide
  - 3-step process
  - Common issues and solutions

## Key Features

### Video Frame Handling
- Supports multiple frames per video sample
- Configurable number of frames (default: 8)
- Efficient frame sampling and loading
- Handles variable-length videos

### Training Options
- **Full Fine-tuning**: Updates all model parameters
- **LoRA Fine-tuning**: Memory-efficient parameter-efficient tuning
- **Multi-GPU Support**: DeepSpeed integration for distributed training

### Dataset Format
The converted dataset includes:
- Video frame paths
- Instruction prompts for instance segmentation
- Ground truth responses describing instances
- Support for occluded object detection

## Usage Workflow

1. **Prepare Data**
   ```bash
   python scripts/convert_ovis_to_llava.py \
       --annotation_path ./playground/data/ovis/annotations_train.json \
       --frames_dir ./playground/data/ovis/train \
       --output_path ./playground/data/ovis/ovis_llava_format.json
   ```

2. **Fine-tune Model**
   ```bash
   bash scripts/finetune_ovis.sh
   # Or use LoRA for memory efficiency
   ```

3. **Evaluate Model**
   ```bash
   python llava/eval/eval_ovis.py \
       --model_path ./checkpoints/llava-next-video-7b-ovis \
       --annotation_path ./playground/data/ovis/ovis_llava_format_val.json \
       --frames_dir ./playground/data/ovis/train \
       --output_path ./results/ovis_evaluation.json
   ```

## Technical Details

### Model Architecture
- Base Model: LLaVA-NeXT-Video-7B-hf
- Vision Tower: CLIP ViT-L/14 336px
- Projector: MLP2x with GELU activation
- Supports video frames through temporal aggregation

### Training Configuration
- Learning Rate: 2e-5
- Batch Size: 4 (adjustable based on GPU memory)
- Gradient Accumulation: 4 steps
- Epochs: 3
- Optimizer: AdamW
- Scheduler: Cosine with warmup

### Memory Optimization
- Gradient checkpointing enabled
- Mixed precision training (bf16)
- LoRA support for reduced memory footprint
- Lazy data loading

## Integration with Existing Codebase

The implementation integrates seamlessly with the existing LLaVA codebase:
- Uses existing model loading utilities
- Extends base training infrastructure
- Compatible with existing evaluation frameworks
- Follows LLaVA code conventions

## Customization Options

### Frame Sampling
- Adjust `--num_frames` to control temporal context
- Modify sampling strategy in dataset converter

### Training Hyperparameters
- Learning rate: Adjust based on convergence
- Batch size: Based on available GPU memory
- Epochs: Based on dataset size and convergence

### Model Architecture
- Vision tower: Can be changed via `--vision_tower`
- Projector type: Configurable via `--mm_projector_type`

## Future Enhancements

Potential improvements:
1. **Temporal Attention**: Add explicit temporal modeling
2. **Occlusion Detection**: Specialized prompts for occluded objects
3. **Multi-scale Training**: Different frame resolutions
4. **Data Augmentation**: Video-specific augmentations
5. **Metrics**: Integration with OVIS evaluation metrics

## Testing

To test the implementation:
1. Use a small subset of data (`--max_samples 100`)
2. Verify frame loading and processing
3. Check training loop runs without errors
4. Validate output format

## References

- **OVIS Dataset**: [https://songbai.site/ovis/](https://songbai.site/ovis/)
- **OVIS Paper**: [https://arxiv.org/pdf/2102.01558](https://arxiv.org/pdf/2102.01558)
- **LLaVA-NeXT-Video**: [https://huggingface.co/llava-hf/LLaVA-NeXT-Video-7B-hf](https://huggingface.co/llava-hf/LLaVA-NeXT-Video-7B-hf)
- **Teammate's Repository**: [https://github.com/usman-khan12/vision-model-ironsite-x-vandy-hackathon](https://github.com/usman-khan12/vision-model-ironsite-x-vandy-hackathon)

## Support

For issues or questions:
1. Check the troubleshooting section in `docs/OVIS_FineTuning.md`
2. Review common issues in `OVIS_QUICKSTART.md`
3. Verify data paths and formats
4. Check GPU memory and adjust batch size

## Citation

If you use this implementation, please cite:

```bibtex
@article{qi2022occluded,
  title={Occluded Video Instance Segmentation: A Benchmark},
  author={Jiyang Qi and Yan Gao and Yao Hu and Xinggang Wang and Xiaoyu Liu and Xiang Bai and Serge Belongie and Alan Yuille and Philip Torr and Song Bai},
  journal={International Journal of Computer Vision},
  year={2022},
}
```

