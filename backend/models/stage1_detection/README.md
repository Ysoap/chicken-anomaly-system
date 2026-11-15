# Stage 1 Final Model: Bird Detection & Tracking (RT-DETRv2)

Place the final trained RT-DETR weights in this directory.

## Expected Filename
`stage1_rtdetr_final.pth`

## Specifications
- **Architecture**: RT-DETRv2-S (PResNet-18) or RT-DETRv2-L (PResNet-50)
- **Input Size**: $640 \times 640$ pixels
- **Classes**: 1 (`chicken`)
- **Format**: PyTorch checkpoint state dict containing EMA weights (`ema['module']` or `model`)

## Fallback
If this file is not found, the pipeline automatically looks for the intermediate training checkpoint at:
`backend/stage1_detection/models/best.pth`
