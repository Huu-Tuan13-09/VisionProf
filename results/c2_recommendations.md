# Bảng Khuyến Nghị Vận Hành C2 (VisionProf TN8)

| Device | Model | BS | Baseline | Recommended | P50 (ms) | Speedup | Break-even Calls | Best Green | FPS/Watt |
| :--- | :--- | ---: | :--- | :--- | ---: | ---: | ---: | :--- | ---: |
| colab_t4 | bert_base | 1 | fp16_cuda_graph | fp16_cuda_graph | 5.0626 | 1.0x | không hòa vốn | fp16_cuda_graph | 5.384604107721403 |
| colab_t4 | resnet50 | 1 | fp32_eager | fp16_cuda_graph+channels_last | 3.013 | 2.203x | 5 | fp16_cuda_graph+channels_last | 7.7904602273397945 |
| colab_t4 | yolov8n | 1 | fp32_eager | fp16_cuda_graph+channels_last | 3.9785 | 1.983x | 4 | fp16_cuda_graph+channels_last | 5.746255815013803 |
