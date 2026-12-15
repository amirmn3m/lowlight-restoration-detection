# Latency benchmark

- Measured on: Tesla T4, 15637.1 MB VRAM
- Platform: Linux-6.6.159+-x86_64-with-glibc2.39
- Processor: x86_64
- torch 2.14.1+cu130, CUDA 13.0
- Batch 1, imgsz 640, 50 images, 3 repeats

| Model | Device | ms/image (mean) | sd | median | p95 | FPS | Params | GFLOPs | Peak VRAM |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| yolo26s | cuda | 14.2 | 3.6 | 13.1 | 23.5 | 70.3 | 10.01 M | 23.1 | 134 MB |
| yolo26s | cpu | 258.7 | 55.4 | 233.6 | 352.2 | 3.9 | 10.01 M | 23.1 | n/a |
| yolo11s | cuda | 17.2 | 3.5 | 16.9 | 23.2 | 58.2 | 9.46 M | 21.8 | 155 MB |
| yolo11s | cpu | 255.0 | 55.4 | 232.0 | 346.1 | 3.9 | 9.46 M | 21.8 | n/a |

Latency is measured on this machine only and is not comparable across hardware.
