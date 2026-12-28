# ADL Project 1 - CIFAR-10 Classification

CNNs implemented from scratch in PyTorch for CIFAR-10, from VGG-16 to a 110-layer RoR-3.
This was a team project for the Advanced Deep Learning Programming course, and I wrote all the code.

[한국어 설명](#한국어-설명)


## Introduction
- The goal was to get the highest accuracy possible on CIFAR-10.
- We started from a simple CNN and changed the structure step by step: VGG, ResNet, pre-activation ResNet, and RoR.
- The whole pipeline is implemented: data loading, normalization, augmentation, models, training loop, and checkpoint save/load.


## Used Language / Frameworks / Library
- Python 3.9.18
- PyTorch (CUDA 12.8)
- NumPy, OpenCV, tqdm


## Models
- VGG-16: its 5 max-pooling layers shrink a 32x32 image down to 1x1, and it did not train properly.
- Light VGG: only 3 conv blocks, so the last feature map stays 4x4. It trained better than VGG-16.
- ResNet-18, ResNet-50
- Pre-activation ResNet
- RoR-3 (Residual Networks of Residual Networks): 110 layers, pre-activation version. This was the best model.

RoR-3 is in `function.py`. The earlier models are in `old_versions/function_old.py`.


## Training
| Setting | Value |
|---|---|
| Optimizer | SGD, momentum 0.9, weight decay 1e-4 |
| Learning rate | 0.1, lowered to 0.01 / 0.001 / 0.0001 at 20k / 40k / 60k iterations |
| Mini-batch size | 128 |
| Loss | Cross-entropy |
| Normalization | Pixel values divided by 255 (mean/std normalization is also implemented) |
| Augmentation | Random horizontal flip |

CutOut is also implemented, but not used because 32x32 images are already small.


## Performance
| Model | Iterations | Test accuracy |
|---|---|---|
| RoR-3 (110 layers) | 65k | 92% |

<!-- TODO: 92%가 테스트 1,000장 기준인지 10,000장 기준인지 적기 -->


## How to Run
1. Put the images in one folder per class.

   ```
   train/airplane/*.png
   test/airplane/*.png
   ```

2. Set `train_path`, `test_path` and `model_save_path` in `main_cpu.py`, then run it.

   ```bash
   python main_cpu.py
   ```

3. To test a saved model, set `model_path`, `model_name` and `test_path` in `test_gpu.py`, then run it.

   ```bash
   python test_gpu.py
   ```

`main_cpu.py` checks the accuracy every 1,000 iterations on a test folder with 1,000 images (100 per class).
`test_gpu.py` uses all 10,000 test images.


## WIP
- DenseNet


## References
- K. Simonyan and A. Zisserman, "Very Deep Convolutional Networks for Large-Scale Image Recognition," ICLR, 2015.
- K. He, X. Zhang, S. Ren, and J. Sun, "Deep Residual Learning for Image Recognition," CVPR, 2016.
- K. He, X. Zhang, S. Ren, and J. Sun, "Identity Mappings in Deep Residual Networks," ECCV, 2016.
- K. Zhang, M. Sun, T. X. Han, X. Yuan, L. Guo, and T. Liu, "Residual Networks of Residual Networks: Multilevel Residual Networks," IEEE Transactions on Circuits and Systems for Video Technology, 2018.


---


# 한국어 설명

고급 딥러닝 프로그래밍 프로젝트 1 - CIFAR-10 분류

VGG-16부터 110층 RoR-3까지, CIFAR-10용 CNN을 PyTorch로 처음부터 직접 구현함.
수업 팀 프로젝트였고, 코드는 전부 내가 작성함.


## 상세설명
- 목표는 CIFAR-10에서 최대한 높은 정확도를 얻는 것이었음.
- 단순한 CNN에서 시작해 VGG, ResNet, Pre-Activation ResNet, RoR 순서로 구조를 바꿔 가며 실험함.
- 데이터 로딩, 정규화, 증강, 모델, 학습 루프, 체크포인트 저장/불러오기까지 전체 파이프라인을 구현함.


## 사용된 언어 / 프레임워크 / 라이브러리
- Python 3.9.18
- PyTorch (CUDA 12.8)
- NumPy, OpenCV, tqdm


## 구현한 모델
- VGG-16: MaxPooling이 5번 있어서 32x32 이미지가 1x1까지 줄어들고, 학습이 제대로 되지 않았음.
- 가벼운 VGG: Conv 블록을 3개로 줄여 마지막 feature map이 4x4로 남음. VGG-16보다 학습이 잘 됨.
- ResNet-18, ResNet-50
- Pre-Activation ResNet
- RoR-3 (Residual Networks of Residual Networks): 110층, Pre-Activation 버전. 성능이 가장 좋았음.

RoR-3는 `function.py`에, 이전 모델들은 `old_versions/function_old.py`에 있음.


## 학습 설정
| 항목 | 값 |
|---|---|
| Optimizer | SGD, momentum 0.9, weight decay 1e-4 |
| Learning rate | 0.1에서 시작, 20k / 40k / 60k iteration에서 0.01 / 0.001 / 0.0001로 낮춤 |
| 미니배치 크기 | 128 |
| Loss | Cross-entropy |
| 정규화 | 픽셀 값을 255로 나눔 (평균/표준편차 정규화도 구현되어 있음) |
| 데이터 증강 | 좌우 반전 |

CutOut도 구현했지만, 32x32 이미지는 해상도가 이미 낮아서 사용하지 않음.


## 성능
| 모델 | Iteration | 테스트 정확도 |
|---|---|---|
| RoR-3 (110층) | 65k | 92% |


## 실행 방법
1. 이미지를 클래스별 폴더에 넣음.

   ```
   train/airplane/*.png
   test/airplane/*.png
   ```

2. `main_cpu.py`에서 `train_path`, `test_path`, `model_save_path`를 정하고 실행함.

   ```bash
   python main_cpu.py
   ```

3. 저장한 모델을 테스트하려면 `test_gpu.py`에서 `model_path`, `model_name`, `test_path`를 정하고 실행함.

   ```bash
   python test_gpu.py
   ```

`main_cpu.py`는 1,000 iteration마다 테스트 이미지 1,000장(클래스당 100장)으로 정확도를 확인함.
`test_gpu.py`는 테스트 이미지 10,000장을 모두 사용함.


## License
[MIT](LICENSE)
