# Underwater Image Classification with OOD Detection

Classifies underwater images from [FathomNet](https://www.fathomnet.org/) into three concepts (Octopus, Shark, Coral), and flags uncertain inputs as possible unknowns.

- Images downloaded through the FathomNet API (3,868 listed), with training classes balanced by undersampling
- Custom CNN with two learning rates, against ImageNet-pretrained ResNet, frozen and fine-tuned
- Out-of-distribution flag based on maximum softmax confidence (threshold 0.7)

| Model | Test accuracy | Macro F1 |
|---|---|---|
| CNN, LR 0.001 | 61.79% | 0.589 |
| CNN, LR 0.01 | 61.96% | 0.517 |
| ResNet, frozen | 82.96% | 0.736 |
| ResNet, fine-tuned | **87.61%** | **0.821** |

Some disabled cells in the notebook are from an earlier pipeline test on CIFAR-10. The results above are on FathomNet images.

Requirements: `torch torchvision tensorflow fathomnet scikit-learn pandas matplotlib seaborn`
