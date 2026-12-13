# Scene Classification with a CNN and a ResNet

Daniel Ikeoluwa Akosile built two compact PyTorch image classifiers for a 26-class scene-recognition task in Deep Learning coursework at Istanbul Technical University. The model definitions are from the completed assignment. The training workflow is adapted from its notebook to run from the command line.

## Recorded coursework comparison

| Architecture | Trainable parameters | Reported validation accuracy |
| --- | ---: | ---: |
| Custom CNN | 245,946 | 43.85% |
| Custom ResNet | 312,250 | 43.85% |

The CNN reached the same reported validation accuracy with 66,304 fewer trainable parameters, a 21.23% reduction. The experiment measured classification accuracy and parameter count. It did not measure embedded latency or accuracy on a separate test set.

## Method

The CNN uses three convolutional stages and a small fully connected classifier. The ResNet uses three residual blocks and global average pooling. Each experiment uses a per-class 80/20 split, 112 × 112 images and AdamW. Random crops and horizontal flips are applied during training. Evaluation uses fixed center crops. The training script saves the best validation checkpoint for each model.

## Run locally

Install the dependencies. Use images you have permission to access and organize them under one folder per class. The repository does not include the course images or trained weights.

```text
scenes/
  class_a/
    image1.jpg
    image2.jpg
  class_b/
    image1.jpg
    image2.jpg
```

```bash
python -m pip install -r requirements.txt
python train.py /path/to/scenes --model cnn
python train.py /path/to/scenes --model resnet
```
