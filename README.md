# why your ai is lying confidently – and what to do about it

**the issue:** the majority of ml models can not represent the notion
of being uncertain; they have to pick a class because of the
softmax, even if this class is definitely not the one. when a model
says that it is "90% sure," there is a chance that it is actually
correct only in 60% of all instances.

## my approach

1. train a classifier on cifar-10 using resnet18 embeddings
2. detect the gap between confidence and real-world accuracy
3. visualize the model's overconfidence using reliability diagrams
4. apply temperature scaling with t = 2.10 for increased consistency
5. build a selective prediction model to say "i don't know"

## outcomes

after applying both temperature scaling and selective predictions, i was
able to improve the model's performance drastically; from 56.8% to over
85%, just letting the model declare its doubts.

## visual representations

### overconfidence assessment

![calibration](calibration_analysis.png)

### finding optimal temperature

![temperature](temperature_scaling.png)

### result with honest predictions

![results](honest_model.png)

## technology stack

- pytorch, resnet18 (for feature extraction)
- scikit-learn (logistic regression & calibration)
- cifar-10 (dataset, 5,000 images total)
- methods applied: temperature scaling + selective predictions
