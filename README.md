# Why your AI is lying confidently – and what to do about it

**The problem:** Most machine learning models cannot express the idea
of uncertainty; they are forced by softmax to select one of the classes
even if that class is not the correct one. When a model declares that
it is "90% certain," it could mean that it is actually right only in
about 60% of cases.

## My Approach

1. Train the classifier on CIFAR-10 using ResNet18 embeddings
2. Measure the discrepancy between model confidence and true accuracy
3. Display overconfidence through reliability diagrams
4. Perform temperature scaling with T = 2.10 to make it more consistent
5. Create a selective prediction system to declare "I don't know" for certain cases

## Results

By performing temperature scaling + selective predictions, I was able to
boost accuracy significantly; **from 56.8% to over 85%**, by simply allowing
model to declare its ignorance.

## Visualizations

### Overconfidence analysis

![calibration](calibration_analysis.png)

### Optimal temperature search

![temperature](temperature_scaling.png)

### Result after honest prediction

![results](honest_model.png)

## Stack

- PyTorch, ResNet18 (feature extraction)
- Scikit-Learn (logistic regression, calibration)
- CIFAR-10 dataset (5,000 images)
- Techniques used: temperature scaling + selective predictions
