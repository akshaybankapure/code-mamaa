---
title: Bias-variance trade-off explained
description: Decompose expected error into bias and variance, analyze how model complexity and data size affect each term, and learn to diagnose issues using learning curves.
track: ml-fundamentals
updated: 2026-12-08
review: passed
---
The bias-variance trade-off describes the decomposition of a model's expected prediction error into three components: bias, variance, and irreducible noise. It matters because it provides the theoretical framework for understanding why models fail: either they are too simple to capture the underlying pattern (high bias) or they are too sensitive to the specific training data (high variance). Mastering this concept allows you to systematically select model complexity, regularisation strength, and data collection strategies to minimise total error.

## Intuition

Imagine you are trying to hit the bullseye of a target with a dart. The distance of your darts from the true bullseye is your total error. This error comes from two distinct sources.

First is **bias**, which is the systematic error. If your aim is consistently off to the left, you have high bias. No matter how many times you throw, your darts will cluster around a point that is not the target. This corresponds to a model that is too simple to learn the true relationship between inputs and outputs. It makes strong, incorrect assumptions about the data.

Second is **variance**, which is the sensitivity to the specific training sample. If your hand is very shaky, your darts will scatter widely across the board, even if your average aim is correct. This corresponds to a model that is too complex. It memorises the noise in the training data rather than learning the general signal. If you train it on a slightly different dataset, its predictions will change drastically.

The goal is not to minimise bias or variance independently, but to minimise their sum. A model with zero bias and infinite variance is useless because its predictions are random. A model with infinite bias and zero variance is useless because it predicts a constant value that is far from the truth. The optimal model sits at the "sweet spot" where the sum of squared bias and variance is minimised.

## How it works (mechanics and the key formulas in plain text, step by step)

To formalise this, consider a supervised learning task where we want to predict a target `y` given an input `x`. Let `f(x)` be the true underlying function that generated the data, and let `E[y|x]` be the expected value of `y` given `x`. The total expected error (Mean Squared Error) of a learned model `g(x)` can be decomposed as follows:

`E[(y - g(x))^2] = Bias[g(x)]^2 + Var[g(x)] + Sigma^2`

Where:
1.  **Bias**: `Bias[g(x)] = E[g(x)] - f(x)`. This is the difference between the average prediction of the model (over different training sets) and the true value. It measures how far off the model's predictions are on average.
2.  **Variance**: `Var[g(x)] = E[(g(x) - E[g(x)])^2]`. This measures the spread of the model's predictions when trained on different datasets of the same size. It captures how much the model changes when the training data changes.
3.  **Sigma^2**: The irreducible error. This is the inherent noise in the data (e.g., measurement error). No model can predict this component.

**Effect of Model Complexity:**
As you increase model complexity (e.g., adding more parameters, deeper networks, or higher polynomial degrees):
*   **Bias decreases**: The model becomes flexible enough to fit the training data more closely, reducing systematic error.
*   **Variance increases**: The model starts fitting the noise in the training data. Small changes in the training set lead to large changes in the learned function.

**Effect of Data Size:**
As you increase the amount of training data:
*   **Bias remains constant**: The model's structural assumptions do not change with more data.
*   **Variance decreases**: With more data, the model's predictions become more stable. The "shakiness" caused by sampling noise is averaged out.

**Effect of Regularisation:**
Regularisation (like L1 or L2) effectively constrains the model's complexity.
*   It increases bias slightly (by forcing the model to be simpler than it might naturally choose).
*   It significantly reduces variance (by penalising large weights, preventing the model from overfitting to noise).
See [L1 vs L2 regularization](/library/compare/l1-vs-l2-regularization/) for details on how different penalties affect this balance.

## Worked example

Consider predicting house prices based on square footage.

**Scenario A: High Bias (Underfitting)**
You use a linear model: `Price = 100 * SqFt + 5000`.
*   If the true relationship is non-linear (e.g., luxury homes have exponential price growth), your model will consistently under-predict for large houses and over-predict for small ones.
*   **Diagnosis**: Training error is high, and validation error is high. Increasing model complexity (e.g., using a quadratic model) will reduce both errors.

**Scenario B: High Variance (Overfitting)**
You use a 100-degree polynomial regression on a small dataset of 50 houses.
*   The model fits the training data perfectly (training error ~0).
*   However, the coefficients are huge and oscillate wildly. On a new test set, the predictions are erratic.
*   **Diagnosis**: Training error is low, but validation error is high. The gap between training and validation error is large.

**Python Snippet: Visualising the Trade-off**

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline

# Generate synthetic data with noise
np.random.seed(42)
X = np.linspace(-3, 3, 50).reshape(-1, 1)
y = np.sin(X).ravel() + np.random.normal(0, 0.3, X.shape[0])

# Fit models of different complexities
degrees = [1, 5, 15]
plt.figure(figsize=(10, 6))

for deg in degrees:
    # Create polynomial features and fit
    poly = PolynomialFeatures(degree=deg)
    model = make_pipeline(poly, LinearRegression())
    model.fit(X, y)
    
    # Predict on a fine grid for plotting
    X_plot = np.linspace(-3, 3, 100).reshape(-1, 1)
    y_plot = model.predict(X_plot)
    
    # Calculate training and validation error (using a hold-out set)
    # For simplicity, we use the training set here to show fit
    train_mse = np.mean((y - model.predict(X))**2)
    
    plt.plot(X_plot, y_plot, label=f'Degree {deg} (Train MSE: {train_mse:.3f})')

plt.scatter(X, y, color='black', s=10, label='Data')
plt.legend()
plt.title('Bias-Variance Trade-off: Polynomial Regression')
plt.xlabel('X')
plt.ylabel('y')
plt.show()
```

In this example:
*   **Degree 1**: High bias. The line cannot capture the sine wave shape.
*   **Degree 5**: Balanced. Captures the general shape without fitting every noise point.
*   **Degree 15**: High variance. The curve oscillates wildly to fit the noise, resulting in poor generalisation.

## When to use it and trade-offs

The bias-variance framework is most useful when you are debugging model performance or selecting a model architecture.

| Situation | Likely Issue | Action |
| :--- | :--- | :--- |
| High Train Error, High Val Error | High Bias (Underfitting) | Increase model complexity, add features, reduce regularisation. |
| Low Train Error, High Val Error | High Variance (Overfitting) | Add more data, increase regularisation, reduce model complexity, use dropout. |
| Low Train Error, Low Val Error | Good Fit | Consider if further improvement is possible or if the problem is solved. |

**Trade-offs:**
*   **Computational Cost**: More complex models (lower bias) are slower to train and predict.
*   **Data Requirements**: High-capacity models require large datasets to keep variance low. If you have limited data, a simpler model with higher bias may generalise better.
*   **Interpretability**: Simple models (high bias) are often more interpretable than complex ones (low bias). In regulated industries, you may accept higher bias for the sake of explainability.

## Common mistakes

1.  **Confusing Bias with Variance in Practice**: Many practitioners look at the training error and assume it reflects bias. In reality, training error is a lower bound on the expected error. A model can have low training error but high variance (overfitting). Always use a validation set to estimate generalisation error.
2.  **Ignoring Irreducible Error**: If your validation error plateaus at a certain level, it might be due to noise in the data (`Sigma^2`), not model limitations. Adding more complexity will not help; it will only increase variance.
3.  **Assuming More Data Always Helps**: More data reduces variance, but it does not reduce bias. If your model is fundamentally too simple (e.g., linear model for non-linear data), collecting more data will not fix the underfitting.
4.  **Over-regularising**: Applying heavy L2 regularisation to a model that is already underfitting will increase bias further, making the model even worse.

## How interviewers test this

Interviewers often ask you to diagnose a model's performance based on learning curves or error metrics.

**Typical Question**: "You have a model with 5% training error and 15% validation error. What is the problem, and how do you fix it?"

**Strong Answer**:
1.  **Identify the Gap**: The large gap between training and validation error indicates high variance (overfitting).
2.  **Explain the Cause**: The model is too complex for the amount of data available, or the regularisation is too weak.
3.  **Propose Solutions**:
    *   Collect more training data to reduce variance.
    *   Increase regularisation (L1/L2) to constrain model complexity.
    *   Reduce model complexity (e.g., fewer layers, lower polynomial degree).
    *   Use techniques like dropout (for neural networks) or early stopping.

**Follow-ups**:
*   "What if the training error is also high (e.g., 10% train, 15% val)?" (Answer: High bias. Increase complexity or add features.)
*   "How does the bias-variance trade-off change with ensemble methods like Bagging and Boosting?" (Answer: Bagging reduces variance by averaging independent models. Boosting reduces bias by sequentially correcting errors.)
*   "Can you have both high bias and high variance?" (Answer: Yes, if the model is poorly initialised or the learning rate is inappropriate, but typically they are inversely related with respect to model complexity.)

## Frequently asked questions

### Does a higher model complexity always lead to better performance?
No. Initially, increasing complexity reduces bias and improves performance. However, beyond a certain point, variance increases rapidly, causing the validation error to rise. The optimal complexity is where the total error is minimised.

### How does the bias-variance trade-off apply to deep learning?
Deep neural networks have high capacity, meaning they can achieve very low bias (fit the training data perfectly). The challenge is controlling variance. Techniques like dropout, batch normalisation, and weight decay are used to regularise the model and prevent overfitting.

### Can I reduce both bias and variance simultaneously?
Not by changing model complexity alone, as they are inversely related. However, you can reduce both by collecting more data (reduces variance) and improving the model architecture to better match the data distribution (reduces bias). Ensemble methods like Bagging reduce variance without increasing bias, while Boosting reduces bias without significantly increasing variance.

### What is the relationship between bias-variance and the curse of dimensionality?
As the number of features (dimensions) increases, the variance of the model tends to increase because the data becomes sparser in the high-dimensional space. This makes it harder to estimate the true function accurately, leading to overfitting. Feature selection or dimensionality reduction can help mitigate this.

### How do I choose the right regularisation strength?
Use cross-validation. Train the model with a grid of regularisation strengths (e.g., lambda values for L2) and select the one that minimises the average validation error. This empirically finds the point where the reduction in variance outweighs the increase in bias.

### Is the bias-variance decomposition applicable to classification problems?
Yes, while the decomposition is derived for Mean Squared Error in regression, the conceptual trade-off applies to classification as well. A simple classifier (e.g., logistic regression) may have high bias if the decision boundary is complex. A complex classifier (e.g., deep neural network) may have high variance if the dataset is small. Metrics like accuracy or F1-score on a validation set will reflect this trade-off.
