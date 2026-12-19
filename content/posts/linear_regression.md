---
date: '2026-12-08T17:52:55+08:00'
draft: false
title: 'Linear Regression - The Choice of The Cost Function'
---
Linear regression predicts a continuous target as a weighted sum of input features plus an intercept. Why fit the model by minimizing squared errors? One answer comes from maximum likelihood under a Gaussian noise model.

##### The linear model

Let $x_1, \ldots, x_d$ be the $d$ input features for a single example. The model predicts the target $y$ as

$$
h_\theta(x) = \theta_0 + \theta_1 x_1 + \cdots + \theta_d x_d,
$$

where $\theta_0$ is the intercept and $\theta_1, \ldots, \theta_d$ are the feature weights. With one feature, the prediction is a line. With two, it is a plane. More generally, the graph is a hyperplane.

By setting $x_0 = 1$, we can include the intercept in the dot product. With $x = (1, x_1, \ldots, x_d)^\top$ and $\theta = (\theta_0, \ldots, \theta_d)^\top$, the prediction becomes

$$
h_\theta(x) = \sum_{j=0}^{d} \theta_j x_j = \theta^\top x.
$$

##### A Gaussian noise model

Suppose we observe $n$ training examples $(x^{(i)}, y^{(i)})$, indexed by $i = 1, \ldots, n$. We model each target as the sum of the linear prediction and an error term $\epsilon^{(i)}$ that captures variation the model does not explain.

$$
y^{(i)} = \theta^\top x^{(i)} + \epsilon^{(i)}.
$$

Given the inputs, assume the errors are independent and each follows $\mathcal{N}(0, \sigma^2)$, with the same variance $\sigma^2 > 0$ across examples. For a given $x^{(i)}$, adding $\theta^\top x^{(i)}$ shifts the mean by that amount and leaves the variance unchanged. The resulting conditional density is

$$
p(y^{(i)} \mid x^{(i)}; \theta, \sigma^2)
= \frac{1}{\sigma\sqrt{2\pi}}
\exp\left(-\frac{(y^{(i)} - \theta^\top x^{(i)})^2}{2\sigma^2}\right).
$$

##### From maximum likelihood to least squares

Let $X$ denote the matrix of training inputs, with row $i$ equal to $(x^{(i)})^\top$, and let $\mathbf{y}$ collect the observed targets. With $\sigma^2$ fixed, the likelihood $L(\theta)$ is the joint conditional density evaluated at $\mathbf{y}$ and viewed as a function of $\theta$. Conditional independence lets us factor it across examples.

$$
L(\theta) = p(\mathbf{y} \mid X; \theta, \sigma^2)
= \prod_{i=1}^{n} p(y^{(i)} \mid x^{(i)}; \theta, \sigma^2).
$$

The logarithm is strictly increasing, so maximizing the likelihood is equivalent to maximizing its logarithm. Taking logs turns the product into a sum and brings the squared errors out of the exponent.

$$
\begin{aligned}
\ell(\theta)
&= \log L(\theta) \\
&= -\frac{n}{2}\log(2\pi\sigma^2) - \frac{1}{2\sigma^2}\sum_{i=1}^{n}
\bigl(y^{(i)} - \theta^\top x^{(i)}\bigr)^2.
\end{aligned}
$$

The first term is constant in $\theta$. The second is a negative multiple of the sum of squared residuals, where a residual is the observed target minus its prediction. Maximizing $\ell(\theta)$ therefore gives the same parameter estimates as minimizing the **ordinary least-squares objective**

$$
J(\theta) = \frac{1}{2}\sum_{i=1}^{n}
\bigl(y^{(i)} - h_\theta(x^{(i)})\bigr)^2.
$$

The Gaussian assumption gives the squared loss its form. The factor $\tfrac{1}{2}$ cancels the factor of $2$ when differentiating and leaves the minimizers unchanged.
