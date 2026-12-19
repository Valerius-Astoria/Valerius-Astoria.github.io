---
date: '2026-12-08T17:52:55+08:00'
draft: false
title: 'Linear Regression - The Choice of The Cost Function'
---
Why do we square the errors when fitting a linear regression model? To see where the squared loss comes from, we can start with the model’s prediction and ask how likely the observed targets are under Gaussian noise.

## The linear prediction

Let $x_1, \ldots, x_d$ be the $d$ input features for a single example. The model predicts the target $y$ as

$$
h_\theta(x) = \theta_0 + \theta_1 x_1 + \cdots + \theta_d x_d,
$$

where $\theta_0$ is the intercept and $\theta_1, \ldots, \theta_d$ are the feature weights. With one feature, the prediction is a line. With two, it is a plane. More generally, the graph is a hyperplane.

By setting $x_0 = 1$, we can include the intercept in the dot product. With $x = (1, x_1, \ldots, x_d)^\top$ and $\theta = (\theta_0, \ldots, \theta_d)^\top$, the prediction becomes

$$
h_\theta(x) = \sum_{j=0}^{d} \theta_j x_j = \theta^\top x.
$$

## From predictions to observed targets

For each of the $n$ training examples $(x^{(i)}, y^{(i)})$, we model the observed target as the sum of the linear prediction and a noise term $\epsilon^{(i)}$.

$$
y^{(i)} = \theta^\top x^{(i)} + \epsilon^{(i)}.
$$

Given the inputs, assume the noise terms are independent and each follows $\mathcal{N}(0, \sigma^2)$, with the same variance $\sigma^2 > 0$ across examples. The prediction $\theta^\top x^{(i)}$ is then the mean of the conditional Gaussian distribution for $y^{(i)}$. Its density is

$$
p(y^{(i)} \mid x^{(i)}; \theta, \sigma^2)
= \frac{1}{\sigma\sqrt{2\pi}}
\exp\left(-\frac{(y^{(i)} - \theta^\top x^{(i)})^2}{2\sigma^2}\right).
$$

## The likelihood of the training data

Let $X$ denote the matrix of training inputs, with row $i$ equal to $(x^{(i)})^\top$, and let $\mathbf{y}$ collect the observed targets. To compare candidate values of $\theta$, we hold $\sigma^2$ fixed and evaluate the joint conditional density at $\mathbf{y}$. This gives the likelihood $L(\theta)$. Because the targets are independent given the inputs, their densities multiply.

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

## The least-squares objective

A residual is the observed target minus its prediction, $y^{(i)} - h_\theta(x^{(i)})$. In the log-likelihood, the first term is constant in $\theta$, and the second is a negative multiple of the sum of squared residuals. Maximizing $\ell(\theta)$ therefore gives the same parameter estimates as minimizing the **ordinary least-squares objective**

$$
J(\theta) = \frac{1}{2}\sum_{i=1}^{n}
\bigl(y^{(i)} - h_\theta(x^{(i)})\bigr)^2.
$$

The factor $\tfrac{1}{2}$ cancels the factor of $2$ when differentiating and leaves the minimizers unchanged.

The Gaussian density is what puts squared residuals in the log-likelihood, and the shared variance gives each residual the same weight. With independent errors given the inputs, ordinary least squares therefore gives the maximum-likelihood fit for the regression coefficients.
