# Supervised Linear Classification

## Training Data

* `X` is your inputs
* `L` is your "one-hot" labels. This is a vector with a 1 for the correct class given the input, and 0 for the others.

### Example

If you have three classes, `a`, `b`, or `c`, represented in that order in the vectors, then a sample training set + labels may be:

| X_i | L_i |
| --- | --- |
| Representation of `a` | `[1, 0, 0]` |
| Representation of `b` | `[0, 1, 0]` |
| Representation of `b` | `[0, 1, 0]` |
| Representation of `a` | `[1, 0, 0]` |
| Representation of `c` | `[0, 0, 1]` |

## Scoring

Scoring is done by the formula:

    Y = W*X + b

* `Y` is the score, or "logit"
* `W` is a matrix of the **weight**. This is **trained**.
* `b` is a vector of the **bias**. This is also **trained**.

### Score --> Probability

Scores are turned into probabilities using the **[softmax](https://en.wikipedia.org/wiki/Softmax_function)** or **normalized exponential** function, which is:

    import numpy as np
    def softmax(e): 
        return np.exp(e) / np.sum(np.exp(e), axis=0)

That is, it's the exponent of each value divided by the sum of the exponents of each value.

It's a way to normalize it, but it's better than regular/cartesian normalization because of (???) - scaling maybe?

### Classifying

The classifier can now tell us the probability that any given input is in each of the classes.

### Scaling

* If scores are multiplied by the same constant, then they all go to 0 or 1. This is because adding 1 to each exponent would keep the ratio the same, but multiplying it affects the larger exponents more, so the one which already is larger takes up more and more of the pie.
* If scores are divided by the same constant, then they all become uniform. This is because subtracting 1 would keep the ratio the same, but dividing it affects larger exponents more, so larger ones get smaller and take up less of the pie, but the other ones don't get smaller by as much, so they all even out.

So to become more confident, you multiply each by the same value. To become less confident, you divide each by the same value.

## Evaluating the Classifier

### Distance

How to tell how well the classifier did? We use something called **cross-entropy**.

Cross-entropy is:

    def cross_entropy(S, L):
        """Cross-entropy between `S`, the softmax of the score, and `L`, the one-hot labels."""
        return -np.sum(L * np.log(S))

The closer these are together, the *lower* the entropy, and the further apart, the higher:

    >>> cross_entropy(softmax([.7, .2, 10]), np.array([1, 0, 0]))
    9.3001468650457113
    >>> cross_entropy(softmax([.7, .2, .001]), np.array([1, 0, 0]))
    0.74365624618254134
    >>> cross_entropy(softmax([.7, .4, .001]), np.array([1, 0, 0]))
    0.80553808617844058

Note that the former component must never have zeroes in it since we're taking a logarithm, but the softmax will ensure no component ever has a 0 (since the `np.exp(0)` is, of course, `1.0`).

We want to *minimize* this distance.

### Loss

The **loss** is the average cross-entropy of the entire training set. It represents how well our classifier did on all the training data.

We want to *minimize* the loss.

## Minimizing the Loss

Imagine the loss as a function of two weights. We want to find the weights which minimize the loss.

Now instead of solving a machine learning problem, we just have to solve a numerical optimization problem.

### Gradient Descent

One way to solve this is **[[Gradient Descent]]**.

# Limitations

## Limited Parameters

with `Y = W*X + b`, you have your input size (e.g. a 28x28 image = 784), your output size (e.g. 10 classes = 10), and so your bias `b` is an `(output_size, 1)`-size matrix, `X` is size `(input_size, 1)`-size matrix, and `W` is an `(input_size, output_size)` matrix.

So the number of parameters you have is `input_size * output_size + output_size`. 

For a classifier of 28x28 images with 10 classes, you thus only have 7850 parameters to tune, which which may not be sufficient when you want to be accurate on hundreds of thousands of images. 

## Linear!

The linear model is, of course, linear! This means you can't model non-linear relations between inputs. E.g. if one input is related multiplicatively to another input, you won't be able to get a good result with a linear model.

# Benefits

## Speed

Linear models are really, really fast. Matrix multiplication is exactly what GPUs are good at.

## Stability

For a small change in input, you only have a small change in output.

## Simple Derivatives

The derivatives of linear functions are constants. Super-easy to compute and work with.

