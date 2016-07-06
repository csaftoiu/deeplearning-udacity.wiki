# Regularization

**Regularization** is a set of techniques applied to prevent overfitting. The **skinny jeans problem** is that it's very hard to get a network that is exactly the right size for the data. So you make it way too big, then add extra constraints to make it behave.

## L2 Loss

"L2" is the euclidean distance function of the vector squared, divided by two. So the L2 of (a, b, c) is `(a**2 + b**2 + c**2)/2`. The L2 of a set of vectors is the same as the sum of the L2 of each vector.

It is divided by two so that the `1/2` disappears when differentiating it.

Adding the L2 to the Loss function, makes the optimizer want to keep the weights small. This is good. All things being equal, you'd prefer smaller weights to larger weights.

## Dropout

A crazy algorithm - when training, simply zero out half of your activation functions, and multiply the others by 2. Or, more generally, zero out `p`% of them and multiply the rest by `1/p`. Then, when predicting, leave the weights unchanged.

Apparently this forces the model to learn multiple redundant routes. When you don't do the dropout, you end up averaging the routes. This is what you want to do.