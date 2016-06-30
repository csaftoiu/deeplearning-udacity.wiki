# Two-Layer Neural Network

As we saw, [[Supervised Linear Classification]] has limitations in that it can only model linear functions.

What follows is the simplest possible step to take to be able to model non-linear relations.

## Rectified Linear Units

Rectified linear units, or ReLUs, are the simplest possible non-linear function. It is defined as:

* `y = x`     if `x >= 0`
* `y = 0`     if `x <  0`

Or, in graphic form:

![image](https://cloud.githubusercontent.com/assets/43113/16501797/096e5c68-3ec0-11e6-8907-653120c58e2e.png)

### Derivatives

The derivative is super simple and easy to compute:

* `y' = 1`    if `x >= 0`
* `y' = 0`    if `x < 0`

## Network of ReLUs

### Linear Recap

The linear classifier was like this:

* `WX + b` --> `Y`

Splitting it up into arithmetic units, with a flow diagram, it's like this:

* `X` --> ` * W ` --> ` + b ` --> `Y` --> `S(Y)` --> max probability = label

That is, `X` comes in, then is multiplied by the matrix W, then is added to the matrix b, which results in the output, `Y`. This then goes into the softmax function etc, and the max probability is the prediction. 

### Simplest Possible ReLU network

For the simplest possible non-linear network, we add one step, with the simplest possible non-linear function, the ReLU:

* `X` --> ` * W_1 ` --> ` + b_1 ` --> ` ReLU ` --> ` * W_2 ` --> ` + b_2 ` --> `Y` --> etc...

In this case, we have two linear functions with parameters `(W_1, b_1)` and `(W_2, b_2)`. The first multiply doesn't result in the vector `Y` which has size `output_size` (e.g. 10 for 10 classes), but rather into a vector of ReLUs, where we can decide how many `ReLU`s we want. We can use `output_size` ReLUs for this layer, or 1000 ReLUs, whatever we want.

All the ReLU does is set the parameters whose value is < 0 to 0. It passes the remainder through as-is.

Then this is multiplied by another linear function at the end, to go from `n_h1` ReLUs to `output_size` outputs into `Y`.

Thus now we have `(input_size + 1) * num_relus + (num_relus + 1) * output_size` parameters, where we can tweak `num_relus`.

And it's still almost entirely linear!








