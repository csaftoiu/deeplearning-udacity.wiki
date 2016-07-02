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

## Derivative of the Network

We'll be using [[Stochastic Gradient Descent]] to train this network. To do this, we need to compute the partial derivatives of the loss function with respect to all the parameters. Then we step each parameter in the opposite direction of its partial derivative.

How do we compute the partial derivative of, say, the ReLU in the middle, or the second matrix multiply? The chain rule.

### Chain Rule

As above, the network is really a series of function feeding into each other. How to derive a series of functions? Well, we all know from basic calculus that:

* `[g(f(x))]'` = `g'(f(x)) * f'(x)` 

That is, the derivative of a function composition is the derivative of the outer function applied to the original inner function, all times the derivative of the inner function. Intuitively, it's how much the outer function is changing at a given spot of the inner function, multiplied by how much the inner function is changing at that point.

So all we need to compute is the following derivative: `[(add_b_2(times_W_2(ReLU(add_b_1(times_W_1(X)))))]'`.

Composing multiple functions looks like this: `[h(INNER(x))]'` -> `h'(INNER(X)) * INNER'(X)` -> `h'(g(f(x))) * [g(f(x))]'` --> `h'(g(f(x))) * g'(f(x)) * f'(x)`. So all you need to be able to do is compute the derivative of each function, which is really simple because we only have really simple functions.

#### Well-suited for Frameworks

Representing everything as a chain of steps like this, is exactly how the deep learning frameworks are designed, so they handle all the math for you.

### Back-Propagation

Say we have a three-function network:

* `X --> f --> g --> h == Y`

That is, `Y = h(g(f(X)))`. Representing each box as the total chain of operations needed to get to that point, we have:

* `X --> f(X) --> g(f(X)) --> h(g(f(X))) == Y`

The derivative of `Y'`, as we saw, is `h'(g(f(X))) * g'(f(X)) * f'(X)`. If you look at each multiplicand, you'll see that there is a *ton of data reuse*! For example, we computed `g(f(X))` to get `Y`, and now we plug this into the derivative of just the function `h` in isolation, to get that component. 

There is some mechanism which starts from the end and goes backwards to compute the partial derivatives. I don't understand it fully, but it has something to do with the above.

#### Forward Propagation

The step from the input to the output is often called **forward propagation**.

#### 2x Time and Memory

Each step of back-prop takes roughly twice the memory and twice the compute as its corresponding step in the forward propagation. This is helpful to keep in mind when fitting your model in memory.

## Implementation 

### Code

See [`main-assignment2.py`](https://github.com/csaftoiu/deeplearning-udacity/blob/master/assignments/main-assignment2.py).

### Tensorflow Graphs

#### Outline

![image](https://cloud.githubusercontent.com/assets/43113/16537268/152eae60-3fb3-11e6-9975-8b8ce8d9ab97.png)

#### Parameters

The `parameters` are the two matrices and two biases:

![image](https://cloud.githubusercontent.com/assets/43113/16537253/bdd360fc-3fb2-11e6-8844-6246c227ff10.png)

#### Training Pipeline

The `training_pipline` is the two linear transforms with the relus stuck between them (flow is from bottom to top):

![image](https://cloud.githubusercontent.com/assets/43113/16537256/c9aed280-3fb2-11e6-8971-e8b72952a859.png)

The `linear1` and `linear2` are just matrix multiply and the bias add, while the relu is just the relu:

![image](https://cloud.githubusercontent.com/assets/43113/16537203/d66f3484-3fb1-11e6-84a4-4e2e2f033301.png) ![image](https://cloud.githubusercontent.com/assets/43113/16537204/da52f3e2-3fb1-11e6-9c04-e209597213de.png)

#### Loss & Optimizer

The `training_pipeline` output sticks into the `loss` function, which then feeds into the `optimizer` and they go back and forth.

The optimizer contains a backwards version of the `training_pipeline`. There's the back propagation!

![image](https://cloud.githubusercontent.com/assets/43113/16537279/6fa1fd16-3fb3-11e6-9174-3dd510de79f3.png)

#### Global Step & Learning Rate

The `global_step` feeds into the `learning_rate`, and is updated on each step by the `optimizer`.


