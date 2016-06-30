# Stochastic Gradient Descent

[[Gradient Descent]] is cool, but it is really slow. How to fix it? **Stochastic Gradient Descent** (SGD)!

## Overview

### Calculating Gradient is Slow

It takes about three times longer to calculate the gradient/derivative than it does to calculate the
loss function. And with a huge loss function, this is very slow.

### Faster Steps

What you do is you only evaluate the loss function on a tiny subset of the data. This is way faster.

Then, you compute the gradient and assume it points you in the right direction.

### Somewhat Right Direction

It takes you in somewhat random directions, but generally it takes you in the right direction. Gradient descent may do this:

![image](https://cloud.githubusercontent.com/assets/43113/16477587/bf5ec4f0-3e47-11e6-8d4b-d62a31218d41.png)

However, stochastic gradient descent will do this:

![image](https://cloud.githubusercontent.com/assets/43113/16477598/d4e97f22-3e47-11e6-9770-c3379e418108.png)

### Small Steps

Because it is way faster, you can do way more steps. It ends up working out better.

### Scaling

It scales really well. So it's great for deep learning.

### Numerical Stability

See [[Numerical Stability]], particularly, zero mean and low variance. This is particularly important for SGD.

## Tweakable Hyperparameters

### Batch Size

How big batches to train and test on? The right answer is the one which gets you the right answer.

### Weight Initialization

How to initialize weights? There are different possible initial values. Different ones will
work better than others.

### Momentum

Generally, SGD takes you in the right direction. So instead of just making a step in the direction
of the gradient, you make a step in the weighted average of the gradient, with each new step only
account for, say, 10% of the value. 

This way you generally go in the direction it has been going, which can help you converge better.

How much momentum to use, is a parameter you can tweak.

### Initial Learning Rate

The size of the steps to take at first. What should it be? You have to get it right!

### Learning Rate Decay

Instead of taking the same-sized steps each time, take smaller and smaller steps each time.
Generally you always want to lower it over time. This gets you in the right direction.

How to do it? You can do linear decay, or exponential decay, you can use different factors, 
etc. All these are ways to tweak the model.

#### How to Tweak It (Important!)

Never trust how quickly you learn:

![image](https://cloud.githubusercontent.com/assets/43113/16477690/ac039baa-3e48-11e6-8df9-a050c537114f.png)

The red learns more quickly. But it plateaus. The green is better, even though it takes longer
to get there.

When in doubt, **lower your learning rate**. 

# AdaGrad (adaptive gradient algorithm)

AdaGrad, or adaptive gradient algorithm, takes care of learning rate and momentum for you. So all you
have to deal with is batch size and initial weights. But, it generally gives worse results than a
perfectly tuned model.
