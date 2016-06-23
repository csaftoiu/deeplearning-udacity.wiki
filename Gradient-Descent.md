# Gradient Descent

How to optimize to minimize a [[loss|Supervised Classification#loss]] function? Here you take the derivative with respect to each weight, and follow the path to the smallest one. Simple enough!

## Weight Initialization - Simple Method

Draw the weights (`W`) randomly from a normal distribution with mean 0, and standard distribution `sigma`. The bias `b` begins at `0`.

### Picking a Small `sigma`

Sigma determines the order of magnitude of your outputs at the initial point of your optimization.

Order of magnitude also determines the "peakiness" of the initial distribution. Large sigma --> large peaks (opinionated), small sigma --> very uncertain.

Better to start with an uncertain one, instead of a certain one.

## Problems?

### Local Minima

This will hit local minima though. Not sure how to go about that - **simulated annealing** perhaps? Just run multiple times?

