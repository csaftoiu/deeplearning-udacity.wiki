# Numerical Stability

The problem: Floating point numbers suck. 

## How to Deal With It

### Zero Mean

When possible, variables should have a mean of zero.

### Equal Variance

When possible, variables should have an equal variance.

## Pictures

Instead of using [0, 255] for pixel data, subtract by 128 and divide by 128. This will give you -1 to 1 instead.




