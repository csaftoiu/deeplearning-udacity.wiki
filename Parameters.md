# Parameters

Stuff I have learned by playing around with parameters.

## Learning Rate

Learning rate has to start off high enough. If you get tiny
incremental improvements, and it appears to be stuck, it may just
be that the learning rate is too small and you're not moving enough.

## Activation Functions

So far tried two activation functions: relu and tanh. 

### relu

Relu seems to suffer a problem where if you chain a lot of
them together, the weights get really large. This makes the
loss function really large - not sure why - and then you
can't use a high learning rate.

### tanh

Tanh you can stick a bunch together and the rate doesn't get out of hand.
