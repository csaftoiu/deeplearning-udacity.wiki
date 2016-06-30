# Training Sets

## Structure

How to structure the training sets?

### Avoid Memorization

What you want to avoid is the model simply memorizing what it's given. If you use
one set of training data and evaluate it on that, a perfectly memorizing model will
get a 100% score. This would seem perfect, yet it'll get it completely wrong on
new data.

### Two Sets: Training and Testing

To avoid this, you can split the training data into two sets: training and testing.

You train the model on the training data, and then you evaluate it on the testing data.

Now the model is only evaluated on how well it does with data it's never seen before - an improvement!

#### Meta-Memorization

However, what ends up happening is you as a human tweak your model to get that testing
score higher. You set all the parameters perfectly until it does close to 100% on the
testing data - data the model was not trained on. However, on new data, it sucks!

What happened? The model "memorized" the data **through you**! You overfit the model 
by all the parameter tweaking you did. 

### Three Sets: Training, Validation, and Testing

To solve for this, you split the data into three sets.

The validation data takes place of the previous testing data. You use this to tweak
your model parameters.

The testing data is what you use to ultimately evaluate it. You put this under a rock
and never look at it until you're done building the model. **Once you are finished**,
then you run the model on the testing data and see how you did.

This avoids over-fitting as you never see the data until the very end.

It's key to experimental design to avoid over-fitting. 

### Cross-Validation

Not sure about this, but it's another way to do it which avoids over-fitting and
can be better when you have less data.

What I **think** the gist of it is: you split the data you have into 40 different
partitions, and train and validate on each partition then show the average of the
scores instead. This spreads it out. The problem is it's slow.
 
## Test Set Size

How big to make the test set?

### Significant Difference

What is a significant difference? If you have 6 in the test set, and you go 
from 4/6 right to 5/6 right, is it significant? It's a 16.7% increase, but
it's only a difference of one label.

#### 30

**30**. That is, **thirty**. Thirty label changes one way or another is a 
significant difference.

Why? It just is.

### 30,000

And so, your test set should be about 30,000 items. This way, a change of
0.1% (i.e. 30) is significant. This gives you granularity.

### Not Enough Data? Get More

Sometimes you don't have enough data to have all these training sets.

In this case, get more data. You can try cross-validation, but usually
it's just better to get more data.
