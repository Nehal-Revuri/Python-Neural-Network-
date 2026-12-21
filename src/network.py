import numpy as np

def softmax(logits):
    shifted_logits = logits - np.max(logits) #numerical stability to prevent overflow
    exponentials = np.exp(shifted_logits) #e^shifted logit, makes every value positive, makes higher scores more dominant as differences grow
    probabilities = exponentials/np.sum(exponentials) #normalizing exponents, calculating their sum, then dividing each exponent by that total to get probabilities
    return probabilities

def cross_entropy_loss(probabilities, target):
    correct_probability = probabilities[target]
    loss = -np.log(correct_probability) #the closer located probability is to 1.0, the smaller the loss
    return loss