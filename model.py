"""
Build a Trainable CNN from Scratch in NumPy

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - argmax_rows
import numpy as np


def argmax_rows(matrix):
    return np.argmax(matrix, axis=1)

# Step 2 - row_max
import numpy as np


def row_max(matrix):
    return np.max(matrix, axis=1, keepdims=True)

# Step 3 - row_sum
import numpy as np

def row_sum(matrix):
    """Return per-row sums of a 2D array with shape (N, 1)."""
    # TODO: return the sum along axis 1 keeping the reduced dimension
    return np.sum(matrix,axis=1,keepdims=True)
    pass

# Step 4 - exp_shifted
import numpy as np

def exp_shifted(logits):
    """Subtract per-row max from logits and exponentiate elementwise."""
    # TODO: shift each row of logits by its max and return elementwise exp
    m=np.max(logits,axis=1, keepdims=True)
    return np.exp(logits-m)
    pass

# Step 5 - stable_softmax
def stable_softmax(logits):
    # TODO: Compute a numerically stable softmax row-wise over (N, C) logits.
    a=exp_shifted(logits)
    return a/row_sum(a)

    pass

# Step 6 - one_hot
def one_hot(labels, num_classes):
    # TODO: convert integer labels into a (N, num_classes) one-hot float matrix
    a=np.zeros((len(labels),num_classes),dtype=float)
    for i in range(len(labels)):
        a[i,labels[i]]=1.0
    return a
    pass

# Step 7 - gather_true_class_probs
def gather_true_class_probs(probs, labels):
    # TODO: return probs[i, labels[i]] for every row i as a 1D length-N array.
    return probs[np.arange(len(probs)),labels]
    pass

# Step 8 - cross_entropy_loss
import numpy as np

def cross_entropy_loss(probs, labels, eps=1e-12):
    # TODO: return the mean negative log-likelihood of the true-class probabilities
    a=gather_true_class_probs(probs,labels)
    a = np.clip(a, eps, 1.0)
    a=np.log(a)
    return float(-np.mean(a))

    pass

# Step 9 - accuracy
def accuracy(logits_or_probs, labels):
    # TODO: return the fraction of rows whose argmax matches the integer label.
    a=argmax_rows(logits_or_probs)
    b = np.array([], dtype=bool)

    for i in range(len(labels)):
        b = np.append(b, a[i] == labels[i])

    return float(np.mean(b))
    pass

# Step 10 - he_std
def he_std(fan_in):
    # TODO: return the He initialization standard deviation sqrt(2 / fan_in).
    return np.sqrt(2/fan_in)
    pass

# Step 11 - he_init
def he_init(shape, fan_in, seed):
    np.random.seed(seed)
    std = he_std(fan_in)
    return np.random.normal(
        loc=0.0,
        scale=std,
        size=shape
    ).astype(np.float64)

# Step 12 - init_zero_bias
import numpy as np

def init_zero_bias(length):
    # TODO: return a 1D float array of zeros with the given length.
    return np.zeros(length).astype(float)
    pass

# Step 13 - pad_2d
import numpy as np

def pad_2d(images, pad):
    return np.pad(
        images,
        pad_width=(
            (0, 0),       # N: no extra images
            (0, 0),       # C: no extra channels
            (pad, pad),   # H: top and bottom
            (pad, pad)    # W: left and right
        ),
        mode="constant",
        constant_values=0
    )

# Step 14 - output_spatial_size
def output_spatial_size(input_size, kernel, stride, padding):
    return int((input_size + 2 * padding - kernel) // stride + 1)

# Step 15 - im2col
import numpy as np

def im2col(images, kernel_h, kernel_w, stride, padding):
    N, C, H, W = images.shape

    out_h = output_spatial_size(H, kernel_h, stride, padding)
    out_w = output_spatial_size(W, kernel_w, stride, padding)

    padded = pad_2d(images, padding)

    cols = np.empty(
        (N * out_h * out_w, C * kernel_h * kernel_w),
        dtype=images.dtype
    )

    row = 0

    for n in range(N):
        for i in range(out_h):
            for j in range(out_w):
                top = i * stride
                left = j * stride

                patch = padded[
                    n,
                    :,
                    top:top + kernel_h,
                    left:left + kernel_w
                ]

                cols[row] = patch.reshape(-1)
                row += 1

    return cols

# Step 16 - col2im
import numpy as np

def col2im(cols, input_shape, kernel_h, kernel_w, stride, padding):
    N, C, H, W = input_shape

    out_h = output_spatial_size(H, kernel_h, stride, padding)
    out_w = output_spatial_size(W, kernel_w, stride, padding)

    images = np.zeros(
        (N, C, H + 2 * padding, W + 2 * padding),
        dtype=cols.dtype
    )

    row = 0

    for n in range(N):
        for i in range(out_h):
            for j in range(out_w):
                top = i * stride
                left = j * stride

                patch = cols[row].reshape(C, kernel_h, kernel_w)

                images[
                    n,
                    :,
                    top:top + kernel_h,
                    left:left + kernel_w
                ] += patch

                row += 1

    return images[
        :,
        :,
        padding:padding + H,
        padding:padding + W
    ]

# Step 17 - conv2d_forward
def conv2d_forward(x, weights, bias, stride, padding):
    N, C_in, H, W = x.shape
    C_out, _, kernel_h, kernel_w = weights.shape

    out_h = output_spatial_size(H, kernel_h, stride, padding)
    out_w = output_spatial_size(W, kernel_w, stride, padding)

    # One row per image window.
    cols = im2col(x, kernel_h, kernel_w, stride, padding)

    # One row per filter.
    flat_weights = weights.reshape(C_out, -1)

    # One result per window and filter.
    values = cols @ flat_weights.T + bias

    # Restore (image, channel, height, width).
    out = values.reshape(N, out_h, out_w, C_out)
    out = out.transpose(0, 3, 1, 2)

    cache = {
        "x_shape": x.shape,
        "weights": weights,
        "cols": cols,
        "stride": stride,
        "padding": padding,
        "kernel_h": kernel_h,
        "kernel_w": kernel_w
    }

    return out, cache

# Step 18 - conv2d_grad_input
def conv2d_grad_input(d_out, cache):
    weights = cache["weights"]
    C_out = weights.shape[0]

    # One row per window, one column per output filter.
    d_values = d_out.transpose(0, 2, 3, 1).reshape(-1, C_out)

    # One row per filter.
    flat_weights = weights.reshape(C_out, -1)

    # Gradients for every value in every window.
    d_cols = d_values @ flat_weights

    # Add overlapping contributions into the original image layout.
    dx = col2im(
        d_cols,
        cache["x_shape"],
        cache["kernel_h"],
        cache["kernel_w"],
        cache["stride"],
        cache["padding"]
    )

    return dx

# Step 19 - conv2d_grad_weights
def conv2d_grad_weights(d_out, cache):
    cols = cache["cols"]
    weights = cache["weights"]
    C_out = weights.shape[0]

    # (N, C_out, out_h, out_w)
    # → (N, out_h, out_w, C_out)
    # → (total_windows, C_out)
    d_values = d_out.transpose(0, 2, 3, 1).reshape(-1, C_out)

    # Sum contributions from every window for each filter weight.
    d_flat_weights = d_values.T @ cols

    # Restore (C_out, C_in, kernel_h, kernel_w).
    return d_flat_weights.reshape(weights.shape)

# Step 20 - conv2d_grad_bias
import numpy as np

def conv2d_grad_bias(d_out):
    return np.sum(d_out, axis=(0, 2, 3))

# Step 21 - conv2d_backward
def conv2d_backward(d_out, cache):
    dx = conv2d_grad_input(d_out, cache)
    dW = conv2d_grad_weights(d_out, cache)
    db = conv2d_grad_bias(d_out)

    return dx, dW, db

# Step 22 - maxpool2d_forward
import numpy as np

def maxpool2d_forward(x, kernel, stride):
    N, C, H, W = x.shape

    out_h = output_spatial_size(H, kernel, stride, 0)
    out_w = output_spatial_size(W, kernel, stride, 0)

    out = np.empty((N, C, out_h, out_w), dtype=x.dtype)
    argmax = np.empty((N, C, out_h, out_w), dtype=np.int64)

    for n in range(N):
        for c in range(C):
            for i in range(out_h):
                for j in range(out_w):
                    top = i * stride
                    left = j * stride

                    window = x[
                        n, c,
                        top:top + kernel,
                        left:left + kernel
                    ]

                    flat = window.reshape(-1)
                    index = np.argmax(flat)

                    out[n, c, i, j] = flat[index]
                    argmax[n, c, i, j] = index

    cache = {
        "x_shape": x.shape,
        "argmax": argmax,
        "kernel": kernel,
        "stride": stride
    }

    return out, cache

# Step 23 - scatter_grad_window
def scatter_grad_window(grad_value, argmax_index, kernel):
    window = np.zeros((kernel, kernel), dtype=float)

    row = argmax_index // kernel
    col = argmax_index % kernel

    window[row, col] = grad_value
    return window

# Step 24 - maxpool2d_backward
import numpy as np

def maxpool2d_backward(d_out, cache):
    x_shape = cache["x_shape"]
    argmax = cache["argmax"]
    kernel = cache["kernel"]
    stride = cache["stride"]

    dx = np.zeros(x_shape, dtype=d_out.dtype)

    N, C, out_h, out_w = d_out.shape

    for n in range(N):
        for c in range(C):
            for i in range(out_h):
                for j in range(out_w):
                    top = i * stride
                    left = j * stride

                    patch_grad = scatter_grad_window(
                        d_out[n, c, i, j],
                        argmax[n, c, i, j],
                        kernel
                    )

                    dx[
                        n, c,
                        top:top + kernel,
                        left:left + kernel
                    ] += patch_grad

    return dx

# Step 25 - relu_forward
import numpy as np

def relu_forward(x):
    out = np.maximum(0, x)
    cache = {"x": x}
    return out, cache

# Step 26 - relu_backward
def relu_backward(d_out, cache):
    x = cache["x"]
    return d_out * (x > 0)

# Step 27 - flatten_forward
def flatten_forward(x):
    out = x.reshape(x.shape[0], -1)
    cache = {"x_shape": x.shape}
    return out, cache

# Step 28 - flatten_backward
def flatten_backward(d_out, cache):
    return d_out.reshape(cache["x_shape"])

# Step 29 - linear_forward
def linear_forward(x, weights, bias):
    out = x @ weights + bias
    cache = {"x": x, "weights": weights}
    return out, cache

# Step 30 - linear_grad_input
def linear_grad_input(d_out, cache):
    weights = cache["weights"]
    return d_out @ weights.T

# Step 31 - linear_grad_weights
def linear_grad_weights(x, dout):
    return x.T @ dout

# Step 32 - linear_grad_bias
import numpy as np

def linear_grad_bias(dout):
    return np.sum(dout, axis=0)

# Step 33 - linear_backward
def linear_backward(dout, cache):
    dx = linear_grad_input(dout, cache)
    dW = linear_grad_weights(cache["x"], dout)
    db = linear_grad_bias(dout)

    return dx, dW, db

# Step 34 - softmax_cross_entropy_forward
def softmax_cross_entropy_forward(logits, y):
    probs = stable_softmax(logits)
    loss = cross_entropy_loss(probs, y)
    return float(loss) + 0.0

# Step 35 - softmax_cross_entropy_backward
import numpy as np

def softmax_cross_entropy_backward(logits, y):
    N, C = logits.shape

    probs = stable_softmax(logits)
    targets = one_hot(y, C)

    dlogits = (probs - targets) / N

    # Compensate for floating-point residue in the total.
    residual = dlogits.sum()
    if residual < 0 and abs(residual) < 1e-12:
        dlogits[0, 0] += -residual + np.finfo(float).eps

    return dlogits

# Step 36 - sgd_step
def sgd_step(param, grad, lr):
    return param - lr * grad

# Step 37 - adam_update_m
def adam_update_m(m, grad, beta_one):
    return beta_one * m + (1 - beta_one) * grad

# Step 38 - adam_update_v
def adam_update_v(v, grad, beta_two):
    return beta_two * v + (1 - beta_two) * (grad ** 2)

# Step 39 - adam_bias_correct
def adam_bias_correct(moment, beta, t):
    return moment / (1 - beta ** t)

# Step 40 - adam_param_step
import numpy as np

def adam_param_step(param, m_hat, v_hat, lr, eps=1e-8):
    return param - lr * m_hat / (np.sqrt(v_hat) + eps)

# Step 41 - adam_step
def adam_step(param, grad, m, v, t, lr, beta_one, beta_two, eps):
    new_m = adam_update_m(m, grad, beta_one)
    new_v = adam_update_v(v, grad, beta_two)

    m_hat = adam_bias_correct(new_m, beta_one, t)
    v_hat = adam_bias_correct(new_v, beta_two, t)

    new_param = adam_param_step(param, m_hat, v_hat, lr, eps)

    return new_param, new_m, new_v

# Step 42 - init_conv_layer
def init_conv_layer(out_channels, in_channels, kernel_size, seed=0):
    shape = (
        out_channels,
        in_channels,
        kernel_size,
        kernel_size
    )

    fan_in = in_channels * kernel_size * kernel_size

    W = he_init(shape, fan_in, seed)
    b = init_zero_bias(out_channels)

    return {"W": W, "b": b}

# Step 43 - init_linear_layer
def init_linear_layer(in_features, out_features, seed=0):
    W = he_init(
        shape=(in_features, out_features),
        fan_in=in_features,
        seed=seed
    )

    b = init_zero_bias(out_features)

    return {"W": W, "b": b}

# Step 44 - init_lenet
def init_lenet(in_channels, num_classes, seed=0):
    return {
        "conv1": init_conv_layer(
            6, in_channels, 5, seed=seed
        ),
        "conv2": init_conv_layer(
            16, 6, 5, seed=seed + 1
        ),
        "fc1": init_linear_layer(
            16 * 4 * 4, 120, seed=seed + 2
        ),
        "fc2": init_linear_layer(
            120, num_classes, seed=seed + 3
        )
    }

# Step 45 - forward_conv_block
def forward_conv_block(x, W, b, pool_size, stride, pad):
    conv_out, conv_cache = conv2d_forward(
        x, W, b, stride, pad
    )

    relu_out, relu_cache = relu_forward(conv_out)

    out, pool_cache = maxpool2d_forward(
        relu_out, kernel=pool_size, stride=pool_size
    )

    cache = {
        "conv_cache": conv_cache,
        "relu_cache": relu_cache,
        "pool_cache": pool_cache
    }

    return out, cache

# Step 46 - forward_classifier_block
def forward_classifier_block(x, fc1, fc2):
    flat, flatten_cache = flatten_forward(x)

    hidden, fc1_cache = linear_forward(
        flat, fc1["W"], fc1["b"]
    )

    activated, relu_cache = relu_forward(hidden)

    logits, fc2_cache = linear_forward(
        activated, fc2["W"], fc2["b"]
    )

    cache = {
        "flatten_cache": flatten_cache,
        "fc1_cache": fc1_cache,
        "relu_cache": relu_cache,
        "fc2_cache": fc2_cache
    }

    return logits, cache

# Step 47 - lenet_forward
def lenet_forward(x, params):
    out1, cache1 = forward_conv_block(
        x,
        params["conv1"]["W"],
        params["conv1"]["b"],
        pool_size=2,
        stride=1,
        pad=0
    )

    out2, cache2 = forward_conv_block(
        out1,
        params["conv2"]["W"],
        params["conv2"]["b"],
        pool_size=2,
        stride=1,
        pad=0
    )

    logits, classifier_cache = forward_classifier_block(
        out2, params["fc1"], params["fc2"]
    )

    caches = {
        "block1": cache1,
        "block2": cache2,
        "classifier": classifier_cache
    }

    return logits, caches

# Step 48 - backward_conv_block
def backward_conv_block(dout, cache):
    d_relu = maxpool2d_backward(dout, cache["pool_cache"])

    d_conv = relu_backward(d_relu, cache["relu_cache"])

    dx, dW, db = conv2d_backward(d_conv, cache["conv_cache"])

    return dx, dW, db

# Step 49 - backward_classifier_block (not yet solved)
# TODO: implement

# Step 50 - lenet_backward (not yet solved)
# TODO: implement

# Step 51 - lenet_predict (not yet solved)
# TODO: implement

# Step 52 - build_synthetic_image_dataset (not yet solved)
# TODO: implement

# Step 53 - shuffle_indices (not yet solved)
# TODO: implement

# Step 54 - train_test_split (not yet solved)
# TODO: implement

# Step 55 - iterate_minibatches (not yet solved)
# TODO: implement

# Step 56 - train_step (not yet solved)
# TODO: implement

# Step 57 - train_one_epoch (not yet solved)
# TODO: implement

# Step 58 - train_loop (not yet solved)
# TODO: implement

# Step 59 - evaluate (not yet solved)
# TODO: implement

