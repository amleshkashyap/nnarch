# WARNING: majority of the code and comments are generated via some LLM

import torch
import tensorflow as tf
import os

os.environ["KERAS_BACKEND"] = "torch"
import keras.backend as K
print("Current Keras Backend:", K.backend())
# Should print: 'torch'

print("Is GPU available to PyTorch?", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU Device Name:", torch.cuda.get_device_name(0))

import os
os.environ["KERAS_BACKEND"] = "tensorflow"
import keras.backend as K
print("Current Keras Backend:", K.backend())
gpus = tf.config.list_physical_devices('GPU')
print("Num GPUs Available: ", len(gpus))
print("GPU Devices:", gpus)