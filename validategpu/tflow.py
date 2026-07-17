# WARNING: majority of the code and comments are generated via some LLM

import tensorflow as tf

print("TensorFlow GPU Available:", len(tf.config.list_physical_devices('GPU')) > 0)
# 1. Enable soft device placement (lets TF assign operations automatically)
tf.config.set_soft_device_placement(True)

# 2. Log device placement to verify the GPU is running calculations
tf.debugging.set_log_device_placement(True)

print("Num GPUs Available: ", len(tf.config.experimental.list_physical_devices('GPU')))

# 3. Create matrices
print("Creating matrices...")
with tf.device('/device:GPU:0'):
    a = tf.constant([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    b = tf.constant([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])

    # 4. Matrix multiplication (this will force the logged GPU assignment)
    c = tf.matmul(a, b)
    print(f"Computation completed on device: {c.device}")
