"""
mnist_dcgan.py
Simple DCGAN for MNIST that saves image_at_epoch_XXXX.png files in ./images
and creates a GIF mnist_dcgan.gif after training.

Run: python mnist_dcgan.py
"""

from __future__ import absolute_import, division, print_function, unicode_literals
import os
import time
import glob
import imageio
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import tensorflow as tf
from tensorflow.keras import layers
import sys
try:
    from IPython import display
except Exception:
    display = None

# -------------------------
# Config - change these if needed
# -------------------------
BUFFER_SIZE = 60000
BATCH_SIZE = 256
EPOCHS = 10                # change to 50 for better results
NOISE_DIM = 100
NUM_EXAMPLES_TO_GENERATE = 16
IMAGE_DIR = "images"
GIF_NAME = "mnist_dcgan.gif"
CHECKPOINT_DIR = "training_checkpoints"

# Create directories
os.makedirs(IMAGE_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# -------------------------
# Load and prepare dataset
# -------------------------
(train_images, _), (_, _) = tf.keras.datasets.mnist.load_data()
train_images = train_images.reshape((-1, 28, 28, 1)).astype("float32")
# Normalize to [-1, 1]
train_images = (train_images - 127.5) / 127.5

train_dataset = tf.data.Dataset.from_tensor_slices(train_images) \
    .shuffle(BUFFER_SIZE).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

# -------------------------
# Generator
# -------------------------
def make_generator_model():
    model = tf.keras.Sequential([
        layers.Dense(7*7*256, use_bias=False, input_shape=(NOISE_DIM,)),
        layers.BatchNormalization(),
        layers.LeakyReLU(),
        layers.Reshape((7, 7, 256)),               # 7x7x256
        layers.Conv2DTranspose(128, (5,5), strides=(1,1), padding='same', use_bias=False),
        layers.BatchNormalization(),
        layers.LeakyReLU(),                        # 7x7x128
        layers.Conv2DTranspose(64, (5,5), strides=(2,2), padding='same', use_bias=False),
        layers.BatchNormalization(),
        layers.LeakyReLU(),                        # 14x14x64
        layers.Conv2DTranspose(1, (5,5), strides=(2,2), padding='same', use_bias=False, activation='tanh')  # 28x28x1
    ])
    return model

# -------------------------
# Discriminator
# -------------------------
def make_discriminator_model():
    model = tf.keras.Sequential([
        layers.Conv2D(64, (5,5), strides=(2,2), padding='same', input_shape=[28,28,1]),
        layers.LeakyReLU(),
        layers.Dropout(0.3),
        layers.Conv2D(128, (5,5), strides=(2,2), padding='same'),
        layers.LeakyReLU(),
        layers.Dropout(0.3),
        layers.Flatten(),
        layers.Dense(1)
    ])
    return model

generator = make_generator_model()
discriminator = make_discriminator_model()

# Print summaries for quick check
generator.summary()
discriminator.summary()

# -------------------------
# Loss, optimizers, checkpoints
# -------------------------
cross_entropy = tf.keras.losses.BinaryCrossentropy(from_logits=True)

def discriminator_loss(real_output, fake_output):
    real_loss = cross_entropy(tf.ones_like(real_output), real_output)
    fake_loss = cross_entropy(tf.zeros_like(fake_output), fake_output)
    return real_loss + fake_loss

def generator_loss(fake_output):
    return cross_entropy(tf.ones_like(fake_output), fake_output)

generator_optimizer = tf.keras.optimizers.Adam(1e-4)
discriminator_optimizer = tf.keras.optimizers.Adam(1e-4)

checkpoint_prefix = os.path.join(CHECKPOINT_DIR, "ckpt")
checkpoint = tf.train.Checkpoint(generator_optimizer=generator_optimizer,
                                 discriminator_optimizer=discriminator_optimizer,
                                 generator=generator,
                                 discriminator=discriminator)

# -------------------------
# Training step (tf.function)
# -------------------------
@tf.function
def train_step(images):
    batch_size = tf.shape(images)[0]
    noise = tf.random.normal([batch_size, NOISE_DIM])

    with tf.GradientTape() as gen_tape, tf.GradientTape() as disc_tape:
        generated_images = generator(noise, training=True)

        real_output = discriminator(images, training=True)
        fake_output = discriminator(generated_images, training=True)

        gen_loss = generator_loss(fake_output)
        disc_loss = discriminator_loss(real_output, fake_output)

    gradients_of_generator = gen_tape.gradient(gen_loss, generator.trainable_variables)
    gradients_of_discriminator = disc_tape.gradient(disc_loss, discriminator.trainable_variables)

    generator_optimizer.apply_gradients(zip(gradients_of_generator, generator.trainable_variables))
    discriminator_optimizer.apply_gradients(zip(gradients_of_discriminator, discriminator.trainable_variables))

    return gen_loss, disc_loss

# -------------------------
# Image generation & saving
# -------------------------
seed = tf.random.normal([NUM_EXAMPLES_TO_GENERATE, NOISE_DIM])

def generate_and_save_images(model, epoch, test_input):
    predictions = model(test_input, training=False)
    # Convert from [-1,1] to [0,255]
    fig = plt.figure(figsize=(4,4))
    for i in range(predictions.shape[0]):
        plt.subplot(4, 4, i+1)
        img = (predictions[i, :, :, 0] * 127.5 + 127.5).numpy().astype(np.uint8)
        plt.imshow(img, cmap='gray')
        plt.axis('off')
    plt.tight_layout()
    fname = os.path.join(IMAGE_DIR, f"image_at_epoch_{epoch:04d}.png")
    plt.savefig(fname)
    plt.close(fig)
    print(f"Saved {fname}")

def create_gif(image_dir=IMAGE_DIR, gif_name=GIF_NAME, duration=0.5):
    filenames = sorted(glob.glob(os.path.join(image_dir, "image_at_epoch_*.png")))
    if not filenames:
        print("No images found to make GIF.")
        return
    with imageio.get_writer(gif_name, mode='I', duration=duration) as writer:
        for filename in filenames:
            image = imageio.imread(filename)
            writer.append_data(image)
    print("Saved GIF to", gif_name)

# -------------------------
# Training loop
# -------------------------
def train(dataset, epochs):
    for epoch in range(1, epochs+1):
        start = time.time()
        g_loss_metric = tf.keras.metrics.Mean()
        d_loss_metric = tf.keras.metrics.Mean()

        for image_batch in dataset:
            g_loss, d_loss = train_step(image_batch)
            g_loss_metric.update_state(g_loss)
            d_loss_metric.update_state(d_loss)

        # generate and save images at end of epoch
        generate_and_save_images(generator, epoch, seed)

        # save checkpoint occasionally
        if epoch % 15 == 0:
            checkpoint.save(file_prefix=checkpoint_prefix)

        print(f"Epoch {epoch}/{epochs} | gen_loss: {g_loss_metric.result():.4f} | "
              f"disc_loss: {d_loss_metric.result():.4f} | time: {time.time()-start:.2f}s")

    # final save
    generate_and_save_images(generator, epochs, seed)

# -------------------------
# Main
# -------------------------
if __name__ == "__main__":
    print("Starting training ...")
    train(train_dataset, EPOCHS)
    create_gif()
    # Try to open last image for quick preview (this will open the default image viewer on your OS)
    last_image = os.path.join(IMAGE_DIR, f"image_at_epoch_{EPOCHS:04d}.png")
    if os.path.exists(last_image):
        try:
            Image.open(last_image).show()
        except Exception as e:
            print("Could not open image automatically:", e)
            print("You can open", last_image, "manually.")
    print("Done.")
