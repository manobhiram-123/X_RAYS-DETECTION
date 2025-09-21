import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Only warnings and errors
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import VGG16
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Flatten, GlobalAveragePooling2D,Conv2D,MaxPooling2D
from tensorflow.keras.optimizers import Adam
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import opendatasets as od
from tensorflow.keras.models import Model
import os

#od.download("https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia",force=True)

DATA_DIR = r"D:\X_rays_detection\chest-xray-pneumonia\chest_xray"
TRAIN_DIR = os.path.join(DATA_DIR, "train")
VAL_DIR   = os.path.join(DATA_DIR, "val")
TEST_DIR  = os.path.join(DATA_DIR, "test")


IMG_SIZE = (100, 100)
BATCH_SIZE = 32
EPOCHS = 10



train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=15,
    zoom_range=0.1,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    horizontal_flip=True
)

test_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary"
)

val_generator = test_datagen.flow_from_directory(
    VAL_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary"
)

test_generator = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    shuffle=False
)

base_model = VGG16(input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
                   include_top=False,
                   weights='imagenet')

# freeze the base layers
for layer in base_model.layers:
    layer.trainable = False

# add custom classification layers
x = Flatten()(base_model.output)
x = Dense(256, activation='relu')(x)
x = Dense(128, activation='relu')(x)
x = Dense(64, activation='relu')(x)
predictions = Dense(1, activation='sigmoid')(x)

# create the final model
model = Model(inputs=base_model.input, outputs=predictions)

# compile
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.summary()

# -------------------------------
# Train model
# -------------------------------
history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=EPOCHS
)

# -------------------------------
# Evaluate on test set
# -------------------------------
test_generator.reset()
test_loss, test_acc = model.evaluate(test_generator)
print("Test accuracy:", test_acc)


model.save("cnn_model.keras")