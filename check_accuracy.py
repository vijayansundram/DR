import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# 1. Load your saved brain
model = tf.keras.models.load_model("model.keras")

# 2. Point to your data
datagen = ImageDataGenerator(rescale=1./255)
test_data = datagen.flow_from_directory(
    'dataset/train', # Or 'dataset/test' if you have one
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical'
)

# 3. Calculate the score
loss, accuracy = model.evaluate(test_data)
print(f"\n✅ Your Project Accuracy is: {accuracy * 100:.2f}%")