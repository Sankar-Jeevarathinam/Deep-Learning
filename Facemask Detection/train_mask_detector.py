# USAGE
# python train_mask_detector.py --dataset dataset

# import the necessary packages
from tensorflow.keras.preprocessing.image import ImageDataGenerator #Used for data augmentation (rotate, zoom, flip images)
from tensorflow.keras.applications import MobileNetV2 #Pretrained CNN model (learned from ImageNet)
from tensorflow.keras.layers import AveragePooling2D #Layers used to build your custom classifier
from tensorflow.keras.layers import Dropout #Layers used to build your custom classifier
from tensorflow.keras.layers import Flatten #Layers used to build your custom classifier
from tensorflow.keras.layers import Dense #Layers used to build your custom classifier
from tensorflow.keras.layers import Input #Layers used to build your custom classifier
from tensorflow.keras.models import Model #Used to combine base model + custom layers
from tensorflow.keras.optimizers import Adam #Optimizer (controls learning process)
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input #Normalizes image pixels (important!)
from tensorflow.keras.preprocessing.image import img_to_array  #Load and convert images
from tensorflow.keras.preprocessing.image import load_img #Load and convert images
from tensorflow.keras.utils import to_categorical #Converts labels to one-hot encoding
from sklearn.preprocessing import LabelBinarizer #Converts text labels → numbers
from sklearn.model_selection import train_test_split #Splits data into train/test
from sklearn.metrics import classification_report #Evaluates model performance
from imutils import paths #Helps read all image file paths
import matplotlib.pyplot as plt #General utilities
import numpy as np #General utilities
import argparse #General utilities
import os #General utilities

# construct the argument parser and parse the arguments
ap = argparse.ArgumentParser()  #Creates a parser to accept command-line input
ap.add_argument("-d", "--dataset", required=True,
	help="path to input dataset") # Must provide dataset path
ap.add_argument("-p", "--plot", type=str, default="plot.png",
	help="path to output loss/accuracy plot") #Output graph file
ap.add_argument("-m", "--model", type=str,
	default="mask_detectorch.model",
	help="path to output face mask detector model") #Model output filename
args = vars(ap.parse_args()) #Converts inputs into dictionary:

# initialize the initial learning rate, number of epochs to train for,
# and batch size
INIT_LR = 1e-4  #Learning rate (small = stable learning)
EPOCHS = 20 #Number of training cycles
BS = 32 #Batch size (images per step)

# grab the list of images in our dataset directory, then initialize
# the list of data (i.e., images) and class images
print("[INFO] loading images...")
imagePaths = list(paths.list_images(args["dataset"])) #Collects all image file paths

data = []  #Lists to store:images
labels = [] #Lists to store:labels

# loop over the image paths
for imagePath in imagePaths:  #Process each image
	# extract the class label from the filename
	label = imagePath.split(os.path.sep)[-2]  #Extract label from folder name [-2] provides second last in path which separated by '\'

	# load the input image (224x224) and preprocess it
	image = load_img(imagePath, target_size=(224, 224))
	image = img_to_array(image) #Convert image to numeric array
	image = preprocess_input(image) #Normalize pixel values

	# update the data and labels lists, respectively
	data.append(image)
	labels.append(label)

# convert the data and labels to NumPy arrays
data = np.array(data, dtype="float32")  #converting to float value from list
labels = np.array(labels) # converting to array from list

# perform one-hot encoding on the labels
lb = LabelBinarizer()
labels = lb.fit_transform(labels)
labels = to_categorical(labels)

# partition the data into training and testing splits using 75% of
# the data for training and the remaining 25% for testing
(trainX, testX, trainY, testY) = train_test_split(data, labels,
	test_size=0.20, stratify=labels, random_state=42)

# construct the training image generator for data augmentation  with different variations
aug = ImageDataGenerator(
	rotation_range=20,
	zoom_range=0.15,
	width_shift_range=0.2,
	height_shift_range=0.2,
	shear_range=0.15,
	horizontal_flip=True,
	fill_mode="nearest")

# load the MobileNetV2 network, ensuring the head FC layer sets are
# left off
# Key idea:Use pretrained model, Remove top classification layer
baseModel = MobileNetV2(weights="imagenet", include_top=False,
	input_tensor=Input(shape=(224, 224, 3)))

# construct the head of the model that will be placed on top of the
# the base model
# CNN and ANN Neural Network work begins
headModel = baseModel.output
headModel = AveragePooling2D(pool_size=(7, 7))(headModel)
headModel = Flatten(name="flatten")(headModel)
headModel = Dense(128, activation="relu")(headModel)
headModel = Dropout(0.5)(headModel)
headModel = Dense(2, activation="softmax")(headModel)

# place the head FC model on top of the base model (this will become
# the actual model we will train)
model = Model(inputs=baseModel.input, outputs=headModel)  #Final model = base + head

# loop over all layers in the base model and freeze them so they will
# *not* be updated during the first training process
for layer in baseModel.layers:
	layer.trainable = False

# compile our model
print("[INFO] compiling model...")
opt = Adam(lr=INIT_LR, decay=INIT_LR / EPOCHS)
model.compile(loss="binary_crossentropy", optimizer=opt,
	metrics=["accuracy"])

# train the head of the network
print("[INFO] training head...")
H = model.fit(
	aug.flow(trainX, trainY, batch_size=BS),
	steps_per_epoch=len(trainX) // BS,
	validation_data=(testX, testY),
	validation_steps=len(testX) // BS,
	epochs=EPOCHS)

# make predictions on the testing set
print("[INFO] evaluating network...")
predIdxs = model.predict(testX, batch_size=BS)

# for each image in the testing set we need to find the index of the
# label with corresponding largest predicted probability
predIdxs = np.argmax(predIdxs, axis=1)

# show a nicely formatted classification report
print(classification_report(testY.argmax(axis=1), predIdxs,
	target_names=lb.classes_))

# serialize the model to disk
print("[INFO] saving mask detector model...")
model.save(args["model"], save_format="h5") #Saves trained model

# plot the training loss and accuracy
N = EPOCHS
plt.style.use("ggplot")
plt.figure()
plt.plot(np.arange(0, N), H.history["loss"], label="train_loss")
plt.plot(np.arange(0, N), H.history["val_loss"], label="val_loss")
plt.plot(np.arange(0, N), H.history["acc"], label="train_acc")
plt.plot(np.arange(0, N), H.history["val_acc"], label="val_acc")
plt.title("Training Loss and Accuracy")
plt.xlabel("Epoch #")
plt.ylabel("Loss/Accuracy")
plt.legend(loc="lower left")
plt.savefig(args["plot"])

#Over all this script does the followings
#Load and preprocess images
#Convert labels
#Use pretrained MobileNet
#Add custom classifier
#Train model
#Evaluate performance
#Save model
