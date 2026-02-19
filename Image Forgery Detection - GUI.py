import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import seaborn as sns
np.random.seed(2)
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
import itertools
from keras.utils.np_utils import to_categorical # convert to one-hot-encoding
from keras.models import Sequential
from keras.layers import Dense, Dropout, Flatten, Conv2D, MaxPool2D
from keras.optimizers import RMSprop
from keras.preprocessing.image import ImageDataGenerator
from keras.callbacks import ReduceLROnPlateau, EarlyStopping
sns.set(style='white', context='notebook', palette='deep')

from PIL import Image
import os
from pylab import *
import re
from PIL import Image, ImageChops, ImageEnhance

from tkinter import *
import PIL.Image
import PIL.ImageTk
from tkinter.filedialog import askopenfilename
from PIL import Image, ImageChops, ImageEnhance

def train():
  
  def get_imlist(path):
      return [os.path.join(path,f) for f in os.listdir(path) if f.endswith('.jpg') or f.endswith('.png')]

  def convert_to_ela_image(path, quality):
      filename = path
      resaved_filename = filename.split('.')[0] + '.resaved.jpg'
      ELA_filename = filename.split('.')[0] + '.ela.png'
      
      im = Image.open(filename).convert('RGB')
      im.save(resaved_filename, 'JPEG', quality=quality)
      resaved_im = Image.open(resaved_filename)
      
      ela_im = ImageChops.difference(im, resaved_im)
      
      extrema = ela_im.getextrema()
      max_diff = max([ex[1] for ex in extrema])
      if max_diff == 0:
          max_diff = 1
      scale = 255.0 / max_diff
      
      ela_im = ImageEnhance.Brightness(ela_im).enhance(scale)
      
      return ela_im

  #Read dataset
  dataset = pd.read_csv('dataset.csv')

  X = []
  Y = []

  for index, row in dataset.iterrows():
      X.append(array(convert_to_ela_image(row[0], 90).resize((128, 128))).flatten() / 255.0)
      Y.append(row[1])

  X = np.array(X)
  Y = to_categorical(Y, 2)
  print(Y)
  X = X.reshape(-1, 128, 128, 3)

  X_train, X_val, Y_train, Y_val = train_test_split(X, Y, test_size = 0.2, random_state=5)

  model = Sequential()

  model.add(Conv2D(filters = 32, kernel_size = (5,5),padding = 'valid', 
                   activation ='relu', input_shape = (128,128,3)))
  print("Input: ", model.input_shape)
  print("Output: ", model.output_shape)

  model.add(Conv2D(filters = 32, kernel_size = (5,5),padding = 'valid', 
                   activation ='relu'))
  print("Input: ", model.input_shape)
  print("Output: ", model.output_shape)

  model.add(MaxPool2D(pool_size=(2,2)))

  model.add(Dropout(0.25))
  print("Input: ", model.input_shape)
  print("Output: ", model.output_shape)

  model.add(Flatten())
  model.add(Dense(256, activation = "relu"))
  model.add(Dropout(0.5))
  model.add(Dense(2, activation = "softmax"))

  model.summary()

  optimizer = RMSprop(lr=0.0005, rho=0.9, epsilon=1e-08, decay=0.0)

  model.compile(optimizer = optimizer , loss = "categorical_crossentropy", metrics=["accuracy"])

  early_stopping = EarlyStopping(monitor='val_acc',
                                min_delta=0,
                                patience=2,
                                verbose=0, mode='auto')

  #Epochs
  epochs = 30
  batch_size = 100

  history = model.fit(X_train, Y_train, batch_size = batch_size, epochs = epochs, 
            validation_data = (X_val, Y_val), verbose = 2, callbacks=[early_stopping])

  #Model save
  model.save('model.h5')

  print('---------------Saved Model---------------')

      
#predict the dataset
def predict():
    
  def get_imlist(path):
      return [os.path.join(path,f) for f in os.listdir(path) if f.endswith('.jpg') or f.endswith('.png')]

  def convert_to_ela_image(path, quality):
      filename = path
      resaved_filename = filename.split('.')[0] + '.resaved.jpg'
      ELA_filename = filename.split('.')[0] + '.ela.png'
      
      im = Image.open(filename).convert('RGB')
      im.save(resaved_filename, 'JPEG', quality=quality)
      resaved_im = Image.open(resaved_filename)
      
      ela_im = ImageChops.difference(im, resaved_im)
      
      extrema = ela_im.getextrema()
      max_diff = max([ex[1] for ex in extrema])
      if max_diff == 0:
          max_diff = 1
      scale = 255.0 / max_diff
      
      ela_im = ImageEnhance.Brightness(ela_im).enhance(scale)
      
      return ela_im

  #file_name = 'authentic0.jpg'
  #file_name = 'F:\\HEMANT\\Task\\Image Forgery Detection\\IF1\\examples\\Au\\authentic6'

  from tkinter.filedialog import askopenfilename
  file_name = askopenfilename(title='Select image file for analysis ',filetypes=[('image files', '.jpg')])  

  X = []
  X.append(array(convert_to_ela_image(file_name, 90).resize((128, 128))).flatten() / 255.0)
  X = np.array(X)
  X = X.reshape(-1, 128, 128, 3)

  #Prediction 
  from keras.models import load_model
  model = load_model('model.h5')

  Y_pred = model.predict(X)
  #print(Y_pred)
  print('------------------------------Prediction Started-------------------------------------')
  print('\nImage is:\n')
  if(Y_pred[0][0]>=Y_pred[0][1]):
      print("Authentic")
  else:
      print("Forged")


#GUI
window9 = Tk()
window9.geometry('700x500')
#image=Image.open('main.jpg')

fp = open("f2.jpg","rb") 
image = PIL.Image.open(fp)
image=image.resize((700,500))
photo_image=PIL.ImageTk.PhotoImage(image)
label=Label(window9,image=photo_image)
label.place(x=0,y=0)

lb1 = Label(window9, text="Image Forgery Detection",font=('algerian',18,'bold'),justify='center',fg="BLUE")
lb1.place(x=190, y=70)

btn1 = Button(window9, text="Train", width=15, height=1,fg="black",font=('algerian',20,'bold'),bg="SKYBLUE",justify='center', command=train)
btn1.place(x=200, y=200)

btn2 = Button(window9, text="Predict", width=15, height=1,fg="black",font=('algerian',20,'bold'),bg="SKYBLUE",justify='center',  command=predict)
btn2.place(x=200, y=300)

window9.mainloop()
