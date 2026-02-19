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
from tkinter.filedialog import askopenfilename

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

#model.summary()

Y_pred = model.predict(X)
#print(Y_pred)
print('------------------------------Prediction Started-------------------------------------')
print('\nImage is:\n')
if(Y_pred[0][0]>=Y_pred[0][1]):
    print("Authentic")
else:
    print("Forged")




    
