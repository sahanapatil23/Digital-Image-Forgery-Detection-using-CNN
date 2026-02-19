import numpy as np
import sys
import os
import random

def create_dataset_file(myDir, is_tp_files):

        #Path for saving Forged & Authentic csv files
	if is_tp_files:
 		data_csv_file = open("F:\\HEMANT\\Task\\Image Forgery Detection\\IF1\\ForgedImages.csv", "w")
	else:
		data_csv_file = open("F:\\HEMANT\\Task\\Image Forgery Detection\\IF1\\AuthenticImages.csv", "w")
	format_ = ['.JPG' , '.jpg', 'jpeg', '.png', '.tiff', '.TIFF', '.Tiff', '.Tif', '.TIF', '.tif']
	print(myDir)
	for root, dirs, files in os.walk(myDir, topdown=False):
		for name in files:
			for type_ in format_:
				if name.endswith(type_):
					fullName = os.path.join(root, name)
					data_csv_file.write("%s\n" % (fullName))
					break
		
	data_csv_file.close()

#Path of Authentic and Forged image
create_dataset_file('F:\\HEMANT\\Task\\Image Forgery Detection\\IF1\\dataset\\CASIA2\\Au\\', 0)
create_dataset_file('F:\\HEMANT\\Task\\Image Forgery Detection\\IF1\\dataset\\CASIA2\\Tp\\', 1)

