import os

def main():
   i = 0
   path = r'H:\\WFH\\Task\\Image Forgery Detection using CNN\\IF20\\dataset\\CASIA2\\Tp\\'
   for filename in os.listdir(path):
      my_dest = "forged" + str(i) + ".jpg"
      my_source =path + filename
      my_dest =path + my_dest
      # rename() function will
      # rename all the files
      os.rename(my_source, my_dest)
      i += 1

# Driver Code
if __name__ == '__main__':
   # Calling main() function
   main()

