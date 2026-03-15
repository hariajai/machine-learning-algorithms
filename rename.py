import os
os.chdir('TOMOTO HEALTHY')
i=1
for file in os.listdir():
    src=file
    dst="TOMOTO_HEALTHY"+"_"+str(i)+".jpg"
    os.rename(src,dst)
    i+=1

