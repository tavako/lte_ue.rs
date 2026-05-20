this code already successfully finds pss and sss and pci but for MIB 

extraction we plot the constellations and it isn't correct , the enodeb 

is 4 port , so there is transmit diversity and sfbc and fstd we need to 

compensate and also we need to detect the 4 CRSes to estimate channels ,

 we have cfo correction we also need to detect if cp is extended or not 

and maybe cp removal  


we need to add center offset to avoid dc leakage and compensate it in all our rx captures