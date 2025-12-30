
import numpy as np


#####################
# Exchange matrix
#####################

# Two sites

def K(kex,pE):
    K= np.zeros([2,2])
    K[0,0] = -1*pE*kex
    K[0,1] = (1-pE)*kex
    K[1,0] = pE*kex
    K[1,1] = -1*(1-pE)*kex
    return K


def binding(Kd,LT,PT):
    L = (-(PT-LT+Kd)+((PT-LT+Kd)**2 + 4*LT*Kd)**0.5)/2
    PL = LT-L
    P = PT - LT + L
    return P, PL, L
    
def Kligand(Kd,LT,PT,kon):
    koff = kon*Kd
    P, PL, L = binding(Kd,LT,PT)
    K= np.zeros([2,2])
    K[0,0] = -1*kon*L
    K[0,1] = koff
    K[1,0] = kon*L
    K[1,1] = -koff
    return K

    
# 14 sites

def Ksliding(kc,ka):
    K=np.zeros([14,14])
    K[0,0] =  -1*kc 
    K[0,1] = kc
    
    K[1,0] = kc
    K[1,1] = -2*kc
    K[1,2] = kc
    
    K[2,1] = kc
    K[2,2] = -2*kc
    K[2,3] = kc
    
    K[3,2] = kc
    K[3,3] = -2*kc
    K[3,4] = kc
    
    K[4,3] = kc
    K[4,4] = -2*kc
    K[4,5] = kc
    
    K[5,4] = kc
    K[5,5] = -2*kc
    K[5,6] = kc
    
    K[6,5] = kc
    K[6,6] = -2*kc
    K[6,7] = ka
    
    K[7,6] = kc
    K[7,7] = -2*ka
    K[7,8] = ka
    
    K[8,7] = ka
    K[8,8] = -2*ka
    K[8,9] = ka
   
    K[9,8] = ka
    K[9,9] = -2*ka
    K[9,10] = ka
    
    K[10,9] = ka
    K[10,10] = -2*ka
    K[10,11] = ka
    
    K[11,10] = ka
    K[11,11] = -2*ka
    K[11,12] = ka
    
    K[12,11] = ka
    K[12,12] = -2*ka
    K[12,13] = ka
    
    K[13,12] = ka
    K[13,13] = -1*ka
  
    return K

def initial_sliding(kc,ka):
    pc = ka/(ka+kc)
    pa = kc/(ka+kc)
    initial = np.array([pc/7,pc/7,pc/7,pc/7,pc/7,pc/7,pc/7,
                        pa/7,pa/7,pa/7,pa/7,pa/7,pa/7,pa/7])
    return initial