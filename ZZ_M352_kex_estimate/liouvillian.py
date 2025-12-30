
import numpy as np

################
# Liouvillian
################

# basis set : Ax, Ay, 2AxBz, 2AyBz, 2AxBx, 2AxBy, 2AyBx, 2AyBy

def L(omegaA,omegaB,JAB):
    L = np.zeros([8,8])
    L[0,1] = -omegaA*2*np.pi
    L[0,3] = -np.pi*JAB
    L[1,0] = omegaA*2*np.pi
    L[1,2] = np.pi*JAB
    L[2,1] = -np.pi*JAB
    L[2,3] = -omegaA*2*np.pi
    L[3,0] = np.pi*JAB
    L[3,2] = omegaA*2*np.pi
    L[4,5] = -omegaB*2*np.pi
    L[4,6] = -omegaA*2*np.pi
    L[5,4] = omegaB*2*np.pi
    L[5,7] = -omegaA*2*np.pi
    L[6,4] = omegaA*2*np.pi
    L[6,7] = -omegaB*2*np.pi
    L[7,5] = omegaA*2*np.pi
    L[7,6] = omegaB*2*np.pi
    return L

#####################
# Rotation
#####################

R_Ax180 = np.eye(8)
R_Ax180[1,1] = -1
R_Ax180[3,3] = -1 
R_Ax180[6,6] = -1 
R_Ax180[7,7] = -1

R_Bx90 = np.zeros([8,8])
R_Bx90[0,0] = R_Bx90[1,1] = R_Bx90[4,4] = R_Bx90[6,6] = R_Bx90[2,5] = R_Bx90[3,7] = 1
R_Bx90[5,2] = R_Bx90[7,3] = -1

R_By90 = np.zeros([8,8])
R_By90[0,0] = R_By90[1,1] = R_By90[5,5] = R_By90[7,7] = R_By90[4,2] = R_By90[6,3] = 1
R_By90[2,4] = R_By90[3,6] =  -1

#####################
# Relaxation rate
#####################

## Simple relaxation matrix
## No cross-relaxation assumed

def Gamma(R2A,R2B):
    Gamma = np.zeros([8,8])
    Gamma[0, 0] = Gamma[1, 1] = Gamma[2, 2] = Gamma[3, 3] = R2A
    Gamma[4, 4] = Gamma[5, 5] = Gamma[6, 6] =Gamma[7, 7] = R2B 
    return Gamma

