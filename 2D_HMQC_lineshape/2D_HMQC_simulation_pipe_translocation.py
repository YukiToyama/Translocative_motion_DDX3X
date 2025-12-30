#!/usr/bin/python

import sys
import importlib

import numpy as np
import scipy as sp
import nmrglue as ng

import liouvillian
importlib.reload(liouvillian)
import exchange
importlib.reload(exchange)

################
#
# Basic usage:
# python 2D_HMQC_simulation_pipe_translocation.py [kex value] [population of Cyt-bound state]
#
# If one wishes to simulate spectra with variable kex values, run this script from terminal as follows.
# Example (windows):
# for ($i=0; $i -le 10; $i++) {python 2D_HMQC_simulation_pipe_translocation.py $i 0.4}
# for ($i=0; $i -le 1000; $i+=10) {python 2D_HMQC_simulation_pipe_translocation.py $i 0.4}
#
################

################
## NMRpipe input
################
template = "./test.fid"
dic,data = ng.pipe.read(template)

# Sepctrum widths and complex points are read from the template FID.
# It is best to create the template fid file from your real spectum.
td2 = int(dic["FDSIZE"])
td1 = dic["FDF1TDSIZE"]
sw = dic["FDF2SW"]
sw1 = dic["FDF1SW"]

f2obs = dic["FDF2OBS"] 
f1obs = dic["FDF1OBS"] 

t2 = np.linspace(0, td2/sw, num=int(td2))
t1 = np.linspace(0, td1/sw1, num=int(td1))

#############
## Parameters
#############

# Frequency
o1p = 0.945
o2p = 17.613

polyC_Hppm = 1.295
polyC_Cppm =   17.35 
polyA_Hppm = 1.220
polyA_Cppm = 16.880

# Noise level
noise = 0.0

# Delay setting
J = 140
tinept = 1/(2*J)

# Relaxation rate
R2t2_polyC = 40
R2t1_polyC = 60

R2t2_polyA = 60
R2t1_polyA = 90

# Output name
outname = str(sys.argv[1]) # Use the kex value

###########################
## Define Liouvillian
###########################

offset_t2_polyC = (polyC_Hppm-o1p)* f2obs
offset_t1_polyC = (polyC_Cppm-o2p)* f1obs

offset_t2_polyA = (polyA_Hppm-o1p)* f2obs
offset_t1_polyA = (polyA_Cppm-o2p)* f1obs

if sys.argv[1]  == "0":
    kex = 0.01
else:
    kex = float(sys.argv[1])

pC = float(sys.argv[2])

kc = kex*(1-pC)
ka = kex*pC

Gamma_polyC = liouvillian.Gamma(R2t2_polyC, R2t1_polyC)
Gamma_polyA = liouvillian.Gamma(R2t2_polyA, R2t1_polyA)

initial_exchange = exchange.initial_sliding(kc,ka)

E7C = np.eye(14)
E7C[7,7]=E7C[8,8]=E7C[9,9]=E7C[10,10]=E7C[11,11]=E7C[12,12]=E7C[13,13]=0

E7A = np.eye(14) - E7C

def evol(JAB,t):
    K = exchange.Ksliding(kc,ka)
    L_G = liouvillian.L(offset_t2_polyC,offset_t1_polyC,JAB) - Gamma_polyC
    L_E = liouvillian.L(offset_t2_polyA,offset_t1_polyA,JAB) - Gamma_polyA
    L_tot = sp.linalg.kron(E7C,L_G)+ sp.linalg.kron(E7A,L_E)+sp.linalg.kron(K,np.eye(8))
    return sp.linalg.expm(L_tot*t)


## Starting fom -Hy
Iy = np.zeros(8)
Iy[1] = -1

initial = np.kron(initial_exchange,Iy)

L_inept = evol(J,tinept)
L_C90x = sp.linalg.kron(np.eye(14),liouvillian.R_Bx90) 
L_C90y = sp.linalg.kron(np.eye(14),liouvillian.R_By90) 
L_H180x = sp.linalg.kron(np.eye(14),liouvillian.R_Ax180) 


rho_before = L_inept @ initial


def calc_F1x(t1):
    L_evol = evol(J,t1/2)
    return L_inept @ L_C90x @ L_evol @ L_H180x @ L_evol @ L_C90x @ rho_before

def calc_F1y(t1):
    L_evol = evol(J,t1/2)
    return L_inept @ L_C90x @ L_evol @ L_H180x @ L_evol @ L_C90y @ rho_before

def calc_F2(t2,rho):
    L_evol = evol(0,t2)
    return L_evol @ rho

def get_signal(rho):
    signal=0j
    for i in range(14):
        signal += np.real(rho[8*i]) + np.real(rho[1+8*i])*1j 
    return signal

###########################
## Calculate FID
###########################

cos_data = np.zeros_like(np.vsplit(data,2)[0])
sin_data = np.zeros_like(np.vsplit(data,2)[0])
sim_data = np.empty_like(data)

for i in range(len(t1)):
    
    t1_x = calc_F1x(t1[i])
    t1_y = calc_F1y(t1[i])
    
    for j in range(len(t2)):
        
        t2_x = calc_F2(t2[j],t1_x)
        t2_y = calc_F2(t2[j],t1_y)
        
        cos_data[i,j] = get_signal(t2_x)
        sin_data[i,j] = get_signal(t2_y)
        
        #print (i,j)

    cos_data[i] += (noise * np.random.randn(len(t2))) + (1j * noise * np.random.randn(len(t2)))
    sin_data[i] += (noise * np.random.randn(len(t2))) + (1j * noise * np.random.randn(len(t2)))


sim_data[::2,:] = cos_data
sim_data[1::2,:] = sin_data

ng.pipe.write("./fid/sim_"+outname+".fid",dic,sim_data,overwrite=True)

print(outname+".fid completed")