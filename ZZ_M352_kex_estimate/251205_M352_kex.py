# -*- coding: utf-8 -*-
"""
Created on Thu Oct 10 08:42:14 2019

@author: toyam
"""

import sys
import importlib
import numpy as np
import scipy as sp
import matplotlib.pyplot as plt

import exchange
importlib.reload(exchange)


def exsy(kc,ka,RC,RA,t):
    # construct relaxation matrix
    E7C = np.eye(14)
    E7C[7,7]=E7C[8,8]=E7C[9,9]=E7C[10,10]=E7C[11,11]=E7C[12,12]=E7C[13,13]=0
    E7A = np.eye(14) - E7C
    Gamma = E7C*RC + E7A*RA
    
    # construct exchange matrix
    initial = exchange.initial_sliding(kc,ka)
    initial_C = initial.copy()
    initial_C[7]=initial_C[8]=initial_C[9]=initial_C[10]=initial_C[11]=initial_C[12]=initial_C[13]=0
    initial_A = initial-initial_C
    K = exchange.Ksliding(kc,ka)
    
    # initial state set to C
    Ct = sp.linalg.expm((K-Gamma)*t)@initial_C
    CtoC = np.sum(Ct[0:7])
    CtoA = np.sum(Ct[7:14])
    
    # initial state set to A
    At = sp.linalg.expm((K-Gamma)*t)@initial_A
    AtoC = np.sum(At[0:7])
    AtoA = np.sum(At[7:14])
    return CtoC,AtoA,CtoA,AtoC
    

# A -> Cyt-bound, B-> Ade-bound
# assuming ka = kc, RAzz = RCzz for simplicity
 
opt_RA = 12.5
opt_RB = 12.5

threshold_A = 0.05
threshold_B = 0.05

tmix = 0.05

kexlist = np.linspace(0,20,1000)
cplist_AA = np.zeros(len(kexlist))
cplist_BB = np.zeros(len(kexlist))

for i in range(len(kexlist)):
    opt_kAB = kexlist[i]
    opt_kBA = kexlist[i]
    AA_sim, BB_sim, AB_sim, BA_sim = exsy(opt_kAB,opt_kBA,opt_RA,opt_RB,tmix)
    
    cplist_AA[i] = AB_sim/AA_sim
    cplist_BB[i] = AB_sim/BB_sim


idxA = np.nanargmin(abs(cplist_AA-threshold_A))
idxB = np.nanargmin(abs(cplist_BB-threshold_B))

print(kexlist[idxA])
print(kexlist[idxB])

# Ploting
fig1 = plt.figure(figsize=(2,2),dpi=300)
ax1 = fig1.add_subplot(111)

ax1.plot(kexlist,cplist_AA, c="black",linewidth=0.75)
ax1.plot([0,kexlist[idxA],kexlist[idxA]],[threshold_A,threshold_A,0],color="tomato",ls="--",linewidth=0.5)

ax1.set_title("$I_{cross}/I_{diag}$, $t_{mix} =$" + str(round(tmix*1000,2))+" [ms]",fontsize=6) 
ax1.set_ylim(0,0.08)
ax1.set_xlim(0,20)
ax1.set_ylabel("Intensity ratio", size=6)
ax1.set_xlabel("$k_{ex}$ [s$^{-1}$]", size=6)
ax1.spines[ 'top' ].set_linewidth( 0 )
ax1.spines[ 'left' ].set_linewidth( 0.5 )
ax1.spines[ 'right' ].set_linewidth( 0 )
ax1.spines[ 'bottom' ].set_linewidth( 0.5 )
ax1.tick_params(direction='out',axis='both',length=2.5,width=0.5,grid_alpha=0.3,bottom=True,top=False,left=True,right=False,labelsize=6)
ax1.locator_params(axis='x',nbins=5)
ax1.locator_params(axis='y',nbins=4)

plt.tight_layout()

plt.tight_layout()
plt.savefig("M352_zz_threshold.pdf",transparent=True)

