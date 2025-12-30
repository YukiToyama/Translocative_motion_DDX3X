# -*- coding: utf-8 -*-
"""
Created on Thu Oct 10 08:42:14 2019

@author: toyam
"""
import numpy as np
import scipy as sp
import matplotlib.pyplot as plt


def exsy(kAB,kBA,RA,RB,t):  
    Aeq =  kBA/(kAB+kBA)    
    Beq =  kAB/(kAB+kBA)
    a11 = RA + kAB
    a12 = -kBA
    a21 = -kAB
    a22 = RB + kBA
    rhamda1 = 0.5*((a11+a22)+((a11-a22)**2+4*kAB*kBA)**0.5)
    rhamda2 = 0.5*((a11+a22)-((a11-a22)**2+4*kAB*kBA)**0.5)
    IAA = Aeq*(-1*(rhamda2-a11)*np.exp(-rhamda1*t)+(rhamda1-a11)*np.exp(-rhamda2*t))/(rhamda1-rhamda2)
    IBB = Beq*(-1*(rhamda2-a22)*np.exp(-rhamda1*t)+(rhamda1-a22)*np.exp(-rhamda2*t))/(rhamda1-rhamda2)
    IAB = Aeq*(a21*np.exp(-rhamda1*t)-a21*np.exp(-rhamda2*t))/(rhamda1-rhamda2)
    IBA = Beq*(a12*np.exp(-rhamda1*t)-a12*np.exp(-rhamda2*t))/(rhamda1-rhamda2)
    return IAA, IBB, IAB, IBA  
 
# A -> Free, B-> Bound
opt_RA = 20.2
opt_RB = 16.3
pB = 0.5

threshold_A = 0.037322638
threshold_B = 0.022951882

tmix = 0.05

kexlist = np.linspace(0,10,1000)
cplist_AA = np.zeros(len(kexlist))
cplist_BB = np.zeros(len(kexlist))

for i in range(len(kexlist)):
    opt_kAB = kexlist[i]*pB
    opt_kBA = kexlist[i]*(1-pB)
    AA_sim, BB_sim, AB_sim, BA_sim = exsy(opt_kAB,opt_kBA,opt_RA,opt_RB,tmix)
    cplist_AA[i] = AB_sim/AA_sim
    cplist_BB[i] = AB_sim/BB_sim


idxA = np.nanargmin(abs(cplist_AA-threshold_A))
idxB = np.nanargmin(abs(cplist_BB-threshold_B))

print(kexlist[idxA])
print(kexlist[idxB])

# Ploting
fig1 = plt.figure(figsize=(2,4),dpi=300)
ax1 = fig1.add_subplot(211)

ax1.plot(kexlist,cplist_AA, c="black",linewidth=0.75)
ax1.plot([0,kexlist[idxA],kexlist[idxA]],[threshold_A,threshold_A,0],color="tomato",ls="--",linewidth=0.5)

ax1.set_title("$I_{UB}/I_{UU}$, $t_{mix} =$" + str(round(tmix*1000,2))+" [ms]",fontsize=6) 
ax1.set_ylim(0,0.08)
ax1.set_xlim(0,3)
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

ax1 = fig1.add_subplot(212)

ax1.plot(kexlist,cplist_BB, c="black",linewidth=0.75)
ax1.plot([0,kexlist[idxB],kexlist[idxB]],[threshold_B,threshold_B,0],color="tomato",ls="--",linewidth=0.5)

ax1.set_title("$I_{UB}/I_{BB}$, $t_{mix} =$" + str(round(tmix*1000,2))+" [ms]",fontsize=6) 
ax1.set_ylim(0,0.08)
ax1.set_xlim(0,3)
ax1.set_ylabel("Intensity ratio", size=6)
ax1.set_xlabel("$k_{ex}$ [s$^{-1}$]", size=6)
ax1.spines[ 'top' ].set_linewidth( 0 )
ax1.spines[ 'left' ].set_linewidth( 0.5 )
ax1.spines[ 'right' ].set_linewidth( 0 )
ax1.spines[ 'bottom' ].set_linewidth( 0.5 )
ax1.tick_params(direction='out',axis='both',length=2.5,width=0.5,grid_alpha=0.3,bottom=True,top=False,left=True,right=False,labelsize=6)
ax1.locator_params(axis='x',nbins=5)
ax1.locator_params(axis='y',nbins=4)
#pdf.close()

plt.tight_layout()
plt.savefig("M221_zz_threshold.pdf",transparent=True)


    
 