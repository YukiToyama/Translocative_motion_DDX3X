# -*- coding: utf-8 -*-
"""
Created on Thu Jun 12 15:10:51 2025

@author: toyama
"""

import numpy as np
from scipy import optimize as opt
import pandas as pd
from functools import partial
import matplotlib.pyplot as plt

from lmfit import minimize, Parameters, fit_report

############################
## Import data
############################

dataset = "core_polyU"
df = pd.read_csv(dataset+".csv")

data_array = np.transpose(df.to_numpy())

RNAconc = 50E-9 # Total RNA concentration

conc = data_array[0]
ave = np.mean(data_array[1:],axis=0)
std = np.std(data_array[1:],axis=0)


##############################
# Functions
##############################

def ffs_complex(q,p):
    
    # Unpack variables and constants
    # L: free ligand, P: free protein, PL: protein-ligand complex
    # PT: total protein concentration, LT: total ligand concentration
    # Kd: dissociation constant, n: Hill coefficient
    
    L, P, PL = p # Variables
    PT, LT, Kd, n = q # Constants
    
    # Equations have to be set up as equal to 0
    eq1 = -PT + P + PL        # Protein equation
    eq2 = -LT + L + PL        # Ligand equation
    eq3 = L*P**n - PL*Kd**n
    return [eq1, eq2, eq3]

# Function to calculate the molar concentration terms.
# conc needs to be an array.
def modelcalc(conc,LT,Kd,n):
    
    L = np.zeros(len(conc))
    P = np.zeros(len(conc))
    PL = np.zeros(len(conc))
    
    for i in range(len(conc)):
        p = [LT,conc[i],1e-9]
        q = [conc[i],LT,Kd,n]
        ffs_partial = partial(ffs_complex,q)
        # Solutions are ordered according to how the initial guess vector is arranged
        L[i],P[i],PL[i] = opt.root(ffs_partial,p,method='lm').x
    
    return PL/LT

def onesite(conc,LT,Kd):
    return (conc + LT + Kd - ((conc - LT + Kd)**2 + 4*Kd*LT)**0.5)/(2*LT)
    
    
#########################
## Define parameters minimize function
#########################

## Global parameter
fit_params = Parameters()
fit_params.add('Kd',value=1e-7)


def objective(fit_params):
   
    Kd = fit_params['Kd']
    
    return onesite(conc,RNAconc,Kd) - ave

#########################
## Fitting
#########################

result = minimize(objective,fit_params,method="leastsq")   
print(fit_report(result))

opt_params = result.params
opt_Kd = opt_params["Kd"].value 
std_Kd = opt_params["Kd"].stderr

concsim = np.logspace(-8.5,-4)

#########################
## Output
#########################


fig1 = plt.figure(figsize=(2.2,1.8))
ax1 = fig1.add_subplot(111)

#for i in range(len(data_array[1:])):
#    ax1.plot(conc,data_array[1:][i],marker='o',linewidth=0,color="white",markersize=2,markeredgewidth=0.5,markeredgecolor="skyblue")
ax1.errorbar(conc,ave,yerr=std,fmt='o',capsize=2,markersize=1.5,elinewidth=0.5,capthick=0.5,color="navy")
ax1.plot(concsim,onesite(concsim,RNAconc,opt_Kd),linewidth=0.5,color="navy")

ax1.set_title(dataset,fontsize=6)
ax1.set_xlabel("Concentration [M]",fontsize=6)
ax1.set_ylabel("Bound fraction",fontsize=6)
ax1.set_ylim(-0.1,1.2)
ax1.set_xlim(10**-8.5,10**-4)

ax1.text(0.05,0.8,"$K_d$ = " + str(round(opt_Kd*1E6,3)) +" $\\pm$ " + str(round(std_Kd*1E6,3)) + " [$\\mu$M]\n" ,transform=ax1.transAxes,fontsize=6)

ax1.tick_params(which='major',direction='out',axis='both',length=3.5,width=0.5,grid_alpha=0.3,bottom=True,top=False,left=True,right=False,labelsize=6)
ax1.tick_params(which='minor',direction='out',axis='both',length=2,width=0.5,grid_alpha=0.3,bottom=True,top=False,left=True,right=False,labelsize=6)

ax1.spines['top'].set_linewidth(0.0)
ax1.spines['right'].set_linewidth(0.0)
ax1.spines['left'].set_linewidth(0.5)
ax1.spines['bottom'].set_linewidth(0.5)

ax1.locator_params(axis='x',nbins=6)
ax1.locator_params(axis='y',nbins=6)
ax1.set_xscale('log')
plt.tight_layout()

plt.savefig(dataset+"_fit.pdf")