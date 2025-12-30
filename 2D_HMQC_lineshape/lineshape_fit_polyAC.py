# -*- coding: utf-8 -*-
"""
Created on Sun Feb 16 15:06:16 2020

@author: toyam
"""
## R2 = pi*FWHM(Hz)

import glob
import os
import numpy as np
import matplotlib.pyplot as plt
import nmrglue as ng
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from lmfit import minimize, Parameters

####################################
# Function
####################################

# Note this function is NOT normalized so A cannot be used to compare between signals.
def Lor(A,ax_hz,C,W):
    return A*ng.analysis.lineshapes1d.sim_lorentz_fwhm(ax_hz,C,W)


####################################
# Output data frame
####################################
   
os.makedirs("./analysis/", exist_ok=True)

col1 = ['kex','A_int','A_height','A_width','A_center','C_int','C_height','C_width','C_center']

out_df = pd.DataFrame(columns=col1)
pdf = PdfPages('./analysis/plot_fitting.pdf')

####################################
# Input data set
####################################

datalist = glob.glob(os.path.join("./ft2", "*.ft2"))
sorted_list = sorted(datalist, key=lambda x: int(x.split('sim_')[1].split('.ft2')[0]))

file_names = [os.path.basename(f) for f in sorted_list]

# Region to display
Hhigh = 1.5
Hlow = 1.0

# Threshold ppm values
threshold_1H = 1.26
threshold_13C = 17.1

fig1 = plt.figure(figsize=(7,4))

for file in sorted_list:
    
    filename= os.path.basename(file)
    kex = filename.split("_")[1].split(".")[0]

    dic,data=ng.pipe.read(file)
    udicg = ng.pipe.guess_udic(dic,data)
    print (udicg)
    
    # Axis1 (direct)
    udic_0=ng.pipe.make_uc(dic,data,dim=0)
    udic_1=ng.pipe.make_uc(dic,data,dim=1)
    ax0_array=udic_0.ppm_scale()
    ax1_array=udic_1.ppm_scale()
    ax1_hz=udic_1.hz_scale()
    sfo1 = udicg[1]["obs"]
    
    thresholdH = udic_1(str(threshold_1H)+"ppm")
    thresholdC = udic_0(str(threshold_13C)+"ppm")
    
    # Find peak top greater than 1H threshold
    sub_gt = data[thresholdC+1:, thresholdH+1:]   
    max_idx_gt = np.unravel_index(np.argmax(sub_gt), sub_gt.shape)
    max_idx_gt = (max_idx_gt[0] + thresholdC + 1, max_idx_gt[1] + thresholdH + 1)

    # Find peak top smaller than 1H threshold
    sub_lt = data[:thresholdC, :thresholdH] 
    max_idx_lt = np.unravel_index(np.argmax(sub_lt), sub_lt.shape)
    max_idx_lt = (max_idx_lt[0], max_idx_lt[1])
    
    Aidx = max_idx_gt[0]
    Cidx = max_idx_lt[0]
    Hidx = [udic_1(str(Hhigh)+"ppm"),udic_1(str(Hlow)+"ppm")]
 
    # Trim data
    dataA = data[Aidx][Hidx[0]:Hidx[1]]
    dataC = data[Cidx][Hidx[0]:Hidx[1]]
    
    ax1_array = ax1_array[Hidx[0]:Hidx[1]]
    ax1_hz = ax1_hz[Hidx[0]:Hidx[1]]
    
    ####################################
    # Define the Position of the signal
    ####################################
    
    fit_params = Parameters()
    
    
    fit_params.add('A',value=1400,vary=True)
    fit_params.add('W',value=10,vary=True,min=0)
    
    # polyA
    fit_params.add('C_A',value=720,vary=True)
    
    # polyC
    fit_params.add('C_C',value=760,vary=True)
    
    ####################################
    # Fitting
    ####################################
    
    param = []
    param.append(kex)
    
    for j in ["A","C"]:
      
        if j =="A":
        
            def objective(fit_params):
                
                A = fit_params['A']
                C = fit_params['C_A'] 
                W = fit_params['W'] 
                
                I = Lor(A,ax1_hz,C,W)
                
                return dataA-I
            result = minimize(objective,fit_params,method="leastsq")   
            
            opt_params = result.params
            opt_A = opt_params["A"].value 
            opt_C = opt_params["C_A"].value 
            opt_W = opt_params["W"].value 
            
            I_sim = Lor(opt_A,ax1_hz,opt_C,opt_W)
            
            param = param + [np.sum(I_sim),opt_A, opt_W, opt_C]
            ax1 = fig1.add_subplot(121)
            
            ax1.plot(ax1_hz/sfo1,dataA,label="Exp",color="navy")
            ax1.plot(ax1_hz/sfo1,I_sim, label="Fit (sim)", ls="--",color="tomato")
            
            ax1.set_title("$k_{ex}$ = "+str(kex)+" $s^{-1}$, polyA "+str(round(ax0_array[Aidx],3))+" ppm")
            ax1.set_ylabel("Intensity",fontsize=12)
            ax1.set_xlabel("1H [ppm]",fontsize=12)
            ax1.legend()
                
        elif j =="C":
        
            def objective(fit_params):
                
                A = fit_params['A']
                C = fit_params['C_C'] 
                W = fit_params['W'] 
                
                I = Lor(A,ax1_hz,C,W)
                
                return dataC-I
        
            result = minimize(objective,fit_params,method="leastsq")   
            
            opt_params = result.params
            opt_A = opt_params["A"].value 
            opt_C = opt_params["C_C"].value 
            opt_W = opt_params["W"].value 
            
            I_sim = Lor(opt_A,ax1_hz,opt_C,opt_W)
            
            param = param + [np.sum(I_sim),opt_A, opt_W, opt_C]
            ax2 = fig1.add_subplot(122)
            ax2.plot(ax1_hz/sfo1,dataC,label="Exp",color="navy")
            ax2.plot(ax1_hz/sfo1,I_sim, label="Fit (sim)", ls="--",color="dodgerblue")
            
            ax2.set_title("$k_{ex}$ = "+str(kex)+" $s^{-1}$, polyC "+str(round(ax0_array[Cidx],3))+" ppm")
            ax2.set_ylabel("Intensity",fontsize=12)
            ax2.set_xlabel("1H [ppm]",fontsize=12)
            ax2.legend()
    
    plt.tight_layout()
    pdf.savefig()
    plt.clf()
        
    tmp_se = pd.Series(param,index=out_df.columns)
    out_df = pd.concat([out_df, pd.DataFrame([tmp_se])], ignore_index=True)
    
pdf.close()
plt.close("all")

out_df.to_csv("./analysis/fitresult.csv")
