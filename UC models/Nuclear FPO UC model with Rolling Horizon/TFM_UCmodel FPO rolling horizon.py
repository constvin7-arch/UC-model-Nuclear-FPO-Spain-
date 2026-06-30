

"""
===============================================================================

- Title        : Yearly Unit Commitment prototype (mUC) with nuclear FPO and rolling horizon 
- Authors      : Constant Chauvin, Javier García Gonzalez
- Affiliation  : Institute for Research in Technology (IIT), ICAI School of Engineering, Comillas Pontifical University, Madrid, Spain.
- Date Created : [29/06/2025]
- Last Updated : [29/06/2025]
- Version      : [v1.0]

Description  :
    This script solves an Unit Commitment optimization model using Pyomo and Gurobi. It will optimize on a weekly horizon, an electrical system composed of a dataset extracted from real data from the 2024 Spanish Electric system.

-------------------------------------------------------------------------------
License:
    This program is open source and uses the Gurobi solver, which is requires a licence.

-------------------------------------------------------------------------------
===============================================================================
"""


##################################################
# Import packages
import sys
import csv
import math
import os

os.environ["GRB_LICENSE_FILE"] = r""

import numpy as np
import pandas as pd
import pyomo.environ as pyo
from pyomo.environ import Var
from pyomo.environ import value
from pyomo.opt import SolverFactory
from pyomo.core import TransformationFactory
# import highspy
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from collections import defaultdict
from pathlib import Path
import pickle
import gurobipy as gp
from gurobipy import GRB


# General parameters
## folders names
input_folder  = Path().resolve() / "Rolling Horizon Flex (4 weeks)"
print("Input folder :",input_folder)
output_folder = Path().resolve()  / "Rolling Horizon Flex (4 weeks)/Outputs"
print("Output folder :",output_folder)

# How to aggregate the results
    # "unit", by unit no aggregation
    # "tech" by technology
Groupby = "tech"

## solver definitions
SolverName = 'gurobi' 

opt = SolverFactory(SolverName)

opt.options["Seed"] = 42 
# opt.options['MIPFocus'] = 1
opt.options['Heuristics'] = 0.5
#opt.options['WarmStart'] = 1


## We define the options of the solver (this depends on the solver you are using)
opt.options['MIPGap'] = 0.01 # Gurobi option for relative gap

############################################



###########################################
# Model definition

## We define an abstract model
mUC = pyo.AbstractModel()

# Sets of the abstract model
mUC.p  = pyo.Set() #time periods (hours)
mUC.w  = pyo.Set() #weeks
mUC.g  = pyo.Set() #Nuclear plants
mUC.psi = pyo.Set() #FPO manoeuvres
mUC.iota = pyo.Set() #FPO subperiods
mUC.t  = pyo.Set() #thermal generation plants (Coal and CCGT)
mUC.h  = pyo.Set() #Hydro generation plants
mUC.r  = pyo.Set() #Renewable plants


## Parameters of the abstract model
    #General
mUC.week_of = pyo.Param(mUC.p, within=pyo.Any,doc ="Mapping between hours and weeks")
mUC.pD_p = pyo.Param(mUC.p, doc ="demand per time period [MW]") 
mUC.pENSCost = pyo.Param(within=pyo.NonNegativeReals, doc='Energy not supplied cost [EUR/MW]') 
mUC.pUpR_p = pyo.Param(mUC.p, doc = 'Upward reserve requirement [MW]')
mUC.pDwR_p = pyo.Param(mUC.p, doc = 'Downward reserve requirement [MW]')
mUC.pRNSCost = pyo.Param(within=pyo.NonNegativeReals, doc='Cost of non served reserve [€/MW]') 
mUC.pCO2Cost = pyo.Param(within=pyo.NonNegativeReals, doc= "CO2 emission cost [EUR / tCO2]") 
mUC.pCO2Cap = pyo.Param(within=pyo.NonNegativeReals, doc='Global CO2 emission cap [tCO2]')


    #Nuclear unit
mUC.p_q_max_g = pyo.Param(mUC.g, doc = "Nominal power base-load [MW]") 
mUC.p_alpha_g = pyo.Param(mUC.g, doc = "variable generation cost [EUR/MW]") 
mUC.p_beta_g = pyo.Param(mUC.g, doc = "Fixed commitment cost [EUR]")
mUC.p_q_hat_g = pyo.Param(mUC.psi, doc = "Modulation of the manoeuvre [p.u.]") 
mUC.p_RU_g = pyo.Param(mUC.psi, mUC.iota, doc = "Modulation step during the ramp-up phase [p.u.]") 
mUC.p_RD_g = pyo.Param(mUC.psi, mUC.iota, doc = "Modulation step during the ramp-down phase [p.u.]")
mUC.p_TU_g = pyo.Param(mUC.psi, doc = "Ramp-up phase duration [h]") 
mUC.p_TD_g = pyo.Param(mUC.psi, doc = "Ramp-down phase duration [h]")
mUC.p_kappa_g = pyo.Param( mUC.psi, doc = "Start-up cost (only for shut-down manoeuvre) [€]")
mUC.p_theta_g = pyo.Param( mUC.psi, doc = "Shut-down cost (only for shut-down manoeuvre) [€]") 
mUC.p_Tmin_FPO_ON_g = pyo.Param( mUC.psi, doc = "Minimum time of a manoeuvre [h]")
mUC.p_Tmin_FPO_OFF_g = pyo.Param( mUC.psi, doc = "Minimum time between two manoeuvres [h]") 
mUC.p_mode_g = pyo.Param(mUC.g, within = pyo.Integers ,doc = 'CO2 Emission rate [tCO2/MWh]')
mUC.p_q0_g = pyo.Param(mUC.g, doc = 'Initial generation power [MW]') 


    #Thermal unit
mUC.p_q_max_t = pyo.Param(mUC.t, doc = "Maximum generation power [MW]") 
mUC.p_q_min_t = pyo.Param(mUC.t, doc = "Minimum generation power [MW]") 
mUC.p_alpha_t = pyo.Param(mUC.t, mUC.p, doc = "variable generation cost [EUR/MW]") 
mUC.p_beta_t = pyo.Param(mUC.t, doc = "Fixed commitment cost [EUR]")
mUC.p_kappa_t = pyo.Param(mUC.t, doc = "Start-up cost [EUR]")
mUC.p_theta_t = pyo.Param(mUC.t, doc = "Shut-down cost [EUR]") 
mUC.p_rs_t = pyo.Param(mUC.t, doc = "Up Ramp rate limit [MW/h]") 
mUC.p_rb_t = pyo.Param(mUC.t, doc = "Down Ramp rate limit [MW/h]") 
mUC.p_Tmin_ON_t = pyo.Param(mUC.t, doc = "Minimum ON time [h]") 
mUC.p_Tmin_OFF_t = pyo.Param(mUC.t, doc = "Minimum OFF time [h]") 
mUC.p_tau_t = pyo.Param(mUC.t, doc = 'CO2 Emission rate [tCO2/MWh]')
mUC.p_mode_t = pyo.Param(mUC.t, within = pyo.Integers ,doc = 'CO2 Emission rate [tCO2/MWh]')
mUC.p_u0_t = pyo.Param(mUC.t, within = pyo.Binary, default = 0 ,doc = 'Commitment mode, 0 : Not available, 1 : Normal, 2 : Must run') 
mUC.p_delta_q0_t = pyo.Param(mUC.t, doc = 'Initial generation power above the minimum stable load [MW]') 
   
    #Hydro unit
mUC.p_q_max_h = pyo.Param(mUC.h, mUC.p, doc = "Maximum generation power for period p [MW]")
mUC.p_q_min_h = pyo.Param(mUC.h,  mUC.p, doc = "Minimum generation power for period p[MW]") 
mUC.p_b_max_h = pyo.Param(mUC.h, doc = "Maximum pumping power [MW]")
mUC.p_E_h = pyo.Param(mUC.h, mUC.w, doc = "Total energy to be used during the week w [MWh]") 
mUC.p_B_h = pyo.Param(mUC.h, mUC.w, doc = "Total energy to be pumped during the week w  [MWh]") 


    #Renewables
mUC.p_a_r = pyo.Param(mUC.r, mUC.p, doc = "Maximum renewable generation  availability [MW]") 


## Variables of the abstract model
    #General
mUC.vENS  = pyo.Var(mUC.p,domain=pyo.NonNegativeReals, doc='energy not supplied  [MW] ')
mUC.vEXC  = pyo.Var(mUC.p,domain=pyo.NonNegativeReals, doc='Excess of power  [MW] ')
mUC.v_urns_p  = pyo.Var(mUC.p,domain=pyo.NonNegativeReals, doc='Non served upward reserve [MW]')
mUC.v_drns_p  = pyo.Var(mUC.p,domain=pyo.NonNegativeReals, doc='Non served downward reserve [MW]')

    #Nuclear unit
mUC.v_x_g = pyo.Var(mUC.g, mUC.p, domain=pyo.NonNegativeReals, doc='Modulation below rated power [MW] ')
mUC.v_u_g = pyo.Var(mUC.g, mUC.p, domain=pyo.Binary, doc='Commitment state (binary variable)  ')
mUC.v_rud_g = pyo.Var(mUC.g, mUC.psi, mUC.p, domain=pyo.Binary, doc='Ramp-up decision (binary variable)  ')
mUC.v_rdd_g = pyo.Var(mUC.g, mUC.psi, mUC.p, domain=pyo.Binary, doc='Ramp-down decision (binary variable)  ')
mUC.v_m_g = pyo.Var(mUC.g, mUC.psi, mUC.p, domain=pyo.Binary, doc='FPO manoeuvre state (binary variable)  ')

    #Thermal unit
mUC.v_q_t = pyo.Var(mUC.t, mUC.p, domain=pyo.NonNegativeReals, doc='Power generated   [MW]  ')
mUC.v_delta_q_t = pyo.Var(mUC.t, mUC.p, domain=pyo.NonNegativeReals, doc='Power above the minimum stable load [MW]  ')
mUC.v_u_t = pyo.Var(mUC.t, mUC.p, domain=pyo.Binary, doc='Commitment state (binary variable)  ')
mUC.v_y_t = pyo.Var(mUC.t, mUC.p, domain=pyo.Binary, doc='Start-up decision (binary variable)  ')
mUC.v_z_t = pyo.Var(mUC.t, mUC.p, domain=pyo.Binary, doc='Shut-down decision (binary variable)  ')

    #Hydro unit
mUC.v_q_h = pyo.Var(mUC.h, mUC.p, domain=pyo.NonNegativeReals, doc='Power generated   [MW]  ')
mUC.v_b_h = pyo.Var(mUC.h, mUC.p, domain=pyo.NonNegativeReals, doc='Pumping consumption   [MW]  ')

    #Renewables
mUC.v_q_r = pyo.Var(mUC.r, mUC.p, domain=pyo.NonNegativeReals, doc='Power generated   [MW] ')

    # Model costs 
mUC.vGenCost = pyo.Var( domain=pyo.NonNegativeReals, doc='Total generation cost [EUR]')
mUC.vENSCost = pyo.Var( domain=pyo.NonNegativeReals, doc='Total ENS and Excess energy Cost [EUR]')
mUC.vRNSCost = pyo.Var( domain=pyo.NonNegativeReals, doc='Total Unserved reserve requirement Cost [EUR]')
mUC.vCO2Cost = pyo.Var( domain=pyo.NonNegativeReals, doc='Total CO2 cost [EUR]')


## Costs 
    # Total CO2 emission Cost [EUR]
def eCO2Cost(model):
  return model.vCO2Cost == sum(model.pCO2Cost*model.p_tau_t[t]*model.v_q_t[t,p] for t in model.t for p in model.p)
mUC.eCO2Cost = pyo.Constraint(rule=eCO2Cost)

    # Total generation  Cost [EUR]
def eGenCost(model):
  return model.vGenCost == sum(model.p_beta_t[t]*model.v_u_t[t,p] +
                               model.p_kappa_t[t]*model.v_y_t[t,p] + 
                               model.p_theta_t[t]*model.v_z_t[t,p] +
                               model.p_alpha_t[t,p]*model.v_q_t[t,p] 
                               for t in model.t for p in model.p
                               ) + sum(model.p_beta_g[g]*model.v_u_g[g,p] +
                                       sum(model.p_kappa_g[psi]* model.v_rud_g[g,psi,p]+
                                           model.p_theta_g[psi]* model.v_rdd_g[g,psi,p]
                                           for psi in model.psi) + 
                               model.p_alpha_g[g]*(model.p_q_max_g[g] * model.v_u_g[g,p] - model.v_x_g[g,p])
                               for g in model.g for p in model.p
                               )
mUC.eGenCost = pyo.Constraint(rule=eGenCost)

    # Total ENS and Excess energy Cost [EUR]
def eENSCost(model):
  return model.vENSCost == sum(model.pENSCost*(model.vENS[p] + model.vEXC[p]) for p in model.p)
mUC.eENSCost = pyo.Constraint(rule=eENSCost)

    # Total Unserved reserve requirement Cost [EUR]
def eRNSCost(model):
  return model.vRNSCost == sum(model.pRNSCost*(model.v_urns_p[p] + model.v_drns_p[p]) for p in model.p)
mUC.eRNSCost = pyo.Constraint(rule=eRNSCost)

## Objective function of the abstract model
def eTotalCost(model):
  return   model.vCO2Cost + model.vENSCost + model.vGenCost + model.vRNSCost
mUC.eTotalCost = pyo.Objective(rule=eTotalCost)


## Constraints
    # Power balance constraint [MW]
def eBalance(model,p):
  return (sum((model.p_q_max_g[g]*model.v_u_g[g,p] - model.v_x_g[g,p])   for g in model.g) +
          sum(model.v_q_t[t,p] for t in model.t) +
          sum(model.v_q_h[h,p] for h in model.h) -
          sum(model.v_b_h[h,p] for h in model.h) +
          sum(model.v_q_r[r,p] for r in model.r) +
          model.vENS[p] - model.vEXC[p]) == model.pD_p[p]
mUC.eBalance = pyo.Constraint(mUC.p,rule=eBalance)

    # Reserve requirement constraint [MW]
def eUpReserve(model,p):
  return  sum(model.p_q_max_t[t]*model.v_u_t[t,p] - model.v_q_t[t,p] for t in model.t) + sum(model.p_q_max_h[h,p] - model.v_q_h[h,p] for h in model.h) + model.v_urns_p[p] >= model.pUpR_p[p]
mUC.eUpReserve = pyo.Constraint(mUC.p,rule=eUpReserve)

def eDwReserve(model,p):
      return + sum(model.v_q_t[t,p] - model.p_q_min_t[t]*model.v_u_t[t,p]  for t in model.t) + sum(model.v_q_h[h,p] - model.p_q_min_h[h,p] for h in model.h) + model.v_drns_p[p] >= model.pDwR_p[p]
mUC.eDwReserve = pyo.Constraint(mUC.p,rule=eDwReserve)

    # Max generation constraint [MW]

def eMaxProd_t(model,t,p):
      return model.v_q_t[t,p] <= model.p_q_max_t[t] * model.v_u_t[t,p]
mUC.eMaxProd_t = pyo.Constraint(mUC.t,mUC.p,rule=eMaxProd_t)

def eMaxProd_h(model,h,p):
      return model.v_q_h[h,p] <= model.p_q_max_h[h,p] 
mUC.eMaxProd_h = pyo.Constraint(mUC.h,mUC.p,rule=eMaxProd_h)

def eMaxProd_r(model,r,p):
      return model.v_q_r[r,p] <=  model.p_a_r[r,p]
mUC.eMaxProd_r = pyo.Constraint(mUC.r,mUC.p,rule=eMaxProd_r)

    # Minimum generation constraint [MW]
def eMinProd_t(model,t,p):
      return - model.v_q_t[t,p] <= - model.p_q_min_t[t] * model.v_u_t[t,p]
mUC.eMinProd_t = pyo.Constraint(mUC.t,mUC.p,rule=eMinProd_t)

def eMinProd_h(model,h,p):
      return - model.v_q_h[h,p] <= - model.p_q_min_h[h,p] 
mUC.eMinProd_h = pyo.Constraint(mUC.h,mUC.p,rule=eMinProd_h)

    # Max pumping constraint [MW]
def eMaxPump_h(model,h,p):
      return model.v_b_h[h,p] <= model.p_b_max_h[h] 
mUC.eMaxPump_h = pyo.Constraint(mUC.h,mUC.p,rule=eMaxPump_h)

    # Commitment decision
def eCommitmentMode_g(model,g,p):
      if model.p_mode_g[g] == 0: # Plant is not available
            return model.v_u_g[g, p] == 0
      else:                      # Must run mode
            return model.v_u_g[g, p] == 1
mUC.eCommitmentMode_g = pyo.Constraint(mUC.g, mUC.p, rule=eCommitmentMode_g)

def eCommitmentMode_t(model,t,p):
      if model.p_mode_t[t] == 0: # Plant is not available
            return model.v_u_t[t, p] == 0
      elif model.p_mode_t[t] == 2: # Must run mode
            return model.v_u_t[t, p] == 1
      else :
           return pyo.Constraint.Skip 
mUC.eCommitmentMode_t = pyo.Constraint(mUC.t, mUC.p, rule=eCommitmentMode_t)

def eCommitmentDec(model, t, p):
    if p == model.p.first():
        if p == 1:
            return model.v_u_t[t, p] == model.p_u0_t[t] + model.v_y_t[t, p] - model.v_z_t[t, p]
        else: 
            return pyo.Constraint.Skip
    else:
        p_prev = model.p.prev(p)
        return model.v_u_t[t, p] == model.v_u_t[t, p_prev] + model.v_y_t[t, p] - model.v_z_t[t, p]
mUC.eCommitmentDec = pyo.Constraint(mUC.t, mUC.p, rule=eCommitmentDec)


def eStartUpOrShutdown(model, t, p):
  return model.v_y_t[t, p] + model.v_z_t[t, p] <= 1
mUC.eStartUpOrShutdown = pyo.Constraint(mUC.t, mUC.p, rule=eStartUpOrShutdown)


    # Nuclear FPO
def eModulationWhenStartedUp(model, g, p):
     return model.v_x_g[g,p] <= model.p_q_max_g[g]*model.v_u_g[g,p]
mUC.eModulationWhenStartedUp = pyo.Constraint(mUC.g, mUC.p, rule=eModulationWhenStartedUp)



def eModulationValue(model, g, p):
    if p <= 168 or p>= model.p.first() + 168:
        return model.v_x_g[g,p] == model.p_q_max_g[g] * (sum( model.p_q_hat_g[psi]*model.v_m_g[g,psi,p]
                                                        + sum(model.p_RD_g[psi, iota] * model.v_rdd_g[g, psi, p+model.p_TD_g[psi]+1-iota] for iota in range(1, int(pyo.value(model.p_TD_g[psi])) +1) if p+model.p_TD_g[psi]+1-iota < model.p.first() + len(model.p))
                                                        + sum(model.p_RU_g[psi, iota] * model.v_rud_g[g, psi, p+1-iota] for iota in range(1, int(pyo.value(model.p_TU_g[psi]))  +1) if p+1-iota >0) 
                                                        for psi in model.psi))
    else:
        return pyo.Constraint.Skip
mUC.eModulationValue = pyo.Constraint(mUC.g, mUC.p, rule=eModulationValue)

def eMinManoeuvreTime(model, g, psi, p):
  if (p <= 168 or p>= model.p.first() + 168) and (p >  model.p_Tmin_FPO_ON_g[psi]) : 
        return sum(model.v_rdd_g[g,psi,k] for k in range(int(p-model.p_Tmin_FPO_ON_g[psi]+1), int(p)+1))  <= sum(model.v_m_g[g,k,p]  for k in model.psi)
  else :
        return pyo.Constraint.Skip
mUC.eMinManoeuvreTime = pyo.Constraint(mUC.g,  mUC.psi, mUC.p, rule=eMinManoeuvreTime)

def eMinBetweenManoeuvreTime(model, g, psi, p):
  if (p <= 168 or p>= model.p.first() + 168) and (p >  model.p_Tmin_FPO_OFF_g[psi]) : 
        return sum(model.v_rud_g[g,psi,k] for k in range(int(p-model.p_Tmin_FPO_OFF_g[psi]+1), int(p)+1))  <= 1 - sum(model.v_m_g[g,k,p]  for k in model.psi)
  else :
        return pyo.Constraint.Skip
mUC.eMinBetweenManoeuvreTime = pyo.Constraint(mUC.g,  mUC.psi, mUC.p, rule=eMinBetweenManoeuvreTime)


def eManoeuvreDecision(model, g, psi, p):
    if p == model.p.first():
        if p == 1:
            return model.v_m_g[g,psi,p] ==  model.v_rdd_g[g, psi, p] - model.v_rud_g[g, psi, p]
        else : 
            return pyo.Constraint.Skip
    else:
        p_prev = model.p.prev(p)        
        return model.v_m_g[g,psi,p] == model.v_m_g[g,psi,p_prev] + model.v_rdd_g[g, psi, p] - model.v_rud_g[g, psi, p]         
mUC.eManoeuvreDecision = pyo.Constraint(mUC.g, mUC.psi, mUC.p, rule=eManoeuvreDecision)

def eOneSimultaneousManoeuvre(model, g, p):
     return sum(model.v_m_g[g, psi, p] for psi in model.psi)<=1
mUC.eOneSimultaneousManoeuvre = pyo.Constraint(mUC.g, mUC.p, rule=eOneSimultaneousManoeuvre)

def eOneSimultaneousdecision(model, g, psi, p):
     return model.v_rdd_g[g, psi, p] + model.v_rud_g[g, psi, p] <=1
mUC.eOneSimultaneousdecision = pyo.Constraint(mUC.g, mUC.psi, mUC.p, rule=eOneSimultaneousdecision)


    # Other thermal Ramp limits
def ePowerAboveMin(model, t, p):
     return model.v_delta_q_t[t, p] == model.v_q_t[t, p] - model.p_q_min_t[t]*model.v_u_t[t,p]
mUC.ePowerAboveMin = pyo.Constraint(mUC.t, mUC.p, rule=ePowerAboveMin)

def eStartUpPowerAboveMin(model, t, p):
     return model.v_delta_q_t[t, p] <= (model.p_q_max_t[t] - model.p_q_min_t[t])*(model.v_u_t[t, p] - model.v_y_t[t,p])
mUC.eStartUpPowerAboveMin = pyo.Constraint(mUC.t, mUC.p, rule=eStartUpPowerAboveMin)

def eShutdownPowerAboveMin(model, t, p):
     if p == max(model.p):
          return pyo.Constraint.Skip 
     else:
          return model.v_delta_q_t[t, p] <= (model.p_q_max_t[t] - model.p_q_min_t[t])*(model.v_u_t[t, p] - model.v_z_t[t,p+1])
mUC.eShutdownPowerAboveMin = pyo.Constraint(mUC.t, mUC.p, rule=eShutdownPowerAboveMin)

def eRampLimitUp_t(model, t, p):
    if p == model.p.first():
        if p == 1:
            return model.v_delta_q_t[t, p] - model.p_delta_q0_t[t] <= model.p_rs_t[t]      
        else:
            return pyo.Constraint.Skip 
    else:
        p_prev = model.p.prev(p)
        return model.v_delta_q_t[t, p] - model.v_delta_q_t[t, p_prev] <= model.p_rs_t[t]
mUC.eRampLimitUp_t = pyo.Constraint(mUC.t, mUC.p, rule=eRampLimitUp_t)

def eRampLimitDown_t(model, t, p):
    if p == model.p.first():
        if p == 1:
            return model.p_delta_q0_t[t] - model.v_delta_q_t[t, p]  <= model.p_rb_t[t]      
        else:
            return pyo.Constraint.Skip 
    else:
        p_prev = model.p.prev(p)
        return model.v_delta_q_t[t, p_prev] - model.v_delta_q_t[t, p] <= model.p_rb_t[t]         
mUC.eRampLimitDown_t = pyo.Constraint(mUC.t, mUC.p, rule=eRampLimitDown_t)


def eMinONTime_t(model, t, p):

    Tmin = int(model.p_Tmin_ON_t[t])

    if (p > Tmin) and (p <= 168 or p>= model.p.first() + 168):
        return sum(
                    model.v_y_t[t, k] for k in range(int(p-model.p_Tmin_ON_t[t]+1), p)
                    ) <= model.v_u_t[t, p]
    else:
        return pyo.Constraint.Skip    
mUC.eMinONTime_t = pyo.Constraint(mUC.t, mUC.p, rule=eMinONTime_t)


def eMinOFFTime_t(model, t, p):

    Tmin = int(model.p_Tmin_OFF_t[t])

    if (p > Tmin) and (p <= 168 or p>= model.p.first() + 168):
        return sum(
        model.v_z_t[t, k] for k in range(int(p-model.p_Tmin_OFF_t[t]+1), p)
    ) <= 1 - model.v_u_t[t, p] 
    else:
        return pyo.Constraint.Skip       
mUC.eMinOFFTime_t = pyo.Constraint(mUC.t, mUC.p, rule=eMinOFFTime_t)


    # Reservoir modelling 
def eEnergyReservoir(model,h,w):
      return sum(model.v_q_h[h,p] for p in model.p if model.week_of[p]==w) <= model.p_E_h[h,w]
mUC.eEnergyReservoir = pyo.Constraint(mUC.h,mUC.w,rule=eEnergyReservoir)

def ePumpingReservoir(model,h,w):
      return sum(model.v_b_h[h,p] for p in model.p if model.week_of[p]==w) == model.p_B_h[h,w]
mUC.ePumpingReservoir = pyo.Constraint(mUC.h,mUC.w,rule=ePumpingReservoir)

    # Max ENS constraint [MW]
def eENSProd(model,p):
  return model.vENS[p] <= model.pD_p[p]
mUC.eENSProd = pyo.Constraint(mUC.p,rule=eENSProd)

    # CO2 Cap [tCO2]
def eCO2Cap(model):
      return sum(model.p_tau_t[t]*model.v_q_t[t,p] for t in model.t for p in model.p) <= model.pCO2Cap
mUC.eCO2Cap = pyo.Constraint(rule=eCO2Cap)
##################################################



##################################################
# Load data 

# We open a DataPortal to load the data
data_year = pyo.DataPortal()

## We read all the data from different files
### Scalars
data_year.load(filename=str(input_folder.joinpath('scalars.dat')))


### Sets
files_sets = {
    'Data_Demand.csv':  'p',
    'Data_weeks.csv': 'w',
    'Data_nuclear.csv': 'g',
    'Data_nuclear_fpo.csv': 'psi',
    'Data_thermal.csv': 't',
    'Data_hydro.csv':   'h',
    'Data_renew.csv':   'r'
}

for filename, set_name in files_sets.items():
    data_year.load(
        filename=str(input_folder / filename),
        format='set',
        set=set_name
    )

iota_max = pd.read_csv(str(input_folder.joinpath('Data_nuclear_FPO_ramps.csv')))["iota"].max()
data_year.data()['iota'] = {None: list(range(1, iota_max + 1))}


### Parameters
files_params = [
    ('Data_Demand.csv',             'p',            ['pD_p', 'week_of']),
    ('Data_nuclear.csv',            'g',            ["p_q_max_g","p_alpha_g","p_beta_g","p_mode_g","p_q0_g"]),
    ('Data_nuclear_FPO.csv',        'psi',          ["p_q_hat_g","p_TD_g","p_TU_g","p_kappa_g",
                                                    "p_theta_g","p_Tmin_FPO_ON_g","p_Tmin_FPO_OFF_g"]),
    ('Data_nuclear_FPO_ramps.csv',  ['psi','iota'], ["p_RU_g","p_RD_g"]),
    ('Data_thermal.csv',            't',            ["p_q_max_t","p_q_min_t","p_beta_t","p_kappa_t",
                                                    "p_theta_t","p_rs_t","p_rb_t","p_Tmin_ON_t","p_Tmin_OFF_t",
                                                    "p_tau_t","p_mode_t",'p_u0_t', 'p_delta_q0_t']),
    ('Data_thermal_varcost.csv',    ['t','p'],      ["p_alpha_t"]),
    ('Data_hydro.csv',              'h',            ["p_b_max_h"]),
    ('Data_hydro_weekly_prod.csv',  ['h','w'],      ['p_E_h', 'p_B_h']),
    ('Data_hydro_avai.csv',         ['h','p'],      ["p_q_max_h", "p_q_min_h"]),
    ('Data_renew_avai.csv',         ['r','p'],      ["p_a_r"])
]

for filename, index_set, params in files_params:
    data_year.load(
        filename=str(input_folder / filename),
        index=index_set,
        param=params
    )

### Add reserve requirement
downward_reserve_requirement = 0.01 #Proportion of the total demand
if "pDwR_p" not in data_year.data():
    data_year.data()["pDwR_p"] = {}
if data_year.data()["pDwR_p"] == {}:
    for key in data_year.data()["pD_p"]:
        data_year.data()["pDwR_p"][key] = downward_reserve_requirement*data_year.data()["pD_p"][key]

upward_reserve_requirement = 0.02 #Proportion of the total demand
if "pUpR_p" not in data_year.data():
    data_year.data()["pUpR_p"] = {}
if data_year.data()["pUpR_p"] == {}:
    for key in data_year.data()["pD_p"]:
        data_year.data()["pUpR_p"][key] = upward_reserve_requirement*data_year.data()["pD_p"][key]

################################################################################


################################################################################
# Rolling horizon functions 

ns = 'block'

def extract_block_data(data_year, start_week, block_size=4, max_week=52, initial_state=None, memory_size=72):
    """
    Extract from the "data_year" Portal the model input data corresponding to the "block_size" weeks 
    following "start_week", and fix the last "memory_size" periods from initial_state for horizon extended warmstart.
    
    - data_year : DataPortal 
    - start_week : int
    - block_size : int, number of weeks to include
    - memory_size : int, number of periods to fix from previous iteration
    - initial_state : DataPortal containing previous values to fix
    """
    # New data portal 
    data_block = pyo.DataPortal()   
    data_block._data.setdefault(ns, {})

    # List of extracted weeks
    if start_week ==1:
        weeks_block = list(range(start_week, start_week + block_size)) 
        weeks_block = [f"w{w}" for w in weeks_block if w <= max_week]
    else:
        weeks_block = list(range(start_week-1, start_week + block_size)) 
        weeks_block = [f"w{w}" for w in weeks_block if w <= max_week]        

    # Select p indexes corresponding to the time window
    p_block = []
    week_of = data_year.data()['week_of']

    for p in data_year.data()['p'][None]:
        if week_of[p] in weeks_block:
            p_block.append(p)

    # Copy reduced time-dependent sets
    data_block.data(namespace=ns)['w'] = {None: list(weeks_block)}
    data_block.data(namespace=ns)['p'] = {None: list(p_block)}

    # Copy all non time-dependent sets
    for set_name in ['g', 't', 'h', 'r', 'psi', 'iota']:
        if set_name in data_year.data():
            data_block.data(namespace=ns)[set_name] = {None: list(data_year.data()[set_name][None])}

    # Extract p-dependent parameters 
    params_p = [
        'pD_p', 'pDwR_p', 'pUpR_p', 'p_a_r', "p_alpha_t", "week_of", "p_q_max_h", "p_q_min_h", 
    ]
    for param in params_p:
        if param in data_year.data():
            data_block.data(namespace=ns)[param] = {}
            for key, value in data_year.data()[param].items():
                t_index = key[-1] if isinstance(key, tuple) else key
                if t_index in p_block:
                    data_block.data(namespace=ns)[param][key] = value    

    # Extract w-dependent parameters 
    params_w = ['p_E_h', 'p_B_h']
    for param in params_w:
        if param in data_year.data():
            data_block.data(namespace=ns)[param] = {}
            for key, value in data_year.data()[param].items():
                week_index = key[-1]
                if week_index in weeks_block:
                    data_block.data(namespace=ns)[param][key] = value

    # Copy static parameters not yet copied
    for param in data_year.data():
        if param not in data_block.data(namespace=ns):
            data_block.data(namespace=ns)[param] = data_year.data()[param].copy()

    return data_block



ns= 'block'

def solve_block(data_block, memory_values=None, previous_solution=None):
    """
    Solve the optimization model for the "block_data"
    """
    instance_block = mUC.create_instance(data_block,
                                        namespace=ns)

    if memory_values is not None:
        for v_name, v_dict in memory_values.items():

            if hasattr(instance_block, v_name):
                instance_var = getattr(instance_block, v_name)
                for index, val in v_dict.items():
                    if index in instance_var:
                        instance_var[index].fix(val)

    # Warmstart
    if previous_solution is not None:
        for v_name, v_dict in previous_solution.items():

            if hasattr(instance_block, v_name):
                instance_var = getattr(instance_block, v_name)

                for index, val in v_dict.items():
                    if index in instance_var and not instance_var[index].fixed:
                        instance_var[index].value = val


    instance_block_LP = instance_block.clone()

    TransformationFactory('core.relax_integer_vars').apply_to(instance_block_LP)
    

    results = opt.solve(instance_block,
                        warmstart=True,
                        symbolic_solver_labels=True,
                        tee=True
                        )
    

    instance_block_LP.dual = pyo.Suffix(direction=pyo.Suffix.IMPORT)
    opt.solve(instance_block_LP)

    print("Objective function for MILP: ",pyo.value(instance_block.eTotalCost))
    print("Objective function for LP: ",pyo.value(instance_block_LP.eTotalCost))

    return results, instance_block, instance_block_LP

INSTANCE_RESULTS_FOLDER = "instance_results"

DUAL_VARIABLE_FOLDER = "dual_variables"
COSTS_RESULTS_FILE = "costs_results.csv"
GENERATION_RESULTS_FILE = "detailled_gen_results.csv"
MANOEUVRE_RESULTS_FILE = "manoeuvre_results.csv"
PREVIOUS_SOLUTION_FILE = "previous_solution.pkl"

MEMORY_VALUES_FILE = "memory_values_file.pkl"
CHECKPOINT_FILE = "checkpoint_state.csv"


def initialize_checkpoint(instance_data):
    if os.path.exists(output_folder.joinpath(CHECKPOINT_FILE)):
        # Read chekpoint and extract the previous results
        state_df = pd.read_csv(output_folder.joinpath(CHECKPOINT_FILE))
        start_week = state_df["checkpoint_week"].max() + 1

        print(f"Starting from w{start_week}")

    else:
        start_week = 1

        if not os.path.exists(output_folder.joinpath(COSTS_RESULTS_FILE)):
            df = pd.DataFrame(
                columns=["RNS Cost",
                         "ENS Cost",
                         "CO2EmissionCost",
                         "CO2Emissions",
                         "Operation cost",
                         "Non-used renewable generation",
                         "Share of non-used renewable generation"]
            )
            df.index.name = "p"       
            df.to_csv(
                output_folder.joinpath(COSTS_RESULTS_FILE),
                index=True
            )
        if not os.path.exists(output_folder.joinpath(GENERATION_RESULTS_FILE)):
            df = pd.DataFrame(
                columns= list(instance_data.data()["g"][None]) +
                         list(instance_data.data()["t"][None]) +
                         [item for pair in zip(list(instance_data.data()["h"][None]), ["Pumping " + str(h) for h in list(instance_data.data()["h"][None])]) for item in pair] +
                         list(instance_data.data()["r"][None])
            )
            df.index.name = "p"       
            df.to_csv(
                output_folder.joinpath(GENERATION_RESULTS_FILE),
                index=True
            )
        if not os.path.exists(output_folder.joinpath(MANOEUVRE_RESULTS_FILE)):
            df = pd.DataFrame(
                columns= ["x"] + [f"m_{psi}, rdd_{psi}, rud_{psi}" for psi in instance_data.data()["psi"][None]]
            )
            df.index.name = "p"       
            df.to_csv(
                output_folder.joinpath(MANOEUVRE_RESULTS_FILE),
                index=True
            )

    return start_week


# initialize_checkpoint(data_year)

def get_cost_results(instance, start_week, num_hours_to_get = 336):
    df_cost = {}
    
    df_cost["RNS Cost"] = [round(instance.pRNSCost*(instance.v_urns_p[p].value + instance.v_drns_p[p].value), 2) for p in instance.p if ((start_week-1)*168<p and p<=(start_week-1)*168+ num_hours_to_get)]
    df_cost["ENS Cost"] = [round(instance.pENSCost*(instance.vENS[p].value + instance.vEXC[p].value), 2) for p in instance.p if ((start_week-1)*168<p and p<=(start_week-1)*168+ num_hours_to_get)]
    df_cost["CO2EmissionCost"] = [round(sum(instance.pCO2Cost*instance.p_tau_t[t]*instance.v_q_t[t,p].value for t in instance.t), 2) for p in instance.p if ((start_week-1)*168<p and p<=(start_week-1)*168+ num_hours_to_get)]
    df_cost["CO2Emissions"] = [round(sum(instance.p_tau_t[t]*instance.v_q_t[t,p].value for t in instance.t), 2) for p in instance.p if ((start_week-1)*168<p and p<=(start_week-1)*168+ num_hours_to_get)]
    df_cost["Operation cost"] = [round(sum(instance.p_beta_t[t]*instance.v_u_t[t,p].value +
                                           instance.p_kappa_t[t]*instance.v_y_t[t,p].value + 
                                           instance.p_theta_t[t]*instance.v_z_t[t,p].value +
                                           instance.p_alpha_t[t,p]*instance.v_q_t[t,p].value for t in instance.t
                                        ) +
                                        sum(instance.p_beta_g[g]*instance.v_u_g[g,p].value +
                                            instance.p_alpha_g[g]*(instance.p_q_max_g[g] * instance.v_u_g[g,p].value - instance.v_x_g[g,p].value) for g in instance.g), 
                                        2) 
                                for p in instance.p if ((start_week-1)*168<p and p<=(start_week-1)*168+ num_hours_to_get)]
    df_cost["Non-used renewable generation"] = [round(sum(instance.p_a_r[r,p] - instance.v_q_r[r,p].value for r in instance.r), 2) for p in instance.p if ((start_week-1)*168<p and p<=(start_week-1)*168+ num_hours_to_get)]
    df_cost["Share of non-used renewable generation"] = [round(sum(instance.p_a_r[r,p] - instance.v_q_r[r,p].value for r in instance.r)/sum(instance.p_a_r[r,p] for r in instance.r), 2) for p in instance.p if ((start_week-1)*168<p and p<=(start_week-1)*168+ num_hours_to_get)]

    hours = [i+1 for i in range(168*(start_week-1),168*(start_week-1)+ num_hours_to_get )]
    
    df_cost = pd.DataFrame(df_cost, index =hours)
    df_cost.index.name = 'p'
    df_cost = df_cost.mask(df_cost.abs() < 0.1, 0) 
      
    return df_cost

# get_cost_results(instance_block, start_week)

def get_gen_results(instance, start_week, num_hours_to_get = 336):
    # Stock hourly generation results in a csv file
    df_gen = {}

    for g in instance.g.data():
        df_gen[g] = [instance.p_q_max_g[g] *instance.v_u_g[g,p].value - instance.v_x_g[g,p].value for p in instance.p if ((start_week-1)*168<p and p<=(start_week-1)*168+ num_hours_to_get)]
        for i in range(len(df_gen[g])):
            if df_gen[g][i]<0:
                df_gen[g][i] = 0

    for t in instance.t.data():
        df_gen[t] = [instance.v_q_t[t, p].value for p in instance.p if ((start_week-1)*168<p and p<=(start_week-1)*168+ num_hours_to_get)]
        for i in range(len(df_gen[t])):
            if df_gen[t][i]<0:
                df_gen[t][i] = 0

    for h in instance.h.data():
        df_gen[h] = [instance.v_q_h[h, p].value for p in instance.p if ((start_week-1)*168<p and p<=(start_week-1)*168+ num_hours_to_get)]
        df_gen['Pumping '+ h] = [-instance.v_b_h[h, p].value for p in instance.p if ((start_week-1)*168<p and p<=(start_week-1)*168+ num_hours_to_get)]
        for i in range(len(df_gen[h])):
            if df_gen[h][i]<0:
                df_gen[h][i] = 0
            if df_gen['Pumping '+h][i]>0:
                df_gen['Pumping '+h][i] = 0

    for r in instance.r.data():
        df_gen[r] = [instance.v_q_r[r, p].value for p in instance.p if ((start_week-1)*168<p and p<=(start_week-1)*168+ num_hours_to_get)]
        for i in range(len(df_gen[r])):
            if df_gen[r][i]<0:
                df_gen[r][i] = 0

    hours = [i+1 for i in range(168*(start_week-1),168*(start_week-1)+ num_hours_to_get )]
    df_gen = pd.DataFrame(df_gen, index = hours)
    df_gen.index.name = 'p'
    df_gen = df_gen.mask(df_gen.abs() < 0.1, 0)   

    return df_gen


def get_manoeuvre_results(instance, start_week, num_hours_to_get = 336):
    df_maoeuvres = pd.DataFrame()
    hours = [i+1 for i in range(168*(start_week-1),168*(start_week-1)+ num_hours_to_get )]
    df_maoeuvres = pd.DataFrame(df_maoeuvres, index = hours)
    df_maoeuvres.index.name = 'p'
    
    # Modulation
    df_maoeuvres["x"] = [sum(instance.v_x_g[g,p].value for g in instance.g) for p in instance.p if ((start_week-1)*168<p and p<=(start_week-1)*168+ num_hours_to_get)] 
    # Manoeuvres details
    for psi in instance.psi:
        df_maoeuvres["m_"+str(psi)] = [sum(instance.v_m_g[g,psi,p].value for g in instance.g) for p in instance.p if ((start_week-1)*168<p and p<=(start_week-1)*168+ num_hours_to_get)]
        df_maoeuvres["rdd_"+str(psi)] = [sum(instance.v_rdd_g[g,psi,p].value for g in instance.g) for p in instance.p if ((start_week-1)*168<p and p<=(start_week-1)*168+ num_hours_to_get)]  
        df_maoeuvres["rud_"+str(psi)] = [sum(instance.v_rud_g[g,psi,p].value for g in instance.g) for p in instance.p if ((start_week-1)*168<p and p<=(start_week-1)*168+ num_hours_to_get)]
    
    df_maoeuvres = df_maoeuvres.mask(df_maoeuvres.abs() < 0.1, 0)   

    return df_maoeuvres


def get_dual_variables(instance_LP, data_block, start_week, num_hours_to_get = 336):
    # List of constraint to export
    constraints_to_export = [# Put the LP instance 
        instance_LP.eBalance
    ]
    start_p = min(data_block.data(namespace=ns)['p'][None])
    
    # Extract the dual variable from the LP results

    for cons in constraints_to_export:
        dual_rows = []
        if cons.is_indexed(): # If indexed constraint
            for idx in cons:
                if type(idx) == int: 
                    p_index = idx
                else:
                    p_index = idx[-1]

                if start_p ==1:
                    if p_index<=(start_week-1)*168+ num_hours_to_get:  
                        dual_value = instance_LP.dual[cons[idx]]
                        dual_rows.append({
                            
                            "index": idx,         
                            "dual_value": dual_value
                        })
                else:
                    if (start_week-1)*168<p_index and p_index<=(start_week-1)*168+ num_hours_to_get:  
                        dual_value = instance_LP.dual[cons[idx]]
                        dual_rows.append({
                            "index": idx,         
                            "dual_value": dual_value
                        })

        else: # If not indexed constraint
            dual_value = instance_LP.dual[cons]
            dual_rows.append({
                "index": None,
                "dual_value": dual_value
            })

        filename = f"Dual_{cons.name}_w{start_week}_w{start_week+1}.csv"

        with open(output_folder / DUAL_VARIABLE_FOLDER / filename, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["index", "dual_value"])
            writer.writeheader()
            writer.writerows(dual_rows)

    print(f"✔ Dual variables exported in {output_folder / filename}")




def get_previous_solution(instance, data_block, memory_size=168, week_length=336):
    df_prev_sol = {}

    for v in instance.component_objects(Var, active=True):
        df_prev_sol[v.name] = {}
        for index in v:
            pp = index[-1] if isinstance(index, tuple) else index

            if pp is not None:
                if pp > week_length:
                    new_index = index 
                    df_prev_sol[v.name][new_index] = value(v[index])



    Variables_to_memorize = ["vENS", "vEXC", "v_urns_p", "v_drns_p",
                             "v_u_t", "v_y_t", "v_z_t", "v_q_t", "v_delta_q_t",
                             "v_x_g", "v_m_g", "v_rdd_g","v_rud_g",
                             "v_q_h", "v_b_h",
                             "v_q_r"]
    memory_values = {}
    instance_results = {}

    start_p = min(data_block.data(namespace=ns)['p'][None]) 
    
    for v in Variables_to_memorize: 
        memory_values[v] = {}
        instance_var = getattr(instance, v)
        
        for index in instance_var:
            if type(index) == int: 
                p_index = index
            else:
                p_index = index[-1]
            if start_p ==1:
                if p_index in data_year.data()['p'][None][week_length-memory_size+1:week_length+1]:  
                    memory_values[v][index] = value(instance_var[index])
            else:
                if p_index in data_year.data()['p'][None][start_p+week_length:start_p+week_length+memory_size]:  
                    memory_values[v][index] = value(instance_var[index])

        instance_results[v] = {}
        instance_var = getattr(instance, v)
        for index in instance_var:
            instance_results[v][index] = value(instance_var[index])

    return df_prev_sol, memory_values, instance_results 


#############################################





##########################################

# Rolling horizon main 


#Implement rolling horizon logic and call the different function


max_week = 52

start_week = initialize_checkpoint(data_year)



if os.path.exists(output_folder.joinpath(PREVIOUS_SOLUTION_FILE)):
    with open(output_folder.joinpath(PREVIOUS_SOLUTION_FILE), "rb") as f:
        previous_solution = pickle.load(f)
else:
    previous_solution = None

if os.path.exists(output_folder.joinpath(MEMORY_VALUES_FILE)):
    with open(output_folder.joinpath(MEMORY_VALUES_FILE), "rb") as f:
        memory_values = pickle.load(f)
else:
    memory_values = None

for week_2 in range(start_week, max_week, 2):
    INSTANCE_NAME = f"Optimizing for w{week_2}-w{week_2+3}, saving results for w{week_2}-w{week_2+1}"
    
    print("⚡",INSTANCE_NAME, "🔌")

    # Extract block
    data_block =  extract_block_data(data_year, week_2, block_size=4, max_week=max_week)
    print(f"Block data extracted for w{week_2} to w{week_2+3}")

    # Solve block
    results_block, instance_block, instance_block_LP = solve_block(data_block, memory_values=memory_values, previous_solution=previous_solution)

    # Save results  
    if results_block.solver.status == pyo.SolverStatus.ok and results_block.solver.termination_condition == pyo.TerminationCondition.optimal:
        print('Solution found ✅💪')
        costs_block = get_cost_results(instance_block, week_2)
        gen_results_block = get_gen_results(instance_block, week_2)
        manoeuvre_results_block = get_manoeuvre_results(instance_block, week_2)


        costs_block.to_csv(output_folder.joinpath(COSTS_RESULTS_FILE), mode='a',
                            header=False, index=True)
        gen_results_block.to_csv(output_folder.joinpath(GENERATION_RESULTS_FILE), mode='a',
                            header=False, index=True)
        manoeuvre_results_block.to_csv(output_folder.joinpath(MANOEUVRE_RESULTS_FILE), mode='a',
                            header=False, index=True)
        print(f'Results saved for w{week_2}-w{week_2+1} ✅💪')

        get_dual_variables(instance_block_LP, data_block, week_2)
    
    # Update checkpoint
        checkpoint_df = pd.DataFrame([{
            "checkpoint_week": week_2+1,
            "Last block status": results_block.solver.status
        }])
        checkpoint_df.to_csv(output_folder.joinpath(CHECKPOINT_FILE), index=False)
        

    # Update previous solution for warmstart
        previous_solution, memory_values, instance_results = get_previous_solution(instance_block, data_block)
        with open(output_folder.joinpath(PREVIOUS_SOLUTION_FILE), "wb") as f:
            pickle.dump(previous_solution, f)
        with open(output_folder.joinpath(MEMORY_VALUES_FILE), "wb") as f:
            pickle.dump(memory_values, f)
        with open(output_folder.joinpath(INSTANCE_RESULTS_FOLDER,INSTANCE_NAME+ ".pkl"), "wb") as f:
            pickle.dump(memory_values, f)        
        
        print('Checkpoint and memory updated')

print("Rolling Horizon simulation is finished ! 🤩")