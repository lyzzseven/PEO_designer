"""SI-compatible scalar relations; utilities are not evidence of a fitted PDE model."""
import numpy as np
F=96485.33212
R=8.314462618

def faraday_um(j_a_cm2,t_s,efficiency=1.,M=40.304,n=2.,rho_g_cm3=3.58):
    return efficiency*np.asarray(j_a_cm2)*np.asarray(t_s)*M/(n*F*rho_g_cm3)*1e4

def pilling_bedworth(M_oxide,rho_oxide,M_metal,rho_metal,stoichiometry=1):
    return M_oxide*rho_metal/(stoichiometry*M_metal*rho_oxide)

def grain_growth(d0,k0,Q,T,t,exponent=2):
    return (np.asarray(d0)**exponent+k0*np.exp(-Q/(R*T))*t)**(1/exponent)

def porosity(apparent_volume,solid_volume):
    return 1-np.asarray(solid_volume)/apparent_volume

def fick_flux(D,concentration_gradient):return -D*np.asarray(concentration_gradient)

def tafel_current(overpotential,icorr,beta_a,beta_c):
    return icorr*(10**(np.asarray(overpotential)/beta_a)-10**(-np.asarray(overpotential)/beta_c))

def mott_schottky_inverse_c2(V,Vfb,epsilon_r,donor_density,T=298.15):
    q=1.602176634e-19;eps0=8.8541878128e-12;kb=1.380649e-23
    return 2*(np.asarray(V)-Vfb-kb*T/q)/(epsilon_r*eps0*q*donor_density)

def fick_second_residual(dc_dt,d2c_dx2,D):return np.asarray(dc_dt)-D*np.asarray(d2c_dx2)
