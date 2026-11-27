import sys
sys.path.append("./lib")

import numpy as np
import healpy as hp
import pymaster as nmt 
import time
from mpfit import mpfit
import scipy
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.patheffects as path_effects
import scipy.stats as st
import basicfunc as func
import analys_lib as an
import simu_lib as sim
from tqdm import tqdm

r = 0 # input tensor-to-scalar ratio in the simulation
nside = 64 #HEALPix nside
Npix = hp.nside2npix(nside) #number of pixels
N = 500  #number of sims
lmax = nside*3-1 #maximum multipole
scale = '5_gauss' #apodization scale in degrees
Nlbin = 10 # Binning scheme of the Cls
lbin = 35 # If not None, bin only multipoles > lbin
fsky = '0.5_P_402_0deg_medium' #fraction of sky for the raw mask
dusttype = 10 #Pysm dust model
synctype = 5 #Pysm syncrotron model
kws = '' #keyword for the simulation
load=False #load previous sims 
masking_strat='' #keywords for choice of mask. If '', use Planck mask 
gaussbeam = True #smooth with gaussian beam?
bandpass = True #integrate on bandpass assuming top-hat functions
e2e_noise = False #whether to use already computed noise simulations
Ngrid = 50 #number of points on bandpass grid
path = '/pscratch/sd/s/svinzl/B_modes_project/' #path for saving sims. Use './' for local and '/pscratch/sd/s/svinzl/B_modes_project/' for shared directory
FM_only = False # If True, use full mission maps for auto-spectra. Otherwise use half missions
HM_only = False # If True, use only half mission maps (all combinations between HM1 and HM2)

if masking_strat=='GWD': #masking strategy From Gilles Weyman Depres (test)
    kws = kws + '_maskGWD'

# instr param

instr_name ='litebird_full' #instrument name in ./lib/instr_dict/
instr =  np.load("./lib/instr_dict/%s.npy"%instr_name,allow_pickle=True).item()
freq = instr['frequencies']
sens_P = instr['sens_P']
beam = instr['beams']
"""
if HM_only:
    freq = np.tile(freq, 2)
    sens_P = np.tile(sens_P, 2)
    beam = np.tile(beam, 2)
"""
N_freqs = len(freq)
Ncross = int(N_freqs*(N_freqs+1)/2)
if HM_only:
    N_freqs_eff = N_freqs * 2
    Ncross = int(N_freqs_eff*(N_freqs_eff+1)/2)
sigpix = sens_P/hp.nside2resol(nside, arcmin=True)

if lbin is None:
    b = nmt.NmtBin.from_lmax_linear(lmax=lmax, nlb=Nlbin, is_Dell=True) # Binning scheme for the cross-spectra
else:
    ell_ini = np.concatenate((np.arange(2, lbin), np.arange(lbin, lmax+1, Nlbin)))
    ell_end = np.concatenate((np.arange(2, lbin)+1, np.arange(lbin, lmax+1, Nlbin)+Nlbin))
    ell_end = ell_end[ell_end <= lmax+1]
    ell_ini = ell_ini[:len(ell_end)]
    b = nmt.NmtBin.from_edges(ell_ini, ell_end, is_Dell=True)
    b.lmax = lmax

leff = b.get_effective_ells()
Nell = len(leff)

if gaussbeam:
    kws = kws + '_gaussbeam'
    Bls = np.zeros((N_freqs, 3*nside))
    for i in range(N_freqs):
         Bls[i] = hp.gauss_beam(beam[i], lmax=3*nside-1, pol=True).T[2]
else:
    Bls = None

if bandpass:
    kws += '_bandpass'
    bw = instr['bandwidths']
    """
    if HM_only:
        bw = np.tile(bw, 2)
    """
    freq_grids = np.zeros((N_freqs, Ngrid))
    for i in range(N_freqs):
        freq_grids[i] = np.geomspace(freq[i]-bw[i]/2, freq[i]+bw[i]/2, Ngrid)
    freq = freq_grids

if FM_only:
    kws += '_FM'
    hm1, hm2 = 0, 0
elif HM_only:
    kws += '_HM'
else:
    hm1, hm2 = 1, 2

#call foreground sky

mapfg = sim.get_fg_QU(freq, nside, dusttype=dusttype, synctype=synctype)

# call cmb

CLcmb_or = hp.read_cl(path+'power_spectra/Cls_Planck2018_r0.fits') #TT EE BB TE
#CLcmb_or = hp.read_cl(path+'power_spectra/Cls_LiteBIRD_e2e_r0.fits') #TT EE BB TE

if r != 0:
    CLtens = hp.read_cl(path+'power_spectra/Cls_Planck2018_tensor_r1.fits')
    CLcmb_or[2] += r * CLtens[2]

#mask

if masking_strat=='GWD':
    mask = sim.masks_GWD(abs(mapfg[-1,0]+1j*mapfg[-1,1]), 
          per_cent_to_keep = fsky*100, 
          smooth_mask_deg = 2, 
          apo_mask_deg = scale, 
          verbose=False)
    hp.write_map(path+"masks/mask_GWD_fsky%s_nside%s_aposcale%s.npy"%(fsky,nside,scale),mask)
else:
    if fsky==1:
        mask=np.ones(Npix)
    elif masking_strat in ['intersection', 'union']:
        if dusttype == None and synctype == None:
            complexity = 'baseline'
        elif dusttype == 1 and synctype == 1:
            complexity = 'baseline'
        elif dusttype == 10 and synctype == 5:
            complexity = 'medium_complexity'
        elif dusttype == 12 and synctype == 7:
            complexity = 'high_complexity'
        mask = hp.read_map(path+"masks/mask_%s_%s_nside%s_aposcale%s.npy"%(masking_strat,complexity,nside,scale))
    else:
        mask = hp.read_map(path+"masks/mask_fsky%s_nside%s_aposcale%s.npy"%(fsky,nside,scale))

#Initialise workspace:

if gaussbeam:
    if HM_only:
        Bls = np.concatenate((Bls, Bls))
    wsp = []
    for i in range(len(Bls)):
        for j in range(i, len(Bls)):
            wsp.append(sim.get_wsp(mapfg,mapfg,mapfg,mapfg,mask,b,purify='BB', beam1=Bls[i], beam2=Bls[j]))
else:
    wsp = sim.get_wsp(mapfg,mapfg,mapfg,mapfg,mask,b)

#compute sims:

if load == True:
    # TO DO: ADD here load options for all cases (dust=None...) 
    if synctype == None:
        if masking_strat in ['intersection', 'union']:
            CLcross = np.load(path+'power_spectra/DLcross_nside%s_%s_scale%s_Nlbin%s_d%sc%s.npy'%(nside,masking_strat,scale,Nlbin,dusttype,kws))
        else:
            CLcross = np.load(path+'power_spectra/DLcross_nside%s_fsky%s_scale%s_Nlbin%s_d%sc%s.npy'%(nside,fsky,scale,Nlbin,dusttype,kws))
    else:
        if masking_strat in ['intersection', 'union']:
            CLcross = np.load(path+'power_spectra/DLcross_nside%s_%s_scale%s_Nlbin%s_d%ss%sc%s.npy'%(nside,masking_strat,scale,Nlbin,dusttype,synctype,kws))
        else:
            if r == 0:
                CLcross = np.load(path+'power_spectra/DLcross_nside%s_fsky%s_scale%s_Nlbin%s_d%ss%sc%s.npy'%(nside,fsky,scale,Nlbin,dusttype,synctype,kws))
            else:
                CLcross = np.load(path+'power_spectra/DLcross_r%s_nside%s_fsky%s_scale%s_Nlbin%s_d%ss%sc%s.npy'%(r,nside,fsky,scale,Nlbin,dusttype,synctype,kws))
    kini=np.argwhere(CLcross == 0)[0,0]
    if kini ==N:
        print("All sims already computed and saved")
        sys.exit()
    if kini > N:
        CLcross_new = np.zeros((N,Ncross,len(leff)))
        CLcross_new[:N,:,:] = CLcross[:N,:,:]
        CLcross = CLcross_new
else:
    kini=0
    CLcross = np.zeros((N,Ncross,len(leff)))

for k in tqdm(range(kini,N)):
    noisemaps = np.zeros((3,N_freqs,2,Npix))
    if e2e_noise:
        noisemaps = np.load(path+f'/maps/e2e_noise_nside64/{k}.npy')[:, :, 1:]
    
    else:
        #create three random noises corresponding to full mission and the two half-missions
        for p in range(3):
            for i in range(N_freqs):
                noisemaps[p,i,0] =np.random.normal(0,sigpix[i],size=Npix) #Q
                noisemaps[p,i,1] =np.random.normal(0,sigpix[i],size=Npix) #U

        noisemaps[1:] *= np.sqrt(2)
    
    mapcmb0 = hp.synfast(CLcmb_or,nside,pixwin=False,new=True)
    mapcmb = np.array([mapcmb0 for i in range(N_freqs)])
    mapcmb = mapcmb[:,1:]

    # Sky signal
    signal = mapfg + mapcmb

    if gaussbeam:
        for i in range(N_freqs):
            for j in range(2): #smooth Q and U maps
                signal[i,j] = hp.smoothing(signal[i,j], fwhm=beam[i])
    #add noise to maps
    maps_k = np.zeros((3, N_freqs, 2, Npix))
    for i in range(3):
        maps_k[i] = signal + noisemaps[i]

    if not HM_only:
        CLcross[k] = sim.computecross(maps_k[0], maps_k[0], maps_k[hm1], maps_k[hm2], wsp, mask, Nell, b, coupled=False, mode='BB', beams=Bls)

    else:
        maps_k = np.concatenate(maps_k[1:])
        CLcross[k] = sim.computecross(maps_k, maps_k, maps_k, maps_k, wsp, mask, Nell, b, coupled=False, mode='BB', beams=Bls)

    #save:
    if synctype==None and dusttype==None:
        if r == 0:
            if masking_strat in ['intersection', 'union']:
                np.save(path+"power_spectra/DLcross_nside%s_%s_scale%s_Nlbin%s_c"%(nside,masking_strat,scale,Nlbin)+kws,CLcross)
            else:
                np.save(path+"power_spectra/DLcross_nside%s_fsky%s_scale%s_Nlbin%s_c"%(nside,fsky,scale,Nlbin)+kws,CLcross)
        else :
            if masking_strat in ['intersection', 'union']:
                np.save(path+"power_spectra/DLcross_r%s_nside%s_%s_scale%s_Nlbin%s_c"%(r,nside,masking_strat,scale,Nlbin)+kws,CLcross)
            else:
                np.save(path+"power_spectra/DLcross_r%s_nside%s_fsky%s_scale%s_Nlbin%s_c"%(r,nside,fsky,scale,Nlbin)+kws,CLcross)
    elif synctype==None:
        if r == 0:
            if masking_strat in ['intersection', 'union']:
                np.save(path+"power_spectra/DLcross_nside%s_%s_scale%s_Nlbin%s_d%sc"%(nside,masking_strat,scale,Nlbin,dusttype)+kws,CLcross)
            else:
                np.save(path+"power_spectra/DLcross_nside%s_fsky%s_scale%s_Nlbin%s_d%sc"%(nside,fsky,scale,Nlbin,dusttype)+kws,CLcross)
        else :
            if masking_strat in ['intersection', 'union']:
                np.save(path+"power_spectra/DLcross_r%s_nside%s_%s_scale%s_Nlbin%s_d%sc"%(r,nside,masking_strat,scale,Nlbin,dusttype)+kws,CLcross)
            else:
                np.save(path+"power_spectra/DLcross_r%s_nside%s_fsky%s_scale%s_Nlbin%s_d%sc"%(r,nside,fsky,scale,Nlbin,dusttype)+kws,CLcross)
    elif dusttype==None:
        if r == 0:
            if masking_strat in ['intersection', 'union']:
                np.save(path+"power_spectra/DLcross_nside%s_%s_scale%s_Nlbin%s_s%sc"%(nside,masking_strat,scale,Nlbin,synctype)+kws,CLcross)
            else:
                np.save(path+"power_spectra/DLcross_nside%s_fsky%s_scale%s_Nlbin%s_s%sc"%(nside,fsky,scale,Nlbin,synctype)+kws,CLcross)
        else :
            if masking_strat in ['intersection', 'union']:
                np.save(path+"power_spectra/DLcross_r%s_nside%s_%s_scale%s_Nlbin%s_s%sc"%(r,nside,masking_strat,scale,Nlbin,synctype)+kws,CLcross)
            else:
                np.save(path+"power_spectra/DLcross_r%s_nside%s_fsky%s_scale%s_Nlbin%s_s%sc"%(r,nside,fsky,scale,Nlbin,synctype)+kws,CLcross)
    elif synctype!=None and dusttype!=None:
        if r == 0:
            if masking_strat in ['intersection', 'union']:
                np.save(path+"power_spectra/DLcross_nside%s_%s_scale%s_Nlbin%s_d%ss%sc"%(nside,masking_strat,scale,Nlbin,dusttype,synctype)+kws,CLcross)
            else:
                np.save(path+"power_spectra/DLcross_nside%s_fsky%s_scale%s_Nlbin%s_d%ss%sc"%(nside,fsky,scale,Nlbin,dusttype,synctype)+kws,CLcross)
        else :
            if masking_strat in ['intersection', 'union']:
                np.save(path+"power_spectra/DLcross_r%s_nside%s_%s_scale%s_Nlbin%s_d%ss%sc"%(r,nside,masking_strat,scale,Nlbin,dusttype,synctype)+kws,CLcross)
            else:
                np.save(path+"power_spectra/DLcross_r%s_nside%s_fsky%s_scale%s_Nlbin%s_d%ss%sc"%(r,nside,fsky,scale,Nlbin,dusttype,synctype)+kws,CLcross)

