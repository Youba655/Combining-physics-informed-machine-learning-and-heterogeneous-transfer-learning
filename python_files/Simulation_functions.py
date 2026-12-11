# Author: Youba Abed
import pandas as pd
import os, sys
import numpy as np
import itertools
import torch
from torchdiffeq import odeint
from torchdiffeq import odeint_adjoint

from python_files.ks_optimized import * # An optimized version of the Kennard-Stone algorithm
from python_files.utils import *
##################################################################################################################################################################
def create_frame(matrix, X_train, nb_feed, columns_names):
    '''
    Create DataFrame by combining operating conditions matrix with feed properties.
    Repeats each feed for all operating conditions and labels them by feed number.
    
    Args:
        matrix (array): Operating conditions matrix.
        X_train (array): Feed properties data.
        nb_feed (int): Number of feeds.
        columns_names (list): List of column names for the resulting DataFrame, including both operating conditions 
                             (e.g., Temperature, LHSV) and feed properties.
    
    Returns:
        DataFrame: Combined dataframe with feed names and all features.
    '''
    repeated_X_train = np.repeat(X_train, len(matrix), axis=0)
    combination_matrix = np.concatenate((np.tile(matrix, (len(X_train), 1)), repeated_X_train), axis=1)
    
    feed_names = []
    for i in range(nb_feed):
        feed_names = feed_names + ["Feed_"+str(i)]*len(matrix)
        
    datdon = pd.DataFrame(combination_matrix, columns=columns_names)
    datdon.insert(0, "Nom_Charge", feed_names)
    return datdon
##################################################################################################################################################################
def create_frame_final(matrix, nb_pt, nb_pt_feed, columns_names):
    '''
    Create final DataFrame with proper feed naming for selected points.
    Handles cases where total points don't divide evenly by points per feed.
    
    Args:
        matrix (array): Data matrix to be converted to DataFrame.
        nb_pt (int): Total number of points.
        nb_pt_feed (int): Number of points per feed.
        columns_names (list): List of column names for the resulting DataFrame.
    
    Returns:
        DataFrame: Dataframe with feed names and all features.
    '''
    nb_feed = nb_pt//nb_pt_feed + min(nb_pt%nb_pt_feed, 1)
    feed_names = []
    for i in range(nb_feed):
        if nb_pt%nb_pt_feed != 0:
            if i == nb_feed-1:
                m = nb_pt%nb_pt_feed
            else:
                m = nb_pt_feed
        else:
            m = nb_pt_feed
        feed_names = feed_names + ["Feed_"+str(i)]*m
        
    datdon = pd.DataFrame(matrix, columns=columns_names)
    datdon.insert(0, "Nom_Charge", feed_names)
    return datdon

##################################################################################################################################################################
def create_list_matrix(N_output, matrix, X_train):
    pt = []
    N_index = []
    index_matrix = 0
    for start in range(0, len(N_output), len(matrix)):
        end = start + len(matrix) 
        N_sortie = N_output[start:end]
        index = [index for index, value in enumerate(N_sortie) if 5 <= value <= 500]
        N_index.append(index)
        repeated_column = np.tile(X_train[index_matrix], (len(index),1))        
        matrix_append = np.concatenate((matrix[index], repeated_column), axis=1)
        pt.append(matrix_append)
        index_matrix+=1
        
    return pt
##################################################################################################################################################################
def add_columns(data):
    data["CFR"] = [1 for i in range(data.shape[0])]
    data["Poids_point"] = data["CFR"]
    data["ppH2out"] = data["ppH2"]
    data["Azote_chg"] = data["N_eq"]
    data["Azote_basique_chg"] = data["N_eq"]
    data["N_GO"] = data["N_eq"]

    data["TMP_GO"] = data["TMP_chg"]
    data["TMP_chg_mere"] = data["TMP_chg"]
    data["S_eq"] = data["Soufre_chg"]
    data["S_GO"] = data["Soufre_chg"]
    return data
##################################################################################################################################################################
def fill_miss_columns(data):
    missing_columns = {'% UCO', 'Azote_basique_liqTot', 'Azote_liqTot', 'BDD','Benzo[gi]perylene_chg',
                   'Benzo[gi]perylene_liqTot','CA_chg','CA_liqTot','CCR_R1','Cata','Catasepa',
                   'Charge_Mere','Classification','Coronene_chg','Coronene_liqTot','D154_chg',
                   'D154_chg_mere','DATASET','DS_10_chg','DS_10_chg_mere','DS_11_chg','DS_11_chg_mere',
                   'DS_12_chg','DS_12_chg_mere','DS_2_chg','DS_2_chg_mere','DS_3_chg','DS_3_chg_mere',
                   'DS_4_chg','DS_4_chg_mere','DS_5_chg','DS_5_chg_mere','DS_6_chg','DS_6_chg_mere',
                   'DS_7_chg','DS_7_chg_mere','DS_8_chg','DS_8_chg_mere','DS_9_chg','DS_9_chg_mere',
                   'DS_GO_10','DS_GO_11','DS_GO_12','DS_GO_2','DS_GO_3','DS_GO_4','DS_GO_5','DS_GO_6','DS_GO_7',
                   'DS_GO_8','DS_GO_9','DS_GO_PF','DS_GO_PI','DS_PF_chg','DS_PF_chg_mere','DS_PI_chg','DS_PI_chg_mere',
                   'H2_sur_HC','HDN_exp','HDN_sim','HDX error','H_chg','KWatson_chg','KWatson_chg_mere','Masse_molaire_chg',
                   'N/S','NaphtoCoro_chg','NaphtoCoro_liqTot','Ovalene_chg','Ovalene_liqTot','P_group','P_tot',
                   'Pyrene_chg','Pyrene_liqTot','RS_chg','RS_eq','Rdt_RS','Rec_rate','Soufre_liqTot','T_group','Test',
                   'Type_Charge','UCO','Unit','VVH_group','X370+','deltaT','deltaT_sim','deltaVVH','error+','error-',
                   'group string','k0','ppH2S','ppNH3','rdt.ESSh','rdt.ESSl','rdt.GO','rdt.KERO','rdt.RS',
                   'rel. error'}
    for col in missing_columns:
        data[col] = 0
    
    return data
##################################################################################################################################################################
def Simulation_multiple_ks_opt(n_data, params, nb_pt, nb_pt_feed, delta_var, noise_per, nte=False, case=1):
    '''
    Generate multiple simulated data sets using Kennard-Stone sampling.
    
    Creates diverse experimental designs by:
    1. Generating all possible operating conditions and feed combinations
    2. Ranking feeds by diversity using Kennard-Stone algorithm
    3. Selecting representative points for each dataset
    4. Simulating HDN reaction and adding measurement noise
    
    Parameters:
    -----------
    n_data : int
        Number of independent data sets to generate
    params : DataFrame
        Kinetic parameters for HDN model
    nb_pt : int
        Total number of points per dataset
    nb_pt_feed : int
        Number of points per feed 
    delta_var : list
        Grid spacing for each variable [T, LHSV, ppH2, Res0, N0, S0, TMP, Tire]
    noise_per : float
        Percentage of measurement noise to add (e.g., 0.05 for ±5% noise)
    nte : bool
        If True, includes tire content for NTE feeds (model 70)
        If False, fossil feeds only (model 24)
    
    Returns:
    --------
    data_final_list : list of DataFrames
        List of n_data simulated datasets with realistic measurement noise
    '''
    # Calculate number of feeds needed based on total points and points per feed
    nb_feed = nb_pt//nb_pt_feed + min(nb_pt%nb_pt_feed, 1)
    
    # Generate operating conditions grid (Temperature, H2 pressure, LHSV)
    T = np.arange(360, 410, delta_var[0], dtype=np.float32)  
    LHSV = np.arange(0.5, 4.25, delta_var[1], dtype=np.float32)  
    ppH2 = np.arange(90, 150, delta_var[2], dtype=np.float32)  
    
    # Generate feed properties grid
    Res0 = np.arange(5, 15.5, delta_var[3], dtype=np.float32)
    N0 = np.arange(500, 3100, delta_var[4], dtype=np.float32)
    S0 = np.arange(0.5, 4, delta_var[5], dtype=np.float32)
    TMP = np.arange(450, 550, delta_var[6], dtype=np.float32)
    Oe = np.arange(0.5, 30.5, delta_var[7], dtype=np.float32)
    
    # Create all combinations of operating conditions
    combinaison1 = list(itertools.product(T, ppH2, LHSV))
    matrix1 = np.array(combinaison1, dtype=np.float32) 

    # Generate feed combinations based on fossil vs NTE
    if nte == True:
        if case==4:
            matrix2 = np.array(list(itertools.product(Res0, N0, S0, Oe)), dtype=np.float32)
            columns_names = ["Temperature", "ppH2", "VVH", "Resines_chg", "N_eq", "Soufre_chg", "Tire_chg"]
        else:
            matrix2 = np.array(list(itertools.product(Res0, N0, S0, TMP, Oe)), dtype=np.float32)
            columns_names = ["Temperature", "ppH2", "VVH", "Resines_chg", "N_eq", "Soufre_chg", "TMP_chg", "Tire_chg"]
    else:
        if case==1 or case==4:
            matrix2 = np.array(list(itertools.product(Res0, N0, S0, TMP)), dtype=np.float32)
            columns_names = ["Temperature", "ppH2", "VVH", "Resines_chg", "N_eq", "Soufre_chg", "TMP_chg"]
        else:
            matrix2 = np.array(list(itertools.product(Res0, N0, S0)), dtype=np.float32)
            columns_names = ["Temperature", "ppH2", "VVH", "Resines_chg", "N_eq", "Soufre_chg"]


    # Rank feeds by diversity using optimized Kennard-Stone algorithm
    # Uses memory-efficient version since feed space can be very large
    index = ks_sampling_mem(matrix2, n_result=len(matrix2))[0]
    feed_ranked = matrix2[index]
    
    # Select different feeds for each dataset to ensure diversity across datasets
    matrix1_list = []
    X_train2_list = []
    for i in range(n_data):
        # Take top nb_feed most diverse feeds for this dataset
        X_train2_iter = feed_ranked[:nb_feed]
        X_train2_list.append(X_train2_iter)
        # Remove first feed and re-rank remaining feeds for next dataset
        feed_ranked = feed_ranked[1:]
        index = ks_sampling_mem(feed_ranked, n_result=len(feed_ranked))[0]
        feed_ranked = feed_ranked[index]
    
    data_final_list = []
    for i in range(n_data):
        # Create full experimental design combining operating conditions and feeds
        datdon = create_frame(matrix1, X_train2_list[i], nb_feed, columns_names)
        if nte:
            if case==4:
                datdon["TMP_chg"]=0
        else:
            if case==2 or case==3:
                datdon["TMP_chg"]=0
        datdon = add_columns(datdon)
        datdon = fill_miss_columns(datdon)

        # Simulate HDN reaction to get nitrogen outputs
        N_output = list(output_data(datdon, params, nte, N=True))
        
        # Check feasibility: ensure enough points in valid range [5, 500] ppm
        ppm = 0  # Counter for feeds with insufficient valid points
        ppm_comb = 0  # Feed combination counter
        for start in range(0, len(N_output), len(matrix1)):
            end = start + len(combinaison1)
            # Count valid nitrogen values (5-500 ppm) for this feed
            if sum(1 for value in N_output[start:end] if 5 <= value <= 500) <= nb_pt_feed:
                print(f"The combination {ppm_comb} of the dataset {i} has number of points (with output nitrogen between [5, 500] ppm) less than {nb_pt_feed}. \
                      Change delta variation.")
                ppm += 1
            ppm_comb += 1

        # Proceed only if all feeds have sufficient valid points
        if ppm == 0:
            pt = create_list_matrix(N_output, matrix1, X_train2_list[i])
        else:
            print("Change delta variations or parameters")
            continue

        pt_ks = []

        # Final Kennard-Stone selection for each feed
        # Uses classical Kennard-Stone (calculating distance matrix at once) since
        # the sampling space is now much smaller after filtering valid points
        if nb_pt % nb_pt_feed != 0:
            # Handle case where points don't divide evenly among feeds
            for j in range(nb_feed):
                if j != nb_feed - 1:
                    # Regular feeds get nb_pt_feed points
                    X_train, X_test = ks.train_test_split(pt[j], test_size=pt[j].shape[0] - nb_pt_feed)
                else:
                    # Last feed gets remaining points
                    X_train, X_test = ks.train_test_split(pt[j], test_size=pt[j].shape[0] - (nb_pt % nb_pt_feed))
                pt_ks.append(X_train)
        else:
            # Equal distribution: all feeds get nb_pt_feed points
            for j in range(nb_feed):
                X_train, X_test = ks.train_test_split(pt[j], test_size=pt[j].shape[0] - nb_pt_feed)
                pt_ks.append(X_train)

        # Combine all selected points from all feeds
        pt_ks = np.concatenate(pt_ks, axis=0)
        pt_ks = create_frame_final(pt_ks, nb_pt, nb_pt_feed, columns_names)
        if nte:
            if case==4:
                pt_ks["TMP_chg"]=0
        else:
            if case==2 or case==3:
                pt_ks["TMP_chg"]=0
        pt_ks = add_columns(pt_ks)
        pt_ks = fill_miss_columns(pt_ks)

        # Final simulation with realistic measurement noise
        data_final = output_data(pt_ks, params, nte)
        data_final["N_simul"] = add_subtract_random(data_final["N_simul"], noise_per, seed=0)
        data_final_list.append(data_final)

    return data_final_list
#####################################################################################################################################################

class GeneralizedPINN(nn.Module):
    def __init__(self, param_min, param_max,
                 scaler_mean_denom, scaler_scale_denom,
                 denom_feature_indices,
                 ode_func, 
                 denom_input_dim, denom_hidden_dim,
                 params_init=None, use_adjoint=False,
                 # Return NN (optional)
                 use_nn_return=False,
                 scaler_mean_return=None, scaler_scale_return=None,
                 return_feature_indices=None,
                 return_input_dim=None, return_hidden_dim=None):
        super().__init__()
        self.param_min = param_min
        self.param_max = param_max 
        self.use_adjoint = use_adjoint
        self.scaler_mean_denom = scaler_mean_denom
        self.scaler_scale_denom = scaler_scale_denom
        self.denom_feature_indices = denom_feature_indices
        self.ode_func = ode_func
        self.use_nn_return = use_nn_return

        # Return term (optionnel)
        if use_nn_return:
            assert scaler_mean_return is not None, "scaler_mean_return requis si use_nn_return=True"
            assert scaler_scale_return is not None, "scaler_scale_return requis si use_nn_return=True"
            assert return_feature_indices is not None, "return_feature_indices requis si use_nn_return=True"
            assert return_input_dim is not None, "return_input_dim requis si use_nn_return=True"
            assert return_hidden_dim is not None, "return_hidden_dim requis si use_nn_return=True"
            
            self.scaler_mean_return = scaler_mean_return
            self.scaler_scale_return = scaler_scale_return
            self.return_feature_indices = return_feature_indices

        # Diagnostic counters
        self.success_count = 0
        self.fail_nan_count = 0
        self.fail_exception_count = 0
        self.using_fallback_solver = False

        # NOTE (public version): the numerical values of the "source" kinetic
        # parameters are CONFIDENTIAL (IFPEN project) and are not distributed here.
        # In the full pipeline, `params_init` comes from the "source" MCMC fit
        # (source MCMC fit -> param_estim_MCMC_source_*.csv; separate Bayesian HTL paper). That CSV and the compiled
        # LSODE solver (Fortran) will be provided later (see the README).
        # We therefore explicitly reject a call without `params_init` instead of
        # silently falling back on an empty / incorrect vector.
        if params_init is None:
            raise ValueError(
                "params_init is required: the default 'source' kinetic parameters "
                "are confidential and are not included in this public version. "
                "Provide a params_init vector (e.g. from the source MCMC CSV, coming soon). "
                "See the README (section 'Data and solver coming soon')."
            )
        else:
            params_init = params_init.to(device).double()

        self.param_scale = torch.maximum(
            torch.abs(params_init),
            torch.ones_like(params_init) * 0.1
        ).detach()

        init_normalized = params_init / self.param_scale
        self.params_normalized = nn.Parameter(init_normalized)

        # Denominator NN (always present)
        self.nn_denominator = DenominatorNN(input_dim=denom_input_dim, hidden_dim=denom_hidden_dim).double().to(device)

        # Return NN (optional)
        if use_nn_return:
            self.nn_return = ReturnNN(input_dim=return_input_dim, hidden_dim=return_hidden_dim).double().to(device)
        else:
            self.nn_return = None

    @property
    def params(self):
        return self.params_normalized * self.param_scale

    def forward(self, X):
        batch_size = X.shape[0]
        y0 = X[:, 4]
        # z0 = torch.log(y0 + 1e-10)
        z0 = torch.log(y0)
        t_end = 1.0 / X[:, 2]

        ode_solver = odeint_adjoint if self.use_adjoint else odeint

        # Reset compteurs
        self.success_count = 0
        self.fail_nan_count = 0
        self.fail_exception_count = 0
        self.using_fallback_solver = False

        t_span = torch.tensor([0.0, 1.0], dtype=torch.float64, device=X.device)

        def batched_ode(s, z):
            y = torch.exp(z)

            if self.use_nn_return:
                # Case 3: deux NN
                dydt = self.ode_func(
                    s * t_end, y, X, self.params,
                    self.nn_denominator, self.nn_return,
                    self.scaler_mean_denom, self.scaler_scale_denom,
                    self.scaler_mean_return, self.scaler_scale_return,
                    self.denom_feature_indices, self.return_feature_indices
                )
            else:
                # Case 1/2: a single NN
                dydt = self.ode_func(
                    s * t_end, y, X, self.params, self.nn_denominator,
                    self.scaler_mean_denom, self.scaler_scale_denom,
                    self.denom_feature_indices
                )

            dzds = t_end * (dydt / (y + 1e-12))
            return dzds

        try:
            solution = odeint(
                batched_ode,
                z0,
                t_span,
                method='implicit_adams',
                rtol=1e-4,
                atol=1e-4
            )

            z_final = solution[-1]
            y_final = torch.exp(z_final)

            bad_mask = torch.isnan(y_final) | torch.isinf(y_final)
            n_bad = bad_mask.sum().item()

            self.success_count = batch_size - n_bad
            self.fail_nan_count = n_bad
            self.fail_exception_count = 0

        except Exception as e:
            print(f"⚠️ ODE solver exception: {e}")
            y_final = torch.full((batch_size,), float('nan'), dtype=torch.float64, device=X.device)
            bad_mask = torch.ones(batch_size, dtype=torch.bool, device=X.device)
            n_bad = batch_size

            self.success_count = 0
            self.fail_nan_count = 0
            self.fail_exception_count = batch_size

        # FALLBACK
        fail_rate = (self.fail_nan_count + self.fail_exception_count) / batch_size
        self.using_fallback_solver = (fail_rate > 0.20)

        if bad_mask.any():
            # nn_params = list(self.nn_denominator.parameters())
            # if self.nn_return is not None:
            #     nn_params += list(self.nn_return.parameters())
            
            # # Safety: fallback computation
            # raw_sum = sum(p.sum() for p in nn_params)
            # nn_effect = raw_sum * 1e-20 if torch.isfinite(raw_sum) else 0.0
            # fallback_values = y0 * (1.0 + nn_effect)

            if self.training:
                # IMPORTANT: during training, we force NaN where it failed.
                # This lets the train_model loop filter out those points instead of returning y_0, which is a bad idea.
                y_final = torch.where(bad_mask, torch.tensor(float('nan'), device=X.device), y_final)
            else:
                # In evaluation (model.eval()), we use the fallback so it does not crash
                # y_final = torch.where(bad_mask, fallback_values, y_final)
                y_final = torch.where(bad_mask, y0, y_final)

        return y_final.unsqueeze(-1)

    def get_success_rate(self):
        total = self.success_count + self.fail_nan_count + self.fail_exception_count
        if total == 0:
            return 0.0
        return (self.success_count / total) * 100

    def clip_params(self):
        with torch.no_grad():
            real_params = self.params_normalized.data * self.param_scale
            clipped = torch.clamp(real_params, self.param_min, self.param_max)
            self.params_normalized.data = clipped / self.param_scale











