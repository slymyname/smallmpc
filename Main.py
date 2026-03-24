# -*- coding: utf-8 -*-
"""
Created on Mon Feb 19 14:57:46 2024

@author: sander
"""
import time
import datetime
import os # Ensure os is imported
import cProfile 
import pstats   
import io       
import json

import numpy as np
import matplotlib.pyplot as plt
from StaticData import StaticData
import pandas as pd
from ProgramModes import ProgramModes
from hydraulicMesh import hydraulicMesh
from TimeSeries import TimeSeries
from ROMtimeseries import ROMTimeSeries # Import ROMTimeSeries
from LoadMeasValues import LoadMeasValues
from optimize import OptimizeStationary

from PlotResults import PlotResult
from MPC import MPCController
from CostModel import CostModel

# Create a profiler object
profiler = cProfile.Profile()

start_time = time.time()

ProgramModes=ProgramModes()
ProgramModes.SystemMode='TimeSeries'
ProgramModes.MeasurementMode='ideal'
ProgramModes.TempratureCalculationMode='dynamic' # 'dynamic' or 'stationary'
ProgramModes.TemperatureDynamicMode='GNN'   # 'ImplicitUpwind' 'ImplicitUpwind2' 'Icking' or 'GNN'
ProgramModes.HeatLossMode='Norm' # 'simple' , 'Norm' and 'EMCM'
ProgramModes.HeatLossNextPipe='No' #'Yes' or 'No' 
ProgramModes.randomConsumerMode='default' # 'Gauss'
ProgramModes.PowerInput='None' #for Measurement Values 'None' 'Q' and 'm' 
ProgramModes.TsupplyMode = 'Custom' # 'Default', 'BenchmarkReplay', 'Custom', or 'MPC'

# FOM snapshot generation
ProgramModes.TInput='None' # Optimizer determines Tsupply
ProgramModes.Optimize='Yes'  # Ensure optimizer is OFF for benchmark replay
ProgramModes.SimulationEngine = 'FOM' # Set to FOM for the first benchmark run

# PINN Data Generation
ProgramModes.ExportPINNData = 'No' # 'Yes' to export training data for GNN, 'No' to skip

ProgramModes.SnapshotGeneration='No' # This flag is not used by current snapshot logic
ProgramModes.EnableSnapshotSaving = False #snapshots are saved for comparison
ProgramModes.startTime=datetime.datetime(2022, 10, 12, 0, 0, 0, 0) #change startdate
ProgramModes.endTime=datetime.datetime(2022,10, 13, 0, 0,0, 0) 


StaticData=StaticData()
StaticData.readData(ProgramModes)
StaticData.convertAllData()

hydraulic_mesh_start_time = time.time()
hydraulicMesh=hydraulicMesh()
hydraulicMesh.MeshPrep(StaticData)
hydraulic_mesh_end_time = time.time()

# Conditional instantiation based on SimulationEngine
if ProgramModes.SimulationEngine == 'ROM':
    print("\n[[ INFO ]] Initializing ROMTimeSeries Engine...")
    SimEngine = ROMTimeSeries(StaticData, hydraulicMesh, ProgramModes)
elif ProgramModes.SimulationEngine == 'FOM':
    print("\n[[ INFO ]] Initializing TimeSeries Engine (FOM)...")
    SimEngine = TimeSeries(StaticData, hydraulicMesh, ProgramModes)
else:
    raise ValueError(f"Unknown SimulationEngine: {ProgramModes.SimulationEngine}")

SimEngine.calcThermalResistanceVertical(StaticData)
SimEngine.datestart(ProgramModes)

LoadMeasValues=LoadMeasValues()

# This section is for ROM, so it won't load Tsupply snapshots when Engine is FOM
loaded_fom_tsupply_values = None
fom_tsupply_idx = 0
using_fom_tsupply_snapshots = False

if ProgramModes.SimulationEngine == 'ROM': 
    tsupply_snapshot_path = os.path.join('fom_snapshots', 'fom_tsupply_snapshots.npy')
    try:
        loaded_fom_tsupply_values = np.load(tsupply_snapshot_path)
        if loaded_fom_tsupply_values.ndim > 1:
            loaded_fom_tsupply_values = loaded_fom_tsupply_values.flatten()
        if loaded_fom_tsupply_values.size > 0:
            using_fom_tsupply_snapshots = True
            print(f"[{datetime.datetime.now()}] INFO: Successfully loaded FOM Tsupply snapshots from {tsupply_snapshot_path} for ROM run. Shape: {loaded_fom_tsupply_values.shape}")
        else:
            print(f"[{datetime.datetime.now()}] WARNING: FOM Tsupply snapshot file {tsupply_snapshot_path} is empty. ROM will not use Tsupply snapshots.")
    except FileNotFoundError:
        print(f"[{datetime.datetime.now()}] WARNING: FOM Tsupply snapshot file not found at {tsupply_snapshot_path}. ROM will not use Tsupply snapshots.")
    except Exception as e:
        print(f"[{datetime.datetime.now()}] WARNING: Error loading FOM Tsupply snapshot file {tsupply_snapshot_path}: {e}. ROM will not use Tsupply snapshots.")



#Custom Tsupply Profile Definition

#Define your custom Tsupply values here. This list will be used if ProgramModes.TsupplyMode is 'Custom'.
custom_tsupply_values = [113.76092522, 112.53497017, 111.28856049, 110.04293572, 109.00121748, 107.76814997,
                         106.51550656, 105.26946385, 104.01535773, 102.76607069, 101.51890526, 100.36007591,
                         99.12319910, 97.95628216, 96.71079341, 95.46896374, 94.22389822, 92.98605836,
                         91.74673845, 90.50059410, 89.25893228, 88.01454093, 86.77046792, 85.52466672,
                         84.27042990, 83.01591626, 81.76291962, 80.50951778, 80.00000000, 80.00000000,
                         80.00000000, 80.00000000, 80.00000000, 80.00000000, 80.00000000, 80.00000000,
                         80.00000000, 80.00000000, 80.00000000, 80.00000000, 80.00000000, 80.00000000,
                         80.00000000, 80.00000000, 80.00000000, 80.00000000, 80.00000000, 80.00000000,
                         80.00000000, 80.00000000, 80.00000000, 80.00000000, 80.00000000, 80.00000000,
                         80.00000000, 80.00000000, 80.00000000, 80.00000000, 80.00000000, 80.00000000,
                         80.00000000, 80.00000000, 80.00000000, 80.00000000, 80.00000000, 80.00000000,
                         80.00000000, 80.00000000, 80.00000000, 80.00000000, 80.00000000, 80.00000000,
                         80.00000000, 80.00000000, 80.00000000, 80.00000000, 80.00000000, 80.00000000,
                         80.00000000, 80.00000000, 80.00000000, 80.00000000, 80.00000000, 80.00000000,
                         80.00000000, 80.00000000, 80.00000000, 80.00000000, 80.00000000, 80.00000000,
                         80.00000000, 80.00000000, 80.00000000, 80.00000000, 80.00000000, 80.00000000]
#Custom Tsupply Profile Definition 

#Benchmark Tsupply Profile Loading 
benchmark_tsupply_values = None
benchmark_idx = 0
#using_benchmark_tsupply = False
if ProgramModes.TsupplyMode == 'BenchmarkReplay':
    benchmark_profile_path = os.path.join('fom_snapshots', 'fom_tsupply_snapshots.npy')
    try:
        benchmark_tsupply_values = np.load(benchmark_profile_path)
        if benchmark_tsupply_values.ndim > 1:
            benchmark_tsupply_values = benchmark_tsupply_values.flatten()
        if benchmark_tsupply_values.size > 0:
            #using_benchmark_tsupply = True
            print(f"[{datetime.datetime.now()}] INFO: Successfully loaded FOM Tsupply snapshots from {benchmark_profile_path} for BenchmarkReplay. Shape: {benchmark_tsupply_values.shape}")
        else:
            print(f"[{datetime.datetime.now()}] CRITICAL: FOM Tsupply snapshot file {benchmark_profile_path} is empty. Exiting.")
            exit()
    except FileNotFoundError:
        print(f"[{datetime.datetime.now()}] CRITICAL: FOM Tsupply snapshot file not found at {benchmark_profile_path}. Please run a FOM simulation to generate snapshots first. Exiting.")
        exit()
elif ProgramModes.TsupplyMode == 'Custom':
    if custom_tsupply_values:
        benchmark_tsupply_values = np.array(custom_tsupply_values)
        #using_benchmark_tsupply = True
        print(f"[{datetime.datetime.now()}] INFO: Using custom Tsupply profile defined in Main.py. Shape: {benchmark_tsupply_values.shape}")
    else:
        print(f"[{datetime.datetime.now()}] WARNING: Custom Tsupply profile is empty. Continuing with default Tsupply behavior.")

# END: Benchmark Tsupply Profile Loading 
elif ProgramModes.TsupplyMode == 'Default':
    Tsupply_current_step_value = np.array([100.0])
    print(f"[{datetime.datetime.now()}] INFO: Using default Tsupply value: {Tsupply_current_step_value}")

if not(ProgramModes.PowerInput=='None' and ProgramModes.TInput=='None'):
    LoadMeasValues.loadmat(SimEngine.datetimeStationary)

# Instantiate Optimizer if ProgramModes.Optimize is 'Yes'
if ProgramModes.Optimize=='Yes': 
    Optimize=OptimizeStationary()
    print(f"[{datetime.datetime.now()}] INFO: Optimizer is ENABLED.")
else:
    Optimize = None # Explicitly set to None if not used
    print(f"[{datetime.datetime.now()}] INFO: Optimizer is DISABLED.")

PlotResult=PlotResult(ProgramModes)

# MPC Initialization
mpc_controller = None
if ProgramModes.TsupplyMode == 'MPC':
    print(f"[{datetime.datetime.now()}] Initializing MPC Controller...")
    # Initialize CostModel with provided CSV
    cost_model = CostModel(mode="gas", gas_csv_path="2025_01_13_en_tsiny_haz_yevropeiski_khaby_spot.csv")
    # Fetch electricity prices for the simulation period
    # Note: If API fails, MPCController handles fallbacks
    try:
        cost_model.fetch_prices(ProgramModes.startTime, ProgramModes.endTime)
    except Exception as e:
        print(f"[[ WARNING ]] Failed to fetch electricity prices: {e}. MPC will use default fallback prices.")
    
    mpc_optimizer = 'COBYLA' if ProgramModes.TemperatureDynamicMode == 'GNN' else 'COBYLA'
    initial_tsupply = 115.0 # Higher guess to satisfy pressure constraints initially
    mpc_controller = MPCController(cost_model, horizon_hours=12, control_step_minutes=15, optimizer_method=mpc_optimizer, initial_t_supply=initial_tsupply)


LoadMeasValues.TemperatureOutside(r'prm/produkt_tu_stunde_19970701_20231231_03379.txt')

initialization_end_time = time.time()

#Snapshot Collection Setup  
# THIS IS THE CORRECTED LOGIC
if ProgramModes.SimulationEngine == 'ROM':
    snapshot_dir = 'rom_snapshots'
    if ProgramModes.EnableSnapshotSaving:
        print(f"[[ INFO ]] ROM snapshots will be saved to: {snapshot_dir}")
    else:
        print(f"[[ INFO ]] ROM run: Snapshot saving is DISABLED for this run.")
elif ProgramModes.SimulationEngine == 'FOM':
    # Special case for benchmark runs if needed, otherwise default to fom_snapshots
    if ProgramModes.TsupplyMode == 'BenchmarkReplay':
        snapshot_dir = 'benchmark_fom_output'
        if ProgramModes.EnableSnapshotSaving:
            print(f"[[ INFO ]] BENCHMARK MODE: FOM snapshots will be saved to: {snapshot_dir}")
    else:
        snapshot_dir = 'fom_snapshots' # Default FOM snapshots go here
        if ProgramModes.EnableSnapshotSaving:
            print(f"[[ INFO ]] FOM snapshots will be saved to: {snapshot_dir} (will overwrite existing if any)")
        else:
            print(f"[[ INFO ]] FOM run: Snapshot saving is DISABLED. Existing fom_snapshots will NOT be overwritten.")
else:
    snapshot_dir = 'unknown_engine_snapshots' 
    print(f"[[ WARNING ]] Unknown simulation engine for snapshot directory: {snapshot_dir}")

if not os.path.exists(snapshot_dir):
    os.makedirs(snapshot_dir)
    print(f"Created directory: {snapshot_dir}")

current_T_snapshots = []
current_rho_nodes_snapshots = []
current_cp_nodes_snapshots = []
current_viscosity_nodes_snapshots = []
current_heat_losses_snapshots = [] 
current_q_loss_pipe_snapshots = [] 
current_t_out_snapshots = []
current_tsupply_snapshots = [] # This will capture the optimized Tsupply
current_datetime_snapshots = []
# End Snapshot Collection Setup 

# Initial Tsupply for the very first step and warm-up
if ProgramModes.TsupplyMode == 'MPC':
    Tsupply_current_step_value = np.array([initial_tsupply if 'initial_tsupply' in locals() else 130.0])
elif ProgramModes.TsupplyMode in ['BenchmarkReplay', 'Custom']:
    if benchmark_tsupply_values is not None and len(benchmark_tsupply_values) > 0:
        Tsupply_current_step_value = np.array([benchmark_tsupply_values[0]])
    else:
        Tsupply_current_step_value = np.array([120.0])
else:
    Tsupply_current_step_value = np.array([120.0])

print(f"[{datetime.datetime.now()}] Initial Tsupply guess for first step and warm-up: {Tsupply_current_step_value}")
Tsupply_default_fallback=120.0

# --- WARM-UP SEQUENCE ---
# Runs the simulation for 24 hours prior to startTime to eliminate initialization artifacts.
warmup_hours = 24
print(f"\n[{datetime.datetime.now()}] --- STARTING WARM-UP ({warmup_hours} Hours) ---")
print("    (Running physics without saving to settle thermal inertia...)")

# Backdate the engine
warmup_start_time = ProgramModes.startTime - datetime.timedelta(hours=warmup_hours)
SimEngine.datetimeStationary = [warmup_start_time]
if ProgramModes.TempratureCalculationMode == 'dynamic':
    SimEngine.datetimeDynamic = [warmup_start_time]

# Initialize with one stationary step to set fields and increment time/counters
print(f"[{datetime.datetime.now()}] WARM-UP INIT: Running initial stationary step...")
SimEngine.timestepStationary(StaticData, hydraulicMesh, ProgramModes, LoadMeasValues, Tsupply_current_step_value, False)

# Warm-up Loop
while SimEngine.datetimeStationary[-1] < ProgramModes.startTime:
    print(f"[{datetime.datetime.now()}] WARM-UP Step: {SimEngine.datetimeStationary[-1]}")
    # Update Boundary Conditions
    LoadMeasValues.updateTout(SimEngine, ProgramModes)
    
    # Use mode-specific initial Tsupply for warm-up to stabilize system smoothly into main loop
    T_warmup = Tsupply_current_step_value.copy()
    
    if ProgramModes.TempratureCalculationMode == 'dynamic':
        # Hydraulic step at the end of dynamic sub-steps
        if not (ProgramModes.PowerInput == 'None' and ProgramModes.TInput == 'None'):
             LoadMeasValues.loadmat(SimEngine.datetimeStationary)
        SimEngine.timestepDynamicHydraulic(StaticData, hydraulicMesh, ProgramModes, LoadMeasValues)
        
        # Dynamic Mode Warm-up
        while SimEngine.datetimeDynamic[-1] < SimEngine.datetimeStationary[-1] + SimEngine.time_change_stationary:
            if ProgramModes.TInput == 'Yes':
                 try:
                    T_warmup = np.array([LoadMeasValues.SupplyTemperature(SimEngine.datetimeDynamic[-1])])
                 except:
                    T_warmup = Tsupply_current_step_value.copy()

            SimEngine.timestepDynamic(StaticData, ProgramModes, T_warmup)
        
    else:
        # Stationary Mode Warm-up
        SimEngine.timestepStationary(StaticData, hydraulicMesh, ProgramModes, LoadMeasValues, T_warmup, True)

print(f"[{datetime.datetime.now()}] --- WARM-UP COMPLETE ---")
print(f"    System state is now initialized for {ProgramModes.startTime}\n")
# --- END WARM-UP SEQUENCE ---

dynamic_temp_calc_total_time = 0
simulation_start_time = time.time()
if ProgramModes.TempratureCalculationMode=='default' or ProgramModes.TempratureCalculationMode=='stationary':
    snapshot_status_message = "ENABLED" if ProgramModes.EnableSnapshotSaving else "DISABLED"
    print("\n[{datetime.datetime.now()}] Starting stationary simulation loop for {ProgramModes.SimulationEngine} (snapshot collection {snapshot_status_message})...")
    
    # profiler.enable() # Commented out global profiling

    while SimEngine.datetimeStationary[-1]<ProgramModes.endTime:
        print(f"\n[{datetime.datetime.now()}] --- Main Timestep Start: {SimEngine.datetimeStationary[-1]} ({ProgramModes.SimulationEngine}) ---")
        
        LoadMeasValues.updateTout(SimEngine, ProgramModes)
        print(f"[{datetime.datetime.now()}] Updated T_out: {SimEngine.T_out:.2f}°C")
        
        # Determine Tsupply for the current step
        if ProgramModes.TsupplyMode == 'BenchmarkReplay':
            if benchmark_idx < len(benchmark_tsupply_values):
                Tsupply_current_step_value = np.array([benchmark_tsupply_values[benchmark_idx]])
                benchmark_idx += 1
            else:
                # Fallback when benchmark values are exhausted
                Tsupply_current_step_value = np.array([120.0])
                print(f"[{datetime.datetime.now()}] BENCHMARK Tsupply profile exhausted, defaulting to 120.0°C")
            print(f"[{datetime.datetime.now()}] BENCHMARK using Tsupply from profile: {Tsupply_current_step_value[0]:.2f}°C")
        
        elif ProgramModes.TsupplyMode == 'Custom':
            if benchmark_idx < len(benchmark_tsupply_values):
                Tsupply_current_step_value = np.array([benchmark_tsupply_values[benchmark_idx]])
                benchmark_idx += 1
            else:
                Tsupply_current_step_value = np.array([120.0]) # Fallback
                print(f"[{datetime.datetime.now()}] CUSTOM Tsupply profile exhausted, defaulting to 120.0°C")
            print(f"[{datetime.datetime.now()}] CUSTOM using Tsupply from profile: {Tsupply_current_step_value[0]:.2f}°C")

        elif ProgramModes.TsupplyMode == 'Default':
            Tsupply_current_step_value = np.array([120.0])
            # This print is for clarity, though it can be verbose
            # print(f"[{datetime.datetime.now()}] DEFAULT using fixed Tsupply: {Tsupply_current_step_value[0]:.2f}°C")

        # Optimizer logic is now separate and can override the Tsupply from the modes above
        if ProgramModes.Optimize == 'Yes' and Optimize is not None:
            print(f"[{datetime.datetime.now()}] {ProgramModes.SimulationEngine} Optimizer input Tsupply: {Tsupply_current_step_value}")
            Tsupply_optimized = Optimize.optimize(Tsupply_current_step_value, StaticData, SimEngine, hydraulicMesh, ProgramModes, LoadMeasValues)
            Tsupply_current_step_value = Tsupply_optimized # Update for this step
            print(f"[{datetime.datetime.now()}] {ProgramModes.SimulationEngine} Optimizer output Tsupply: {Tsupply_current_step_value}")
        
        # Fallback for non-optimized measurement input (legacy)
        elif ProgramModes.TInput == 'Yes':
            Tsupply_from_meas = np.array([LoadMeasValues.SupplyTemperature(SimEngine.datetimeStationary[-1])])
            if Tsupply_from_meas.ndim > 1: Tsupply_from_meas = Tsupply_from_meas.flatten()
            Tsupply_current_step_value = Tsupply_from_meas
            print(f"[{datetime.datetime.now()}] Tsupply from measurements: {Tsupply_current_step_value}")

        print(f"[{datetime.datetime.now()}] Using Tsupply for timestepStationary: {Tsupply_current_step_value}")
        SimEngine.timestepStationary(StaticData,hydraulicMesh,ProgramModes,LoadMeasValues, Tsupply_current_step_value,True)
        
        PlotResult.T.append(SimEngine.T)
        PlotResult.m_i.append(SimEngine.m_i)
        PlotResult.p.append(SimEngine.p)
        PlotResult.m_consumer.append(SimEngine.m_consumer)
        PlotResult.HL1.append(SimEngine.HeatLoses) 
        PlotResult.PumpPower.append(SimEngine.hydraulicPower)
        PlotResult.HeatDelivered.append(SimEngine.HeatPowerSupply) # Store heat delivered to network

        # --- MPC State Collection ---
        # Store the Tsupply that was used for this step
        PlotResult.T_supply.append(Tsupply_current_step_value)
        PlotResult.HeatDelivered.append(SimEngine.HeatPowerSupply) # Store heat delivered to network

        # Store plant pressures (Outlet from Supplies, Inlet from Pumps)
        # Assuming the first supply is the main plant outlet and first pump is main plant inlet
        plant_outlet_pressure = SimEngine.p[StaticData.vorlauf_SupplieNodes[0]]
        plant_inlet_pressure = SimEngine.p[StaticData.Pumps_startnode[0]]
        PlotResult.p_plant.append([plant_outlet_pressure, plant_inlet_pressure])

        # Calculate and store the minimum pressure difference across all consumers
        consumer_p_diffs = SimEngine.p[StaticData.vorlauf_consumptionnode] - SimEngine.p[StaticData.ruecklauf_consumptionnode]
        min_p_diff = np.min(consumer_p_diffs) if len(consumer_p_diffs) > 0 else 0
        PlotResult.p_diff_consumer_min.append(min_p_diff)
        
        # --- Record Data for NN Training ---
        # current_ambient_temp = SimEngine.T_out # Corrected: Get temp from SimEngine
        # # Calculate total heat delivered to consumers (a proxy for demand)
        # cp_water = 4186 # J/kgK, approximate
        # heat_delivered = np.sum(SimEngine.m_consumer * cp_water * 
        #                         (SimEngine.T[StaticData.vorlauf_consumptionnode] - SimEngine.T[StaticData.ruecklauf_consumptionnode]))
        
        # snapshot = {
        #     # Inputs
        #     'T_supply': Tsupply_current_step_value,
        #     'T_ambient': current_ambient_temp,
        #     'Heat_Demand': heat_delivered,
        #     # Outputs
        #     'Heat_Loss': SimEngine.HeatLoses,
        #     'Pump_Power': SimEngine.hydraulicPower,
        #     'P_outlet': plant_outlet_pressure,
        #     'P_inlet': plant_inlet_pressure,
        #     'P_diff_min': min_consumer_p_diff
        # }
        # mpc_data_recorder.append(snapshot)

        
        if ProgramModes.EnableSnapshotSaving: 
            current_datetime_snapshots.append(SimEngine.datetimeStationary[-1])
            current_T_snapshots.append(SimEngine.T.copy())
            current_rho_nodes_snapshots.append(SimEngine.rho_Nodes.copy())
            current_cp_nodes_snapshots.append(SimEngine.cp_Nodes.copy())
            current_viscosity_nodes_snapshots.append(SimEngine.viscosity_Nodes.copy())
            current_heat_losses_snapshots.append(np.sum(SimEngine.Q_loss_Pipe)) 
            current_q_loss_pipe_snapshots.append(SimEngine.Q_loss_Pipe.copy()) 
            current_t_out_snapshots.append(SimEngine.T_out)
            current_tsupply_snapshots.append(Tsupply_current_step_value.copy()) # Save the Tsupply used for this step
        
        print(f"[{datetime.datetime.now()}] --- Main Timestep End: {SimEngine.datetimeStationary[-1]} ({ProgramModes.SimulationEngine}) ---")

    profiler.disable() 

elif ProgramModes.TempratureCalculationMode=='dynamic':
    print(f"[{datetime.datetime.now()}] Starting dynamic simulation setup ({ProgramModes.SimulationEngine})...")
    
    # List to collect data for PINN training
    pinn_data_list = []

    LoadMeasValues.updateTout(SimEngine, ProgramModes)
    
    # Initialize Tsupply based on mode for the first step
    if ProgramModes.TsupplyMode == 'MPC':
        # Match initial_tsupply / warm-up (avoid 135°C placeholder vs 115°C MPC state)
        Tsupply = np.array([initial_tsupply])
    elif ProgramModes.TsupplyMode in ['BenchmarkReplay', 'Custom']:
        if benchmark_tsupply_values is not None and len(benchmark_tsupply_values) > 0:
            Tsupply = np.array([benchmark_tsupply_values[0]])
        else:
            Tsupply = np.array([120.0])
    elif ProgramModes.TInput == 'Yes':
        Tsupply = np.array([LoadMeasValues.SupplyTemperature(SimEngine.datetimeStationary[-1])]) 
    else:
        Tsupply = np.array([120.0])
    
    # REMOVED: This stationary step wipes out the warm-up state!
    # SimEngine.timestepStationary(StaticData, hydraulicMesh, ProgramModes, LoadMeasValues, Tsupply, False)
    
    # ... (PlotResult updates) ...
    PlotResult.m_i.append(SimEngine.m_i.copy())
    PlotResult.p.append(SimEngine.p.copy())
    PlotResult.T_s.append(SimEngine.T.copy())
    PlotResult.HL1.append(SimEngine.HeatLoses)
    PlotResult.PumpPower.append(SimEngine.hydraulicPower)
    PlotResult.m_consumer.append(SimEngine.m_consumer.copy())

    dynamic_step_counter = 0
    mpc_tsupply_collected = []  # Collect optimized T_supply for FOM verification
    benchmark_idx = 0 # Initialize/Reset for dynamic run
    
    # Compute total MPC/stationary steps for progress
    total_stationary_steps = int((ProgramModes.endTime - ProgramModes.startTime).total_seconds() / (ProgramModes.stationaryTimeStep * 60))
    stationary_step_idx = 0
    
    while SimEngine.datetimeStationary[-1] < ProgramModes.endTime:
        stationary_step_idx += 1
        if ProgramModes.TsupplyMode == 'MPC' and mpc_controller:
            print(f"[{datetime.datetime.now()}] MPC step {stationary_step_idx}/{total_stationary_steps} | Time: {SimEngine.datetimeStationary[-1]}")
        
        # Determine Tsupply for the current step (Outer Loop)
        if ProgramModes.TsupplyMode == 'MPC' and mpc_controller:
            Tsupply = mpc_controller.optimize(SimEngine, StaticData, hydraulicMesh, ProgramModes, LoadMeasValues)
            mpc_tsupply_collected.append(float(Tsupply[0]))
        
        elif ProgramModes.TsupplyMode in ['BenchmarkReplay', 'Custom']:
            if benchmark_tsupply_values is not None and benchmark_idx < len(benchmark_tsupply_values):
                Tsupply = np.array([benchmark_tsupply_values[benchmark_idx]])
                benchmark_idx += 1
            else:
                Tsupply = np.array([120.0])
                print(f"[{datetime.datetime.now()}] {ProgramModes.TsupplyMode} profile exhausted, defaulting to 120.0°C")
            print(f"[{datetime.datetime.now()}] {ProgramModes.TsupplyMode} using Tsupply from profile: {Tsupply[0]:.2f}°C")
            
        elif ProgramModes.TsupplyMode == 'Default':
            Tsupply = np.array([120.0])

        while SimEngine.datetimeDynamic[-1] < SimEngine.datetimeStationary[-1] + SimEngine.time_change_stationary:
            if ProgramModes.TInput == 'Yes':
                Tsupply = np.array([LoadMeasValues.SupplyTemperature(SimEngine.datetimeDynamic[-1])]) 
            
            # Ensure W is updated using latest flow velocities before the dynamic step, especially crucial for GNN
            SimEngine.W = abs(np.concatenate((SimEngine.m_i, SimEngine.m_p, SimEngine.m_consumer, np.atleast_1d(SimEngine.m_supply)), axis=0)) * np.concatenate((SimEngine.cp, SimEngine.cp_Pumps, SimEngine.cp_consumer, np.atleast_1d(SimEngine.cp_Supply)), axis=0)

            dynamic_step_start_time = time.time()
            profiler.enable() # Start profiling only the dynamic step
            SimEngine.timestepDynamic(StaticData, ProgramModes, Tsupply)
            profiler.disable() # Stop profiling
            dynamic_step_end_time = time.time()
            dynamic_temp_calc_total_time += (dynamic_step_end_time - dynamic_step_start_time)
            
            PlotResult.T.append(SimEngine.T.copy())
            
            current_datetime = SimEngine.datetimeDynamic[-1]
            t_supply_val = Tsupply[0] if isinstance(Tsupply, np.ndarray) else Tsupply
            t_ambient = SimEngine.T_out

            # Collect data for each pipe and its segments
            if ProgramModes.ExportPINNData == 'Yes':
                for pipe_idx in range(StaticData.nbPipes):
                    velocity = SimEngine.v[pipe_idx]
                    temp_segments = SimEngine.DynamicTemperature.TPipe[pipe_idx]
                    control_length = SimEngine.DynamicTemperature.ControlLength[pipe_idx]
                    
                    if hasattr(temp_segments, '__iter__'):
                        for segment_idx, temp in enumerate(temp_segments):
                            # Calculate relative x position in the pipe
                            x_pos = segment_idx * control_length
                            
                            pinn_data_list.append({
                                'datetime': current_datetime,
                                'timestep': dynamic_step_counter,
                                'pipe_index': pipe_idx,
                                'x_pos': x_pos,
                                'temperature': temp,
                                'velocity': velocity,
                                'T_ambient': t_ambient,
                                'T_supply_inlet': t_supply_val
                            })
            
            dynamic_step_counter += 1

        LoadMeasValues.updateTout(SimEngine, ProgramModes)
        if not (ProgramModes.PowerInput == 'None' and ProgramModes.TInput == 'None'):
            LoadMeasValues.loadmat(SimEngine.datetimeStationary)           
        if len(SimEngine.datetimeStationary) > 0:
            if ProgramModes.TInput == 'Yes':
                Tsupply = np.array([LoadMeasValues.SupplyTemperature(SimEngine.datetimeDynamic[-1])]) 
            SimEngine.timestepDynamicHydraulic(StaticData, hydraulicMesh, ProgramModes, LoadMeasValues)
            PlotResult.m_i.append(SimEngine.m_i.copy())
            PlotResult.p.append(SimEngine.p.copy())
            PlotResult.m_consumer.append(SimEngine.m_consumer.copy())
            PlotResult.T_s.append(SimEngine.T.copy())
            PlotResult.HL1.append(SimEngine.HeatLoses)
            PlotResult.PumpPower.append(SimEngine.hydraulicPower)

    # Save MPC optimized T_supply values for FOM verification (format like custom_tsupply_values)
    if ProgramModes.TsupplyMode == 'MPC' and mpc_tsupply_collected:
        mpc_tsupply_path = os.path.join('simulation_output', 'mpc_optimized_tsupply_values.txt')
        if not os.path.exists('simulation_output'):
            os.makedirs('simulation_output')
        with open(mpc_tsupply_path, 'w') as f:
            f.write("# MPC optimized T_supply values - use with ProgramModes.TsupplyMode = 'Custom'\n")
            f.write("# Copy-paste the array into Main.py, or: exec(open('simulation_output/mpc_optimized_tsupply_values.txt').read())\n\n")
            f.write("custom_tsupply_values = ")
            # Format like custom_tsupply_values: ~6 values per line
            vals = mpc_tsupply_collected
            lines = []
            for i in range(0, len(vals), 6):
                chunk = vals[i:i+6]
                lines.append(", ".join(f"{v:.8f}" for v in chunk))
            f.write("[" + ",\n                         ".join(lines) + "]")
        print(f"[{datetime.datetime.now()}] MPC optimized T_supply values saved to {mpc_tsupply_path} ({len(mpc_tsupply_collected)} values)")

    # Export PINN data using Pandas
    if ProgramModes.ExportPINNData == 'Yes' and pinn_data_list:
        print(f"[{datetime.datetime.now()}] Exporting PINN training data...")
        pinn_df = pd.DataFrame(pinn_data_list)
        pinn_output_dir = 'pinn_training_data'
        if not os.path.exists(pinn_output_dir):
            os.makedirs(pinn_output_dir)
        
        pinn_filename = f"pinn_dynamic_data_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        pinn_filepath = os.path.join(pinn_output_dir, pinn_filename)
        pinn_df.to_csv(pinn_filepath, index=False)
        print(f"PINN training data exported to {pinn_filepath}")

    def export_dynamic_to_csv(plot_result, num_nodes, datetimes, output_dir='.', filename_prefix='simulation_results_dynamic'):
        """Exports dynamic simulation data to CSV files."""
        import pandas as pd
        import os
        import datetime

        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        # Create a separate summary CSV with network-wide values
        summary_data = []
        num_summary_steps = len(datetimes)
        for i in range(num_summary_steps):
            summary_data.append({
                'datetime': datetimes[i],
                'timestep': i,
                'total_heat_loss_network': plot_result.HL1[i] if i < len(plot_result.HL1) else 'N/A',
                'total_pump_power_network': plot_result.PumpPower[i] if i < len(plot_result.PumpPower) else 'N/A'
            })
        
        # Save summary CSV
        summary_df = pd.DataFrame(summary_data)
        summary_filename = f"{filename_prefix}_summary_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        summary_filepath = os.path.join(output_dir, summary_filename)
        summary_df.to_csv(summary_filepath, index=False)
        print(f"Dynamic network summary exported to {summary_filepath}")

    export_dynamic_to_csv(PlotResult, StaticData.nbNodes, SimEngine.datetimeStationary, output_dir='simulation_output')


            
        
simulation_end_time = time.time()
        
def export_to_csv(plot_result, num_nodes, output_dir='.', filename_prefix='simulation_results'):
    """Exports simulation data to a CSV file.

    Args:
        plot_result (PlotResult): The PlotResult object containing the simulation data.
        num_nodes (int): The number of nodes in the simulation.
        output_dir (str): The directory to save the CSV file in.
        filename_prefix (str): The prefix for the output CSV filename.
    """
    import pandas as pd
    import os

    # Create the output directory if it doesn't exist
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Prepare data for each time step
    all_data = []
    for i in range(len(plot_result.T)):
        for j in range(num_nodes):
            all_data.append({
                'timestep': i,
                'node_number': j,
                'temperature': plot_result.T[i][j] if i < len(plot_result.T) and j < len(plot_result.T[i]) else 'N/A',
                'pressure': plot_result.p[i][j] if i < len(plot_result.p) and j < len(plot_result.p[i]) else 'N/A',
                'mass_flow': plot_result.m_i[i][j] if i < len(plot_result.m_i) and j < len(plot_result.m_i[i]) else 'N/A'
            })

    # Create a DataFrame and save to CSV
    df = pd.DataFrame(all_data)
    filename = f"{filename_prefix}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    filepath = os.path.join(output_dir, filename)
    df.to_csv(filepath, index=False)
    print(f"Data exported to {filepath}")
    
    # Create a separate summary CSV with network-wide values
    summary_data = []
    for i in range(len(plot_result.T)):
        summary_data.append({
            'timestep': i,
            'total_heat_loss_network': plot_result.HL1[i] if i < len(plot_result.HL1) else 'N/A',
            'total_pump_power_network': plot_result.PumpPower[i] if i < len(plot_result.PumpPower) else 'N/A'
        })
    
    # Save summary CSV
    summary_df = pd.DataFrame(summary_data)
    summary_filename = f"{filename_prefix}_network_summary_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    summary_filepath = os.path.join(output_dir, summary_filename)
    summary_df.to_csv(summary_filepath, index=False)
    print(f"Network summary exported to {summary_filepath}")

# Calculate and print execution time breakdown
total_duration = simulation_end_time - start_time
initialization_duration = initialization_end_time - start_time
hydraulic_mesh_duration = hydraulic_mesh_end_time - hydraulic_mesh_start_time
simulation_duration = simulation_end_time - simulation_start_time

print("\n--- Execution Time Breakdown ---")
print(f"Total Initialization:          {initialization_duration:.4f}s")
print(f"  - Hydraulic Mesh Setup:      {hydraulic_mesh_duration:.4f}s")
print(f"Simulation Run Time:           {simulation_duration:.4f}s")
if ProgramModes.TempratureCalculationMode=='dynamic':
    print(f"  - Dynamic Temp Calc:         {dynamic_temp_calc_total_time:.4f}s")
print(f"Total Execution Time:          {total_duration:.4f}s")
print("--------------------------------\n")

# Snapshot Saving (Adjusted for dynamic snapshot_dir) 
if ProgramModes.TempratureCalculationMode=='default' or ProgramModes.TempratureCalculationMode=='stationary':
    if current_datetime_snapshots: # Check if snapshots were collected
        if ProgramModes.EnableSnapshotSaving:
            print(f"\n[{datetime.datetime.now()}] Saving {ProgramModes.SimulationEngine} snapshots to {snapshot_dir}...")
            np.save(os.path.join(snapshot_dir, f'{ProgramModes.SimulationEngine.lower()}_datetimes.npy'), np.array(current_datetime_snapshots))
            np.save(os.path.join(snapshot_dir, f'{ProgramModes.SimulationEngine.lower()}_T_snapshots.npy'), np.array(current_T_snapshots).T)
            np.save(os.path.join(snapshot_dir, f'{ProgramModes.SimulationEngine.lower()}_rho_nodes_snapshots.npy'), np.array(current_rho_nodes_snapshots).T)
            np.save(os.path.join(snapshot_dir, f'{ProgramModes.SimulationEngine.lower()}_cp_nodes_snapshots.npy'), np.array(current_cp_nodes_snapshots).T)
            np.save(os.path.join(snapshot_dir, f'{ProgramModes.SimulationEngine.lower()}_viscosity_nodes_snapshots.npy'), np.array(current_viscosity_nodes_snapshots).T)
            np.save(os.path.join(snapshot_dir, f'{ProgramModes.SimulationEngine.lower()}_heat_losses_sum_snapshots.npy'), np.array(current_heat_losses_snapshots))
            np.save(os.path.join(snapshot_dir, f'{ProgramModes.SimulationEngine.lower()}_q_loss_pipe_snapshots.npy'), np.array(current_q_loss_pipe_snapshots).T)
            np.save(os.path.join(snapshot_dir, f'{ProgramModes.SimulationEngine.lower()}_t_out_snapshots.npy'), np.array(current_t_out_snapshots))
            np.save(os.path.join(snapshot_dir, f'{ProgramModes.SimulationEngine.lower()}_tsupply_snapshots.npy'), np.array(current_tsupply_snapshots).T if current_tsupply_snapshots and isinstance(current_tsupply_snapshots[0], np.ndarray) else np.array(current_tsupply_snapshots))
            print(f"[{datetime.datetime.now()}] {ProgramModes.SimulationEngine} snapshots saved to '{snapshot_dir}/' directory.")
        else:
            print(f"\n[{datetime.datetime.now()}] Snapshot saving is DISABLED for {ProgramModes.SimulationEngine} run (EnableSnapshotSaving=False).")
    else:
        print(f"[{datetime.datetime.now()}] No {ProgramModes.SimulationEngine} snapshots collected to save.")
#  End Snapshot Saving 

# Export data to CSV
export_to_csv(PlotResult, StaticData.nbNodes, output_dir='simulation_output')
    
# Load FOM key data if it exists (for ROM comparison runs)
fom_key_data = None
if ProgramModes.SimulationEngine == 'ROM':
    try:
        with open('fom_key_data.json', 'r') as f:
            fom_key_data = json.load(f)
        print("INFO: Successfully loaded fom_key_data.json for ROM plotting comparison.")
    except FileNotFoundError:
        print("INFO: fom_key_data.json not found. Proceeding with ROM-only data for plotting.")
    except Exception as e:
        print(f"WARNING: Could not load fom_key_data.json. Error: {e}")

PlotResult.plot_combined(SimEngine, StaticData, ProgramModes, fom_key_data=fom_key_data) 
# print(sum(PlotResult.HL1)*ProgramModes.stationaryTimeStep/60*1e-6,'MWh') # HL1 is already sums
total_heat_loss_joules = sum(h_sum * ProgramModes.stationaryTimeStep * 60 for h_sum in PlotResult.HL1 if isinstance(h_sum, (int, float, np.number)))
print(f"Total Heat Loss from PlotResult.HL1: {total_heat_loss_joules * 1e-6 / 3600:.4f} MWh ({ProgramModes.SimulationEngine} run)") # Convert Joules to MWh



print("\n\n--- cProfile Stats ---") 
s = io.StringIO()                  
sortby = pstats.SortKey.CUMULATIVE 
ps = pstats.Stats(profiler, stream=s).sort_stats(sortby) 
ps.print_stats(50) 
print(s.getvalue())                
# profiler.dump_stats(os.path.join(snapshot_dir, 'rom_profile.prof')) 
# print(f"Profiling data saved to {os.path.join(snapshot_dir, 'rom_profile.prof')}") 

if __name__ == "__main__":
    
    # --- Initialize Data Structures ---
    # PlotResult = PlotResult(ProgramModes) # Re-instantiation of existing object causes error if name shadowed
    mpc_data_recorder = [] # To store data for NN training
    
    if ProgramModes.SystemMode=='TimeSeries' and ProgramModes.TempratureCalculationMode=='stationary':
        
        # --- Save Recorded Data for NN Training ---
        if mpc_data_recorder:
            # Convert list of dicts to a structured NumPy array for easier handling later
            # We define the data type for each column
            dtype = [('T_supply', 'f8'), ('T_ambient', 'f8'), ('Heat_Demand', 'f8'),
                     ('Heat_Loss', 'f8'), ('Pump_Power', 'f8'), ('P_outlet', 'f8'), 
                     ('P_inlet', 'f8'), ('P_diff_min', 'f8')]
            
            # Create an empty array with the correct shape and dtype
            data_array = np.empty(len(mpc_data_recorder), dtype=dtype)
            
            # Fill the array
            for i, record in enumerate(mpc_data_recorder):
                data_array[i] = (record['T_supply'], record['T_ambient'], record['Heat_Demand'],
                                 record['Heat_Loss'], record['Pump_Power'], record['P_outlet'],
                                 record['P_inlet'], record['P_diff_min'])
            
            output_filename = 'mpc_training_data.npy'
            np.save(output_filename, data_array)
            print(f"\nSuccessfully saved MPC training data to '{output_filename}'")
            print(f"Recorded {len(data_array)} timesteps.")

    
    elif ProgramModes.SystemMode=='coupling' and ProgramModes.TempratureCalculationMode=='stationary':
        
        # --- Save Recorded Data for NN Training ---
        if mpc_data_recorder:
            # Convert list of dicts to a structured NumPy array for easier handling later
            # We define the data type for each column
            dtype = [('T_supply', 'f8'), ('T_ambient', 'f8'), ('Heat_Demand', 'f8'),
                     ('Heat_Loss', 'f8'), ('Pump_Power', 'f8'), ('P_outlet', 'f8'), 
                     ('P_inlet', 'f8'), ('P_diff_min', 'f8')]
            
            # Create an empty array with the correct shape and dtype
            data_array = np.empty(len(mpc_data_recorder), dtype=dtype)
            
            # Fill the array
            for i, record in enumerate(mpc_data_recorder):
                data_array[i] = (record['T_supply'], record['T_ambient'], record['Heat_Demand'],
                                 record['Heat_Loss'], record['Pump_Power'], record['P_outlet'],
                                 record['P_inlet'], record['P_diff_min'])
            
            output_filename = 'mpc_training_data.npy'
            np.save(output_filename, data_array)
            print(f"\nSuccessfully saved MPC training data to '{output_filename}'")
            print(f"Recorded {len(data_array)} timesteps.") 
