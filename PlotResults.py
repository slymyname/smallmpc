# -*- coding: utf-8 -*-
"""
Created on Tue Jul  2 09:49:29 2024

@author: sander
"""

import matplotlib.pyplot as plt
import numpy as np
import matplotlib.dates as mdates
import json
import os

class PlotResult:
    
    def __init__(self,ProgramModes):
        self.T=[]
        self.m_i=[]
        self.m_consumer=[]
        self.p=[]
        self.T_s=[]
        self.HL1=[]
        self.HL2=[]
        self.PumpPower=[]
        self.HeatDelivered=[]
        # Attributes for Main.py data collection
        self.T_supply = []
        self.p_plant = []
        self.p_diff_consumer_min = []

    def plotT(self, ax, TimeSeries, ProgramModes, node_indices=None):
        arrayT = np.vstack(self.T)
        if node_indices is None or len(node_indices) == 0:
            node_indices = np.arange(arrayT.shape[1])
        
        plot_data = arrayT[:, node_indices]

        time_data = []
        if ProgramModes.TempratureCalculationMode=='default' or ProgramModes.TempratureCalculationMode=='stationary':
            time_data = TimeSeries.datetimeStationary[:]
        elif ProgramModes.TempratureCalculationMode=='dynamic':
            time_data = TimeSeries.datetimeDynamic[:]
            
        # Adjust time_data to match plot_data length (handle warm-up offset)
        if len(time_data) > len(plot_data):
            time_data = time_data[-len(plot_data):]
        elif len(time_data) < len(plot_data):
             # Should not happen typically, but safeguard
             plot_data = plot_data[:len(time_data)]

        for i, node_idx in enumerate(node_indices):
            ax.plot(time_data, plot_data[:, i], label=f'Node {node_idx}', drawstyle='steps-post')

        ax.set_title('Temperature Plot')
        ax.set_ylabel(r'Temperature in $°C$')
        ax.grid(True)
        
        if plot_data.size > 0:
            y_min, y_max = np.min(plot_data), np.max(plot_data)
            padding = (y_max - y_min) * 0.1 if (y_max - y_min) > 1e-9 else 0.1
            ax.set_ylim([y_min - padding, y_max + padding])

        ax.legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize='x-small')

    def plotp(self, ax, TimeSeries, ProgramModes, node_indices=None):
        arrayp = np.vstack(self.p)
        if node_indices is None or len(node_indices) == 0:
            node_indices = np.arange(arrayp.shape[1])
            
        plot_data = arrayp[:, node_indices]
        
        # Adjust time_data for pressure plot
        time_data = TimeSeries.datetimeStationary[:]
        if len(time_data) > len(plot_data):
            time_data = time_data[-len(plot_data):]
        # Exclude last point to avoid boundary spike at endTime (demand/weather transition)
        if len(plot_data) > 1:
            plot_data = plot_data[:-1]
            time_data = time_data[:-1]
            
        for i, node_idx in enumerate(node_indices):
            ax.plot(time_data, plot_data[:, i], label=f'Node {node_idx}', drawstyle='steps-post')

        ax.set_title('Pressure Plot')
        ax.set_ylabel(r'Pressure in $bar$')
        ax.grid(True)
        
        if plot_data.size > 0:
            y_min, y_max = np.min(plot_data), np.max(plot_data)
            padding = (y_max - y_min) * 0.1 if (y_max - y_min) > 1e-9 else 0.1
            ax.set_ylim([y_min - padding, y_max + padding])
    

    
    def plotm_i(self, ax, TimeSeries, ProgramModes, pipe_indices=None):
        arraym_i = np.vstack(self.m_i)
        if pipe_indices is None or len(pipe_indices) == 0:
            pipe_indices = np.arange(arraym_i.shape[1])
            
        plot_data = arraym_i[:, pipe_indices]
        
        # Adjust time_data for massflow plot
        time_data = TimeSeries.datetimeStationary[:]
        if len(time_data) > len(plot_data):
            time_data = time_data[-len(plot_data):]
        # Exclude last point to avoid boundary spike at endTime (demand/weather transition)
        if len(plot_data) > 1:
            plot_data = plot_data[:-1]
            time_data = time_data[:-1]
            
        for i, pipe_idx in enumerate(pipe_indices):
            ax.plot(time_data, plot_data[:, i], label=f'Pipe {pipe_idx}', drawstyle='steps-post')

        ax.set_title('Massflow Plot')
        ax.set_ylabel(r'Massflow in $\frac{kg}{s}$')
        ax.grid(True)

        if plot_data.size > 0:
            y_min, y_max = np.min(plot_data), np.max(plot_data)
            padding = (y_max - y_min) * 0.1 if (y_max - y_min) > 1e-9 else 0.1
            ax.set_ylim([y_min - padding, y_max + padding])

        ax.legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize='x-small')
        
    def plotHeatLosses(self, ax, TimeSeries, ProgramModes):
        # Convert lists to arrays for plotting
        arrayPumpPower = np.array(self.PumpPower).flatten()
        arrayHeatDelivered = np.array(self.HeatDelivered).flatten()
        arrayHeatLoss = np.array(self.HL1).flatten()
        
        datetimes = TimeSeries.datetimeStationary[:]
        
        # Adjust datetimes to match data length
        if len(datetimes) > len(arrayHeatLoss):
             datetimes = datetimes[-len(arrayHeatLoss):]
        # Exclude last point to avoid boundary spike at endTime (demand/weather transition)
        if len(arrayHeatLoss) > 1:
            n = len(arrayHeatLoss) - 1
            arrayHeatLoss = arrayHeatLoss[:n]
            datetimes = datetimes[:n]
            if len(arrayPumpPower) > n:
                arrayPumpPower = arrayPumpPower[:n]
            if len(arrayHeatDelivered) > n:
                arrayHeatDelivered = arrayHeatDelivered[:n]
        
        # Plot Pump Power in green
        if len(arrayPumpPower) == len(datetimes):
            ax.plot(datetimes, arrayPumpPower, label='Total Pump Power', drawstyle='steps-post', color='green')
        
        # Plot Heat Delivered to Consumers in orange
        if len(arrayHeatDelivered) == len(datetimes):
            ax.plot(datetimes, arrayHeatDelivered, label='Heat Delivered', drawstyle='steps-post', color='orange')

        # Plot Heat Loss in red
        if len(arrayHeatLoss) == len(datetimes):
             ax.plot(datetimes, arrayHeatLoss, label='Total Heat Loss', drawstyle='steps-post', color='red')

        ax.set_title('Power and Loss Plot')
        ax.set_ylabel(r'Power / Loss in $W$')
        ax.grid(True)
        ax.legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize='x-small')

    def plot_mpc_states(self, TimeSeries, StaticData):
        fig, axes = plt.subplots(2, 2, figsize=(16, 10), sharex=True, constrained_layout=True)
        fig.suptitle('MPC-Relevant States and Constraints', fontsize=16)
        ax = axes.ravel()
        
        datetimes = TimeSeries.datetimeStationary[:]

        # 1. Objective Function Components
        ax[0].plot(datetimes, [val / 1e6 for val in self.HL1], label='Total Heat Loss (MW)', color='red', drawstyle='steps-post')
        ax0_twin = ax[0].twinx()
        ax0_twin.plot(datetimes, [val / 1e6 for val in self.PumpPower], label='Total Pump Power (MW)', color='blue', drawstyle='steps-post')
        ax[0].set_title('Objective Function Components')
        ax[0].set_ylabel('Heat Loss (MW)', color='red')
        ax0_twin.set_ylabel('Pump Power (MW)', color='blue')
        ax[0].grid(True)
        ax[0].legend(loc='upper left')
        ax0_twin.legend(loc='upper right')

        # 2. Plant Pressures
        p_plant_array = np.array(self.p_plant)
        if p_plant_array.ndim > 1:
            ax[1].plot(datetimes, p_plant_array[:, 0], label='Outlet Pressure', color='darkorange', drawstyle='steps-post')
            ax[1].plot(datetimes, p_plant_array[:, 1], label='Inlet Pressure', color='purple', drawstyle='steps-post')
        ax[1].axhline(y=17.5, color='darkorange', linestyle='--', label='Max Outlet Pressure (17.5 bar)')
        ax[1].axhline(y=4, color='purple', linestyle='--', label='Min Inlet Pressure (4 bar)')
        ax[1].set_title('Power Plant Pressures')
        ax[1].set_ylabel('Pressure (bar)')
        ax[1].grid(True)
        ax[1].legend()

        # 3. Minimum Consumer Pressure Difference
        ax[2].plot(datetimes, self.p_diff_consumer_min, label='Min. Consumer Pressure Difference', color='green', drawstyle='steps-post')
        ax[2].axhline(y=0.8, color='green', linestyle='--', label='Min Required Difference (0.8 bar)')
        ax[2].set_title('Consumer Pressure Difference')
        ax[2].set_ylabel('Pressure Difference (bar)')
        ax[2].grid(True)
        ax[2].legend()
        ax[2].set_xlabel('Time')


        # 4. Supply Temperature
        T_supply_flat = [item[0] if isinstance(item, np.ndarray) and item.size > 0 else item for item in self.T_supply]
        ax[3].plot(datetimes, T_supply_flat, label='Supply Temperature', color='magenta', drawstyle='steps-post')
        ax[3].axhline(y=150, color='magenta', linestyle='--', label='Max Supply Temp (150°C)')
        ax[3].axhline(y=80, color='magenta', linestyle=':', label='Min Supply Temp (80°C)')
        ax[3].set_title('Supply Temperature (MPC Input)')
        ax[3].set_ylabel('Temperature (°C)')
        ax[3].grid(True)
        ax[3].legend()
        ax[3].set_xlabel('Time')

        locator = mdates.AutoDateLocator(minticks=5, maxticks=10)
        formatter = mdates.ConciseDateFormatter(locator)
        for axis in ax:
            axis.xaxis.set_major_locator(locator)
            axis.xaxis.set_major_formatter(formatter)

        fig.autofmt_xdate()
        plt.show()

    def plot_combined(self, TimeSeries, StaticData, ProgramModes, fom_key_data=None):
        fig, axes = plt.subplots(2, 2, sharex=True, figsize=(16, 9), constrained_layout=True)
        axes = axes.flatten()

        node_indices = None
        pipe_indices = None

        self.plotT(axes[0], TimeSeries, ProgramModes, node_indices=node_indices)
        self.plotp(axes[1], TimeSeries, ProgramModes, node_indices=node_indices)
        self.plotm_i(axes[2], TimeSeries, ProgramModes, pipe_indices=pipe_indices)
        self.plotHeatLosses(axes[3], TimeSeries, ProgramModes)

        # Set xlabel only for the bottom row of subplots
        axes[2].set_xlabel('Time')
        axes[3].set_xlabel('Time')
        
        locator = mdates.AutoDateLocator(minticks=5, maxticks=10)
        formatter = mdates.DateFormatter('%m-%d %H')
        for ax in axes:
            ax.xaxis.set_major_locator(locator)
            ax.xaxis.set_major_formatter(formatter)

        fig.autofmt_xdate() # Rotates and aligns the x-axis labels
        plt.show()
        # self.plot_mpc_states(TimeSeries, StaticData)
    
    def plot_meas_sim(self,TimeSeries,LoadMeasValues,StaticData,ProgramModes,measType,no):
        plt.figure()
        if not LoadMeasValues.Data:
            print("No measurement data loaded to plot against.")
            return

        data_found = False
        target_akz = ""
        if measType == 'm':
            target_akz = StaticData.mMeasurements[no, 0] + 'XQ20'
            ValuesCalc = np.array([m[StaticData.mMeasurements[no, 1]] for m in self.m_i])
            TimeCalc = TimeSeries.datetimeStationary
        elif measType == 'T':
            target_akz = StaticData.TMeasurements[no, 0] + 'XQ01'
            ValuesCalc = np.array([T[StaticData.TMeasurements[no, 1]] for T in self.T])
            if ProgramModes.TempratureCalculationMode in ['default', 'stationary']:
                TimeCalc = TimeSeries.datetimeStationary
            else:
                TimeCalc = TimeSeries.datetimeDynamic
        elif measType == 'p':
            target_akz = StaticData.pMeasurements[no, 0] + 'XQ01'
            ValuesCalc = np.array([p[StaticData.pMeasurements[no, 1]] for p in self.p])
            TimeCalc = TimeSeries.datetimeStationary

        for data_set in LoadMeasValues.Data:
            for entry in data_set:
                if entry.get("AKZ") == target_akz:
                    ValuesMeas = entry['value']
                    TimeMeas = entry['time']
                    if measType == 'm':
                        ValuesMeas = ValuesMeas / 3.6
                    
                    plt.plot(TimeMeas, ValuesMeas, label=f'Measured ({target_akz})')
                    data_found = True
                    break
            if data_found:
                        break
                    
        if not data_found:
            print(f"Warning: No measurement data found for AKZ: {target_akz}")
            return
        
        plt.plot(TimeCalc, ValuesCalc, label=f'Calculated ({target_akz})')
        plt.xlabel('Datetime')
        plt.ylabel('Values')
        plt.grid(True)
        plt.xticks(rotation=45)
        plt.legend()
        plt.tight_layout()
        plt.show()
    