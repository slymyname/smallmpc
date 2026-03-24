#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Plot StandardConsumptionProfile to visualize expected demand (power) dynamics.
Demand drives massflow and temperature behavior in the district heating simulation.
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for saving without display
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime
import sys
import os

# Add project root for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from StandardConsumptionProfile import StandardConsumptionProfile


def plot_demand_profiles():
    """Plot demand (power) profiles for different seasons and consumer types."""
    scp = StandardConsumptionProfile()

    # Consumer types used in LEACaGE network
    consumer_types = [
        'OneFamilyHouse.RoomAndWaterOld',
        'OneFamilyHouse.RoomAndWaterNew',
        'MultiFamilyHouse.RoomAndWaterOld',
        'MultiFamilyHouse.RoomAndWaterNew',
    ]

    # Outdoor temperatures: winter (cold), mild, summer (warm)
    T_outdoor = {
        'Winter (T_out=2°C)': 2,
        'Mild (T_out=10°C)': 10,
        'Summer (T_out=20°C)': 20,
    }

    # Weekday: 0=Monday, 5=Saturday
    weekdays = {'Monday': 0, 'Saturday': 5}

    fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex=True)
    fig.suptitle('Standard Consumption Profile – Demand (Power) vs Hour of Day\n'
                 'Drives massflow and temperature dynamics in the simulation',
                 fontsize=12)

    hours = np.arange(24)
    Qa_nominal = 100e3  # 100 kW nominal annual heat demand for scaling

    for ax, consumer in zip(axes.ravel(), consumer_types):
        denom = scp.prepareConsumption(consumer)
        ax.set_title(consumer.replace('.', ' – '))

        for label, T_out in T_outdoor.items():
            P = np.array([
                scp.calcConsumption(consumer, denom, Qa_nominal, T_out, weekdays['Monday'], h)
                for h in hours
            ])
            ax.plot(hours, P / 1000, 'o-', label=label, markersize=4)

        ax.set_xlabel('Hour of day')
        ax.set_ylabel('Power (kW)')
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.set_xlim(-0.5, 23.5)
        ax.set_xticks(hours[::2])

    plt.tight_layout()
    plt.savefig('consumption_profile_by_season.png', dpi=150, bbox_inches='tight')
    print("Saved: consumption_profile_by_season.png")
    plt.close()


def plot_24h_massflow_reference():
    """
    Plot a 24h reference showing expected demand shape for a typical day.
    Use this to compare with simulation massflow plots.
    """
    scp = StandardConsumptionProfile()

    # Representative mix: OFH + MFH (similar to LEACaGE)
    consumer = 'OneFamilyHouse.RoomAndWaterOld'
    denom = scp.prepareConsumption(consumer)
    Qa = 100e3

    # January (winter) vs August (summer)
    scenarios = [
        ('January (T_out=10°C)', 10, 'tab:blue'),
        ('August (T_out=22°C)', 22, 'tab:orange'),
    ]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    hours = np.arange(24)
    times = [datetime(2024, 1, 1, h, 0) for h in hours]

    # --- Power (demand) profile ---
    ax1.set_title('Demand Profile (Power) – Reference for Massflow Shape')
    for label, T_out, color in scenarios:
        P = np.array([
            scp.calcConsumption(consumer, denom, Qa, T_out, 0, h) for h in hours
        ])
        ax1.plot(times, P / 1000, 'o-', label=label, color=color, markersize=5)
    ax1.set_ylabel('Power (kW)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
    ax1.xaxis.set_major_locator(mdates.HourLocator(interval=3))

    # --- Relative demand (normalized 0–1) – direct proxy for massflow shape ---
    ax2.set_title('Relative Demand (Normalized) – Expected Massflow Shape')
    for label, T_out, color in scenarios:
        P = np.array([
            scp.calcConsumption(consumer, denom, Qa, T_out, 0, h) for h in hours
        ])
        P_norm = P / np.max(P) if np.max(P) > 0 else P
        ax2.plot(times, P_norm, 'o-', label=label, color=color, markersize=5)
    ax2.set_ylabel('Relative demand (0–1)')
    ax2.set_xlabel('Time of day')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
    ax2.xaxis.set_major_locator(mdates.HourLocator(interval=3))

    fig.autofmt_xdate()
    plt.tight_layout()
    plt.savefig('consumption_profile_24h_reference.png', dpi=150, bbox_inches='tight')
    print("Saved: consumption_profile_24h_reference.png")
    plt.close()


def plot_sigmoid_vs_outdoor_temp():
    """Plot how demand scales with outdoor temperature (sigmoid)."""
    scp = StandardConsumptionProfile()
    consumer = 'OneFamilyHouse.RoomAndWaterOld'
    A, B, C, D = scp.getSigmoidCoeff(consumer)

    T_range = np.linspace(-10, 30, 100)
    h = np.array([scp.calcSigmoid(T, A, B, C, D) for T in T_range])

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(T_range, h, 'b-', linewidth=2)
    ax.axvline(10, color='gray', linestyle='--', alpha=0.7, label='Jan ~10°C')
    ax.axvline(22, color='orange', linestyle='--', alpha=0.7, label='Aug ~22°C')
    ax.set_xlabel('Outdoor temperature (°C)')
    ax.set_ylabel('Sigmoid factor h (demand multiplier)')
    ax.set_title('Demand vs Outdoor Temperature (Sigmoid)\nHigher h = more heating demand')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('consumption_sigmoid_vs_Tout.png', dpi=150, bbox_inches='tight')
    print("Saved: consumption_sigmoid_vs_Tout.png")
    plt.close()


if __name__ == '__main__':
    print("Plotting Standard Consumption Profile...")
    plot_demand_profiles()
    plot_24h_massflow_reference()
    plot_sigmoid_vs_outdoor_temp()
    print("Done.")
