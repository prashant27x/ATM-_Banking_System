"""
Analytics and Visual Reporting module for the Multi-User AI Face-Verified ATM Banking System.
Generates modern, dark-themed Matplotlib visual charts strictly for the logged-in user.
"""

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import pandas as pd
import numpy as np
from typing import Optional
import config
from src.database import get_all_transactions_df, get_user

# Dark theme palette for Matplotlib charts
CHART_BG = config.THEME["bg_card"]
PLOT_BG = config.THEME["bg_dark"]
TEXT_COLOR = config.THEME["text_primary"]
MUTED_TEXT = config.THEME["text_secondary"]
GRID_COLOR = config.THEME["border"]
CYAN = config.THEME["accent_cyan"]
BLUE = config.THEME["accent_blue"]
GREEN = config.THEME["success"]
RED = config.THEME["danger"]
ORANGE = config.THEME["warning"]

def create_analytics_figure(account_number: Optional[str] = None) -> Figure:
    """
    Generate a 6-panel comprehensive analytics dashboard figure strictly for the specified user account.
    """
    account_number = str(account_number).strip() if account_number else None
    df = get_all_transactions_df(account_number)
    user = get_user(account_number) if account_number else None
    user_name = user.get("full_name", user.get("name", "User")) if user else "Account"
    
    # Create Figure
    fig = Figure(figsize=(12, 7.5), dpi=100, facecolor=CHART_BG)
    fig.subplots_adjust(left=0.06, right=0.96, top=0.92, bottom=0.08, wspace=0.32, hspace=0.45)
    
    # Title
    title_text = f"ATM Intelligence & Risk Analytics - {user_name} (Acc: {account_number})"
    fig.suptitle(title_text, color=TEXT_COLOR, fontsize=14, fontweight="bold", y=0.98)

    if df.empty or len(df) == 0:
        ax = fig.add_subplot(111)
        ax.set_facecolor(PLOT_BG)
        ax.text(0.5, 0.5, "No personal transaction records found for this account.\nDeposit or withdraw funds to generate intelligent analytics.",
                ha="center", va="center", color=MUTED_TEXT, fontsize=12)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color(GRID_COLOR)
        return fig

    # 1. Deposits vs Withdrawals (Donut Chart)
    ax1 = fig.add_subplot(231)
    ax1.set_facecolor(CHART_BG)
    type_counts = df["transaction_type"].value_counts()
    labels = type_counts.index.tolist()
    counts = type_counts.values.tolist()
    colors = [GREEN if l == "DEPOSIT" else RED for l in labels]
    
    wedges, texts, autotexts = ax1.pie(
        counts, 
        labels=labels, 
        autopct='%1.1f%%', 
        colors=colors,
        startangle=140,
        pctdistance=0.75,
        wedgeprops=dict(width=0.45, edgecolor=CHART_BG, linewidth=2),
        textprops=dict(color=TEXT_COLOR, fontsize=9)
    )
    for at in autotexts:
        at.set_color('#FFFFFF')
        at.set_fontweight('bold')
    ax1.set_title("Deposits vs Withdrawals", color=TEXT_COLOR, fontsize=10, fontweight="bold")

    # 2. Account Balance Trajectory (Area / Line Chart)
    ax2 = fig.add_subplot(232)
    ax2.set_facecolor(PLOT_BG)
    df_sorted = df.copy().reset_index()
    ax2.plot(df_sorted.index + 1, df_sorted["balance_after"], color=CYAN, linewidth=2.2, marker='o', markersize=4)
    ax2.fill_between(df_sorted.index + 1, df_sorted["balance_after"], color=CYAN, alpha=0.2)
    ax2.set_title("Account Balance Trajectory", color=TEXT_COLOR, fontsize=10, fontweight="bold")
    ax2.set_xlabel("Transaction Sequence", color=MUTED_TEXT, fontsize=8)
    ax2.set_ylabel("Balance (₹)", color=MUTED_TEXT, fontsize=8)
    ax2.tick_params(colors=MUTED_TEXT, labelsize=7)
    ax2.grid(True, linestyle="--", alpha=0.3, color=GRID_COLOR)
    for spine in ax2.spines.values():
        spine.set_color(GRID_COLOR)

    # 3. Transaction Amount Distribution (Histogram)
    ax3 = fig.add_subplot(233)
    ax3.set_facecolor(PLOT_BG)
    amounts = df["amount"]
    ax3.hist(amounts, bins=min(10, max(3, len(amounts))), color=BLUE, edgecolor=CHART_BG, alpha=0.85)
    ax3.set_title("Amount Distribution (₹)", color=TEXT_COLOR, fontsize=10, fontweight="bold")
    ax3.set_xlabel("Amount Bracket (₹)", color=MUTED_TEXT, fontsize=8)
    ax3.set_ylabel("Frequency", color=MUTED_TEXT, fontsize=8)
    ax3.tick_params(colors=MUTED_TEXT, labelsize=7)
    ax3.grid(True, linestyle="--", alpha=0.3, color=GRID_COLOR)
    for spine in ax3.spines.values():
        spine.set_color(GRID_COLOR)

    # 4. Daily Transaction Volume Trend
    ax4 = fig.add_subplot(234)
    ax4.set_facecolor(PLOT_BG)
    daily_vol = df.groupby("date")["amount"].sum()
    dates = [d.split("-")[-2] + "/" + d.split("-")[-1] for d in daily_vol.index]
    ax4.bar(dates, daily_vol.values, color=CYAN, width=0.5, edgecolor=CHART_BG)
    ax4.set_title("Daily Transaction Volume", color=TEXT_COLOR, fontsize=10, fontweight="bold")
    ax4.set_xlabel("Date (MM/DD)", color=MUTED_TEXT, fontsize=8)
    ax4.set_ylabel("Volume (₹)", color=MUTED_TEXT, fontsize=8)
    ax4.tick_params(colors=MUTED_TEXT, labelsize=7, rotation=25)
    ax4.grid(True, linestyle="--", alpha=0.3, color=GRID_COLOR)
    for spine in ax4.spines.values():
        spine.set_color(GRID_COLOR)

    # 5. Hourly Activity Pattern
    ax5 = fig.add_subplot(235)
    ax5.set_facecolor(PLOT_BG)
    hours = df["time"].apply(lambda t: int(t.split(":")[0]) if ":" in str(t) else 12)
    hour_counts = hours.value_counts().sort_index()
    ax5.plot(hour_counts.index, hour_counts.values, marker='s', color=ORANGE, linewidth=2, markersize=5)
    ax5.set_title("Activity by Hour of Day", color=TEXT_COLOR, fontsize=10, fontweight="bold")
    ax5.set_xlabel("Hour (24h)", color=MUTED_TEXT, fontsize=8)
    ax5.set_ylabel("Count", color=MUTED_TEXT, fontsize=8)
    ax5.tick_params(colors=MUTED_TEXT, labelsize=7)
    ax5.grid(True, linestyle="--", alpha=0.3, color=GRID_COLOR)
    for spine in ax5.spines.values():
        spine.set_color(GRID_COLOR)

    # 6. AI Risk Score Classification
    ax6 = fig.add_subplot(236)
    ax6.set_facecolor(PLOT_BG)
    risk_counts = df["risk_status"].value_counts()
    risk_labels = risk_counts.index.tolist()
    risk_vals = risk_counts.values.tolist()
    risk_colors = [RED if r == "SUSPICIOUS" else GREEN for r in risk_labels]
    bars = ax6.bar(risk_labels, risk_vals, color=risk_colors, width=0.45)
    for bar in bars:
        yval = bar.get_height()
        ax6.text(bar.get_x() + bar.get_width()/2.0, yval + 0.05, f"{int(yval)}", ha='center', va='bottom', color=TEXT_COLOR, fontsize=8, fontweight='bold')
    ax6.set_title("AI Risk Classification", color=TEXT_COLOR, fontsize=10, fontweight="bold")
    ax6.set_ylabel("Transactions", color=MUTED_TEXT, fontsize=8)
    ax6.tick_params(colors=MUTED_TEXT, labelsize=8)
    ax6.grid(True, linestyle="--", alpha=0.3, color=GRID_COLOR)
    for spine in ax6.spines.values():
        spine.set_color(GRID_COLOR)

    return fig
