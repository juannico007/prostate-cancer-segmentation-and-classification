#!/usr/bin/env python3
"""
Analyze and visualize the distribution of lesions by PRIMARY class (3, 4, 5).
Outputs a histogram and a console table with the distribution data.
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

def load_and_analyze_lesions():
    """Load data and analyze lesion distribution by PRIMARY class."""
    # Get the data file path
    repo_root = Path(__file__).parent.parent
    data_file = repo_root / 'Data' / 'data_with_new_lesions.csv'
    
    # Load the data
    df = pd.read_csv(data_file)
    
    # Filter for PRIMARY classes 3, 4, and 5
    df_filtered = df#[df['PRIMARY'].isin([3, 4, 5])]
    
    # Count lesions by PRIMARY class
    lesion_counts = df_filtered['PRIMARY'].value_counts().sort_index()
    
    return lesion_counts

def print_table(lesion_counts):
    """Print the lesion distribution as a formatted table in the console."""
    print("\n" + "="*50)
    print("LESION DISTRIBUTION BY PRIMARY CLASS")
    print("="*50)
    print(f"{'PRIMARY Class':<20} {'Number of Lesions':<20}")
    print("-"*50)
    
    for primary_class, count in lesion_counts.items():
        print(f"{int(primary_class):<20} {int(count):<20}")
    
    print("-"*50)
    print(f"{'TOTAL':<20} {int(lesion_counts.sum()):<20}")
    print("="*50 + "\n")

def create_visualization(lesion_counts):
    """Create and save a histogram visualization of the lesion distribution."""
    # Create figure and axis
    fig, ax = plt.subplots(figsize=(10, 6))
    
    
    # Create bar plot
    bars = ax.bar([str(int(x)) for x in lesion_counts.index], 
                   lesion_counts.values,
                   edgecolor='black', 
                   linewidth=1.5,
                   alpha=0.8)
    
    # Add value labels on top of bars
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height)}',
                ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    # Customize the plot
    ax.set_xlabel('PRIMARY Class', fontsize=13, fontweight='bold')
    ax.set_ylabel('Number of Lesions', fontsize=13, fontweight='bold')
    ax.set_title('Distribution of Lesions by PRIMARY Class', 
                 fontsize=14, fontweight='bold', pad=20)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.set_axisbelow(True)
    
    # Set y-axis to start from 0
    ax.set_ylim(0, max(lesion_counts.values) * 1.1)
    
    # Improve layout
    plt.tight_layout()
    
    # Save the figure
    output_path = Path(__file__).parent / 'lesion_distribution.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Visualization saved to: {output_path}")
    
    # Display the plot
    plt.show()

def main():
    """Main function to run the analysis."""
    print("\nAnalyzing lesion distribution...")
    
    # Load and analyze data
    lesion_counts = load_and_analyze_lesions()
    
    # Print table to console
    print_table(lesion_counts)
    
    # Create and save visualization
    print("Creating visualization...")
    create_visualization(lesion_counts)
    
    print("✓ Analysis complete!")

if __name__ == "__main__":
    main()
