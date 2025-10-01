"""
Performing a sequential dilution when very small sample concentrations in
in comparison to the stock solution must be prepared.
"""

import pandas as pd
import numpy as np
from dilution_solver.routines import calculate_stock_volumes
from dilution_solver.routines import validate_or_optimize
from dilution_solver.routines import calculate_sample_concentrations
from dilution_solver.routines import create_sequential_dilutions


def sequential_dilution(min_pipetting_vol = 0.02, intermediate_stock_vol = 1):
    """
    It is possible to solve for the dilution of any compound into any sample,
    given an arbitrary amount which can be transferred.
    However, in reality, the volume required to be transferred may be so small
    as to be impossible to measure, given the liquid transfer apparatus
    available. For instance, a 2 M solution must be diluted 1000 times to get a
    0.002 M solution. If the final solution volume is 100 μL, this requires
    pipetting a volume of 100 nL - too small for a 20 μL pipette.
    Therefore, an intermediate dilution is required so that realistic volumes
    can be prepared.

    1. Establish the minimum volume which can be transferred.
    2. Find which volumes transferred to samples are below this minimum
       transfer volume.
    3. Create a new, intermediate stock solution for these samples, created
       from an existing stock solution, which can be pipetted with a
       reasonable volume. Create a new stock solution to be prepared.
    4. Note that this new stock solution is 'special', and must be created as a
       sample from an existing stock, yet is not a sample which will be
       measured.

    #TODO:
    - multiple dilutions round (now 1 intermediate dilution can be made)
    - double check concentration (especially when there is an error due to a too low concentration)
    - prob one pipette should be used -> if 1 uL is margin in P20, P1000 will be used to do 999 uL (but this is not accurate)
    """

    ## Stocks
    # Concentrations of four stock solutions, one for each component
    stock_df = pd.read_csv("data/stocks.csv")
    stock_c = stock_df.concentration.to_numpy()
    bounds = [(row.lower_bound, row.upper_bound) for _, row in stock_df.iterrows()]

    ## Targets
    target_df = pd.read_csv("data/targets.csv")
    # Target concentrations
    targets_c = target_df.drop(columns=["sample_name", "volume"]).to_numpy()
    # Target volumes
    targets_v = target_df.volume.to_numpy()

    # Lowest volume which can be transferred
    min_volume = min_pipetting_vol

    stock_concs = validate_or_optimize(stock_c, targets_c, targets_v, bounds)

    stock_volumes, solvent_volumes = calculate_stock_volumes(
        stock_concs, targets_c, targets_v
    )
    

    new_stock_volumes, new_stock_concs, idxs_stock_diluted = create_sequential_dilutions(
        stock_volumes,
        solvent_volumes,
        stock_concs,
        targets_c,
        targets_v,
        min_volume,
    )
    # calculate solvent volumes
    solvent_volumes_updated = targets_v - new_stock_volumes.sum(axis=1)

    stock_names_dil = []
    if idxs_stock_diluted:
        targets_c_stock_dil = []
        for i, idx_stock_diluted in enumerate(idxs_stock_diluted):
            stock_names_dil.append(stock_df.stock_name[idx_stock_diluted] + "_diluted")
            target_c_stock_dil = np.zeros(len(stock_concs))
            target_c_stock_dil[idx_stock_diluted] = new_stock_concs[len(stock_concs)+i]
            targets_c_stock_dil.append(target_c_stock_dil)

        targets_v_stock_dil = intermediate_stock_vol * np.ones(len(new_stock_concs[idxs_stock_diluted]))
        stock_volumes_dil, solvent_volumes_dil  = calculate_stock_volumes(stock_concs, targets_c_stock_dil, targets_v_stock_dil)

        # Create result output intermediate solution
        stock_design = pd.DataFrame()
        stock_design["stock_name"] = stock_df.stock_name
        stock_design["concentration"] = stock_concs
        stock_design["minimum_volume"] = stock_volumes_dil.sum(axis=0)

        target_design = pd.DataFrame(
            stock_volumes_dil, columns=[f"{stock}_volume" for stock in stock_df.stock_name]
        )
        target_design["sample_name"] = stock_names_dil
        target_design["solvent"] = solvent_volumes_dil
        cols = ["sample_name"] + [col for col in target_design.columns if col != "sample_name"]
        target_design = target_design[cols]
        
        # Output to csv
        stock_design.to_csv("data/stock_design_intermediate.csv", index=False)
        target_design.to_csv("data/target_design_intermediate.csv", index=False)
        



    # df stock design
    stock_design = pd.DataFrame()
    stock_names = stock_df.stock_name.to_list()
    if idxs_stock_diluted:
        for idx_stock_diluted in idxs_stock_diluted:
            stock_name_diluted = stock_df.stock_name[idx_stock_diluted] + "_diluted"
            stock_names.append(stock_name_diluted)
    stock_design["stock_name"] = stock_names
    stock_design["concentration"] = new_stock_concs
    stock_design["minimum_volume"] = new_stock_volumes.sum(axis=0)
    # df target design
    concentrations = calculate_sample_concentrations(stock_c=new_stock_concs, stock_v=new_stock_volumes, targets_v=targets_v)
    target_design = pd.DataFrame(
        new_stock_volumes, columns=[f"{stock}_volume" for stock in stock_names]
    )
    # Add concentration columns for each stock/component
    for i, stock in enumerate(stock_names):
        if "_diluted" in stock:
            stock = stock.replace("_diluted", "")
        target_design[f"{stock}_concentration"] = concentrations[:, i]
    target_design["sample_name"] = target_df.sample_name
    target_design["solvent"] = solvent_volumes_updated
    cols = ["sample_name"] + [col for col in target_design.columns if col != "sample_name"]
    target_design = target_design[cols]
    print(target_design)

    # save as csv
    stock_design.to_csv("data/stocks_design.csv", index=False)
    target_design.to_csv("data/target_design.csv", index=False)

def main():
    sequential_dilution()


if __name__ == "__main__":
    main()
