from mp_api.client import MPRester
import pandas as pd
import os
import zipfile
from itertools import combinations
from tqdm import tqdm  # for progress bar
from pymatgen.core import Structure

# Define elements in the reaction
elements = ["Elements"]

all_compounds = []
with MPRester("API Key") as mpr:
    # Loop through possible combination lengths (2 to all elements)
    for r in range(2, len(elements) + 1):
        for element_comb in combinations(elements, r):
            print(f"Searching: {'-'.join(element_comb)}")
            docs = mpr.materials.summary.search(
                chemsys='-'.join(element_comb),
                fields=["material_id", "formula_pretty", "formation_energy_per_atom",
                        "energy_above_hull", "symmetry"],
            )
            all_compounds.extend(docs)

# Convert all collected results to a DataFrame
data = []
for doc in all_compounds:
    data.append({
        "Material ID": doc.material_id,
        "Formula": doc.formula_pretty,
        "Formation Energy (eV/atom)": doc.formation_energy_per_atom,
        "Energy Above Hull (eV/atom)": doc.energy_above_hull,
        "Space Group": doc.symmetry.symbol if hasattr(doc, 'symmetry') and doc.symmetry else None
    })

df = pd.DataFrame(data)

# Check if we got any results
if len(df) == 0:
    print("No materials found! Check your query or API key.")
else:
    # Sort by formation energy (ascending, most stable first)
    df_sorted = df.sort_values(by="Formation Energy (eV/atom)")

    # Save to Excel
    desktop = os.path.join(os.path.expanduser("~"), "File Path")
    save_path = os.path.join(desktop, "File Name.xlsx")
    df_sorted.to_excel(save_path, index=False)

    print(f"Found {len(df)} compounds. Saved to 'File Name.xlsx'.")
    print(df_sorted.head(10))  # Preview top 10 most stable compounds

    # Download CIF files and create ZIP archive
    print("\nDownloading CIF files...")
    zip_path = os.path.join(desktop, "File name.zip")

    with zipfile.ZipFile(zip_path, 'w') as zipf:
        with MPRester("API Key") as mpr:
            for material_id in tqdm(df_sorted['Material ID']):
                try:
                    # Get the structure
                    structure = mpr.get_structure_by_material_id(material_id)
                    # Convert to CIF string using the correct method
                    cif_data = structure.to(fmt="cif")
                    # Create a filename with material_id and formula
                    formula = df_sorted[df_sorted['Material ID'] == material_id]['Formula'].values[0]
                    filename = f"{material_id}_{formula}.cif"
                    # Add to zip file
                    zipf.writestr(filename, cif_data)
                except Exception as e:
                    print(f"\nFailed to download {material_id}: {str(e)}")

    print(f"\nAll CIF files saved to {zip_path}")